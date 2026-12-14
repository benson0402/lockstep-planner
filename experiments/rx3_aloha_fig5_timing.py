"""X3（縮減）：Figure 5 的每一條放在同一批狀態（obs 040–049）上重量，只計時、不評品質。

推論模式：AR planning（官方 ALOHA policy＋planning model），cudnn 固定（AR11）。
審稿 R21：原 Figure 5 混用了不同狀態集合（ar8 的 obs 020–029、ar10 的 obs 040–139、ar0 的 obs 000–019）。
這裡把「Unmodified official」以外的每一條在同一批 10 個狀態上量 action 與 planning 兩階段的時間，
迴圈順序為「重複 → 狀態 → 條」，同一狀態內所有條連續跑完。Unmodified official 另用
`ar0_aloha_planning.py --start 40` 量。

| key              | 圖上標籤               | action                                     | planning                                         |
| official_batched | Batched official       | run_action(serial)                         | run_policy(MemberExecutor(off0), "official")     |
| crn2x1           | + CRN 2×1              | run_action(serial)                         | run_policy(MemberExecutor(crn0), crn_J01_I0)     |
| batched_actions  | + batched actions      | run_action(batched)                        | 同上                                             |
| shared_action    | + shared action cond.  | run_action(condshare)                      | 同上                                             |
| shared_future    | + shared future cond.  | action_condshare(0)                        | members(crn0, J=(0,1), I=(0,), share=True)       |
| n16              | Lockstep, N = 16       | action_condshare(0)＋action_condshare(N)   | members(concat, crn0, J=(0,1), I=(0,), share=True) |

輸出 outputs/rx3/<run>/：timings.jsonl（每 (重複, 狀態, 條) 一列）、summary.json、config.json、env.json。
    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    HF_HUB_OFFLINE=1 $AL experiments/rx3_aloha_fig5_timing.py --run main_x3 --start 40 --n-obs 10 --repeats 5
"""

import argparse
import json
import subprocess

import common  # noqa: F401
from common import env_info, out_dir, save_json

import numpy as np
import torch

from ar0_aloha_planning import PLANNING_CFG, sample_observations
from ar2_aloha_lossless import N, FastAR
from ar5_aloha_adaptive import MemberExecutor, run_policy
from ar5_aloha_pool import Planner, fix_cudnn
from ar8_aloha_action_stage import PLANS, run_action, sync
from ar10_aloha_scale import action_condshare, concat, members

BARS = (("official_batched", "Batched official"), ("crn2x1", "+ CRN 2×1"), ("batched_actions", "+ batched actions"),
        ("shared_action", "+ shared action cond."), ("shared_future", "+ shared future cond."),
        ("n16", "Lockstep, N = 16"))


def gpu_state():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,power.draw", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip()
    except Exception as e:  # 記錄失敗不影響計時
        return f"error: {e}"


def run_bar(pl, key, payload_fn):
    """回傳 (t_action, t_plan)，兩段各自以 torch.cuda.synchronize() 包住。"""
    pl.share_future = False  # MemberExecutor 的條都不共用 future 條件
    if key in ("official_batched", "crn2x1", "batched_actions", "shared_action"):
        v = {"official_batched": "serial", "crn2x1": "serial", "batched_actions": "batched",
             "shared_action": "condshare"}[key]
        t = sync()
        c = run_action(pl, payload_fn(), v)
        t_action = sync() - t
        t = sync()
        if key == "official_batched":
            run_policy(MemberExecutor(pl, c, "off0"), "official")
        else:
            run_policy(MemberExecutor(pl, c, "crn0"), PLANS["crn_J01_I0"])
        return t_action, sync() - t
    if key == "shared_future":
        t = sync()
        A = action_condshare(pl, payload_fn(), 0)
        t_action = sync() - t
        t = sync()
        members(pl, A, "crn0", J=(0, 1), I=(0,), share=True)
        return t_action, sync() - t
    if key == "n16":
        t = sync()
        A = action_condshare(pl, payload_fn(), 0)
        B = action_condshare(pl, payload_fn(), N)
        t_action = sync() - t
        AB = concat([A, B])
        t = sync()
        members(pl, AB, "crn0", J=(0, 1), I=(0,), share=True)
        return t_action, sync() - t
    raise ValueError(key)


def summarize(out, n_states, n_repeats):
    recs = [json.loads(line) for line in open(out / "timings.jsonl")]
    res = dict(n_states=n_states, n_repeats=n_repeats, bars={})
    for key, label in BARS:
        per_rep = {}
        for r in recs:
            if r["bar"] == key:
                per_rep.setdefault(r["repeat"], []).append(r)
        if not per_rep:
            continue
        # 先對狀態平均，再對重複平均；標準差是重複之間的
        a = np.array([np.mean([x["t_action_s"] for x in v]) for v in per_rep.values()])
        p = np.array([np.mean([x["t_plan_s"] for x in v]) for v in per_rep.values()])
        t = a + p
        sd = (lambda x: float(x.std(ddof=1)) if len(x) > 1 else 0.0)
        res["bars"][key] = dict(label=label, t_action_s=float(a.mean()), t_plan_s=float(p.mean()),
                                t_total_s=float(t.mean()), t_action_sd_s=sd(a), t_plan_sd_s=sd(p),
                                t_total_sd_s=sd(t), n_states=len(next(iter(per_rep.values()))),
                                n_repeats=len(per_rep))
    base = res["bars"].get("official_batched", {}).get("t_total_s")
    if base:
        for v in res["bars"].values():
            v["speedup_vs_batched_official"] = base / v["t_total_s"]
    save_json(res, out / "summary.json")
    print(json.dumps(res, indent=1, ensure_ascii=False), flush=True)
    return res


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main_x3")
    ap.add_argument("--start", type=int, default=40)
    ap.add_argument("--n-obs", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()
    from cosmos_policy.experiments.robot.aloha import deploy as D

    out = out_dir(f"rx3/{a.run}")
    save_json(dict(args=vars(a), bars=[k for k, _ in BARS], planning_cfg=PLANNING_CFG), out / "config.json")
    pl = Planner(FastAR(D.PolicyServer(D.DeployConfig(**PLANNING_CFG))))
    before = fix_cudnn(True)
    save_json(env_info() | {"cudnn_after_load": before,
                            "cudnn_used": dict(benchmark=torch.backends.cudnn.benchmark,
                                               deterministic=torch.backends.cudnn.deterministic)},
              out / "env.json")
    obs_list = sample_observations(a.start + a.n_obs, 0)[a.start:]
    print(f"[rx3] 狀態 {obs_list[0]['id']}–{obs_list[-1]['id']}，{a.repeats} 次重複", flush=True)

    def P(o):
        return lambda: {k: (v.copy() if hasattr(v, "copy") else v) for k, v in o["payload"].items()}

    # warmup：每一條在第一個狀態跑一次，不計入
    for key, _ in BARS:
        ta, tp = run_bar(pl, key, P(obs_list[0]))
        print(f"[rx3] warmup {key}: action {ta:.2f} s, plan {tp:.2f} s", flush=True)

    with open(out / "timings.jsonl", "w") as fo:
        for rep in range(a.repeats):
            g = gpu_state()
            print(f"[rx3] 重複 {rep}：GPU {g}", flush=True)
            for o in obs_list:
                for key, _ in BARS:
                    ta, tp = run_bar(pl, key, P(o))
                    rec = dict(repeat=rep, id=o["id"], task=o["task"], bar=key, t_action_s=ta, t_plan_s=tp,
                               t_total_s=ta + tp, gpu_at_repeat_start=g)
                    fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fo.flush()
                print(f"[rx3] rep {rep} {o['id']}：" + "；".join(
                    f"{k}" for k, _ in BARS) + " 完成", flush=True)
    summarize(out, len(obs_list), a.repeats)


if __name__ == "__main__":
    main()
