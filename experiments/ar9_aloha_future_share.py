"""AR9：planning future 階段的條件 frame 跨候選共用（E7 用在 planning model）。

推論模式：AR planning（官方 ALOHA policy＋planning model）。action 階段用 AR8 最快的無損等級變體
（condshare，8 個候選一批＋條件共用）；planning 用 AR5 的 CRN 配置（crn0 的 seed）。

ALOHA 的 latent frame：0 空白、1 目前 proprio、2–4 目前影像、5 action、6–9 future、10 value。future 階段以
frame 0–5 為條件（min_num_conditional_frames + 1），其中 0–4 是同一個觀測、所有候選相同，5 是各候選的 action。
共用時（Planner.share_future）第 0 列完整計算，其餘列只算 frame 5 之後的 token，並沿用第 0 列 frame 0–4 的
K/V（近似：雙向 attention 下 frame 0–4 的深層表示會受各列自己的 token 影響）。value 階段的條件是各候選自己的
future，跨候選沒有可共用的 frame，所以不共用。

每個觀測：
  1. 檢查 action 階段產生的 latent 在 frame 0–4 是否各候選完全相同（共用的前提）；
  2. 兩種 CRN 配置 × {不共用, 共用}：計時、選中的候選、成員 value；
  3. 共用與不共用的成員 value 差（候選相對部分），和 AR7 的 batch 數值差、CRN 雜訊比較；
  4. 用與選擇無關的 CRN 噪聲（crn1、crn2）評 8 個候選（不共用），算各配置選中候選的捕獲率。

輸出 outputs/ar9/<run>/decisions.jsonl、summary.json
    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    HF_HUB_OFFLINE=1 $AL experiments/ar9_aloha_future_share.py --run main --n-obs 10
"""

import argparse
import json
import time

import common  # noqa: F401
from common import env_info, out_dir, save_json

import numpy as np
import torch

from ar0_aloha_planning import PLANNING_CFG, sample_observations
from ar2_aloha_lossless import N, FastAR
from ar5_aloha_adaptive import MemberExecutor, run_policy
from ar5_aloha_pool import Planner, fix_cudnn
from ar8_aloha_action_stage import PLANS, action_batched, evaluate


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--n-obs", type=int, default=10)
    ap.add_argument("--start", type=int, default=20)
    a = ap.parse_args()
    from cosmos_policy.experiments.robot.aloha import deploy as D

    out = out_dir(f"ar9/{a.run}")
    save_json(dict(args=vars(a)), out / "config.json")
    pl = Planner(FastAR(D.PolicyServer(D.DeployConfig(**PLANNING_CFG))))
    save_json(env_info() | {"cudnn_after_load": fix_cudnn(True),
                            "plan_min_num_conditional_frames": int(pl.fast.plan.config.min_num_conditional_frames)},
              out / "env.json")
    obs_list = sample_observations(a.start + a.n_obs, 0)[a.start:]

    def P(o):
        return {k: (v.copy() if hasattr(v, "copy") else v) for k, v in o["payload"].items()}

    # warmup
    c = action_batched(pl, P(obs_list[0]), shared=True)
    for share in (False, True):
        pl.share_future = share
        for spec in PLANS.values():
            run_policy(MemberExecutor(pl, c, "crn0"), spec)
    pl.share_future = False

    recs = []
    with open(out / "decisions.jsonl", "w") as fo:
        for o in obs_list:
            t = sync()
            ctx = action_batched(pl, P(o), shared=True)
            t_act = sync() - t
            nc = pl.fast.plan.config.min_num_conditional_frames
            g = ctx["gen"][:, :, :nc]
            rec = dict(id=o["id"], task=o["task"], t_action=t_act, t_plan={}, sel={}, val_diff={},
                       cond_frames_identical=bool(torch.equal(g, g[:1].expand_as(g))),
                       cond_frames_max_diff=float((g - g[:1]).abs().max().item()))
            vals = {}
            for name, spec in PLANS.items():
                for share in (False, True):
                    pl.share_future = share
                    ex = MemberExecutor(pl, ctx, "crn0")
                    t = sync()
                    q = run_policy(ex, spec)
                    key = f"{name}{'+share' if share else ''}"
                    rec["t_plan"][key] = sync() - t
                    rec["sel"][key] = int(q)
                    vals[key] = dict(ex.val)
                # 成員 value 差：每個 (j, i) 成員的候選相對差
                u, s = vals[name], vals[f"{name}+share"]
                mem = sorted({(j, i) for _, j, i in u})
                d = np.array([[s[(q, j, i)] - u[(q, j, i)] for q in range(N)] for j, i in mem])  # (成員, N)
                rel = d - d.mean(1, keepdims=True)
                rec["val_diff"][name] = dict(max_abs=float(np.abs(d).max()), rel_sd=float(rel.std()),
                                             common=float(d.mean()))
            pl.share_future = False
            t = sync()
            V = evaluate(pl, [ctx])
            rec["t_eval"] = sync() - t
            H = max(V.max() - V.mean(), 1e-12)
            rec["captured_eval"] = {k: float((V[q] - V.mean()) / H) for k, q in rec["sel"].items()}
            rec["cand_value"] = V.tolist()
            recs.append(rec)
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            print(f"[ar9] {o['id']} 條件 frame 相同 {rec['cond_frames_identical']}（差 {rec['cond_frames_max_diff']:.1e}）"
                  f"｜action {t_act:.1f}s｜plan " + "，".join(f"{k} {v:.2f}s" for k, v in rec["t_plan"].items())
                  + "｜選 " + "，".join(f"{k} {v}" for k, v in rec["sel"].items())
                  + "｜value 相對差 " + "，".join(f"{k} {v['rel_sd']:.1e}" for k, v in rec["val_diff"].items()), flush=True)

    summ = dict(cond_frames_identical=float(np.mean([r["cond_frames_identical"] for r in recs])))
    for key in recs[0]["t_plan"]:
        summ[key] = dict(t_plan_s=float(np.mean([r["t_plan"][key] for r in recs])),
                         t_total_s=float(np.mean([r["t_action"] + r["t_plan"][key] for r in recs])),
                         captured_eval=float(np.mean([r["captured_eval"][key] for r in recs])))
    for name in PLANS:
        summ[name]["same_selection_with_share"] = float(np.mean([r["sel"][name] == r["sel"][f"{name}+share"] for r in recs]))
        summ[name]["val_rel_sd_mean"] = float(np.mean([r["val_diff"][name]["rel_sd"] for r in recs]))
        summ[name]["val_max_abs"] = float(np.max([r["val_diff"][name]["max_abs"] for r in recs]))
    summ["t_action_s"] = float(np.mean([r["t_action"] for r in recs]))
    save_json(summ, out / "summary.json")
    print(json.dumps(summ, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
