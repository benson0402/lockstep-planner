"""AR8：CRN planning 之後的 Amdahl 瓶頸——action 階段的批次化與條件共用，端到端比較。

推論模式：AR planning（官方 ALOHA policy＋planning model）。AR5 之後，CRN planning（2 future × 1 value）
只剩 6.6 s，官方 serial 的 action 階段（8 × get_action，13 s）佔 66%。這裡把 PD-ALOHA 的 action 加速
（E2 批次、E7 條件共用、減步）用在 AR planning 的 action 階段，接上 CRN planning。

action 階段變體（候選 q 的 seed 一律 base+q，與官方 AR 相同）：
  serial     官方：8 次 get_action，encode 一次（AR2，與官方逐位元相同）
  batched    8 個候選一批，per-candidate noise（數學上同分佈，數值不同）
  condshare  batched＋條件 token 跨候選共用（E7，近似）
  batched_s5 batched，action 5 步（改變取樣器，權衡點）

每個變體接兩種 CRN planning（crn0 的 seed）：J01 I0（128 fwd）、J0 I0（96 fwd）；serial 另接官方 15 成員。

端到端品質（沒有模擬器，用 planner 自己的評價）：所有變體的 4 × 8 = 32 個候選放在一起，用與選擇無關的
CRN 噪聲（crn1、crn2 的 seed，所有候選共用，所以變體之間是配對比較）評一次
  V_eval = future 1/3/5 步 × value 1 步 的平均，兩組 seed 再平均。
報告每條 pipeline 選中候選的 V_eval（減掉同觀測官方 pipeline 的值），以及每個變體候選的平均與最大 V_eval
（候選本身的品質）、action 與 serial／batched 的差、候選間多樣性。

輸出 outputs/ar8/<run>/decisions.jsonl、summary.json
    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    HF_HUB_OFFLINE=1 $AL experiments/ar8_aloha_action_stage.py --run main --n-obs 10
"""

import argparse
import contextlib
import json
import time

import common  # noqa: F401
from common import env_info, out_dir, save_json

import numpy as np
import torch

from ar0_aloha_planning import PLANNING_CFG, sample_observations
from ar2_aloha_lossless import N, FastAR, slice_batch
from ar5_aloha_adaptive import MemberExecutor, run_policy
from ar5_aloha_pool import Planner, fix_cudnn, set_spec
from e7_cond_share import cond_share
from fastpath import per_candidate_noise

VARIANTS = ("serial", "batched", "condshare", "batched_s5")
PLANS = {"crn_J01_I0": "static:01:0:crn0", "crn_J0_I0": "static:0:0:crn0"}


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def action_batched(pl: Planner, payload, shared=False, steps=None):
    """8 個候選一批（seed base+q），回傳與 Planner.action_stage 相同格式的 ctx。"""
    from cosmos_policy.experiments.robot import cosmos_utils as CU

    f, cfg = pl.fast, pl.cfg
    f.cache.reset()
    ob = dict(payload, proprio=np.tile(np.asarray(payload["proprio"], dtype=np.float32), (N, 1)))
    seeds = [pl.base + q for q in range(N)]
    cs = cond_share(f.policy.net, f.policy.config.min_num_conditional_frames) if shared else contextlib.nullcontext()
    with f.cache.active(), per_candidate_noise(f.policy, seeds), cs:
        r = CU.get_action(cfg, f.policy, f.s.dataset_stats, ob, payload["task_description"], seed=pl.base,
                          num_denoising_steps_action=steps or cfg.num_denoising_steps_action,
                          generate_future_state_and_value_in_parallel=False, batch_size=N)
    a = np.asarray(r["actions"], dtype=np.float32)
    return dict(gen=r["generated_latent"], orig=r["orig_clean_latent_frames"], li=r["latent_indices"],
                db1=slice_batch(r["data_batch"], 0, 1, B=N), actions=a.reshape(N, -1, a.shape[-1]))


def run_action(pl, payload, v):
    if v == "serial":
        return pl.action_stage(payload)
    return action_batched(pl, payload, shared=(v == "condshare"), steps=5 if v == "batched_s5" else None)


def evaluate(pl, ctxs, set_names=("crn1", "crn2"), J=(0, 1, 2), chunk=16):
    """所有變體的候選一起評：共用 CRN 噪聲，future J × value 1 步，回傳 (變體數 × N,) 的平均 value。"""
    ctx = dict(gen=torch.cat([c["gen"] for c in ctxs], 0), orig=torch.cat([c["orig"] for c in ctxs], 0),
               li=ctxs[0]["li"], db1=ctxs[0]["db1"])
    M = len(ctxs) * N
    tot = np.zeros(M)
    for s in set_names:
        fs, vs, steps_f, steps_v = set_spec(s, pl.base)
        vals = np.zeros((M, len(J)))
        for k, j in enumerate(J):
            lat = torch.cat([pl.futures(ctx, list(range(a, min(a + chunk, M))), [fs(0, j)] * (min(a + chunk, M) - a),
                                        steps_f[j]) for a in range(0, M, chunk)], 0)
            vals[:, k] = pl.values(ctx, lat, [vs(0, j, 0)] * M, steps_v[0], max_batch=chunk)
        tot += vals.mean(1)
    return tot / len(set_names)


def pairwise(a):
    """候選間多樣性：兩兩 action 平均絕對差的平均。"""
    a = a.reshape(a.shape[0], -1)
    return float(np.mean([np.abs(a[i] - a[k]).mean() for i in range(len(a)) for k in range(i + 1, len(a))]))


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--n-obs", type=int, default=10)
    ap.add_argument("--start", type=int, default=20)
    a = ap.parse_args()
    from cosmos_policy.experiments.robot.aloha import deploy as D

    out = out_dir(f"ar8/{a.run}")
    save_json(dict(args=vars(a)), out / "config.json")
    pl = Planner(FastAR(D.PolicyServer(D.DeployConfig(**PLANNING_CFG))))
    save_json(env_info() | {"cudnn_after_load": fix_cudnn(True)}, out / "env.json")
    obs_list = sample_observations(a.start + a.n_obs, 0)[a.start:]

    def P(o):
        return {k: (v.copy() if hasattr(v, "copy") else v) for k, v in o["payload"].items()}

    # warmup：每個變體與 planning 各跑一次
    for v in VARIANTS:
        c = run_action(pl, P(obs_list[0]), v)
        for spec in PLANS.values():
            run_policy(MemberExecutor(pl, c, "crn0"), spec)
    recs = []
    with open(out / "decisions.jsonl", "w") as fo:
        for o in obs_list:
            ctxs, rec = [], dict(id=o["id"], task=o["task"], t_action={}, t_plan={}, sel={})
            for v in VARIANTS:
                t = sync()
                c = run_action(pl, P(o), v)
                rec["t_action"][v] = sync() - t
                ctxs.append(c)
                for name, spec in PLANS.items():
                    t = sync()
                    q = run_policy(MemberExecutor(pl, c, "crn0"), spec)
                    rec["t_plan"][f"{v}+{name}"] = sync() - t
                    rec["sel"][f"{v}+{name}"] = int(q)
                if v == "serial":
                    t = sync()
                    q = run_policy(MemberExecutor(pl, c, "off0"), "official")
                    rec["t_plan"]["serial+official"] = sync() - t
                    rec["sel"]["serial+official"] = int(q)
            t = sync()
            V = evaluate(pl, ctxs)
            rec["t_eval"] = sync() - t
            Vv = {v: V[k * N:(k + 1) * N] for k, v in enumerate(VARIANTS)}
            rec["cand_value"] = {v: x.tolist() for v, x in Vv.items()}
            rec["cand_mean"] = {v: float(x.mean()) for v, x in Vv.items()}
            rec["cand_max"] = {v: float(x.max()) for v, x in Vv.items()}
            base = Vv["serial"][rec["sel"]["serial+official"]]
            rec["sel_value_vs_official"] = {p: float(Vv[p.split("+")[0]][q] - base) for p, q in rec["sel"].items()}
            # 選中候選在該變體候選中的捕獲率（V_eval 當參考值；÷ 該變體 max − mean）
            rec["captured_eval"] = {}
            for p, q in rec["sel"].items():
                x = Vv[p.split("+")[0]]
                rec["captured_eval"][p] = float((x[q] - x.mean()) / max(x.max() - x.mean(), 1e-12))
            acts = {v: c["actions"] for v, c in zip(VARIANTS, ctxs)}
            rec["action_diff_vs_serial"] = {v: float(np.abs(acts[v] - acts["serial"]).max()) for v in VARIANTS}
            rec["action_diff_vs_batched"] = {v: float(np.abs(acts[v] - acts["batched"]).max()) for v in VARIANTS}
            rec["diversity"] = {v: pairwise(acts[v]) for v in VARIANTS}
            recs.append(rec)
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            print(f"[ar8] {o['id']} action " + "，".join(f"{v} {t:.1f}s" for v, t in rec["t_action"].items())
                  + "｜選中 V−官方(×1e-4) " + "，".join(f"{p} {1e4 * x:+.1f}" for p, x in rec["sel_value_vs_official"].items())
                  + "｜多樣性 " + "，".join(f"{v} {x:.1e}" for v, x in rec["diversity"].items()), flush=True)

    summ = {}
    pipes = list(recs[0]["sel"])
    for p in pipes:
        v = p.split("+")[0]
        tt = [r["t_action"][v] + r["t_plan"][p] for r in recs]
        d = np.array([r["sel_value_vs_official"][p] for r in recs])
        bs = d[np.random.default_rng(0).integers(0, len(d), (5000, len(d)))].mean(1)
        summ[p] = dict(t_total_s=float(np.mean(tt)), t_action_s=float(np.mean([r["t_action"][v] for r in recs])),
                       t_plan_s=float(np.mean([r["t_plan"][p] for r in recs])),
                       sel_value_vs_official=float(d.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    for v in VARIANTS:
        dm = np.array([r["cand_mean"][v] - r["cand_mean"]["serial"] for r in recs])
        summ[f"cands:{v}"] = dict(mean_vs_serial=float(dm.mean()), mean_vs_serial_sd=float(dm.std(ddof=1)),
                                  max_vs_serial=float(np.mean([r["cand_max"][v] - r["cand_max"]["serial"] for r in recs])),
                                  diversity=float(np.mean([r["diversity"][v] for r in recs])),
                                  action_diff_vs_serial=float(np.max([r["action_diff_vs_serial"][v] for r in recs])),
                                  action_diff_vs_batched=float(np.max([r["action_diff_vs_batched"][v] for r in recs])))
    save_json(summ, out / "summary.json")
    print(json.dumps(summ, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
