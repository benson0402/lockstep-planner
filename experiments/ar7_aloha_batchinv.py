"""AR7：AR planning 的 batch invariance——同一列的 future／value 是否只取決於自己的輸入？

推論模式：AR planning（官方 ALOHA policy＋planning model）。action 階段官方 serial；future／value 用
ar5 的 Planner（per-candidate noise），噪聲用 CRN 組 crn0 的 seed（所有候選共用），所以理想上
同一列的輸出只取決於候選本身。這裡改變的只有「同一批還有誰、batch 多大、自己在第幾列」。

測試（每個觀測）：
  future（1 步，j=0）：batch 1、2、4、8（基準）、16（8 列重複兩次）、8 列反序、8 列內容換掉一半
                       （[0,1,2,3,0,1,2,3]），比較每列 latent 與基準的最大差。
  value（1 步與 5 步，i=0）：同一組 future latent（基準），value batch 1、2、4、8（基準）、16、24、48
                       （重複列補滿）、8 列反序；比較每列 value 與基準的差。
  下游：batch 1 算出的 future，再用 batch 8 算 value，看 future 階段的差傳到 value 有多大。

value 差拆成「所有候選一起偏」（共模，不影響排序）和「候選相對」（扣掉候選平均，影響排序），
後者和 CRN 單一成員的相對雜訊標準差（約 2e-4，AR5）比較。

輸出 outputs/ar7/<run>/batchinv.jsonl、summary.json
    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    HF_HUB_OFFLINE=1 $AL experiments/ar7_aloha_batchinv.py --run main --n-obs 5
"""

import argparse
import json

import common  # noqa: F401
from common import env_info, out_dir, save_json

import numpy as np
import torch

from ar0_aloha_planning import PLANNING_CFG, sample_observations
from ar2_aloha_lossless import N, FastAR
from ar5_aloha_pool import Planner, fix_cudnn, set_spec


def rel(d):
    """候選相對部分：扣掉候選平均。"""
    d = np.asarray(d, dtype=np.float64)
    return d - d.mean()


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--n-obs", type=int, default=5)
    ap.add_argument("--start", type=int, default=20, help="預設用 held-out 觀測（obs 020 起）")
    a = ap.parse_args()
    from cosmos_policy.experiments.robot.aloha import deploy as D

    out = out_dir(f"ar7/{a.run}")
    save_json(dict(args=vars(a)), out / "config.json")
    pl = Planner(FastAR(D.PolicyServer(D.DeployConfig(**PLANNING_CFG))))
    save_json(env_info() | {"cudnn_after_load": fix_cudnn(True)}, out / "env.json")
    fs, vs, _, _ = set_spec("crn0", pl.base)
    obs_list = sample_observations(a.start + a.n_obs, 0)[a.start:]
    Q = list(range(N))
    recs = []
    with open(out / "batchinv.jsonl", "w") as fo:
        for o in obs_list:
            payload = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in o["payload"].items()}
            ctx = pl.action_stage(payload)
            fut = lambda qs: pl.futures(ctx, qs, [fs(q, 0) for q in qs], 1)  # noqa: E731
            F8 = fut(Q)
            rec = dict(id=o["id"], task=o["task"], future={}, value={}, downstream={})

            def fdiff(rows, qs):
                return float(max((rows[k] - F8[q]).abs().max().item() for k, q in enumerate(qs)))

            # ---- future 階段
            for B in (1, 2, 4):
                rows = torch.cat([fut(Q[s:s + B]) for s in range(0, N, B)], 0)
                rec["future"][f"B{B}"] = fdiff(rows, Q)
                if B == 1:
                    F1 = rows
            R = fut(Q + Q)
            rec["future"]["B16_first"] = fdiff(R[:N], Q)
            rec["future"]["B16_second"] = fdiff(R[N:], Q)
            rec["future"]["B16_copies_equal"] = bool(torch.equal(R[:N], R[N:]))
            rev = Q[::-1]
            rec["future"]["B8_reversed"] = fdiff(fut(rev), rev)
            half = [0, 1, 2, 3, 0, 1, 2, 3]
            Rh = fut(half)
            rec["future"]["B8_content_half"] = fdiff(Rh[:4], half[:4])

            # ---- value 階段（固定 future latent = F8）
            for steps in (1, 5):
                seeds = [vs(q, 0, 0) for q in Q]
                v8 = np.array(pl.values(ctx, F8, seeds, steps, max_batch=N))
                d = {}
                for B in (1, 2, 4, 16, 24, 48):
                    if B < N:
                        v = np.array(pl.values(ctx, F8, seeds, steps, max_batch=B))
                    else:
                        reps = B // N
                        v_all = np.array(pl.values(ctx, F8.repeat(reps, *([1] * (F8.dim() - 1))), seeds * reps,
                                                   steps, max_batch=B)).reshape(reps, N)
                        d[f"B{B}_copies_equal"] = bool((v_all == v_all[0]).all())
                        v = v_all[0]
                    d[f"B{B}"] = dict(max_abs=float(np.abs(v - v8).max()), rel_sd=float(rel(v - v8).std()),
                                      common=float((v - v8).mean()), same_argmax=bool(np.argmax(v) == np.argmax(v8)))
                vr = np.array(pl.values(ctx, F8.flip(0), seeds[::-1], steps, max_batch=N))[::-1]
                d["B8_reversed"] = dict(max_abs=float(np.abs(vr - v8).max()), rel_sd=float(rel(vr - v8).std()))
                d["spread"] = float(np.ptp(v8))
                rec["value"][f"steps{steps}"] = d

            # ---- 下游：batch 1 的 future → batch 8 的 value（1 步）
            seeds = [vs(q, 0, 0) for q in Q]
            v8 = np.array(pl.values(ctx, F8, seeds, 1, max_batch=N))
            v1f = np.array(pl.values(ctx, F1, seeds, 1, max_batch=N))
            rec["downstream"] = dict(max_abs=float(np.abs(v1f - v8).max()), rel_sd=float(rel(v1f - v8).std()),
                                     same_argmax=bool(np.argmax(v1f) == np.argmax(v8)))
            recs.append(rec)
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            print(f"[ar7] {o['id']} future 差 " + "，".join(f"{k} {v:.1e}" if isinstance(v, float) else f"{k} {v}"
                                                       for k, v in rec["future"].items())
                  + f"｜value(1 步) B1 rel_sd {rec['value']['steps1']['B1']['rel_sd']:.1e}"
                  + f"，B16 {rec['value']['steps1']['B16']['rel_sd']:.1e}"
                  + f"｜下游 rel_sd {rec['downstream']['rel_sd']:.1e}", flush=True)

    summ = {}
    for steps in ("steps1", "steps5"):
        summ[steps] = {k: dict(rel_sd_mean=float(np.mean([r["value"][steps][k]["rel_sd"] for r in recs])),
                               max_abs_max=float(np.max([r["value"][steps][k]["max_abs"] for r in recs])),
                               same_argmax=float(np.mean([r["value"][steps][k].get("same_argmax", np.nan)
                                                          for r in recs])))
                       for k in ("B1", "B2", "B4", "B16", "B24", "B48", "B8_reversed")}
    summ["future"] = {k: float(np.max([r["future"][k] for r in recs]))
                      for k in recs[0]["future"] if not k.endswith("equal")}
    summ["downstream"] = dict(rel_sd_mean=float(np.mean([r["downstream"]["rel_sd"] for r in recs])),
                              same_argmax=float(np.mean([r["downstream"]["same_argmax"] for r in recs])))
    save_json(summ, out / "summary.json")
    print(json.dumps(summ, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
