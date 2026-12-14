"""X7：把 X6 找到的小 GEMM 改成逐樣本計算後，整個決策是否與批次形狀無關？

推論模式：AR planning（官方 ALOHA policy＋planning model），cudnn 固定（AR11）。設定與 AR14 --part flip
相同：候選 A 用條件共用 action（seed base+0..7），CRN 2×1（crn0、future 不共用，只讓批次形狀改變），
future 與 value 都切成 chunk 列，chunk = 1、2、4、8、16（16 = 8 個候選鋪兩份，只取前 8 列）。

每個狀態先跑未修改的 chunk 1、8（基準：形狀會改變分數），再把 planning DiT 裡符合 X6 SMALL_GEMMS 的 Linear
改成逐樣本（每個樣本一次 batch-1 GEMM），跑 chunk 1、2、4、8、16。比較：
  - 修改後各 chunk 的 8 個分數是否與修改後 chunk 8 逐位元相同（batch-invariant）；
  - 修改後的分數是否等於未修改的 chunk 1（逐樣本計算＝每個 GEMM 都用 batch 1 的形狀）；
  - 未修改時 chunk 1 與 8 的決策是否不同（確認這組狀態確實會因形狀翻轉）；
  - 修改前後 chunk 8 的計分時間（members 階段）。
輸出 outputs/x7/<run>/state_<id>.npz、states.jsonl、summary.json。可中斷續跑。
    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    HF_HUB_OFFLINE=1 $AL experiments/x7_aloha_rowwise_flip.py --run local3090 --limit 20
"""

import argparse
import json
import re
import time

import common  # noqa: F401
from common import env_info, out_dir, save_json

import numpy as np

CHUNKS = (1, 2, 4, 8, 16)


def patch_rowwise(net, patterns):
    """把符合 patterns 的 Linear 改成逐樣本計算；回傳還原用的函式。"""
    import torch

    pats = [re.compile(p) for p in patterns]
    mods = [m for n, m in net.named_modules()
            if isinstance(m, torch.nn.Linear) and any(p.search(n.replace("_checkpoint_wrapped_module.", "")) for p in pats)]
    for m in mods:
        orig = m.forward
        m.forward = (lambda x, orig=orig: orig(x) if x.shape[0] <= 1
                     else torch.cat([orig(x[i:i + 1]) for i in range(x.shape[0])], 0))

    def undo():
        for m in mods:
            del m.forward

    return len(mods), undo


def analyze(out):
    recs = list({r["id"]: r for r in map(json.loads, open(out / "states.jsonl"))}.values())
    res = dict(n_states=len(recs))
    inv, eq1, flip0, flipr = [], [], {c: 0 for c in CHUNKS}, {c: 0 for c in CHUNKS}
    for r in recs:
        z = np.load(out / f"state_{r['id']}.npz")
        ref = z["row_chunk8"]
        inv.append(all(np.array_equal(z[f"row_chunk{c}"], ref) for c in CHUNKS))
        eq1.append(bool(np.array_equal(ref, z["base_chunk1"])))
        for c in CHUNKS:
            flipr[c] += int(np.argmax(z[f"row_chunk{c}"]) != np.argmax(ref))
        flip0[1] += int(np.argmax(z["base_chunk1"]) != np.argmax(z["base_chunk8"]))
    t_b = [r["t_members_chunk8"]["base"] for r in recs]
    t_r = [r["t_members_chunk8"]["rowwise"] for r in recs]
    res.update(
        rowwise_all_chunks_identical=int(sum(inv)),
        rowwise_equals_base_chunk1=int(sum(eq1)),
        rowwise_decision_flips=flipr,
        base_flips_chunk1_vs_8=flip0[1],
        base_scores_differ_chunk1_vs_8=int(sum(not np.array_equal(np.load(out / f"state_{r['id']}.npz")["base_chunk1"],
                                                                   np.load(out / f"state_{r['id']}.npz")["base_chunk8"])
                                             for r in recs)),
        t_members_chunk8_median_s=dict(base=float(np.median(t_b)), rowwise=float(np.median(t_r))),
        overhead_median=float(np.median([b / a - 1 for a, b in zip(t_b, t_r)])))
    save_json(res, out / "summary.json")
    print(f"[x7] {res['n_states']} 個狀態：逐樣本後各 chunk 分數逐位元相同 {res['rowwise_all_chunks_identical']}，"
          f"＝未修改 chunk 1 {res['rowwise_equals_base_chunk1']}；未修改時 chunk 1 vs 8 分數不同 "
          f"{res['base_scores_differ_chunk1_vs_8']}、決策不同 {res['base_flips_chunk1_vs_8']}；"
          f"chunk 8 計分時間 {res['t_members_chunk8_median_s']['base']:.2f} → "
          f"{res['t_members_chunk8_median_s']['rowwise']:.2f} s（中位數 {100 * res['overhead_median']:+.1f}%）", flush=True)


def run(a):
    import torch

    from ar0_aloha_planning import PLANNING_CFG, sample_observations
    from ar2_aloha_lossless import FastAR
    from ar5_aloha_pool import Planner, fix_cudnn, set_spec
    from ar10_aloha_scale import action_condshare
    from cosmos_policy.experiments.robot.aloha import deploy as D
    from x6_aloha_batch_kernels import SMALL_GEMMS

    out = out_dir(f"x7/{a.run}")
    pl = Planner(FastAR(D.PolicyServer(D.DeployConfig(**PLANNING_CFG))))
    save_json(dict(env={k: v for k, v in env_info().items() if k != "gpu_compute_processes"},
                   cudnn_after_load=fix_cudnn(True), args=vars(a), patterns=list(SMALL_GEMMS),
                   sm_count=torch.cuda.get_device_properties(0).multi_processor_count), out / "meta.json")
    obs_list = sample_observations(140, 0)[40:]
    if a.limit:
        obs_list = obs_list[:a.limit]
    net = pl.fast.plan.net

    def P(o):
        return {k: (v.copy() if hasattr(v, "copy") else v) for k, v in o["payload"].items()}

    def members_chunk(ctx, chunk, J=(0, 1), I=(0,)):
        K = ctx["gen"].shape[0]
        fs, vs, sf, sv = set_spec("crn0", pl.base, pl.obs_index)
        tile = 2 if chunk == 16 else 1
        qs = list(range(K)) * tile
        M = np.zeros((K, len(J), len(I)))
        prev = pl.share_future
        pl.share_future = False
        try:
            for x, j in enumerate(J):
                lat = torch.cat([pl.futures(ctx, qs[s:s + chunk], [fs(q, j) for q in qs[s:s + chunk]], sf[j])
                                 for s in range(0, len(qs), chunk)], 0)
                for y, i in enumerate(I):
                    M[:, x, y] = pl.values(ctx, lat, [vs(q, j, i) for q in qs], sv[i], max_batch=chunk)[:K]
        finally:
            pl.share_future = prev
        return M.mean((1, 2))

    def timed(fn):
        torch.cuda.synchronize()
        t = time.perf_counter()
        y = fn()
        torch.cuda.synchronize()
        return y, time.perf_counter() - t

    with torch.inference_mode(), open(out / "states.jsonl", "a") as fo:
        pl.obs_index = int(obs_list[0]["id"])
        members_chunk(action_condshare(pl, P(obs_list[0]), 0), 8)  # warmup（不存）
        for o in obs_list:
            f = out / f"state_{o['id']}.npz"
            if f.exists():
                continue
            pl.obs_index = int(o["id"])
            t0 = time.perf_counter()
            A = action_condshare(pl, P(o), 0)
            sc, t8 = {}, {}
            sc["base_chunk1"] = members_chunk(A, 1)
            sc["base_chunk8"], t8["base"] = timed(lambda: members_chunk(A, 8))
            n_patched, undo = patch_rowwise(net, SMALL_GEMMS)
            try:
                for c in CHUNKS:
                    if c == 8:
                        sc["row_chunk8"], t8["rowwise"] = timed(lambda: members_chunk(A, 8))
                    else:
                        sc[f"row_chunk{c}"] = members_chunk(A, c)
            finally:
                undo()
            rec = dict(id=o["id"], task=o["task"], n_patched=n_patched, t_members_chunk8=t8,
                       sel={k: int(np.argmax(v)) for k, v in sc.items()},
                       rowwise_invariant=all(np.array_equal(sc[f"row_chunk{c}"], sc["row_chunk8"]) for c in CHUNKS),
                       t=time.perf_counter() - t0)
            np.savez(out / f"state_{o['id']}.tmp.npz", **sc)
            (out / f"state_{o['id']}.tmp.npz").rename(f)
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            print(f"[x7] {o['id']}: {rec['t']:.0f} s｜逐樣本 batch-invariant {rec['rowwise_invariant']}｜"
                  f"chunk 8 計分 {t8['base']:.2f} → {t8['rowwise']:.2f} s｜選 {rec['sel']}", flush=True)
    analyze(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="local3090")
    ap.add_argument("--limit", type=int, default=20, help="確認集的前幾個狀態（obs 040 起）；0 = 全部 100 個")
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    analyze(out_dir(f"x7/{a.run}")) if a.analyze else run(a)


if __name__ == "__main__":
    main()
