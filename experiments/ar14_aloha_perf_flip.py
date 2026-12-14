"""AR14：效能特性（FLOPs、達成 TFLOP/s、決定性設定的時間成本）與批次形狀翻轉研究（ALOHA）。

推論模式：AR planning（官方 ALOHA policy＋planning model），cudnn 固定（AR11）。

--part perf（obs 040–044）：
  1. bf16 GEMM（8192³）的實測吞吐量，當作這張卡實際可達的上限。
  2. planning DiT：future（1 步）與 value（1 步）在 batch 1、2、4、8、16 的每列 FLOPs（FlopCounterMode，
     含 SDPA）與每列時間 → 達成 TFLOP/s。
  3. action 階段：官方 serial（8 個候選）vs 條件共用（AR8）的 FLOPs 與時間；future 階段（batch 8、1 步）
     共用 vs 不共用的 FLOPs 與時間。
  4. 決定性設定的時間成本：最終 pipeline（條件共用 action＋CRN 2×1＋future 共用）在
     (benchmark=False, deterministic=True) 與 (benchmark=True, deterministic=False) 交替執行。
--part flip（AR10 的 100 個狀態，obs 040–139）：
  重建候選 A（條件共用 action，與 AR10 存檔比對），用 CRN 2×1（crn0、不共用，只讓批次形狀改變）在
  batch 1、2、4、8、16（16 = 8 個候選鋪兩份）下計分。batch 8 應與 AR13 的 A_crn0_noshare 逐位元相同。
  分析：相對 batch 8 的決策翻轉率、候選相對擾動、各形狀決策的捕獲率（AR10 的共同評價 V）。

輸出 outputs/ar14/<run>/perf.json、flip_<id>.npz、flip.jsonl、summary.json。flip 可中斷續跑。
    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    HF_HUB_OFFLINE=1 $AL experiments/ar14_aloha_perf_flip.py --run main --part all
    third_party/cosmos-policy/.venv/bin/python experiments/ar14_aloha_perf_flip.py --run main --analyze
"""

import argparse
import json
import statistics

import common  # noqa: F401
from common import OUTPUTS, env_info, out_dir, save_json

import numpy as np

CHUNKS = (1, 2, 4, 8, 16)  # 16：8 個候選鋪兩份，只取前 8 列


def boot(x, n=10000, seed=0):
    x = np.asarray(x, dtype=float)
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def analyze(out, ar10_run, ar13_run):
    recs = list({r["id"]: r for r in map(json.loads, open(out / "flip.jsonl"))}.values())
    res = dict(n_states=len(recs), repro_actions_A=float(np.mean([r["repro_A"] for r in recs])),
               chunk8_equals_ar13=float(np.mean([r["chunk8_equals_ar13"] for r in recs])))
    cap = {c: [] for c in CHUNKS}
    flips = {c: [] for c in CHUNKS}
    pert = {c: [] for c in CHUNKS}
    noise_2x1 = []
    reseed_flip = []
    for r in recs:
        z = np.load(out / f"flip_{r['id']}.npz")
        V = np.load(OUTPUTS / "ar5" / ar10_run / f"pipe_{r['id']}.npz")["eval_members"].mean((1, 2))[8:16]
        ref = z["chunk8"]
        for c in CHUNKS:
            s = z[f"chunk{c}"]
            q = int(np.argmax(s))
            cap[c].append((V[q] - V.mean()) / (V.max() - V.mean()))
            flips[c].append(q != int(np.argmax(ref)))
            d = (s - s.mean()) - (ref - ref.mean())
            pert[c].append(float(np.sqrt(np.mean(d ** 2) * 8 / 7)))
        # 統計雜訊（同樣不共用、batch 8）：crn0 vs crn1（AR13）
        a13 = np.load(OUTPUTS / "ar13" / ar13_run / f"scores_{r['id']}.npz")
        s0, s1 = a13["A_crn0_noshare"], a13["A_crn1_noshare"]
        d = (s0 - s0.mean()) - (s1 - s1.mean())
        noise_2x1.append(float(np.mean(d ** 2) * 8 / 7 / 2))  # 單一估計量的相對雜訊變異
        reseed_flip.append(int(np.argmax(s0)) != int(np.argmax(s1)))
    res["by_chunk"] = {c: dict(flip_rate=float(np.mean(flips[c])), captured=float(np.mean(cap[c])),
                               captured_ci=boot(cap[c]), rel_perturbation_rms=float(np.sqrt(np.mean(np.square(pert[c])))))
                       for c in CHUNKS}
    res["estimator_rel_noise_sd_2x1"] = float(np.sqrt(np.mean(noise_2x1)))
    res["reseed_flip_rate_2x1"] = float(np.mean(reseed_flip))
    # 翻轉時兩個候選的評價差（翻轉代價）
    loss = []
    for r in recs:
        z = np.load(out / f"flip_{r['id']}.npz")
        V = np.load(OUTPUTS / "ar5" / ar10_run / f"pipe_{r['id']}.npz")["eval_members"].mean((1, 2))[8:16]
        q8 = int(np.argmax(z["chunk8"]))
        for c in CHUNKS:
            q = int(np.argmax(z[f"chunk{c}"]))
            if q != q8:
                loss.append(abs(V[q] - V[q8]) / (V.max() - V.mean()))
    res["flip_value_gap_over_headroom_median"] = float(np.median(loss)) if loss else None
    save_json(res, out / "summary.json")
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--part", default="all", choices=("perf", "flip", "all"))
    ap.add_argument("--ar10-run", default="scale")
    ap.add_argument("--ar13-run", default="main")
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    out = out_dir(f"ar14/{a.run}")
    if a.analyze:
        return analyze(out, a.ar10_run, a.ar13_run)

    import time

    import torch
    from torch.utils.flop_counter import FlopCounterMode

    from ar0_aloha_planning import PLANNING_CFG, sample_observations
    from ar2_aloha_lossless import FastAR
    from ar5_aloha_pool import Planner, fix_cudnn, set_spec
    from ar10_aloha_scale import action_condshare, members, sync
    from cosmos_policy.experiments.robot.aloha import deploy as D

    pl = Planner(FastAR(D.PolicyServer(D.DeployConfig(**PLANNING_CFG))))
    save_json(env_info() | {"cudnn_after_load": fix_cudnn(True), "args": vars(a)}, out / "env.json")
    obs_list = sample_observations(140, 0)[40:]

    def P(o):
        return {k: (v.copy() if hasattr(v, "copy") else v) for k, v in o["payload"].items()}

    def flops(fn):
        try:
            with FlopCounterMode(display=False) as fc:
                fn()
            return int(fc.get_total_flops())
        except Exception as e:  # FLOP 計數失敗不該擋住後面的計時與翻轉研究
            print(f"[ar14] FlopCounterMode 失敗：{type(e).__name__}: {e}", flush=True)
            return -1

    def timed(fn, reps=3):
        ts = []
        for _ in range(reps):
            t = sync()
            fn()
            ts.append(sync() - t)
        return statistics.median(ts)

    def members_chunk(ctx, set_name, J, I, chunk, tile=1, share=False):
        K = ctx["gen"].shape[0]
        fs, vs, sf, sv = set_spec(set_name, pl.base)
        qs = list(range(K)) * tile
        M = np.zeros((K, len(J), len(I)))
        prev = pl.share_future
        pl.share_future = share
        try:
            for x, j in enumerate(J):
                lat = torch.cat([pl.futures(ctx, qs[s:s + chunk], [fs(q, j) for q in qs[s:s + chunk]], sf[j])
                                 for s in range(0, len(qs), chunk)], 0)
                for y, i in enumerate(I):
                    M[:, x, y] = pl.values(ctx, lat, [vs(q, j, i) for q in qs], sv[i], max_batch=chunk)[:K]
        finally:
            pl.share_future = prev
        return M

    with torch.inference_mode():
        # warmup
        c = action_condshare(pl, P(obs_list[0]))
        members(pl, c, "crn0", J=(0, 1), I=(0,), share=True)

        if a.part in ("perf", "all") and not (out / "perf.json").exists():
            perf = {}
            # 1. GEMM 上限
            x = torch.randn(8192, 8192, dtype=torch.bfloat16, device="cuda")
            for _ in range(3):
                x @ x
            t = sync()
            for _ in range(20):
                x @ x
            perf["gemm_bf16_tflops"] = 2 * 8192 ** 3 * 20 / (sync() - t) / 1e12
            del x
            print(f"[ar14] GEMM bf16 {perf['gemm_bf16_tflops']:.1f} TFLOP/s", flush=True)
            # 2. planning forward 的每列 FLOPs 與時間
            ctx = action_condshare(pl, P(obs_list[0]))
            fs, vs, sf, sv = set_spec("crn0", pl.base)
            pl.share_future = False
            lat8 = pl.futures(ctx, list(range(8)), [fs(q, 0) for q in range(8)], 1)
            perf["planning"] = {}
            for b in (1, 2, 4, 8, 16):
                qs = (list(range(8)) * 2)[:b]
                lat = torch.cat([lat8, lat8], 0)[:b]
                ff = lambda: pl.futures(ctx, qs, [fs(q, 0) for q in qs], 1)  # noqa: E731
                fv = lambda: pl.values(ctx, lat, [vs(q, 0, 0) for q in qs], 1, max_batch=b)  # noqa: E731
                ff()
                fv()
                rec = dict(future_flops_per_row=flops(ff) / b, value_flops_per_row=flops(fv) / b,
                           future_s_per_row=timed(ff) / b, value_s_per_row=timed(fv) / b)
                rec["future_tflops"] = rec["future_flops_per_row"] / rec["future_s_per_row"] / 1e12
                rec["value_tflops"] = rec["value_flops_per_row"] / rec["value_s_per_row"] / 1e12
                perf["planning"][b] = rec
                print(f"[ar14] batch {b}: future {rec['future_flops_per_row'] / 1e12:.2f} TFLOP/列 "
                      f"{rec['future_s_per_row'] * 1e3:.0f} ms/列 {rec['future_tflops']:.1f} TFLOP/s；value "
                      f"{rec['value_flops_per_row'] / 1e12:.2f} TFLOP/列 {rec['value_s_per_row'] * 1e3:.0f} ms/列 "
                      f"{rec['value_tflops']:.1f} TFLOP/s", flush=True)
            # 3. action 階段與 future 共用
            st = {}
            for o in obs_list[:5]:
                fa = lambda: pl.action_stage(P(o))  # noqa: E731
                fc_ = lambda: action_condshare(pl, P(o), 0)  # noqa: E731
                A = fc_()
                fsh = lambda: pl.futures(A, list(range(8)), [fs(q, 0) for q in range(8)], 1)  # noqa: E731
                rec = dict(action_serial_flops=flops(fa), action_serial_s=timed(fa, 1),
                           action_condshare_flops=flops(fc_), action_condshare_s=timed(fc_, 1))
                pl.share_future = False
                rec["future_b8_noshare_flops"], rec["future_b8_noshare_s"] = flops(fsh), timed(fsh)
                pl.share_future = True
                rec["future_b8_share_flops"], rec["future_b8_share_s"] = flops(fsh), timed(fsh)
                pl.share_future = False
                for k, v in rec.items():
                    st.setdefault(k, []).append(v)
                print(f"[ar14] {o['id']} action serial {rec['action_serial_flops'] / 1e12:.1f} TFLOP {rec['action_serial_s']:.1f} s；"
                      f"condshare {rec['action_condshare_flops'] / 1e12:.1f} TFLOP {rec['action_condshare_s']:.1f} s；future b8 "
                      f"{rec['future_b8_noshare_flops'] / 1e12:.1f}→{rec['future_b8_share_flops'] / 1e12:.1f} TFLOP "
                      f"{rec['future_b8_noshare_s']:.2f}→{rec['future_b8_share_s']:.2f} s", flush=True)
            perf["stages"] = {k: float(np.mean(v)) for k, v in st.items()}
            # 4. 決定性設定的時間成本（最終 pipeline，交替）
            T = {"fixed": [], "benchmark": []}
            # 先在 benchmark 模式下不計時跑一次：cuDNN 第一次遇到每個形狀時會調校演算法，否則這次調校會算進
            # benchmark 的第一筆時間（論文因此改報中位數）
            torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = True, False
            A = action_condshare(pl, P(obs_list[0]), 0)
            members(pl, A, "crn0", J=(0, 1), I=(0,), share=True)
            for o in obs_list[:5]:
                for rep in range(2):
                    for mode in (("fixed", "benchmark") if rep == 0 else ("benchmark", "fixed")):
                        torch.backends.cudnn.benchmark = mode == "benchmark"
                        torch.backends.cudnn.deterministic = mode == "fixed"
                        t = sync()
                        A = action_condshare(pl, P(o), 0)
                        members(pl, A, "crn0", J=(0, 1), I=(0,), share=True)
                        T[mode].append(sync() - t)
            fix_cudnn(True)
            perf["final_pipeline_s"] = {k: dict(mean=float(np.mean(v)), median=float(np.median(v)), n=len(v))
                                        for k, v in T.items()}
            print(f"[ar14] 最終 pipeline：fixed {np.mean(T['fixed']):.2f} s，benchmark {np.mean(T['benchmark']):.2f} s", flush=True)
            save_json(perf, out / "perf.json")

        if a.part in ("flip", "all"):
            src = OUTPUTS / "ar5" / a.ar10_run
            with open(out / "flip.jsonl", "a") as fo:
                for o in obs_list:
                    if (out / f"flip_{o['id']}.npz").exists() or not (src / f"pipe_{o['id']}.npz").exists():
                        continue
                    t0 = time.perf_counter()
                    A = action_condshare(pl, P(o), 0)
                    rec = dict(id=o["id"], task=o["task"],
                               repro_A=bool(np.array_equal(A["actions"], np.load(src / f"pipe_{o['id']}.npz")["actions_A"])))
                    sc = {}
                    for c in CHUNKS:
                        tile = 2 if c == 16 else 1
                        sc[f"chunk{c}"] = members_chunk(A, "crn0", (0, 1), (0,), c, tile).mean((1, 2))
                    a13 = OUTPUTS / "ar13" / a.ar13_run / f"scores_{o['id']}.npz"
                    rec["chunk8_equals_ar13"] = bool(a13.exists() and np.array_equal(sc["chunk8"], np.load(a13)["A_crn0_noshare"]))
                    rec["sel"] = {k: int(np.argmax(v)) for k, v in sc.items()}
                    rec["t"] = time.perf_counter() - t0
                    np.savez(out / f"flip_{o['id']}.tmp.npz", **sc)
                    (out / f"flip_{o['id']}.tmp.npz").rename(out / f"flip_{o['id']}.npz")
                    fo.write(json.dumps(rec) + "\n")
                    fo.flush()
                    print(f"[ar14] flip {o['id']}: {rec['t']:.0f} s｜重現 A {rec['repro_A']}｜batch8=AR13 "
                          f"{rec['chunk8_equals_ar13']}｜選 {rec['sel']}", flush=True)
    if a.part in ("flip", "all"):
        analyze(out, a.ar10_run, a.ar13_run)


if __name__ == "__main__":
    main()
