"""X4（reviewer E7）：kernel 層級的 profiling——為什麼 B=1 用不滿 GPU、為什麼 future 共用省的 FLOPs 沒有全部變成時間。

推論模式：AR planning（ALOHA policy＋planning model），cudnn 固定（AR11）。狀態固定為 obs 040、seed 用 crn0（同 AR14 perf）。

workload（都是 E1／AR14 已經計時過的單位，一次呼叫）：
  future_b{1,2,4,8,16}   planning DiT future（1 步），不共用
  future_b8_share        同 future_b8，future 條件共用（AR9）
  value_b{1,8,16}        planning DiT value（1 步）
  action_serial          官方 serial action 階段（8 次 get_action，encode 一次）
  action_condshare       條件共用 action 階段（8 個候選一批）

--tool cupti（預設，不需要 root）：torch.profiler（CUPTI activity tracing，與 Nsight Systems 同一套機制）
  每個 workload 先 warmup 2 次，再 profile --reps 次，從 trace 計算：
  - kernel 時間依類別拆分（GEMM、attention、norm／elementwise、conv、copy、其他）與前幾名 kernel；
  - GPU 忙碌時間（kernel 區間的聯集）、GPU 閒置比例、kernel 數、相鄰 kernel 間隔的分布；
  - FlopCounterMode 把 FLOPs 拆成 GEMM 與 attention，除以對應類別的 kernel 時間 → 各自達成的 TFLOP/s。
  profiler 本身會增加 CPU 端的 launch 成本，所以同時記錄不開 profiler 的時間（同樣 --reps 次），比較兩者。
--tool ncu：不開 torch.profiler，每個 workload 在 NVTX range "x4_<name>" 內各執行一次，供 Nsight Compute 以
  --nvtx --nvtx-include 篩選（需要 root 或 RmProfilingAdminOnly=0，見 experiments/run_x4_ncu.sh）。

輸出 outputs/x4/<run>/cupti.json（--tool cupti）。
    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    HF_HUB_OFFLINE=1 $AL experiments/x4_aloha_profile.py --run r5090
"""

import argparse
import gzip
import json
import re
import statistics

import common  # noqa: F401
from common import env_info, out_dir, save_json

import numpy as np

CATS = (  # 依序比對 kernel 名稱（小寫）
    ("attention", r"flash|fmha|attention|attn|sdpa"),
    ("gemm", r"gemm|nvjet|cutlass|xmma|cublas|sm\d+_.*(hmma|bf16|tensorop)|matmul|splitk"),
    ("conv", r"conv|cudnn|implicit|winograd|dgrad|wgrad"),
    ("norm", r"norm|rms|softmax|reduce|welford"),
    ("copy", r"copy|memcpy|memset|transpose|cat_|catarray|index|gather|scatter"),
    ("elementwise", r"elementwise|vectorized|unrolled|pointwise|triton|act_|gelu|silu|mul|add"),
)
GEMM_OPS = ("mm", "addmm", "bmm", "baddbmm", "linear", "_scaled_mm", "matmul")
ATTN_OPS = ("_scaled_dot_product", "flash", "_efficient_attention", "_cudnn_attention")


def category(name):
    n = name.lower()
    for c, pat in CATS:
        if re.search(pat, n):
            return c
    return "other"


def flop_split(counts):
    """FlopCounterMode 的 Global 計數 → GEMM／attention／其他。"""
    out = dict(gemm=0, attention=0, other=0)
    for op, f in counts.items():
        s = str(op)
        base = s.split(".")[1] if s.startswith("aten.") and s.count(".") >= 1 else s
        if any(k in s for k in ATTN_OPS):
            out["attention"] += f
        elif base in GEMM_OPS:
            out["gemm"] += f
        else:
            out["other"] += f
    return out


def analyze_trace(path, reps):
    ev = json.load(gzip.open(path) if str(path).endswith(".gz") else open(path))["traceEvents"]
    ks = sorted(((e["ts"], e["ts"] + e["dur"], e["name"]) for e in ev
                 if e.get("cat") == "kernel" and "dur" in e), key=lambda x: x[0])
    if not ks:
        return {}
    # 忙碌時間：區間聯集
    busy, cur_s, cur_e = 0.0, ks[0][0], ks[0][1]
    gaps = []
    for s, e, _ in ks[1:]:
        if s > cur_e:
            busy += cur_e - cur_s
            gaps.append(s - cur_e)
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    busy += cur_e - cur_s
    span = ks[-1][1] - ks[0][0]
    by_cat, by_name = {}, {}
    for s, e, n in ks:
        c = category(n)
        by_cat[c] = by_cat.get(c, 0.0) + (e - s)
        by_name[n] = by_name.get(n, [0.0, 0])
        by_name[n][0] += e - s
        by_name[n][1] += 1
    ktot = sum(by_cat.values())
    top = sorted(by_name.items(), key=lambda x: -x[1][0])[:12]
    g = np.asarray(gaps) if gaps else np.zeros(1)
    return dict(
        n_kernels_per_call=len(ks) / reps,
        span_ms_per_call=span / 1e3 / reps,  # 含 rep 之間的空隙，僅供參考
        busy_ms_per_call=busy / 1e3 / reps,
        kernel_ms_per_call=ktot / 1e3 / reps,
        idle_frac_within_span=1 - busy / span,
        gap_us=dict(median=float(np.median(g)), p90=float(np.percentile(g, 90)), total_ms_per_call=float(g.sum() / 1e3 / reps),
                    n_over_10us=int((g > 10).sum() / reps)),
        mean_kernel_us=ktot / len(ks),
        cat_ms_per_call={c: v / 1e3 / reps for c, v in sorted(by_cat.items(), key=lambda x: -x[1])},
        cat_frac={c: v / ktot for c, v in sorted(by_cat.items(), key=lambda x: -x[1])},
        top_kernels=[dict(name=n[:160], cat=category(n), ms_per_call=v[0] / 1e3 / reps, calls_per_call=v[1] / reps,
                          mean_us=v[0] / v[1]) for n, v in top],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="r5090")
    ap.add_argument("--tool", choices=("cupti", "ncu"), default="cupti")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--only", default="", help="逗號分隔的 workload 名稱，只跑這些")
    ap.add_argument("--keep-traces", action="store_true", help="保留 chrome trace（gz）")
    a = ap.parse_args()
    out = out_dir(f"x4/{a.run}")

    import torch
    from torch.profiler import ProfilerActivity, profile
    from torch.utils.flop_counter import FlopCounterMode

    from ar0_aloha_planning import PLANNING_CFG, sample_observations
    from ar2_aloha_lossless import FastAR
    from ar5_aloha_pool import Planner, fix_cudnn, set_spec
    from ar10_aloha_scale import action_condshare, sync
    from cosmos_policy.experiments.robot.aloha import deploy as D

    pl = Planner(FastAR(D.PolicyServer(D.DeployConfig(**PLANNING_CFG))))
    env = env_info() | {"cudnn_after_load": fix_cudnn(True), "args": vars(a), "torch_profiler": "kineto/CUPTI"}
    o = sample_observations(41, 0)[40]

    def P():
        return {k: (v.copy() if hasattr(v, "copy") else v) for k, v in o["payload"].items()}

    with torch.inference_mode():
        ctx = action_condshare(pl, P(), 0)
        fs, vs, sf, sv = set_spec("crn0", pl.base)
        pl.share_future = False
        lat8 = pl.futures(ctx, list(range(8)), [fs(q, 0) for q in range(8)], 1)
        lat16 = torch.cat([lat8, lat8], 0)

        def fut(b, share=False):
            def f():
                pl.share_future = share
                try:
                    qs = (list(range(8)) * 2)[:b]
                    pl.futures(ctx, qs, [fs(q, 0) for q in qs], 1)
                finally:
                    pl.share_future = False
            return f

        def val(b):
            return lambda: pl.values(ctx, lat16[:b], [vs(q % 8, 0, 0) for q in range(b)], 1, max_batch=b)

        W = {f"future_b{b}": fut(b) for b in (1, 2, 4, 8, 16)}
        W["future_b8_share"] = fut(8, share=True)
        W.update({f"value_b{b}": val(b) for b in (1, 8, 16)})
        W["action_serial"] = lambda: pl.action_stage(P())
        W["action_condshare"] = lambda: action_condshare(pl, P(), 0)
        rows = {"future_b1": 1, "future_b2": 2, "future_b4": 4, "future_b8": 8, "future_b16": 16, "future_b8_share": 8,
                "value_b1": 1, "value_b8": 8, "value_b16": 16, "action_serial": 8, "action_condshare": 8}
        if a.only:
            W = {k: v for k, v in W.items() if k in a.only.split(",")}

        if a.tool == "ncu":
            for name, fn in W.items():
                fn()
                fn()  # warmup（ncu 只量 NVTX range 內）
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_push(f"x4_{name}")
                fn()
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop()
                print(f"[x4 ncu] {name} done", flush=True)
            return

        res = dict(env=env, workloads={})
        for name, fn in W.items():
            for _ in range(2):
                fn()
            ts = []
            for _ in range(a.reps):
                t = sync()
                fn()
                ts.append(sync() - t)
            with FlopCounterMode(display=False) as fc:
                fn()
            fl = fc.get_flop_counts().get("Global", {})
            split = flop_split(fl)
            total_flops = int(sum(split.values()))
            trace = out / f"trace_{name}.json"
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                tp = []
                for _ in range(a.reps):
                    t = sync()
                    fn()
                    tp.append(sync() - t)
            prof.export_chrome_trace(str(trace))
            st = analyze_trace(trace, a.reps)
            if a.keep_traces:
                with open(trace, "rb") as fi, gzip.open(str(trace) + ".gz", "wb") as fo:
                    fo.write(fi.read())
            trace.unlink()
            wall = statistics.median(ts)
            rec = dict(rows=rows[name], wall_ms=wall * 1e3, wall_ms_all=[t * 1e3 for t in ts],
                       wall_ms_profiled=statistics.median(tp) * 1e3, flops=total_flops,
                       flops_split={k: int(v) for k, v in split.items()},
                       achieved_tflops_wall=total_flops / wall / 1e12, **st)
            gk = st["cat_ms_per_call"].get("gemm", 0) / 1e3
            ak = st["cat_ms_per_call"].get("attention", 0) / 1e3
            rec["gemm_tflops_in_kernels"] = split["gemm"] / gk / 1e12 if gk else None
            rec["attention_tflops_in_kernels"] = split["attention"] / ak / 1e12 if ak else None
            rec["gpu_busy_frac_of_wall"] = st["busy_ms_per_call"] / (wall * 1e3)
            res["workloads"][name] = rec
            print(f"[x4] {name:17s} wall {wall * 1e3:8.1f} ms（profiled {rec['wall_ms_profiled']:8.1f}）"
                  f"  busy {st['busy_ms_per_call']:8.1f} ms ({rec['gpu_busy_frac_of_wall']:.0%})"
                  f"  kernels {st['n_kernels_per_call']:6.0f}  "
                  + "  ".join(f"{c} {f:.0%}" for c, f in list(st["cat_frac"].items())[:4])
                  + f"  GEMM {rec['gemm_tflops_in_kernels'] or 0:.0f} TF/s  attn {rec['attention_tflops_in_kernels'] or 0:.0f} TF/s",
                  flush=True)
            save_json(res, out / "cupti.json")
    print("→", out / "cupti.json")


if __name__ == "__main__":
    main()
