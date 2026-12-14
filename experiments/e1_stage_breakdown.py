"""E1: single-candidate (N=1) stage breakdown.

Parts (each can be toggled from the CLI):
  timing    warmup + repeated official `get_action` decisions; per-stage CUDA-event times
  flops     FlopCounterMode on DiT forward / VAE encode / VAE decode
  profile   torch.profiler on one decision; kernel time grouped by category + Chrome trace
  gemm      bf16 GEMM / SDPA micro-benchmarks at the model's real shapes (achieved TFLOPS)

Usage:
  third_party/cosmos-policy/.venv/bin/python experiments/e1_stage_breakdown.py [--warmup 3] [--repeats 20]
"""

from __future__ import annotations

import argparse
import re
import time
from collections import defaultdict

from common import (
    StageTimer,
    describe_model,
    env_info,
    instrument_model,
    load_libero,
    load_sample_observation,
    out_dir,
    save_json,
    summarize,
)

import numpy as np
import torch


def run_decision(cfg, model, stats, obs, task, seed=1):
    from cosmos_policy.experiments.robot.cosmos_utils import get_action

    return get_action(
        cfg,
        model,
        stats,
        obs,
        task,
        seed=seed,
        num_denoising_steps_action=cfg.num_denoising_steps_action,
        generate_future_state_and_value_in_parallel=True,
    )


# --------------------------------------------------------------------------------------
def part_timing(cfg, model, stats, obs, task, warmup, repeats):
    timer = StageTimer()
    undo = instrument_model(model, timer)
    for _ in range(warmup):
        with timer.stage("decision"):
            run_decision(cfg, model, stats, obs, task)
    timer.collect()

    per_decision = defaultdict(list)  # stage -> per-decision total gpu ms
    dit_each = []  # every dit forward, ms
    walls = []
    counts = None
    for i in range(repeats):
        timer.reset()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with timer.stage("decision"):
            run_decision(cfg, model, stats, obs, task)
        torch.cuda.synchronize()
        walls.append((time.perf_counter() - t0) * 1e3)
        st = timer.collect()
        counts = dict(timer.counts)
        for k, v in st.items():
            per_decision[k].append(float(np.sum(v["gpu_ms"])))
        dit_each.extend(st.get("dit_forward", {}).get("gpu_ms", []))
    undo()

    decision = np.asarray(per_decision["decision"])
    known = sum(np.asarray(per_decision[k]) for k in ("vae_encode", "vae_decode", "dit_forward") if k in per_decision)
    per_decision["other(preproc+sampler+sync+host)"] = list(decision - known)

    table = {}
    mean_dec = float(decision.mean())
    for k, v in per_decision.items():
        s = summarize(v)
        s["share_of_decision"] = s["mean"] / mean_dec
        table[k] = s
    return {
        "calls_per_decision": counts,
        "stage_gpu_ms": table,
        "dit_forward_each_ms": summarize(dit_each),
        "host_wall_ms": summarize(walls),
    }


# --------------------------------------------------------------------------------------
def part_flops(cfg, model, stats, obs, task):
    from torch.utils.flop_counter import FlopCounterMode

    # FlopCounterMode resets its counts on every __enter__, so use a fresh counter per call
    # and accumulate totals ourselves.
    totals = defaultdict(int)
    by_op_acc = defaultdict(lambda: defaultdict(int))
    calls = defaultdict(int)
    origs = {}

    def make(obj, attr, key):
        orig = getattr(obj, attr)
        origs[(id(obj), attr)] = (obj, attr, attr in vars(obj), orig)

        def wrapped(*a, **k):
            calls[key] += 1
            counter = FlopCounterMode(display=False)
            with counter:
                ret = orig(*a, **k)
            totals[key] += counter.get_total_flops()
            for op, n in counter.get_flop_counts().get("Global", {}).items():
                by_op_acc[key][str(op)] += n
            return ret

        setattr(obj, attr, wrapped)

    make(model, "encode", "vae_encode")
    make(model, "decode", "vae_decode")
    make(model.net, "forward", "dit_forward")
    run_decision(cfg, model, stats, obs, task)
    for obj, attr, had, orig in origs.values():
        if had:
            setattr(obj, attr, orig)
        else:
            delattr(obj, attr)

    out = {}
    for key in calls:
        total, by_op = totals[key], by_op_acc[key]
        n = max(calls[key], 1)
        out[key] = {
            "calls": calls[key],
            "total_tflop": total / 1e12,
            "per_call_tflop": total / n / 1e12,
            "by_op_tflop_per_call": {k: v / n / 1e12 for k, v in sorted(by_op.items(), key=lambda x: -x[1])},
        }
    return out


# --------------------------------------------------------------------------------------
# Order matters: VAE convolutions run as cuDNN "implicit_gemm"/"fprop" kernels, so match conv first.
CATEGORIES = [
    ("attention", re.compile(r"flash|fmha|attn|attention|softmax", re.I)),
    ("conv", re.compile(r"conv|fprop|implicit_gemm|winograd|nchwToNhwc|nhwcToNchw|cudnn|fft", re.I)),
    ("gemm", re.compile(r"gemm|cutlass|xmma|s16816|s1688|cublas|sm80_|sm86_|ampere_", re.I)),
    ("norm", re.compile(r"norm", re.I)),
    ("copy/index", re.compile(r"memcpy|memset|copy|cat|index|gather|scatter|transpose|permute", re.I)),
]


def _dev_time_us(evt) -> float:
    for attr in ("device_time", "cuda_time", "device_time_total", "cuda_time_total"):
        v = getattr(evt, attr, None)
        if v:
            return float(v)
    return 0.0


def part_profile(cfg, model, stats, obs, task, out):
    from torch.profiler import ProfilerActivity, profile

    # Capture the inputs of one real DiT forward so the DiT can be profiled in isolation.
    captured = {}
    orig_fwd = model.net.forward

    def capture(*a, **k):
        if not captured:
            captured["args"], captured["kwargs"] = a, k
        return orig_fwd(*a, **k)

    model.net.forward = capture
    run_decision(cfg, model, stats, obs, task)  # warm + capture
    del model.net.forward
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        run_decision(cfg, model, stats, obs, task)
        torch.cuda.synchronize()
    trace = out / "e1_decision_trace.json"
    prof.export_chrome_trace(str(trace))
    decision = _categorize(prof, out / "e1_profiler_top_ops.txt")
    decision["chrome_trace"] = str(trace)

    with torch.inference_mode():
        for _ in range(3):
            model.net(*captured["args"], **captured["kwargs"])
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
            model.net(*captured["args"], **captured["kwargs"])
            torch.cuda.synchronize()
    prof.export_chrome_trace(str(out / "e1_dit_forward_trace.json"))
    dit = _categorize(prof, out / "e1_profiler_dit_top_ops.txt")
    return {"decision": decision, "dit_forward_only": dit}


def _categorize(prof, table_path):
    by_cat = defaultdict(float)
    by_kernel = defaultdict(lambda: [0.0, 0])
    n_kernels = 0
    for evt in prof.events():
        if str(getattr(evt, "device_type", "")).endswith("CUDA"):
            t = _dev_time_us(evt)
            if t <= 0:
                continue
            n_kernels += 1
            cat = "other(elementwise etc.)"
            for c, rx in CATEGORIES:
                if rx.search(evt.name):
                    cat = c
                    break
            by_cat[cat] += t
            by_kernel[evt.name][0] += t
            by_kernel[evt.name][1] += 1
    total = sum(by_cat.values()) or 1.0
    top = sorted(by_kernel.items(), key=lambda x: -x[1][0])[:30]
    table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=40)
    table_path.write_text(table)
    return {
        "kernel_launches": n_kernels,
        "kernel_time_ms_total": total / 1e3,
        "by_category_ms": {k: v / 1e3 for k, v in sorted(by_cat.items(), key=lambda x: -x[1])},
        "by_category_share": {k: v / total for k, v in sorted(by_cat.items(), key=lambda x: -x[1])},
        "top_kernels": [{"name": n[:160], "ms": t / 1e3, "count": c} for n, (t, c) in top],
    }


# --------------------------------------------------------------------------------------
def _bench(fn, iters=20, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def part_gemm(seq_len: int, d=2048, heads=16):
    dev, dt = "cuda", torch.bfloat16
    res = {"seq_len": seq_len, "d": d}
    gemms = {}
    for batch in (1, 4, 8):
        M = batch * seq_len
        for name, (K, Nn) in {"qkv": (d, 3 * d), "mlp_up": (d, 4 * d), "mlp_down": (4 * d, d), "o_proj": (d, d)}.items():
            a = torch.randn(M, K, device=dev, dtype=dt)
            w = torch.randn(K, Nn, device=dev, dtype=dt)
            ms = _bench(lambda: a @ w)
            gemms[f"B{batch}_{name}"] = {"M": M, "K": K, "N": Nn, "ms": ms, "tflops": 2 * M * K * Nn / ms / 1e9}
            del a, w
    res["gemm"] = gemms
    attn = {}
    hd = d // heads
    for batch in (1, 4, 8):
        q = torch.randn(batch, heads, seq_len, hd, device=dev, dtype=dt)
        k, v = torch.randn_like(q), torch.randn_like(q)
        ms = _bench(lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v))
        flops = 4 * batch * heads * seq_len * seq_len * hd
        attn[f"B{batch}_sdpa"] = {"ms": ms, "tflops": flops / ms / 1e9}
    res["sdpa"] = attn
    return res


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--parts", default="timing,flops,profile,gemm")
    args = ap.parse_args()
    parts = set(args.parts.split(","))

    out = out_dir("e1")
    result = {"args": vars(args), "env_before": env_info()}
    cfg, model, stats = load_libero()
    obs, task = load_sample_observation()
    result["model"] = describe_model(model)

    if "timing" in parts:
        print("== timing")
        result["timing"] = part_timing(cfg, model, stats, obs, task, args.warmup, args.repeats)
        for k, v in result["timing"]["stage_gpu_ms"].items():
            print(f"  {k:36s} {v['mean']:9.1f} ms  ({v['share_of_decision'] * 100:5.1f}%)")
        print("  calls/decision:", result["timing"]["calls_per_decision"])
        save_json(result, out / "e1_result.json")
    if "flops" in parts:
        print("== flops")
        result["flops"] = part_flops(cfg, model, stats, obs, task)
        for k, v in result["flops"].items():
            print(f"  {k:12s} calls={v['calls']} per_call={v['per_call_tflop']:.3f} TFLOP")
        save_json(result, out / "e1_result.json")
    if "profile" in parts:
        print("== profile")
        result["profile"] = part_profile(cfg, model, stats, obs, task, out)
        for scope, prof in result["profile"].items():
            print(f"  [{scope}] kernels={prof['kernel_launches']} gpu={prof['kernel_time_ms_total']:.1f} ms")
            for k, v in prof["by_category_share"].items():
                print(f"    {k:24s} {v * 100:5.1f}%")
        save_json(result, out / "e1_result.json")
    if "gemm" in parts:
        print("== gemm/sdpa microbench")
        seq_len = (result["model"].get("state_t") or 9) * 196
        result["gemm"] = part_gemm(seq_len)
        for k, v in result["gemm"]["gemm"].items():
            print(f"  {k:16s} {v['tflops']:6.1f} TFLOPS")
        for k, v in result["gemm"]["sdpa"].items():
            print(f"  {k:16s} {v['tflops']:6.1f} TFLOPS")
    result["env_after"] = env_info()
    save_json(result, out / "e1_result.json")
    print("saved", out / "e1_result.json")


if __name__ == "__main__":
    main()
