"""X6：每列輸出為什麼會隨 batch size 改變？找出 planning DiT 裡 batch-variant 的運算與對應的 kernel。

推論模式：AR planning（官方 ALOHA policy＋planning model），cudnn 固定（AR11）。AR7 已知：同一列的輸出
與同批其他列的內容、列的位置無關，只與 batch size 有關（3090、5090；H100 不會）。這裡把一次 value 步
（1 步，8 列，CRN crn0）的 DiT forward 輸入抓下來，原封不動地改 batch size 重跑：

  1. 整個 forward：batch 1、2、4、16（前 8 列重複兩次）的第 0 列與 batch 8 的第 0 列是否逐位元相同。
  2. 第一個分歧的模組：在所有葉模組（以及 Transformer Engine 的 DotProductAttention）掛 hook，依執行順序
     比較 batch 1 與 batch 8 的第 0 列輸出，找出第一個不同的模組。
  3. 逐一隔離：第 0 個 block 的每個 Linear、LayerNorm、RMSNorm、attention，以及 block 外的 Linear，
     各自拿 batch 8 時的真實輸入，只改 batch size 重跑，看第 0 列是否相同，並用 torch.profiler 記錄
     batch 1 與 8 的 CUDA kernel 名稱。
  4. 整個 forward 在 batch 1 與 8 的 kernel 名稱集合差異。

輸出 outputs/x6/<run>/summary.json。只需要單張 GPU，約 5 分鐘。可在 5090、H100 上用同一指令對照。
    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    HF_HUB_OFFLINE=1 $AL experiments/x6_aloha_batch_kernels.py --run local3090
"""

import argparse
import collections

import common  # noqa: F401
from common import env_info, out_dir, save_json

import numpy as np
import torch

BATCHES = (1, 2, 4, 8, 16)
REF = 8


def rows(b):
    return [q % REF for q in range(b)]


def slice_tree(x, idx, B=REF):
    """把第一維是 B 的 tensor 換成 x[idx]；其他（如 RoPE 表）不動。"""
    if torch.is_tensor(x):
        return x.index_select(0, idx) if x.dim() > 0 and x.shape[0] == B else x
    if isinstance(x, (list, tuple)):
        return type(x)(slice_tree(v, idx, B) for v in x)
    if isinstance(x, dict):
        return {k: slice_tree(v, idx, B) for k, v in x.items()}
    return x


def first_tensor(x):
    if torch.is_tensor(x):
        return x
    if isinstance(x, (list, tuple)):
        for v in x:
            t = first_tensor(v)
            if t is not None:
                return t
    return None


def cuda_kernels(fn):
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        fn()
        torch.cuda.synchronize()
    return [e.name for e in p.events() if e.device_type.name == "CUDA" and not e.name.startswith("Memcpy")]


def short(names):
    c = collections.Counter(n[:110] for n in names)
    return [f"{k} ×{v}" for k, v in c.most_common()]


# 3090 上 batch-variant 的只有小 M 的 GEMM（cuBLAS 依 M 換 split-K）：時間嵌入與 AdaLN 調變（每個樣本 11 列）、
# 文字 token 的 cross-attention K/V、最後的投影。--rowwise 讓它們逐樣本計算，看整個 forward 是否變成 batch-invariant。
SMALL_GEMMS = (r"t_embedder\.1\.linear_[12]$", r"adaln_modulation(_\w+)?\.1$", r"cross_attn\.[kv]_proj$",
               r"final_layer\.linear$")


def rowwise_check(net, fwd, out, res):
    """把 SMALL_GEMMS 改成逐樣本（每個樣本一次 batch-1 GEMM），重做 batch 1–16 的第 0 列比較，並量 batch 8 的時間。"""
    import re
    import time

    pats = [re.compile(p) for p in SMALL_GEMMS]
    mods = [(n, m) for n, m in net.named_modules()
            if isinstance(m, torch.nn.Linear) and any(p.search(n.replace("_checkpoint_wrapped_module.", "")) for p in pats)]

    def timed(b, reps=10):
        fwd(b)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(reps):
            fwd(b)
        torch.cuda.synchronize()
        return (time.perf_counter() - t) / reps

    res["rowwise"] = dict(n_patched=len(mods), patched_patterns=list(SMALL_GEMMS), t_b8_s={"default": timed(REF)})
    for n, m in mods:
        orig = m.forward
        m.forward = (lambda x, orig=orig: orig(x) if x.shape[0] <= 1
                     else torch.cat([orig(x[i:i + 1]) for i in range(x.shape[0])], 0))
    try:
        ref = fwd(REF)
        res["rowwise"]["forward"] = {b: dict(row0_identical=bool(torch.equal(fwd(b)[0], ref[0])))
                                     for b in BATCHES if b != REF}
        # 第 0 列以外：batch 8 的每一列都要等於 batch 1 單獨算那一列
        same_rows = []
        for q in range(REF):
            idx = torch.as_tensor([q], device=ref.device)
            y = net(*slice_tree(fwd.args, idx), **slice_tree(fwd.kw, idx))
            same_rows.append(bool(torch.equal(y[0], ref[q])))
        res["rowwise"]["all_rows_b8_equal_b1"] = all(same_rows)
        res["rowwise"]["t_b8_s"]["rowwise"] = timed(REF)
    finally:
        for n, m in mods:
            del m.forward
    r = res["rowwise"]
    r["overhead"] = r["t_b8_s"]["rowwise"] / r["t_b8_s"]["default"] - 1
    save_json(res, out / "summary_rowwise.json")
    print(f"[x6] rowwise：改了 {r['n_patched']} 個 Linear；第 0 列與 batch 8 相同 "
          f"{ {b: v['row0_identical'] for b, v in r['forward'].items()} }，batch 8 每列＝batch 1：{r['all_rows_b8_equal_b1']}，"
          f"batch 8 時間 {r['t_b8_s']['default']:.3f} → {r['t_b8_s']['rowwise']:.3f} s（{100 * r['overhead']:+.1f}%）", flush=True)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="local3090")
    ap.add_argument("--obs", type=int, default=40, help="確認集第一個狀態（obs 040）")
    ap.add_argument("--rowwise", action="store_true", help="只做 SMALL_GEMMS 逐樣本計算的 batch-invariance 檢查")
    a = ap.parse_args()

    from ar0_aloha_planning import PLANNING_CFG, sample_observations
    from ar2_aloha_lossless import FastAR
    from ar5_aloha_pool import Planner, fix_cudnn, set_spec
    from ar10_aloha_scale import action_condshare
    from cosmos_policy.experiments.robot.aloha import deploy as D

    out = out_dir(f"x6/{a.run}")
    pl = Planner(FastAR(D.PolicyServer(D.DeployConfig(**PLANNING_CFG))))
    cudnn_before = fix_cudnn(True)
    o = [x for x in sample_observations(a.obs + 1, 0) if int(x["id"]) == a.obs][0]
    pl.obs_index = a.obs
    payload = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in o["payload"].items()}
    ctx = action_condshare(pl, payload, 0)
    fs, vs, sf, sv = set_spec("crn0", pl.base, a.obs)
    lat = pl.futures(ctx, list(range(REF)), [fs(q, 0) for q in range(REF)], 1)

    # 抓 value 步的 DiT forward 輸入（8 列）
    net = pl.fast.plan.net
    cap = {}
    orig_forward = net.forward

    def grab(*args, **kw):
        if "args" not in cap:
            cap["args"], cap["kw"] = args, kw
        return orig_forward(*args, **kw)

    net.forward = grab
    try:
        pl.values(ctx, lat, [vs(q, 0, 0) for q in range(REF)], 1, max_batch=REF)
    finally:
        del net.forward
    args, kw = cap["args"], cap["kw"]
    dev = first_tensor(list(args) + list(kw.values())).device

    def fwd(b):
        idx = torch.as_tensor(rows(b), device=dev)
        return net(*slice_tree(args, idx), **slice_tree(kw, idx))

    fwd.args, fwd.kw = args, kw

    res = dict(obs=o["id"], env={k: v for k, v in env_info().items() if k != "gpu_compute_processes"}, cudnn_after_load=cudnn_before,
               sm_count=torch.cuda.get_device_properties(0).multi_processor_count, forward={})
    if a.rowwise:
        return rowwise_check(net, fwd, out, res)
    ref = fwd(REF)
    for b in BATCHES:
        y = fwd(b)
        res["forward"][b] = dict(row0_identical=bool(torch.equal(y[0], ref[0])),
                                 max_abs_diff_row0=float((y[0].float() - ref[0].float()).abs().max()))
    print("[x6] forward 第 0 列與 batch 8 相同：", {b: v["row0_identical"] for b, v in res["forward"].items()}, flush=True)

    # 2. 第一個分歧的模組（依執行順序）
    from transformer_engine.pytorch.attention import DotProductAttention

    watch = [(n, m) for n, m in net.named_modules()
             if n and (len(list(m.children())) == 0 or isinstance(m, DotProductAttention))]
    # 以（模組名稱, 第幾次呼叫）對齊兩次 forward；第一維不是 batch 的輸出（如 RoPE 表）跳過
    log = {"mode": None, "B": None, "ref": {}, "cmp": [], "count": collections.Counter()}

    def hook(name):
        def h(mod, inp, outp):
            t = first_tensor(outp)
            if t is None or t.dim() == 0 or t.shape[0] != log["B"]:
                return
            key = (name, log["count"][name])
            log["count"][name] += 1
            if log["mode"] == "ref":
                log["ref"][key] = t[0].detach().to("cpu", copy=True)
            elif key in log["ref"]:
                rt = log["ref"][key]
                log["cmp"].append((name, bool(rt.shape == t[0].shape and torch.equal(rt, t[0].cpu()))))
        return h

    hs = [m.register_forward_hook(hook(n)) for n, m in watch]
    try:
        log.update(mode="ref", B=REF)
        fwd(REF)
        log.update(mode="cmp", B=1, count=collections.Counter())
        fwd(1)
    finally:
        for h in hs:
            h.remove()
    first = next(((k, n) for k, (n, s) in enumerate(log["cmp"]) if not s), None)
    res["first_divergence"] = None if first is None else dict(call_index=first[0], module=first[1],
                                                              calls_before=first[0], calls_total=len(log["cmp"]))
    res["first_divergent_modules"] = [n for n, s in log["cmp"] if not s][:15]
    print(f"[x6] 第一個不同的模組：{res['first_divergence']}", flush=True)
    del log

    # 3. 逐一隔離：block 0 的每個葉模組與 attention、block 外的 Linear
    targets = [(n, m) for n, m in net.named_modules()
               if n and (n.startswith("blocks.0.") or not n.startswith("blocks."))
               and (isinstance(m, (torch.nn.Linear, torch.nn.LayerNorm, DotProductAttention))
                    or type(m).__name__ in ("RMSNorm", "LayerNorm", "TorchRMSNorm"))]
    inputs = {}

    def pre(name):
        def h(mod, inp, kwargs):
            if name not in inputs:
                inputs[name] = (inp, kwargs)
        return h

    hs = [m.register_forward_pre_hook(pre(n), with_kwargs=True) for n, m in targets]
    try:
        fwd(REF)
    finally:
        for h in hs:
            h.remove()
    ops = []
    for n, m in targets:
        if n not in inputs:
            continue
        inp, kwargs = inputs[n]
        x0 = first_tensor(inp)
        if x0 is None or x0.shape[0] != REF:
            continue

        def call(b, m=m, inp=inp, kwargs=kwargs):
            idx = torch.as_tensor(rows(b), device=dev)
            return first_tensor(m(*slice_tree(inp, idx), **slice_tree(kwargs, idx)))

        y8 = call(REF)
        row = dict(module=n, type=type(m).__name__, input_shape=list(x0.shape), identical_vs_b8={})
        for b in BATCHES:
            if b != REF:
                row["identical_vs_b8"][b] = bool(torch.equal(call(b)[0], y8[0]))
        row["kernels_b1"] = short(cuda_kernels(lambda: call(1)))
        row["kernels_b8"] = short(cuda_kernels(lambda: call(REF)))
        row["same_kernels_b1_b8"] = row["kernels_b1"] == row["kernels_b8"]
        ops.append(row)
        flag = "" if all(row["identical_vs_b8"].values()) else "  ← batch-variant"
        print(f"[x6] {n:45s} {row['type']:22s} {row['identical_vs_b8']}{flag}", flush=True)
    res["ops"] = ops
    res["batch_variant_ops"] = [r["module"] for r in ops if not all(r["identical_vs_b8"].values())]

    # 4. 整個 forward 的 kernel 名稱集合
    k1, k8 = collections.Counter(cuda_kernels(lambda: fwd(1))), collections.Counter(cuda_kernels(lambda: fwd(REF)))
    res["forward_kernels"] = dict(n_b1=sum(k1.values()), n_b8=sum(k8.values()),
                                  only_b1=short([k for k in k1 if k not in k8]),
                                  only_b8=short([k for k in k8 if k not in k1]))
    save_json(res, out / "summary.json")
    print(f"[x6] batch-variant：{res['batch_variant_ops']}", flush=True)
    print(f"[x6] 只在 batch 1 出現的 kernel：{res['forward_kernels']['only_b1'][:8]}", flush=True)
    print(f"[x6] 只在 batch 8 出現的 kernel：{res['forward_kernels']['only_b8'][:8]}", flush=True)


if __name__ == "__main__":
    main()
