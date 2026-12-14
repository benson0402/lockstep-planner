"""X1：背景程式（Steam）對計時的影響——同一套量測，在 Steam 開／關各跑一個 process。

建議順序 on → off → on（區分 Steam 效應與時間漂移／升溫）。每次量：
  1. bf16 GEMM 8192³：5 組 × 20 次，TFLOP/s
  2. planning DiT batch 8：future 1 步、value 1 步，各 10 次（每次 = 一次 batch-8 呼叫）
  3. action 階段（條件共用，AR8）：同一個觀測 3 次
每次也存 nvidia-smi 的 GPU 程序、clock、溫度、功耗。

    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    HF_HUB_OFFLINE=1 $AL experiments/x1_aloha_steam_ab.py --tag on1      # Steam 開著
    HF_HUB_OFFLINE=1 $AL experiments/x1_aloha_steam_ab.py --tag off1     # Steam 完全結束
    HF_HUB_OFFLINE=1 $AL experiments/x1_aloha_steam_ab.py --tag on2
    $AL experiments/x1_aloha_steam_ab.py --compare
"""

import argparse
import json
import statistics

import common  # noqa: F401
from common import _sh, env_info, gpu_snapshot, out_dir, save_json

import numpy as np


def gfx_procs() -> str:
    # nvidia-smi 的 G 型（圖形）程序不在 --query-compute-apps 裡
    return _sh(["bash", "-c", "nvidia-smi | sed -n '/Processes:/,$p' | grep -E '^\\|\\s+[0-9]' || true"])


def stats(ts):
    a = np.asarray(ts)
    return dict(mean=float(a.mean()), median=float(np.median(a)), min=float(a.min()), max=float(a.max()),
                sd=float(a.std(ddof=1)) if len(a) > 1 else 0.0, n=len(a), all=a.tolist())


def compare(out):
    runs = {p.stem: json.load(open(p)) for p in sorted(out.glob("*.json"))}
    keys = ("gemm_tflops", "future_b8_s", "value_b8_s", "action_condshare_s")
    print(f"{'tag':8s}" + "".join(f"{k:>22s}" for k in keys) + "   steam_procs")
    for tag, r in runs.items():
        steam = sum("steam" in l.lower() for l in r["gfx_procs_before"].splitlines())
        print(f"{tag:8s}" + "".join(f"{r[k]['median']:>14.4f} ±{r[k]['sd']:6.4f}" for k in keys) + f"   {steam}")
    on = [r for t, r in runs.items() if t.startswith("on")]
    off = [r for t, r in runs.items() if t.startswith("off")]
    if on and off:
        print("\noff 相對 on 的差（median；正值 = 關掉 Steam 比較快／GEMM 比較高）：")
        for k in keys:
            m_on = statistics.mean(r[k]["median"] for r in on)
            m_off = statistics.mean(r[k]["median"] for r in off)
            rel = (m_off - m_on) / m_on if k == "gemm_tflops" else (m_on - m_off) / m_on
            spread_on = max(r[k]["median"] for r in on) - min(r[k]["median"] for r in on)
            print(f"  {k:20s} on {m_on:.4f}  off {m_off:.4f}  差 {rel * 100:+.2f}%   "
                  f"（兩次 on 之間的差 {spread_on / m_on * 100:.2f}%，當作雜訊底線）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="steam_ab")
    ap.add_argument("--tag")
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    out = out_dir(f"x1/{a.run}")
    if a.compare:
        return compare(out)
    assert a.tag, "--tag 必填（例如 on1、off1、on2）"

    import torch

    from ar0_aloha_planning import PLANNING_CFG, sample_observations
    from ar2_aloha_lossless import FastAR
    from ar5_aloha_pool import Planner, fix_cudnn, set_spec
    from ar10_aloha_scale import action_condshare, sync
    from cosmos_policy.experiments.robot.aloha import deploy as D

    rec = dict(tag=a.tag, env=env_info(), gfx_procs_before=gfx_procs(), gpu_before=gpu_snapshot())
    pl = Planner(FastAR(D.PolicyServer(D.DeployConfig(**PLANNING_CFG))))
    rec["cudnn_after_load"] = fix_cudnn(True)
    obs = sample_observations(41, 0)[40]

    def P(o):
        return {k: (v.copy() if hasattr(v, "copy") else v) for k, v in o["payload"].items()}

    def timed(fn, reps):
        ts = []
        for _ in range(reps):
            t = sync()
            fn()
            ts.append(sync() - t)
        return ts

    with torch.inference_mode():
        # warmup（和 ar14 相同）
        ctx = action_condshare(pl, P(obs))
        fs, vs, sf, sv = set_spec("crn0", pl.base)
        pl.share_future = False
        lat8 = pl.futures(ctx, list(range(8)), [fs(q, 0) for q in range(8)], 1)
        pl.values(ctx, lat8, [vs(q, 0, 0) for q in range(8)], 1, max_batch=8)

        x = torch.randn(8192, 8192, dtype=torch.bfloat16, device="cuda")
        for _ in range(3):
            x @ x
        g = []
        for _ in range(5):
            t = sync()
            for _ in range(20):
                x @ x
            g.append(2 * 8192 ** 3 * 20 / (sync() - t) / 1e12)
        del x
        rec["gemm_tflops"] = stats(g)
        print(f"[x1 {a.tag}] GEMM {statistics.median(g):.1f} TFLOP/s", flush=True)

        rec["future_b8_s"] = stats(timed(lambda: pl.futures(ctx, list(range(8)), [fs(q, 0) for q in range(8)], 1), 10))
        rec["value_b8_s"] = stats(timed(lambda: pl.values(ctx, lat8, [vs(q, 0, 0) for q in range(8)], 1,
                                                          max_batch=8), 10))
        rec["action_condshare_s"] = stats(timed(lambda: action_condshare(pl, P(obs), 0), 3))
    rec["gpu_after"] = gpu_snapshot()
    rec["gfx_procs_after"] = gfx_procs()
    save_json(rec, out / f"{a.tag}.json")
    print(f"[x1 {a.tag}] future b8 {rec['future_b8_s']['median']:.3f}s  value b8 {rec['value_b8_s']['median']:.3f}s  "
          f"action {rec['action_condshare_s']['median']:.2f}s  steam procs:",
          sum("steam" in l.lower() for l in rec["gfx_procs_before"].splitlines()), flush=True)


if __name__ == "__main__":
    main()
