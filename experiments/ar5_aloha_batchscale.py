"""AR5（成本模型）：planning model 的 future／value 呼叫時間隨批次列數的變化（單張 3090）。

自適應配置（successive halving、racing、篩選）在後幾輪只剩少數候選，批次變小。這裡量每列的時間是否近似固定
（compute-bound → 少算的 forward 會等比例變成 wall-clock 的節省），以及小批次的效率損失。

    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    HF_HUB_OFFLINE=1 $AL experiments/ar5_aloha_batchscale.py --run batchscale

2026-11-26：future 階段加上 B=32、48（reviewer E1），並記錄每個 B 的峰值顯存；OOM 時記成 "OOM" 而不中斷。
計時方式不變（warmup 一次、重複 --reps 次取中位數），所以 B≤16 的數字可以和舊版直接比較。
"""

import argparse
import time

import common  # noqa: F401
from common import env_info, out_dir, save_json

import numpy as np
import torch

from ar0_aloha_planning import PLANNING_CFG, sample_observations
from ar2_aloha_lossless import FastAR
from ar5_aloha_pool import Planner


def timed(fn, reps):
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="batchscale")
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    from cosmos_policy.experiments.robot.aloha import deploy as D

    out = out_dir(f"ar5/{a.run}")
    save_json(env_info(), out / "env.json")
    pl = Planner(FastAR(D.PolicyServer(D.DeployConfig(**PLANNING_CFG))))
    o = sample_observations(1, 0)[0]
    payload = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in o["payload"].items()}
    ctx = pl.action_stage(payload)
    lat8 = pl.futures(ctx, list(range(8)), list(range(8)), 1)
    res = {"future": {}, "value": {}, "peak_alloc_gib": {"future": {}, "value": {}}}

    def measure(stage, B, fn):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        try:
            fn()  # warmup
            res[stage][B] = timed(fn, a.reps)
        except torch.OutOfMemoryError:
            res[stage][B] = "OOM"
            torch.cuda.empty_cache()
            print(f"{stage:6s} B={B:2d}: OOM", flush=True)
            return
        finally:
            res["peak_alloc_gib"][stage][B] = torch.cuda.max_memory_allocated() / 2 ** 30
        print(f"{stage:6s} B={B:2d}: {res[stage][B] * 1000:7.1f} ms，每列 {res[stage][B] * 1000 / B:6.1f} ms，"
              f"峰值 {res['peak_alloc_gib'][stage][B]:.1f} GiB", flush=True)

    for B in (1, 2, 4, 8, 16, 32, 48):
        qs = [q % 8 for q in range(B)]
        measure("future", B, lambda: pl.futures(ctx, qs, list(range(B)), 1))
    for B in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48):
        lat = lat8[[q % 8 for q in range(B)]]
        measure("value", B, lambda: pl.values(ctx, lat, list(range(B)), 1, max_batch=64))
    save_json(res, out / "batchscale.json")


if __name__ == "__main__":
    main()
