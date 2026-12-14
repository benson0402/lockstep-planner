"""AR11：cudnn.benchmark 是否就是跨 process 不重現的原因（受控實驗）。

推論模式：AR planning 的 action 階段（官方 serial，encode 一次；與官方逐位元相同的路徑）。
每次執行是一個新的 process：載入模型後
  --mode official：維持官方 loader 的設定（cudnn.benchmark=True、deterministic=False）
  --mode fixed   ：關掉 benchmark、打開 deterministic（ar5 的 --cudnn-fixed）
  --mode nobench ：只關掉 benchmark，deterministic 維持 loader 的 False（分開兩個開關的效果；12/01 方法審查建議）
對同樣幾個觀測產生 8 個候選 action，存成 outputs/ar11/<run>/<mode>_<tag>.npz。
--compare 讀所有檔案，計算每種模式下各觀測出現幾種不同的 action（逐位元）。

    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    for t in 1 2 3 4 5; do for m in official fixed; do
      HF_HUB_OFFLINE=1 $AL experiments/ar11_aloha_cudnn_repro.py --mode $m --tag $t; done; done
    $AL experiments/ar11_aloha_cudnn_repro.py --compare
"""

import argparse
import glob
import json
import os

import common  # noqa: F401
from common import OUTPUTS, env_info, save_json

import numpy as np


def compare(run):
    files = sorted(glob.glob(str(OUTPUTS / "ar11" / run / "*.npz")))
    res = {}
    for mode in ("official", "fixed", "nobench"):
        fs = [f for f in files if os.path.basename(f).startswith(mode + "_")]
        if not fs:
            continue
        data = [np.load(f) for f in fs]
        ids = sorted(set.intersection(*[set(d.files) for d in data]))
        per = {}
        for i in ids:
            arrs = [d[i] for d in data]
            distinct = []
            for a in arrs:
                if not any(np.array_equal(a, b) for b in distinct):
                    distinct.append(a)
            maxdiff = max(float(np.abs(a - arrs[0]).max()) for a in arrs)
            per[i] = dict(n_processes=len(arrs), n_distinct=len(distinct), max_diff_vs_first=maxdiff)
        res[mode] = dict(n_processes=len(fs), per_obs=per,
                         all_identical=all(v["n_distinct"] == 1 for v in per.values()))
    # 兩種模式之間：fixed 的結果是否等於 official 的其中一種
    if "official" in res and "fixed" in res:
        f0 = np.load([f for f in files if os.path.basename(f).startswith("fixed_")][0])
        offs = [np.load(f) for f in files if os.path.basename(f).startswith("official_")]
        res["fixed_equals_some_official"] = {i: any(np.array_equal(f0[i], o[i]) for o in offs) for i in f0.files}
    save_json(res, OUTPUTS / "ar11" / run / "summary.json")
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--mode", choices=("official", "fixed", "nobench"))
    ap.add_argument("--tag", default="0")
    ap.add_argument("--obs", default="20,21,22", help="觀測序號（sample_observations 的順序）")
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    if a.compare:
        return compare(a.run)
    import torch

    from ar0_aloha_planning import PLANNING_CFG, sample_observations
    from ar2_aloha_lossless import FastAR
    from ar5_aloha_pool import Planner, fix_cudnn
    from cosmos_policy.experiments.robot.aloha import deploy as D

    out = OUTPUTS / "ar11" / a.run
    out.mkdir(parents=True, exist_ok=True)
    pl = Planner(FastAR(D.PolicyServer(D.DeployConfig(**PLANNING_CFG))))
    before = fix_cudnn(a.mode == "fixed")
    if a.mode == "nobench":
        torch.backends.cudnn.benchmark = False  # deterministic stays as the loader left it (False)
    idx = [int(x) for x in a.obs.split(",")]
    obs = sample_observations(max(idx) + 1, 0)
    res = {}
    with torch.inference_mode():
        for i in idx:
            o = obs[i]
            payload = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in o["payload"].items()}
            res[o["id"]] = np.asarray(pl.action_stage(payload)["actions"], dtype=np.float32)
    np.savez(out / f"{a.mode}_{a.tag}.npz", **res)
    save_json(env_info() | {"cudnn_after_load": before, "mode": a.mode, "tag": a.tag}, out / f"{a.mode}_{a.tag}.env.json")
    print(f"[ar11] {a.mode} {a.tag} 完成：{list(res)}", flush=True)


if __name__ == "__main__":
    main()
