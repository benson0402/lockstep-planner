"""AR15：兩種耦合的 2×2 因子實驗（時間與顯存），ALOHA 確認集前 10 個狀態（obs 040–049）。

推論模式：AR planning（官方 ALOHA policy＋planning model），cudnn 固定（AR11）。

因子：
  隨機數耦合：官方 ensemble（獨立 seed，3 future × 5 value，off0）vs CRN 2×1（crn0，future 1、3 步 × value 1 步）
  條件耦合  ：官方 serial action、future 不共用 vs 條件共用 action（AR8）＋ future 共用（AR9）
四格在同一個 process、同樣的狀態上量：每格的 action 時間、planning 時間、峰值顯存（max_memory_allocated）。
「官方 ensemble＋條件共用」是 Lockstep 的系統面最佳化套在官方 ensemble 上，用來分開兩種耦合各自的貢獻。

輸出 outputs/ar15/<run>/records.jsonl、summary.json。
    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    HF_HUB_OFFLINE=1 $AL experiments/ar15_aloha_factorial.py --run main
"""

import argparse
import json

import common  # noqa: F401
from common import env_info, out_dir, save_json

import numpy as np

CELLS = (("official", "serial"), ("official", "shared"), ("crn", "serial"), ("crn", "shared"))
# --batched-cells：action 階段 8 個候選一批、但不共用條件（future 也不共用）。把表 3「Cond.」裡的批次化與共用分開，
# 並直接量「全批次化的官方 planner」這個較強的 baseline（12/01 第二輪審稿建議）。
CELLS_BATCHED = (("official", "batched"), ("crn", "batched"))


def summarize(out):
    recs = [json.loads(line) for line in open(out / "records.jsonl")]
    res = {"n_states": len(recs)}
    cells = [c for c in CELLS + CELLS_BATCHED if f"{c[0]}_{c[1]}" in recs[0]]
    for ens, cond in cells:
        k = f"{ens}_{cond}"
        a = np.array([r[k]["t_action"] for r in recs])
        p = np.array([r[k]["t_plan"] for r in recs])
        t = a + p
        res[k] = dict(t_action=float(a.mean()), t_plan=float(p.mean()), t_total=float(t.mean()), t_total_sd=float(t.std(ddof=1)),
                      peak_mem_gb=float(max(r[k]["peak_mem_gb"] for r in recs)))
    base = res["official_serial"]["t_total"]
    for ens, cond in cells:
        res[f"{ens}_{cond}"]["speedup"] = base / res[f"{ens}_{cond}"]["t_total"]
    if "official_batched" in res:  # Lockstep 對「全批次化的官方 planner」
        res["lockstep_vs_official_batched"] = res["official_batched"]["t_total"] / res["crn_shared"]["t_total"]
    save_json(res, out / "summary.json")
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--batched-cells", action="store_true",
                    help="另加兩格：action 批次化但不共用條件（官方與 CRN 2×1）")
    ap.add_argument("--legacy-order", action="store_true",
                    help="舊流程：只 warm up CRN 兩格、每個狀態固定順序（重現 2026-11 的表 3 量測用）")
    a = ap.parse_args()
    out = out_dir(f"ar15/{a.run}")
    if a.summarize:
        return summarize(out)

    import torch

    from ar0_aloha_planning import PLANNING_CFG, sample_observations
    from ar2_aloha_lossless import FastAR
    from ar5_aloha_pool import Planner, fix_cudnn, run_set
    from ar8_aloha_action_stage import action_batched
    from ar10_aloha_scale import action_condshare, members, sync
    from cosmos_policy.experiments.robot.aloha import deploy as D

    pl = Planner(FastAR(D.PolicyServer(D.DeployConfig(**PLANNING_CFG))))
    save_json(env_info() | {"cudnn_after_load": fix_cudnn(True), "args": vars(a)}, out / "env.json")
    obs_list = sample_observations(40 + a.n, 0)[40:]

    def P(o):
        return {k: (v.copy() if hasattr(v, "copy") else v) for k, v in o["payload"].items()}

    def cell(o, ens, cond):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = sync()
        if cond == "serial":
            ctx = pl.action_stage(P(o))
        elif cond == "batched":
            ctx = action_batched(pl, P(o), shared=False)
        else:
            ctx = action_condshare(pl, P(o), 0)
        t_action = sync() - t
        pl.share_future = cond == "shared"
        t = sync()
        if ens == "official":
            run_set(pl, ctx, "off0")
        else:
            members(pl, ctx, "crn0", J=(0, 1), I=(0,), share=cond == "shared")
        t_plan = sync() - t
        pl.share_future = False
        return dict(t_action=t_action, t_plan=t_plan, peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)

    with torch.inference_mode(), open(out / "records.jsonl", "w") as fo:
        # warmup：預設四格都跑一次（官方格第一次跑 24 列的 value 與 10.8 GiB 的配置；只 warm up CRN 會讓第一個狀態的
        # 官方格多約 0.8 s，H100 上約 +0.7%）。每個狀態輪換四格的順序，避免順序效應（時脈、快取）偏向某一格。
        cells = CELLS + (CELLS_BATCHED if a.batched_cells else ())
        for ens, cond in (CELLS[2:] if a.legacy_order else cells):
            cell(obs_list[0], ens, cond)
        for k, o in enumerate(obs_list):
            rec = dict(id=o["id"], task=o["task"])
            r = k % len(cells)
            order = CELLS if a.legacy_order else cells[r:] + cells[:r]
            for ens, cond in order:
                rec[f"{ens}_{cond}"] = cell(o, ens, cond)
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            print(f"[ar15] {o['id']}: " + "；".join(f"{k} {v['t_action'] + v['t_plan']:.1f} s {v['peak_mem_gb']:.1f} GB"
                                                   for k, v in rec.items() if isinstance(v, dict)), flush=True)
    summarize(out)


if __name__ == "__main__":
    main()
