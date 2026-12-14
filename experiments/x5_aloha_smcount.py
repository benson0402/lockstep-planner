"""X5：同一張 GPU、同一套軟體，只改「可用的 SM 數」時，Lockstep 的決策還會逐位元相同嗎？

推論模式：AR planning（官方 ALOHA policy＋planning model），Lockstep 的最終 pipeline：條件共用 action 階段
（候選 A，seed base+0..7）＋CRN 2×1（future 1、3 步 × value 1 步，crn0）＋future 階段條件共用，全部切成
8 列（CHUNK，標準形狀）。程式路徑直接 import AR10 的 action_condshare／members，與論文的 final8 相同。
cudnn 在載入後固定（AR11）。

一個 process 只跑一種設定（--tag），在確認集狀態上存每個狀態的 8 個候選 action 與 8 個分數：
  - full_a、full_b：整張 GPU，兩個 fresh process（同機器的重現基準）；
  - mps50、mps25：用 CUDA MPS 的 active thread percentage 限制 SM（見 experiments/run_x5_mps.sh）。
    MPS 會讓 CUDA 回報的 multi_processor_count 變小，cuBLAS／cuBLASLt 依 SM 數挑 GEMM 演算法。
torch 看到的 SM 數記在 meta.json。--compare 比較各設定與 full_a，並和隊友 3090 的 AR10 紀錄
（outputs/ar5/scale/pipeline.jsonl 的 sel.final8，同一條程式路徑）比對 argmax。

輸出 outputs/x5/<run>/<tag>/state_<id>.npz、meta.json；--compare 寫 outputs/x5/<run>/summary.json。
    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    HF_HUB_OFFLINE=1 $AL experiments/x5_aloha_smcount.py --run local3090 --tag full_a
    bash experiments/run_x5_mps.sh local3090 50 mps50
    $AL experiments/x5_aloha_smcount.py --run local3090 --compare
"""

import argparse
import json
import os
import time

import common  # noqa: F401
from common import OUTPUTS, env_info, out_dir, save_json

import numpy as np


def run(a):
    import torch

    from ar0_aloha_planning import PLANNING_CFG, sample_observations
    from ar2_aloha_lossless import FastAR
    from ar5_aloha_pool import Planner, fix_cudnn
    from ar10_aloha_scale import action_condshare, members
    from cosmos_policy.experiments.robot.aloha import deploy as D

    out = out_dir(f"x5/{a.run}/{a.tag}")
    t0 = time.perf_counter()
    pl = Planner(FastAR(D.PolicyServer(D.DeployConfig(**PLANNING_CFG))))
    load_s = time.perf_counter() - t0
    cudnn_before = fix_cudnn(True)
    props = torch.cuda.get_device_properties(0)
    meta = dict(args=vars(a), sm_count=props.multi_processor_count, device=props.name, load_s=load_s,
                mps_active_thread_percentage=os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"),
                mps=bool(os.environ.get("CUDA_MPS_PIPE_DIRECTORY")), cudnn_after_load=cudnn_before,
                env={k: v for k, v in env_info().items() if k != "gpu_compute_processes"})
    print(f"[x5] {a.tag}: SM = {props.multi_processor_count}，MPS = {meta['mps_active_thread_percentage']}", flush=True)
    obs_list = sample_observations(a.n_obs, 0)[a.start:]
    if a.limit:
        obs_list = obs_list[:a.limit]

    def P(o):
        return {k: (v.copy() if hasattr(v, "copy") else v) for k, v in o["payload"].items()}

    with torch.inference_mode():
        # warmup（不存）
        c = action_condshare(pl, P(obs_list[0]))
        members(pl, c, "crn0", J=(0, 1), I=(0,), share=True)
        times = {}
        for o in obs_list:
            f = out / f"state_{o['id']}.npz"
            if f.exists():
                continue
            pl.obs_index = int(o["id"])
            torch.cuda.synchronize()
            t = time.perf_counter()
            A = action_condshare(pl, P(o), 0)
            M = members(pl, A, "crn0", J=(0, 1), I=(0,), share=True)
            torch.cuda.synchronize()
            times[o["id"]] = time.perf_counter() - t
            sc = M.mean((1, 2))
            np.savez(out / f"state_{o['id']}.tmp.npz", actions=A["actions"], members=M, score8=sc)
            (out / f"state_{o['id']}.tmp.npz").rename(f)
            print(f"[x5] {a.tag} {o['id']}: {times[o['id']]:.1f} s，選 {int(np.argmax(sc))}", flush=True)
    meta["t_decision_s"] = times
    save_json(meta, out / "meta.json")


def compare(a):
    root = OUTPUTS / "x5" / a.run
    tags = sorted(p.name for p in root.iterdir() if p.is_dir())
    ref = a.ref
    ids = sorted(p.stem.split("_")[1] for p in (root / ref).glob("state_*.npz"))
    load = {t: {i: np.load(root / t / f"state_{i}.npz") for i in ids if (root / t / f"state_{i}.npz").exists()}
            for t in tags}
    meta = {t: json.load(open(root / t / "meta.json")) for t in tags if (root / t / "meta.json").exists()}
    team = {}
    tp = OUTPUTS / "ar5" / "scale" / "pipeline.jsonl"
    if tp.exists():
        team = {r["id"]: r["sel"]["final8"] for r in map(json.loads, open(tp))}
    res = dict(ref=ref, n_states=len(ids), configs={})
    for t in tags:
        common_ids = [i for i in ids if i in load[t]]
        R, X = load[ref], load[t]
        act_eq = [bool(np.array_equal(R[i]["actions"], X[i]["actions"])) for i in common_ids]
        sc_eq = [bool(np.array_equal(R[i]["score8"], X[i]["score8"])) for i in common_ids]
        sel_eq = [int(np.argmax(R[i]["score8"])) == int(np.argmax(X[i]["score8"])) for i in common_ids]
        rel = [np.abs((X[i]["score8"] - X[i]["score8"].mean()) - (R[i]["score8"] - R[i]["score8"].mean())).max()
               for i in common_ids]
        # 候選 action 的最大差（每個狀態），與候選相對分數的 rms 變化、候選間標準差（每個狀態）
        act_d = [float(np.abs(X[i]["actions"] - R[i]["actions"]).max()) for i in common_ids]
        rms = [float(np.sqrt(np.mean(((X[i]["score8"] - X[i]["score8"].mean())
                                       - (R[i]["score8"] - R[i]["score8"].mean())) ** 2))) for i in common_ids]
        spread = [float(R[i]["score8"].std()) for i in common_ids]
        team_ids = [i for i in common_ids if i in team]
        team_eq = [int(np.argmax(X[i]["score8"])) == team[i] for i in team_ids]
        m = meta.get(t, {})
        td = list(m.get("t_decision_s", {}).values())
        res["configs"][t] = dict(
            sm_count=m.get("sm_count"), mps=m.get("mps_active_thread_percentage"), n=len(common_ids),
            actions_identical=int(sum(act_eq)), scores_identical=int(sum(sc_eq)),
            decisions_changed=int(len(sel_eq) - sum(sel_eq)),
            max_rel_score_diff=float(max(rel)) if rel else None,
            action_max_abs_diff=dict(min=float(min(act_d)), median=float(np.median(act_d)), max=float(max(act_d)))
            if act_d else None,
            rel_score_rms_change_median=float(np.median(rms)) if rms else None,
            candidate_score_sd_median=float(np.median(spread)) if spread else None,
            argmax_equals_team_3090=int(sum(team_eq)), n_team=len(team_ids),
            t_decision_median_s=float(np.median(td)) if td else None)
        c = res["configs"][t]
        print(f"[x5] {t}（SM {c['sm_count']}，MPS {c['mps']}）：action 逐位元相同 {c['actions_identical']}/{c['n']}，"
              f"分數相同 {c['scores_identical']}/{c['n']}，決策改變 {c['decisions_changed']}/{c['n']}，"
              f"argmax 與隊友 3090 相同 {c['argmax_equals_team_3090']}/{c['n_team']}，"
              f"中位時間 {c['t_decision_median_s']}")
    save_json(res, root / "summary.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="local3090")
    ap.add_argument("--tag", default="full_a")
    ap.add_argument("--n-obs", type=int, default=140)
    ap.add_argument("--start", type=int, default=40, help="預設用 100 個確認狀態（obs 040–139）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--ref", default="full_a")
    a = ap.parse_args()
    compare(a) if a.compare else run(a)


if __name__ == "__main__":
    main()
