"""AR0：官方 ALOHA AR planning 在單 GPU 上的基準。

推論模式：AR planning（官方 deploy.py 的主要 planning 設定，serial 路徑）：
    policy model（Cosmos-Policy-ALOHA-Predict2-2B）以 parallel decoding 生成 N=8 個 action（10 步）；
    planning model（648 rollouts、V(s')）對每個候選生成 3 個 future（linspace 步數 1..5），
    每個 future 再生成 5 個 value（linspace 1..5），共 15 個 value，以 majority_mean 聚合。

做法：直接建立官方 `PolicyServer` 並呼叫 `get_server_action`，只在外面包計時、DiT forward 計數，
並記錄每個 ensemble 成員的 value。不修改官方原始碼。

觀測：ALOHA-Cosmos-Policy 資料集（離線 demo 影格，256×256，與官方 client 的 resize 一致）。
沒有真機，所以這裡只量成本與官方選擇結果，作為之後加速版本的保真度對照（C2）。

輸出 outputs/ar0/<run>/：
    env.json、config.json
    decisions.jsonl：每個觀測一筆（每個候選的聚合 value、15 個成員 value、選中的 seed、
                     各階段時間、各模型的 DiT forward 與 VAE decode 次數）
    actions.npz：每個觀測 8 個候選的 action chunk（50×14）

用法：
    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    $AL experiments/ar0_aloha_planning.py --n-obs 2 --run smoke
    $AL experiments/ar0_aloha_planning.py --n-obs 20 --repeat 3 --run base20
"""

import argparse
import glob
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import common  # noqa: F401  (CUDA_HOME、chdir 到 upstream)
from common import StageTimer, env_info, out_dir, save_json, summarize

import numpy as np
import torch

PLANNING_CFG = dict(
    suite="aloha",
    config="cosmos_predict2_2b_480p_aloha_185_demos_4_tasks_mixture_foldshirt15_candiesinbowl45_candyinbag45_eggplantchickenonplate80__inference_only",
    ckpt_path="nvidia/Cosmos-Policy-ALOHA-Predict2-2B",
    planning_model_config_name="cosmos_predict2_2b_480p_aloha_185_demos_4_tasks_mixture_foldshirt15_candiesinbowl45_candyinbag45_eggplantchickenonplate80__resumeFrom50K_648_rollouts_Vsprime_value_func__inference_only",
    planning_model_ckpt_path="nvidia/Cosmos-Policy-ALOHA-Planning-Model-Predict2-2B",
    config_file="cosmos_policy/config/config.py",
    use_third_person_image=True,
    use_wrist_image=True,
    num_wrist_images=2,
    use_proprio=True,
    normalize_proprio=True,
    unnormalize_actions=True,
    dataset_stats_path="nvidia/Cosmos-Policy-ALOHA-Predict2-2B/aloha_dataset_statistics.json",
    t5_text_embeddings_path="nvidia/Cosmos-Policy-ALOHA-Predict2-2B/aloha_t5_embeddings.pkl",
    trained_with_image_aug=True,
    chunk_size=50,
    num_open_loop_steps=50,
    ar_future_prediction=True,
    ar_value_prediction=True,
    ar_qvalue_prediction=False,
    use_jpeg_compression=False,
    flip_images=False,
    num_denoising_steps_action=10,
    num_denoising_steps_future_state=5,
    num_denoising_steps_value=5,
    deterministic=True,
    seed=195,
    search_depth=1,
    value_ensemble_aggregation_scheme="majority_mean",
    randomize_seed=False,
    num_queries_best_of_n=8,
    use_parallel_inference=False,  # 單 GPU：官方 serial 路徑
    use_ensemble_value_predictions=True,
    num_value_predictions_in_ensemble=5,
    use_ensemble_future_state_predictions=True,
    num_future_state_predictions_in_ensemble=3,
    future_state_ensemble_aggregation_scheme="average",
    mask_current_state_action_for_value_prediction=True,
)

TASK_DIRS = {
    "put_candy_in_bag": "put candy in bag",
    "candies_in_bowl": "put candies in bowl",
    "brown_chicken_wing_on_plate": "put brown chicken wing on plate",
    "purple_eggplant_on_plate": "put purple eggplant on plate",
    "fold_shirt": "fold shirt",
}


def task_of(path: str) -> str:
    d = path.split("/")[-3]
    for k, v in TASK_DIRS.items():
        if k in d:
            return v
    raise ValueError(d)


def sample_observations(n_obs: int, seed: int = 0):
    """從資料集各任務的 episode 中，均勻挑 n_obs 個（episode, 時間點）。"""
    import h5py
    from huggingface_hub import snapshot_download

    from cosmos_policy.datasets.aloha_dataset import load_video_as_images

    root = Path(snapshot_download("nvidia/ALOHA-Cosmos-Policy", repo_type="dataset", local_files_only=True))
    files = sorted(glob.glob(str(root / "preprocessed" / "*" / "train" / "*.hdf5")))
    by_task = defaultdict(list)
    for f in files:
        by_task[task_of(f)].append(f)
    rng = np.random.default_rng(seed)
    tasks = sorted(by_task)
    obs = []
    for k in range(n_obs):
        task = tasks[k % len(tasks)]
        f = by_task[task][rng.integers(len(by_task[task]))]
        with h5py.File(f, "r") as h:
            qpos = h["/observations/qpos"][()]
            vp = {c: h[f"/observations/video_paths/{c}"][()] for c in ("cam_high", "cam_left_wrist", "cam_right_wrist")}
        vp = {c: (v.decode() if isinstance(v, bytes) else str(v)) for c, v in vp.items()}
        vp = {c: v if os.path.isabs(v) else str(Path(f).parent / v) for c, v in vp.items()}
        frames = {c: load_video_as_images(v) for c, v in vp.items()}
        T = min(len(qpos), *(len(x) for x in frames.values()))
        t = int(rng.integers(0, max(1, int(T * 0.8))))  # 避開結尾的靜止段
        obs.append(
            dict(
                id=f"{k:03d}",
                task=task,
                file=str(Path(f).relative_to(root)),
                t=t,
                payload=dict(
                    # .copy()：索引是 view，會讓整段影片留在記憶體（140 個觀測時 OOM）；數值不變
                    primary_image=frames["cam_high"][t].copy(),
                    left_wrist_image=frames["cam_left_wrist"][t].copy(),
                    right_wrist_image=frames["cam_right_wrist"][t].copy(),
                    proprio=qpos[t].astype(np.float32),
                    task_description=task,
                ),
            )
        )
    return obs


def wrap(obj, attr, fn_before_after):
    orig = getattr(obj, attr)

    def wrapped(*a, **k):
        return fn_before_after(orig, *a, **k)

    setattr(obj, attr, wrapped)
    return orig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-obs", type=int, default=2)
    ap.add_argument("--start", type=int, default=0, help="從第幾個觀測開始（sample_observations 依序抽，前綴穩定；預設 0 與原本相同）")
    ap.add_argument("--repeat", type=int, default=1, help="同一觀測重跑次數（量測與決定性檢查）")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--obs-seed", type=int, default=0)
    ap.add_argument("--run", default="smoke")
    args = ap.parse_args()

    import json_numpy

    from cosmos_policy.experiments.robot import cosmos_utils as CU
    from cosmos_policy.experiments.robot.aloha import deploy as D

    out = out_dir(f"ar0/{args.run}")
    save_json(env_info(), out / "env.json")
    save_json(dict(args=vars(args), planning_cfg=PLANNING_CFG), out / "config.json")

    cfg = D.DeployConfig(**PLANNING_CFG)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    server = D.PolicyServer(cfg)
    load_s = time.perf_counter() - t0
    mem_after_load = torch.cuda.memory_allocated() / 2**30
    print(f"[ar0] 模型載入 {load_s:.1f} s，顯存 {mem_after_load:.2f} GiB", flush=True)

    # ---- instrumentation（只包裝，不改官方邏輯）----
    timer = StageTimer()
    for name in ("get_action", "get_future_state_prediction", "get_value_prediction"):
        stage = {"get_action": "action", "get_future_state_prediction": "future", "get_value_prediction": "value"}[name]
        orig = getattr(D, name)

        def make(orig=orig, stage=stage):
            def w(*a, **k):
                with timer.stage(stage):
                    return orig(*a, **k)

            return w

        setattr(D, name, make())
    for tag, m in (("policy", server.model), ("plan", server.planning_model)):
        for attr, st in (("encode", "vae_encode"), ("decode", "vae_decode")):
            o = getattr(m, attr)
            setattr(m, attr, (lambda o, s: (lambda *a, **k: _timed(timer, s, o, *a, **k)))(o, f"{tag}_{st}"))
        o = m.net.forward
        m.net.forward = (lambda o, s: (lambda *a, **k: _timed(timer, s, o, *a, **k)))(o, f"{tag}_dit")

    calls = []  # 每次 generate_samples_from_batch：(模型, 階段, num_steps, 實際 DiT forward 次數)
    for tag, m in (("policy", server.model), ("plan", server.planning_model)):
        o = m.generate_samples_from_batch

        def gen(*a, _o=o, _tag=tag, **k):
            before = timer.counts[f"{_tag}_dit"]
            res = _o(*a, **k)
            ncond = a[0].get("num_conditional_frames") if a else None
            calls.append((_tag, int(ncond) if ncond is not None else None, k.get("num_steps"),
                          timer.counts[f"{_tag}_dit"] - before))
            return res

        m.generate_samples_from_batch = gen

    members = []  # 每次 aggregate_value_predictions 收到的 15 個成員 value
    orig_agg = CU.aggregate_value_predictions

    def agg(values, scheme):
        members.append([float(v.flatten()[0]) for v in values])
        return orig_agg(values, scheme)

    CU.aggregate_value_predictions = agg

    obs_list = sample_observations(args.start + args.n_obs, args.obs_seed)[args.start:]
    print(f"[ar0] {len(obs_list)} 個觀測：" + ", ".join(f"{o['task']}@{o['t']}" for o in obs_list), flush=True)

    def run_one(o):
        payload = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in o["payload"].items()}
        payload["return_all_query_results"] = True
        members.clear()
        calls.clear()
        timer.reset()
        torch.cuda.synchronize()
        t = time.perf_counter()
        resp = server.get_server_action(payload)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t
        assert not isinstance(resp, str), "官方 server 回傳 error，見上方 traceback"
        r = json_numpy.loads(resp.body.decode())
        st = timer.collect()
        st["_calls"] = list(calls)
        return wall, r, st, [list(m) for m in members]

    for _ in range(args.warmup):
        run_one(obs_list[0])

    acts = {}
    with open(out / "decisions.jsonl", "w") as fo:
        for o in obs_list:
            for rep in range(args.repeat):
                wall, r, st, mem = run_one(o)
                gen_calls = st.pop("_calls")
                vals = [float(v) for v in r["all_value_predictions"]]
                sel = int(np.argmax(vals)) if max(vals) > vals[0] else 0  # 官方規則：嚴格大於 base seed 才換
                rec = dict(
                    id=o["id"], task=o["task"], file=o["file"], t=o["t"], rep=rep,
                    wall_s=wall,  # 含官方 server 把結果（含未來影像）序列化成 JSON 的時間
                    compute_s=sum(float(np.sum(st[k]["host_ms"])) for k in ("action", "future", "value") if k in st) / 1e3,
                    values=vals,
                    member_values=mem,
                    selected_idx=sel,
                    selected_value=float(r["value_prediction"]),
                    stages={k: dict(n=len(v["gpu_ms"]), gpu_ms_sum=float(np.sum(v["gpu_ms"])),
                                    host_ms_sum=float(np.sum(v["host_ms"]))) for k, v in st.items()},
                    peak_mem_gib=torch.cuda.max_memory_allocated() / 2**30,
                    gen_calls=gen_calls,  # (模型, num_conditional_frames, num_steps, DiT forward 次數)
                )
                fo.write(json.dumps(rec) + "\n")
                fo.flush()
                acts[f"{o['id']}_r{rep}"] = np.asarray(r["all_actions"], dtype=np.float32)
                print(f"[ar0] obs {o['id']} rep {rep} {o['task']}@{o['t']}: {wall:.1f} s，"
                      f"policy DiT {rec['stages'].get('policy_dit', {}).get('n')}、"
                      f"plan DiT {rec['stages'].get('plan_dit', {}).get('n')}、"
                      f"plan decode {rec['stages'].get('plan_vae_decode', {}).get('n')}；"
                      f"選 {sel}，values {np.round(vals, 3).tolist()}", flush=True)
    np.savez_compressed(out / "actions.npz", **acts)

    recs = [json.loads(line) for line in open(out / "decisions.jsonl")]
    summary = dict(
        load_s=load_s,
        mem_after_load_gib=mem_after_load,
        peak_mem_gib=max(r["peak_mem_gib"] for r in recs),
        wall_s=summarize([r["wall_s"] for r in recs]),
        compute_s=summarize([r["compute_s"] for r in recs]),
        stage_gpu_ms_mean={k: float(np.mean([r["stages"][k]["gpu_ms_sum"] for r in recs if k in r["stages"]]))
                           for k in recs[0]["stages"]},
        stage_counts={k: recs[0]["stages"][k]["n"] for k in recs[0]["stages"]},
    )
    if args.repeat > 1:
        same_sel, max_dv = [], []
        for oid in sorted({r["id"] for r in recs}):
            rs = [r for r in recs if r["id"] == oid]
            same_sel.append(all(r["selected_idx"] == rs[0]["selected_idx"] for r in rs))
            max_dv.append(max(np.max(np.abs(np.subtract(r["values"], rs[0]["values"]))) for r in rs))
        summary["repeat_same_selection"] = float(np.mean(same_sel))
        summary["repeat_max_abs_value_diff"] = float(np.max(max_dv))
    save_json(summary, out / "summary.json")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def _timed(timer, stage, fn, *a, **k):
    with timer.stage(stage):
        return fn(*a, **k)


if __name__ == "__main__":
    main()
