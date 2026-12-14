"""AR1（LIBERO 部分）：同一 checkpoint 的 1+1 步 AR 成本。

推論模式：
    pd       官方 Best-of-8 逐一執行，只用 action 階段（parallel decoding，5 步）並從 latent 讀 PD value
    ar_1_1   同上，再對每個候選跑官方 get_future_state_prediction（1 步）＋get_value_prediction（1 步）
             ——H0-LIBERO／H0-RoboCasa 用的 AR value 設定（沒有 planning model、沒有 ensemble）

輸入：官方 sample_libero_10_observation.pkl（與 E0／E1 相同）。
輸出：outputs/ar1/libero/summary.json（每種設定的時間、DiT forward 與 VAE 次數、各階段 GPU 時間）、frames.json。

用法：
    PY=third_party/cosmos-policy/.venv/bin/python
    $PY experiments/ar1_libero_ar_cost.py --repeats 5
"""

import argparse
import time
from collections import defaultdict

from common import env_info, load_libero, load_sample_observation, out_dir, save_json, summarize

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    from cosmos_policy.experiments.robot.cosmos_utils import (
        get_action,
        get_future_state_prediction,
        get_value_prediction,
    )

    out = out_dir("ar1/libero")
    save_json(env_info(), out / "env.json")
    cfg, model, stats = load_libero()
    obs, task = load_sample_observation()

    counts, gpu_ms, pending = defaultdict(int), defaultdict(float), []
    frames, cur = [], {}

    def timed(obj, attr, key):
        orig = getattr(obj, attr)

        def w(*a, **k):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            r = orig(*a, **k)
            e.record()
            pending.append((key, s, e))
            counts[key] += 1
            return r

        setattr(obj, attr, w)

    for attr in ("encode", "decode"):
        timed(model, attr, f"vae_{attr}")
    timed(model.net, "forward", "dit")
    orig_gen, orig_den = model.generate_samples_from_batch, model.denoise

    def gen(data_batch, *a, **k):
        cur.clear()
        cur.update(ncond=int(data_batch.get("num_conditional_frames", 1)), num_steps=k.get("num_steps"), sigmas=[], masks=None)
        frames.append(cur.copy())
        return orig_gen(data_batch, *a, **k)

    def den(x, sigma, condition):
        f = frames[-1]
        f["sigmas"].append(float(sigma.flatten()[0]))
        if f["masks"] is None:
            f["masks"] = condition.condition_video_input_mask_B_C_T_H_W[0, 0, :, 0, 0].float().cpu().tolist()
        return orig_den(x, sigma, condition)

    model.generate_samples_from_batch, model.denoise = gen, den

    def stage(name, fn):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        r = fn()
        e.record()
        pending.append((name, s, e))
        return r

    def decision(mode):
        for s in range(195, 195 + args.n):
            r = stage("action", lambda: get_action(cfg, model, stats, obs, task, seed=s,
                                                   num_denoising_steps_action=cfg.num_denoising_steps_action,
                                                   generate_future_state_and_value_in_parallel=False))
            if mode == "ar_1_1":
                li = r["latent_indices"]
                fs = stage("future", lambda: get_future_state_prediction(
                    cfg, model=model, data_batch=r["data_batch"], generated_latent_with_action=r["generated_latent"],
                    orig_clean_latent_frames=r["orig_clean_latent_frames"],
                    future_proprio_latent_idx=li["future_proprio_latent_idx"],
                    future_wrist_image_latent_idx=li["future_wrist_image_latent_idx"],
                    future_wrist_image2_latent_idx=li["future_wrist_image2_latent_idx"],
                    future_image_latent_idx=li["future_image_latent_idx"],
                    future_image2_latent_idx=li["future_image2_latent_idx"],
                    seed=s, num_denoising_steps_future_state=1))
                stage("value", lambda: get_value_prediction(
                    cfg, model=model, data_batch=r["data_batch"],
                    future_state_samples_list=fs["future_state_samples_list"], seed=s, num_denoising_steps_value=1))

    summary = {}
    for mode in ("pd", "ar_1_1"):
        decision(mode)  # warmup
        walls, per = [], []
        for _ in range(args.repeats):
            counts.clear(), gpu_ms.clear(), pending.clear(), frames.clear()
            torch.cuda.synchronize()
            t = time.perf_counter()
            decision(mode)
            torch.cuda.synchronize()
            walls.append(time.perf_counter() - t)
            for k, s, e in pending:
                gpu_ms[k] += s.elapsed_time(e)
            per.append(dict(gpu_ms))
        summary[mode] = dict(
            wall_s=summarize(walls),
            gpu_ms_mean={k: float(np.mean([p.get(k, 0) for p in per])) for k in per[0]},
            counts=dict(counts),
        )
        if mode == "ar_1_1":
            rows = [dict(ncond=f["ncond"], num_steps=f["num_steps"], n_forward=len(f["sigmas"]),
                         sigmas=[round(x, 4) for x in f["sigmas"]],
                         cond=[i for i, v in enumerate(f["masks"] or []) if v > 0.5],
                         gen=[i for i, v in enumerate(f["masks"] or []) if v <= 0.5]) for f in frames[:3]]
            save_json(rows, out / "frames.json")
            summary["frames_first_candidate"] = rows
        print(mode, summary[mode], flush=True)
    save_json(summary, out / "summary.json")


if __name__ == "__main__":
    main()
