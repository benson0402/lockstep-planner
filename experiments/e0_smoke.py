"""E0: environment and numerical sanity check.

- Load the official LIBERO checkpoint and print the actual network / backend / dtype.
- Run one official `get_action` (N=1) on the bundled sample observation.
- Count DiT forwards per decision; check determinism for a fixed seed.

Outputs: outputs/e0/{e0_result.json, future_image.png, future_wrist_image.png}
"""

from __future__ import annotations

import time

from common import (
    StageTimer,
    describe_model,
    env_info,
    instrument_model,
    load_libero,
    load_sample_observation,
    out_dir,
    save_json,
)

import numpy as np
import torch
from PIL import Image


def main():
    out = out_dir("e0")
    result = {"env_before_load": env_info()}

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    cfg, model, dataset_stats = load_libero()
    torch.cuda.synchronize()
    result["load_seconds"] = time.perf_counter() - t0
    result["mem_after_load_gb"] = {
        "allocated": torch.cuda.memory_allocated() / 2**30,
        "reserved": torch.cuda.memory_reserved() / 2**30,
    }
    result["model"] = describe_model(model)
    print("model:", result["model"])

    from cosmos_policy.experiments.robot.cosmos_utils import get_action, t5_text_embeddings_cache

    obs, task = load_sample_observation()
    result["observation_keys"] = {k: (getattr(v, "shape", None), str(getattr(v, "dtype", type(v)))) for k, v in obs.items()}
    result["t5_cache_hit"] = task in t5_text_embeddings_cache

    timer = StageTimer()
    instrument_model(model, timer)

    runs = []
    for rep in range(2):  # same seed twice -> determinism check
        timer.reset()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with timer.stage("decision"):
            ret = get_action(
                cfg,
                model,
                dataset_stats,
                obs,
                task,
                seed=1,
                num_denoising_steps_action=cfg.num_denoising_steps_action,
                generate_future_state_and_value_in_parallel=True,
            )
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        stages = timer.collect()
        runs.append(
            {
                "wall_s": wall,
                "stage_counts": dict(timer.counts),
                "stage_gpu_ms_total": {k: float(np.sum(v["gpu_ms"])) for k, v in stages.items()},
                "peak_allocated_gb": torch.cuda.max_memory_allocated() / 2**30,
                "actions": np.asarray(ret["actions"]),
                "value": ret["value_prediction"],
                "generated_latent_shape": list(ret["generated_latent"].shape),
            }
        )
        print(f"rep {rep}: wall={wall:.3f}s counts={dict(timer.counts)} value={ret['value_prediction']:.4f}")

    a0, a1 = runs[0]["actions"], runs[1]["actions"]
    result["determinism"] = {
        "actions_max_abs_diff": float(np.abs(a0 - a1).max()),
        "value_abs_diff": abs(runs[0]["value"] - runs[1]["value"]),
    }
    result["actions_shape"] = list(a0.shape)
    result["runs"] = [{k: v for k, v in r.items() if k != "actions"} for r in runs]
    result["actions_first_run"] = a0
    result["env_after"] = env_info()

    fut = ret["future_image_predictions"]
    for key in ("future_image", "future_wrist_image"):
        if fut.get(key) is not None:
            Image.fromarray(np.asarray(fut[key])).save(out / f"{key}.png")

    save_json(result, out / "e0_result.json")
    print("saved", out / "e0_result.json")
    print("determinism:", result["determinism"])


if __name__ == "__main__":
    main()
