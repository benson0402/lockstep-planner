"""E3f: is the WAN 2.1 VAE encode causal in time for Cosmos Policy inputs?

If the latents of the conditioning frames depend only on earlier pixel frames, a decision only
needs to encode the prefix of the 33-frame input that covers them (blank + proprio + current
images = 1 + 3*4 = 13 frames for LIBERO) instead of all 33.

Checks: full encode vs prefix encode on the conditioning latent frames (bitwise / max abs),
then a full decision with the prefix latents (remaining frames from the full encode replaced by
zeros) vs the official decision (actions / value). Also times both encodes.
"""

from __future__ import annotations

from common import load_libero, load_sample_observation, out_dir, save_json

import numpy as np
import torch


def timed(fn, iters=10):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        out = fn()
    e.record()
    torch.cuda.synchronize()
    return out, s.elapsed_time(e) / iters


def main():
    from cosmos_policy.experiments.robot.cosmos_utils import get_action

    cfg, model, stats = load_libero()
    obs, task = load_sample_observation()
    n_cond_latent = model.config.min_num_conditional_frames  # 4 for LIBERO
    n_prefix_pixels = 1 + (n_cond_latent - 1) * 4  # 13

    captured = {}
    orig_encode = model.encode

    def capture(state):
        captured["state"] = state.clone()
        return orig_encode(state)

    model.encode = capture
    ref = get_action(cfg, model, stats, obs, task, seed=1, num_denoising_steps_action=5,
                     generate_future_state_and_value_in_parallel=True)
    del model.encode
    state = captured["state"]

    full, t_full = timed(lambda: orig_encode(state))
    prefix, t_prefix = timed(lambda: orig_encode(state[:, :, :n_prefix_pixels].contiguous()))
    cond_full = full[:, :, :n_cond_latent]
    diff = (cond_full.float() - prefix.float()).abs()
    result = {
        "input_shape": list(state.shape),
        "full_latent_shape": list(full.shape),
        "prefix_latent_shape": list(prefix.shape),
        "n_prefix_pixel_frames": n_prefix_pixels,
        "cond_latents_bitwise_equal": bool(torch.equal(cond_full, prefix)),
        "cond_latents_max_abs_diff": float(diff.max()),
        "encode_full_ms": t_full,
        "encode_prefix_ms": t_prefix,
    }

    # Full decision using prefix latents for the conditioning frames and zeros elsewhere.
    def prefix_encode(s):
        z = torch.zeros_like(full).repeat(s.shape[0], 1, 1, 1, 1)
        p = orig_encode(s[:, :, :n_prefix_pixels].contiguous())
        z[:, :, :n_cond_latent] = p
        return z

    model.encode = prefix_encode
    out = get_action(cfg, model, stats, obs, task, seed=1, num_denoising_steps_action=5,
                     generate_future_state_and_value_in_parallel=True)
    del model.encode
    result["decision_actions_max_abs_diff"] = float(np.abs(np.asarray(out["actions"]) - np.asarray(ref["actions"])).max())
    result["decision_value_abs_diff"] = abs(out["value_prediction"] - ref["value_prediction"])
    result["future_images_max_abs_diff"] = {
        k: float(np.abs(out["future_image_predictions"][k].astype(np.int16) - ref["future_image_predictions"][k].astype(np.int16)).max())
        for k in ref["future_image_predictions"]
    }
    print(result)
    save_json(result, out_dir("e3f") / "e3f_result.json")


if __name__ == "__main__":
    main()
