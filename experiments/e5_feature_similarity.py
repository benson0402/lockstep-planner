"""E5: cross-candidate and cross-step similarity of DiT block outputs.

One observation, N candidates with independent seeds, run as one batch with exactly the
official per-candidate initial noise. Forward hooks on all 28 blocks compute, online:

  cross-candidate  ||h_i - h_ref|| / ||h_ref||   (ref = candidate 0), per frame type
                   + per-token map, + token cosine similarity
  cross-step       ||h_t - h_{t-1}|| / ||h_{t-1}||  for the same candidate (ToCa-style baseline)

and at the input of block 0 checks whether the conditioning frames (and their adaLN
embedding) are bit-identical across candidates and across denoising steps.

High similarity does NOT mean a feature can be safely substituted; E6 tests that.

Usage:
  third_party/cosmos-policy/.venv/bin/python experiments/e5_feature_similarity.py [--n 8] [--seed-sets 1,101,201]
"""

from __future__ import annotations

import argparse

from common import env_info, load_libero, load_sample_observation, out_dir, save_json
from fastpath import per_candidate_noise

import numpy as np
import torch

LIBERO_FRAMES = ["blank", "proprio", "wrist", "primary", "action", "fut_proprio", "fut_wrist", "fut_primary", "value"]


class Probe:
    def __init__(self, net, n_blocks, n_steps, n_frames, n_tokens):
        self.net = net
        self.step = -1
        S, K, F = n_steps, n_blocks, n_frames
        self.cand_rel = np.full((S, K, F), np.nan)
        self.cand_cos = np.full((S, K, F), np.nan)
        self.cand_tok = np.full((S, K, F, n_tokens), np.nan)
        self.step_rel = np.full((S, K, F), np.nan)
        self.prev = [None] * K
        self.block0 = {"x_cond_equal_across_cands": [], "x_cond_equal_to_step0": [],
                       "emb_cond_equal_across_cands": [], "emb_cond_equal_to_step0": []}
        self._x0 = self._e0 = None
        self.n_cond = None
        self.handles = []

    def install(self, n_cond):
        self.n_cond = n_cond
        orig_fwd = self.net.forward

        def fwd(*a, **k):
            self.step += 1
            return orig_fwd(*a, **k)

        self.net.forward = fwd
        self.handles.append(self.net.blocks[0].register_forward_pre_hook(self._pre0))
        for k, blk in enumerate(self.net.blocks):
            self.handles.append(blk.register_forward_hook(self._make(k)))

    def remove(self):
        for h in self.handles:
            h.remove()
        del self.net.forward

    def _pre0(self, module, args):
        x, emb = args[0], args[1]
        c = self.n_cond
        xc, ec = x[:, :c], emb[:, :c]
        self.block0["x_cond_equal_across_cands"].append(bool(torch.equal(xc, xc[:1].expand_as(xc))))
        self.block0["emb_cond_equal_across_cands"].append(bool(torch.equal(ec, ec[:1].expand_as(ec))))
        if self._x0 is None:
            self._x0, self._e0 = xc.clone(), ec.clone()
        self.block0["x_cond_equal_to_step0"].append(bool(torch.equal(xc, self._x0)))
        self.block0["emb_cond_equal_to_step0"].append(bool(torch.equal(ec, self._e0)))

    def _make(self, k):
        def hook(module, args, out):
            s = self.step
            h = out.float()  # (B, T, H, W, D)
            B, T = h.shape[:2]
            ref = h[:1]
            d = h[1:] - ref
            ref_norm = torch.linalg.vector_norm(ref, dim=(2, 3, 4)).clamp_min(1e-12)  # (1, T)
            rel = torch.linalg.vector_norm(d, dim=(2, 3, 4)) / ref_norm  # (B-1, T)
            self.cand_rel[s, k] = rel.mean(0).cpu().numpy()
            cos = torch.nn.functional.cosine_similarity(h[1:], ref, dim=-1)  # (B-1, T, H, W)
            self.cand_cos[s, k] = cos.mean(dim=(0, 2, 3)).cpu().numpy()
            tok = torch.linalg.vector_norm(d, dim=-1) / torch.linalg.vector_norm(ref, dim=-1).clamp_min(1e-12)
            self.cand_tok[s, k] = tok.mean(0).reshape(T, -1).cpu().numpy()
            if self.prev[k] is not None:
                p = self.prev[k].float()
                r = torch.linalg.vector_norm(h - p, dim=(2, 3, 4)) / torch.linalg.vector_norm(p, dim=(2, 3, 4)).clamp_min(1e-12)
                self.step_rel[s, k] = r.mean(0).cpu().numpy()
            self.prev[k] = out.detach().clone()

        return hook


def run_set(cfg, model, stats, obs, task, seeds):
    from cosmos_policy.experiments.robot.cosmos_utils import get_action

    n = len(seeds)
    T = model.config.state_t
    probe = Probe(model.net, len(model.net.blocks), cfg.num_denoising_steps_action, T, 14 * 14)
    probe.install(model.config.min_num_conditional_frames)
    try:
        obs_b = dict(obs, proprio=np.tile(np.asarray(obs["proprio"]), (n, 1)))
        with per_candidate_noise(model, seeds):
            ret = get_action(cfg, model, stats, obs_b, task, seed=seeds[0],
                             num_denoising_steps_action=cfg.num_denoising_steps_action,
                             generate_future_state_and_value_in_parallel=False, batch_size=n)
    finally:
        probe.remove()
    assert probe.step + 1 == cfg.num_denoising_steps_action, probe.step
    acts = np.asarray(ret["actions"]).reshape(n, -1, 7)
    return probe, acts


def plot(res, path, frames):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rel = res["cand_rel"].mean(0)  # (S, K, F)
    step = np.nanmean(res["step_rel"], 0)
    S, K, F = rel.shape
    fig, axes = plt.subplots(2, F, figsize=(2.2 * F, 6), sharey=True)
    for f in range(F):
        for row, (arr, title) in enumerate([(rel, "cross-cand"), (step, "cross-step")]):
            ax = axes[row, f]
            im = ax.imshow(arr[:, :, f].T, aspect="auto", origin="lower", vmin=0, vmax=1.0, cmap="viridis")
            ax.set_title(f"{frames[f]}\n{title}" if row == 0 else title, fontsize=8)
            ax.set_xlabel("step", fontsize=7)
            if f == 0:
                ax.set_ylabel("block", fontsize=7)
            ax.tick_params(labelsize=6)
    fig.colorbar(im, ax=axes, shrink=0.6, label="relative L2 difference")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed-sets", default="1,101,201", help="base seeds; each set uses base..base+n-1")
    args = ap.parse_args()

    out = out_dir("e5")
    cfg, model, stats = load_libero()
    obs, task = load_sample_observation()
    frames = LIBERO_FRAMES[: model.config.state_t]
    bases = [int(b) for b in args.seed_sets.split(",")]

    acc = {"cand_rel": [], "cand_cos": [], "cand_tok": [], "step_rel": []}
    block0 = []
    action_spread = []
    for b in bases:
        seeds = list(range(b, b + args.n))
        probe, acts = run_set(cfg, model, stats, obs, task, seeds)
        for key in acc:
            acc[key].append(getattr(probe, key))
        block0.append(probe.block0)
        action_spread.append(float(np.abs(acts - acts[:1]).max()))
        print(f"seed set {b}: block0 checks = { {k: all(v) for k, v in probe.block0.items()} }", flush=True)

    res = {k: np.stack(v) for k, v in acc.items()}  # leading dim = seed set
    np.savez_compressed(out / "e5_arrays.npz", frames=np.array(frames), **res)
    plot(res, out / "e5_heatmaps.png", frames)

    rel = res["cand_rel"]  # (sets, S, K, F)
    summary = {
        "args": vars(args),
        "frames": frames,
        "n_cond_frames": model.config.min_num_conditional_frames,
        "block0_checks": [{k: all(v) for k, v in b0.items()} for b0 in block0],
        "max_action_diff_between_candidates": action_spread,
        # mean over seed sets; also std across sets to show stability
        "cross_cand_rel_by_block_last_step": {
            f: {"mean": rel[:, -1, :, i].mean(0).round(4).tolist(), "std_over_sets": rel[:, -1, :, i].std(0).round(4).tolist()}
            for i, f in enumerate(frames)
        },
        "cross_cand_rel_by_block_first_step": {f: rel[:, 0, :, i].mean(0).round(4).tolist() for i, f in enumerate(frames)},
        "cross_cand_rel_mean_over_steps_blocks": {f: float(rel[..., i].mean()) for i, f in enumerate(frames)},
        "cross_cand_cos_mean_over_steps_blocks": {f: float(res["cand_cos"][..., i].mean()) for i, f in enumerate(frames)},
        "cross_step_rel_mean_over_steps_blocks": {f: float(np.nanmean(res["step_rel"][..., i])) for i, f in enumerate(frames)},
        "env": env_info(),
    }
    save_json(summary, out / "e5_summary.json")

    print("\nmean relative L2 diff (all steps, blocks):")
    print(f"  {'frame':12s} {'cross-cand':>10s} {'cos':>7s} {'cross-step':>10s}")
    for i, f in enumerate(frames):
        print(f"  {f:12s} {summary['cross_cand_rel_mean_over_steps_blocks'][f]:10.4f} "
              f"{summary['cross_cand_cos_mean_over_steps_blocks'][f]:7.4f} "
              f"{summary['cross_step_rel_mean_over_steps_blocks'][f]:10.4f}")
    print("\ncross-cand rel diff, last step, blocks 0/3/7/13/20/27:")
    for i, f in enumerate(frames):
        row = rel[:, -1, :, i].mean(0)
        print(f"  {f:12s} " + " ".join(f"{row[k]:.3f}" for k in (0, 3, 7, 13, 20, 27)))
    print("saved", out)


if __name__ == "__main__":
    main()
