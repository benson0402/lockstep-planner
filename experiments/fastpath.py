"""Lossless fast paths for Joint Best-of-N on top of the official `get_action` (E3 / E2).

Nothing here changes what the model computes for a candidate; it only removes repeated or
unused work around it:

- EncodeCache        VAE-encode the (identical) observation once per decision and reuse the
                     latent for every candidate / batch row.                       [E3b]
- PerCandidateNoise  When several candidates share one batched call, give row i exactly the
                     initial noise the official serial path would draw with seed base+i. [E2]
- joint_values       Read the value straight from the generated latent (official extraction)
                     so `get_action` can skip decoding future images.            [E3c]
- decode_winner      Decode future images only for the selected candidate.        [E3c]
"""

from __future__ import annotations

import contextlib

import torch


@contextlib.contextmanager
def _patched(obj, attr, fn):
    """Temporarily set an instance attribute, restoring any earlier instance-level wrapper."""
    prev = obj.__dict__.get(attr)
    setattr(obj, attr, fn)
    try:
        yield
    finally:
        if prev is None:
            delattr(obj, attr)
        else:
            setattr(obj, attr, prev)


class EncodeCache:
    """Wraps model.encode. Call reset() at the start of every decision."""

    def __init__(self, model):
        self.model = model
        self._orig = model.encode
        self._in = None
        self._out = None
        self.hits = 0
        self.misses = 0

    def reset(self):
        self._in = None
        self._out = None

    def _encode(self, state: torch.Tensor) -> torch.Tensor:
        row0 = state[:1]
        if state.shape[0] > 1 and not torch.equal(state, row0.expand_as(state)):
            # Rows differ: not the Best-of-N case; fall back to the official call.
            return self._orig(state)
        if self._in is not None and self._in.shape == row0.shape and torch.equal(self._in, row0):
            self.hits += 1
        else:
            self.misses += 1
            self._in = row0.clone()
            self._out = self._orig(row0)
        # Downstream code edits gt_frames in place (latent injection), so hand out copies.
        return self._out.repeat(state.shape[0], *([1] * (self._out.dim() - 1)))

    @contextlib.contextmanager
    def active(self):
        with _patched(self.model, "encode", self._encode):
            yield self


@contextlib.contextmanager
def per_candidate_noise(model, seeds: list[int]):
    """Inject x_sigma_max so batch row i == official serial candidate with seed seeds[i]."""
    from cosmos_policy.models import policy_text2world_model as ptm

    orig = model.generate_samples_from_batch

    def gen(data_batch, *args, **kwargs):
        assert not kwargs.get("use_variance_scale", False), "per-candidate variance scale not implemented"
        if kwargs.get("x_sigma_max") is None:
            B, _, T, H, W = data_batch["video"].shape
            assert B == len(seeds), (B, seeds)
            f = model.tokenizer.spatial_compression_factor
            state_shape = (model.config.state_ch, model.tokenizer.get_latent_num_frames(T), H // f, W // f)
            dev = model.tensor_kwargs["device"]
            noise = [ptm.misc.arch_invariant_rand((1,) + state_shape, torch.float32, dev, s) for s in seeds]
            kwargs["x_sigma_max"] = torch.cat(noise, 0) * model.sde.sigma_max
        return orig(data_batch, *args, **kwargs)

    with _patched(model, "generate_samples_from_batch", gen):
        yield


def joint_values(generated_latent: torch.Tensor) -> torch.Tensor:
    """Official Joint value extraction (same as get_action): last latent frame, mapped to [0, 1]."""
    from cosmos_policy.experiments.robot.cosmos_utils import extract_value_from_latent_sequence

    idx = torch.full((generated_latent.shape[0],), -1, dtype=torch.int64, device=generated_latent.device)
    v = extract_value_from_latent_sequence(generated_latent, idx)
    return torch.clamp((v + 1) / 2, 0, 1)


LIBERO_INDICES_TO_REPLACE = [0, 1, 4, 5]  # same constant get_action uses for the LIBERO suite


def decode_winner(model, cfg, ret: dict, row: int) -> dict:
    """Future images for one candidate, via the official helper (same args as get_action)."""
    from cosmos_policy.experiments.robot.cosmos_utils import (
        COSMOS_TEMPORAL_COMPRESSION_FACTOR,
        get_future_images_from_generated_samples,
    )

    assert cfg.suite == "libero", "INDICES_TO_REPLACE only set for LIBERO"
    li = ret["latent_indices"]
    pred = get_future_images_from_generated_samples(
        model,
        ret["generated_latent"][row : row + 1].clone(),
        cfg,
        ret["orig_clean_latent_frames"][row : row + 1],
        LIBERO_INDICES_TO_REPLACE,
        li["future_wrist_image_latent_idx"] if cfg.use_wrist_image else -1,
        li["future_wrist_image2_latent_idx"] if cfg.use_wrist_image and cfg.num_wrist_images == 2 else -1,
        li["future_image_latent_idx"] if cfg.use_third_person_image else -1,
        li["future_image2_latent_idx"] if cfg.use_third_person_image and cfg.num_third_person_images == 2 else -1,
        temporal_compression_factor=COSMOS_TEMPORAL_COMPRESSION_FACTOR,
    )
    return {k: v[0] for k, v in pred.items() if v is not None}
