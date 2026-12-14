"""E7: wall-clock PoC of cross-candidate conditioning-token sharing.

Real compute skipping (not masking): inside every DiT block of a batched Best-of-N forward,

  reference (row 0)   runs the original block on all tokens and exposes its self-attention
                      K/V for the conditioning frames;
  followers (1..N-1)  run the block only on their generated frames (5 of 9 frames for LIBERO);
                      self-attention keys/values = [reference conditioning K/V ; own K/V].
                      Their conditioning-token outputs are copies of the reference's.

This is exactly E6 mode=ref, k0=0/1, all steps (block-0 conditioning inputs are bit-identical
across candidates, E5), now with the work actually removed. The reference and followers run
one after the other inside each block (followers need the reference's K/V of that block).

Compared with the dense batched path (E2 batch_fast_m=N) at the same N: decision time, DiT
time, peak memory, and output deviation (actions, values, future latents, action diversity).

Usage:
  third_party/cosmos-policy/.venv/bin/python experiments/e7_cond_share.py [--ns 2,4,8,16] [--repeats 3]
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import time

from common import (
    StageTimer,
    env_info,
    instrument_model,
    load_libero,
    load_sample_observation,
    out_dir,
    save_json,
    summarize,
)
from fastpath import EncodeCache, decode_winner, joint_values, per_candidate_noise

import numpy as np
import torch
import torch.amp as amp
from einops import rearrange

FUTURE_FRAMES = {"fut_wrist": 6, "fut_primary": 7}


def _follower_block(blk, x, emb, ctx, rope, lora, k_pre, v_pre):
    """Block.forward restricted to a token subset whose self-attn also sees prefix K/V."""
    with amp.autocast("cuda", enabled=blk.use_wan_fp32_strategy, dtype=torch.float32):
        if blk.use_adaln_lora:
            sh_sa, sc_sa, g_sa = (blk.adaln_modulation_self_attn(emb) + lora).chunk(3, dim=-1)
            sh_ca, sc_ca, g_ca = (blk.adaln_modulation_cross_attn(emb) + lora).chunk(3, dim=-1)
            sh_m, sc_m, g_m = (blk.adaln_modulation_mlp(emb) + lora).chunk(3, dim=-1)
        else:
            sh_sa, sc_sa, g_sa = blk.adaln_modulation_self_attn(emb).chunk(3, dim=-1)
            sh_ca, sc_ca, g_ca = blk.adaln_modulation_cross_attn(emb).chunk(3, dim=-1)
            sh_m, sc_m, g_m = blk.adaln_modulation_mlp(emb).chunk(3, dim=-1)
    b5 = lambda t: rearrange(t, "b t d -> b t 1 1 d").type_as(x)  # noqa: E731
    sh_sa, sc_sa, g_sa, sh_ca, sc_ca, g_ca, sh_m, sc_m, g_m = map(b5, (sh_sa, sc_sa, g_sa, sh_ca, sc_ca, g_ca, sh_m, sc_m, g_m))
    B, T, H, W, D = x.shape
    flat = lambda t: rearrange(t, "b t h w d -> b (t h w) d")  # noqa: E731
    unflat = lambda t: rearrange(t, "b (t h w) d -> b t h w d", t=T, h=H, w=W)  # noqa: E731

    nx = blk.layer_norm_self_attn(x) * (1 + sc_sa) + sh_sa
    q, k, v = blk.self_attn.compute_qkv(flat(nx), None, rope_emb=rope)
    k = torch.cat([k_pre.expand(B, -1, -1, -1), k], dim=1)
    v = torch.cat([v_pre.expand(B, -1, -1, -1), v], dim=1)
    x = x + g_sa * unflat(blk.self_attn.compute_attention(q, k, v))

    nx = blk.layer_norm_cross_attn(x) * (1 + sc_ca) + sh_ca
    x = unflat(blk.cross_attn(flat(nx), ctx, rope_emb=rope)) * g_ca + x

    nx = blk.layer_norm_mlp(x) * (1 + sc_m) + sh_m
    return x + g_m * blk.mlp(nx)


@contextlib.contextmanager
def cond_share(net, n_cond):
    """Install the reference/follower block forward on every DiT block."""
    patched = []
    for wrapper in net.blocks:
        inner = getattr(wrapper, "_checkpoint_wrapped_module", wrapper)
        orig = wrapper.forward

        def fwd(x, emb, crossattn_emb, rope_emb_L_1_1_D=None, adaln_lora_B_T_3D=None,
                extra_per_block_pos_emb=None, kv_cache_cfg=None, _orig=orig, _blk=inner):
            B, T, H, W, D = x.shape
            if B == 1:
                return _orig(x, emb, crossattn_emb, rope_emb_L_1_1_D=rope_emb_L_1_1_D,
                             adaln_lora_B_T_3D=adaln_lora_B_T_3D, extra_per_block_pos_emb=extra_per_block_pos_emb)
            assert extra_per_block_pos_emb is None and kv_cache_cfg is None
            c = n_cond
            Lc = c * H * W
            sa = _blk.self_attn
            cap = {}
            orig_cqkv = sa.compute_qkv

            def cqkv(*a, **k):
                q_, k_, v_ = orig_cqkv(*a, **k)
                cap["k"], cap["v"] = k_[:, :Lc], v_[:, :Lc]
                return q_, k_, v_

            sa.compute_qkv = cqkv
            try:
                ref = _orig(x[:1], emb[:1], crossattn_emb[:1], rope_emb_L_1_1_D=rope_emb_L_1_1_D,
                            adaln_lora_B_T_3D=None if adaln_lora_B_T_3D is None else adaln_lora_B_T_3D[:1])
            finally:
                del sa.compute_qkv
            fol = _follower_block(
                _blk,
                x[1:, c:],
                emb[1:, c:],
                crossattn_emb[1:],
                rope_emb_L_1_1_D[Lc:] if rope_emb_L_1_1_D is not None else None,
                None if adaln_lora_B_T_3D is None else adaln_lora_B_T_3D[1:, c:],
                cap["k"],
                cap["v"],
            )
            out = torch.empty_like(x)
            out[:1] = ref
            out[1:, :c] = ref[:, :c]
            out[1:, c:] = fol
            return out

        wrapper.forward = fwd
        patched.append(wrapper)
    try:
        yield
    finally:
        for w in patched:
            del w.forward


class Bench:
    def __init__(self, cfg, model, stats, obs, task):
        self.cfg, self.model, self.stats, self.obs, self.task = cfg, model, stats, obs, task
        self.timer = StageTimer()
        instrument_model(model, self.timer)
        self.cache = EncodeCache(model)
        self.n_cond = model.config.min_num_conditional_frames

    def decide(self, seeds, shared):
        from cosmos_policy.experiments.robot.cosmos_utils import get_action

        n = len(seeds)
        self.cache.reset()
        obs_b = dict(self.obs, proprio=np.tile(np.asarray(self.obs["proprio"]), (n, 1)))
        ctx = cond_share(self.model.net, self.n_cond) if shared else contextlib.nullcontext()
        with self.cache.active(), per_candidate_noise(self.model, seeds), ctx:
            r = get_action(self.cfg, self.model, self.stats, obs_b, self.task, seed=seeds[0],
                           num_denoising_steps_action=self.cfg.num_denoising_steps_action,
                           generate_future_state_and_value_in_parallel=False, batch_size=n)
        vals = joint_values(r["generated_latent"]).float().cpu().numpy()
        w = int(np.argmax(vals))
        with self.timer.stage("decode_winner"):
            decode_winner(self.model, self.cfg, r, w)
        lat = r["generated_latent"].float()
        return {
            "actions": np.asarray(r["actions"]).reshape(n, -1, 7),
            "values": vals,
            "winner": w,
            "future": {k: lat[:, :, i].cpu().numpy() for k, i in FUTURE_FRAMES.items()},
        }

    def bench(self, seeds, shared, warmup, repeats):
        torch.cuda.empty_cache()
        first = None
        for _ in range(warmup):
            first = self.decide(seeds, shared)
        walls, dit, peak = [], [], 0.0
        for _ in range(repeats):
            self.timer.reset()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            self.decide(seeds, shared)
            torch.cuda.synchronize()
            walls.append((time.perf_counter() - t0) * 1e3)
            peak = max(peak, torch.cuda.max_memory_allocated() / 2**30)
            st = self.timer.collect()
            dit.append(float(np.sum(st["dit_forward"]["gpu_ms"])))
        return first, {"wall_ms": summarize(walls), "dit_ms": summarize(dit), "peak_allocated_gb": peak}


def deviation(out, base):
    rows = list(range(1, len(out["values"])))  # followers; the reference row is computed identically
    da = np.abs(out["actions"][rows] - base["actions"][rows])
    pw = lambda a: np.mean([np.abs(a[i] - a[j]).mean() for i, j in itertools.combinations(range(len(a)), 2)])  # noqa: E731
    m = {
        "ref_row_action_max_abs": float(np.abs(out["actions"][0] - base["actions"][0]).max()),
        "action_max_abs": float(da.max()),
        "action_mean_abs": float(da.mean()),
        "value_max_abs": float(np.abs(out["values"][rows] - base["values"][rows]).max()),
        "action_diversity_ratio": float(pw(out["actions"]) / pw(base["actions"])),
        "winner_same": bool(out["winner"] == base["winner"]),
    }
    for k in FUTURE_FRAMES:
        d = (out["future"][k][rows] - base["future"][k][rows]).reshape(len(rows), -1)
        b = base["future"][k][rows].reshape(len(rows), -1)
        m[f"{k}_latent_rel"] = float(np.linalg.norm(d, axis=1).mean() / np.linalg.norm(b, axis=1).mean())
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", default="2,4,8,16")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--base-seed", type=int, default=1)
    args = ap.parse_args()

    out = out_dir("e7")
    cfg, model, stats = load_libero()
    obs, task = load_sample_observation()
    b = Bench(cfg, model, stats, obs, task)
    b.decide([args.base_seed], False)  # warm cuDNN / allocator

    result = {"args": vars(args), "env_before": env_info(), "runs": []}
    print(f"{'N':>3} {'dense ms':>9} {'shared ms':>9} {'E2E x':>6} {'dense DiT':>9} {'shared DiT':>10} {'DiT x':>6} "
          f"{'peakGB d/s':>11} | {'dA_max':>8} {'dA_mean':>8} {'dV':>8} {'div':>6} {'fut_pri':>8} win")
    for N in [int(x) for x in args.ns.split(",")]:
        seeds = list(range(args.base_seed, args.base_seed + N))
        base, d = b.bench(seeds, False, args.warmup, args.repeats)
        sh, s = b.bench(seeds, True, args.warmup, args.repeats)
        dev = deviation(sh, base)
        rec = {"N": N, "dense": d, "shared": s, "deviation_vs_dense": dev,
               "speedup_e2e": d["wall_ms"]["mean"] / s["wall_ms"]["mean"],
               "speedup_dit": d["dit_ms"]["mean"] / s["dit_ms"]["mean"]}
        result["runs"].append(rec)
        save_json(result, out / "e7_result.json")
        print(f"{N:>3} {d['wall_ms']['mean']:9.0f} {s['wall_ms']['mean']:9.0f} {rec['speedup_e2e']:6.2f} "
              f"{d['dit_ms']['mean']:9.0f} {s['dit_ms']['mean']:10.0f} {rec['speedup_dit']:6.2f} "
              f"{d['peak_allocated_gb']:5.2f}/{s['peak_allocated_gb']:5.2f} | {dev['action_max_abs']:8.2e} "
              f"{dev['action_mean_abs']:8.2e} {dev['value_max_abs']:8.2e} {dev['action_diversity_ratio']:6.3f} "
              f"{dev['fut_primary_latent_rel']:8.2e} {dev['winner_same']}", flush=True)
    result["env_after"] = env_info()
    save_json(result, out / "e7_result.json")
    print("saved", out / "e7_result.json")


if __name__ == "__main__":
    main()
