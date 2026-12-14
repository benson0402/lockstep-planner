"""E6: substitution sensitivity of conditioning-frame features.

N candidates run as one batch (official per-candidate noise). From block k0 on, the
conditioning-frame tokens at the INPUT of every block are overwritten:

  mode=ref     followers (rows 1..N-1) take candidate 0's conditioning tokens. Equivalent to
               followers skipping their conditioning tokens and attending to the reference's
               conditioning K/V -- the error E7's real skip would introduce.
  mode=freeze  every row, at every step > 0, takes candidate 0's step-0 conditioning tokens:
               conditioning tokens computed once per decision.

Substitution can be limited to a subset of denoising steps. Each setting is compared with the
same batch without substitution; the "floor" is batching's own numeric error (batched vs
official serial), measured here too.

This is a Python-level quality test: the dense kernels still run, so no speed is claimed (E7).

Usage:
  third_party/cosmos-policy/.venv/bin/python experiments/e6_substitution.py [--n 8] [--seed-sets 1,101,201]
"""

from __future__ import annotations

import argparse
import itertools

from common import env_info, load_libero, load_sample_observation, out_dir, save_json
from fastpath import joint_values, per_candidate_noise

import numpy as np
import torch

FUTURE_FRAMES = {"fut_wrist": 6, "fut_primary": 7}  # LIBERO latent indices


class Substituter:
    def __init__(self, net, n_cond, k0, steps, mode):
        self.net, self.c, self.k0, self.steps, self.mode = net, n_cond, k0, set(steps), mode
        self.step = -1
        self.saved = {}
        self.handles = []

    def install(self):
        orig = self.net.forward

        def fwd(*a, **k):
            self.step += 1
            return orig(*a, **k)

        self.net.forward = fwd
        for k, blk in enumerate(self.net.blocks):
            if k >= self.k0:
                self.handles.append(blk.register_forward_pre_hook(self._make(k)))

    def remove(self):
        for h in self.handles:
            h.remove()
        del self.net.forward

    def _make(self, k):
        c = self.c

        def pre(module, args):
            x = args[0]
            if self.mode == "freeze":
                if self.step == 0:
                    self.saved[k] = x[:1, :c].clone()
                    return None
                if self.step not in self.steps:
                    return None
                x = x.clone()
                x[:, :c] = self.saved[k]
            else:
                if self.step not in self.steps:
                    return None
                x = x.clone()
                x[1:, :c] = x[:1, :c]
            return (x,) + tuple(args[1:])

        return pre


def run_batch(cfg, model, stats, obs, task, seeds, sub=None):
    from cosmos_policy.experiments.robot.cosmos_utils import get_action

    n = len(seeds)
    if sub:
        sub.install()
    try:
        obs_b = dict(obs, proprio=np.tile(np.asarray(obs["proprio"]), (n, 1)))
        with per_candidate_noise(model, seeds):
            r = get_action(cfg, model, stats, obs_b, task, seed=seeds[0],
                           num_denoising_steps_action=cfg.num_denoising_steps_action,
                           generate_future_state_and_value_in_parallel=False, batch_size=n)
    finally:
        if sub:
            sub.remove()
    lat = r["generated_latent"].float()
    return {
        "actions": np.asarray(r["actions"]).reshape(n, -1, 7),
        "values": joint_values(r["generated_latent"]).float().cpu().numpy(),
        "future": {k: lat[:, :, i].cpu().numpy() for k, i in FUTURE_FRAMES.items()},
    }


def run_serial(cfg, model, stats, obs, task, seeds):
    from cosmos_policy.experiments.robot.cosmos_utils import get_action

    acts, vals, fut = [], [], {k: [] for k in FUTURE_FRAMES}
    for s in seeds:
        r = get_action(cfg, model, stats, obs, task, seed=s, num_denoising_steps_action=cfg.num_denoising_steps_action,
                       generate_future_state_and_value_in_parallel=False)
        acts.append(np.asarray(r["actions"]))
        vals.append(float(joint_values(r["generated_latent"])[0]))
        lat = r["generated_latent"].float()
        for k, i in FUTURE_FRAMES.items():
            fut[k].append(lat[0, :, i].cpu().numpy())
    return {"actions": np.stack(acts), "values": np.asarray(vals), "future": {k: np.stack(v) for k, v in fut.items()}}


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def pairwise_action_dist(a):
    return float(np.mean([np.abs(a[i] - a[j]).mean() for i, j in itertools.combinations(range(len(a)), 2)]))


def compare(out, base, rows):
    """Metrics over `rows` (followers for mode=ref, all rows for freeze)."""
    da = np.abs(out["actions"][rows] - base["actions"][rows])
    m = {
        "action_max_abs": float(da.max()),
        "action_mean_abs": float(da.mean()),
        "value_max_abs": float(np.abs(out["values"][rows] - base["values"][rows]).max()),
        "value_spearman": spearman(out["values"], base["values"]),
        "top1_same": bool(np.argmax(out["values"]) == np.argmax(base["values"])),
        "action_diversity_ratio": pairwise_action_dist(out["actions"]) / pairwise_action_dist(base["actions"]),
    }
    for k in FUTURE_FRAMES:
        d = out["future"][k][rows] - base["future"][k][rows]
        m[f"{k}_latent_rel"] = float(np.linalg.norm(d.reshape(len(rows), -1), axis=1).mean()
                                     / np.linalg.norm(base["future"][k][rows].reshape(len(rows), -1), axis=1).mean())
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed-sets", default="1,101,201")
    ap.add_argument("--k0s", default="1,2,4,8,14,21")
    args = ap.parse_args()

    out = out_dir("e6")
    cfg, model, stats = load_libero()
    obs, task = load_sample_observation()
    n_cond = model.config.min_num_conditional_frames
    S = cfg.num_denoising_steps_action
    step_sets = {"all": list(range(S)), "last3": list(range(S - 3, S)), "last1": [S - 1]}
    k0s = [int(k) for k in args.k0s.split(",")]

    settings = [("ref", k0, sname) for k0 in k0s for sname in step_sets]
    settings += [("freeze", k0, "all") for k0 in k0s]

    records = {}
    floors = []
    for b in [int(x) for x in args.seed_sets.split(",")]:
        seeds = list(range(b, b + args.n))
        base = run_batch(cfg, model, stats, obs, task, seeds)
        serial = run_serial(cfg, model, stats, obs, task, seeds)
        floors.append(compare(base, serial, list(range(args.n))))
        for mode, k0, sname in settings:
            sub = Substituter(model.net, n_cond, k0, step_sets[sname], mode)
            o = run_batch(cfg, model, stats, obs, task, seeds, sub)
            rows = list(range(1, args.n)) if mode == "ref" else list(range(args.n))
            records.setdefault((mode, k0, sname), []).append(compare(o, base, rows))
        print(f"seed set {b} done", flush=True)

    def agg(lst):
        keys = lst[0].keys()
        return {k: float(np.mean([x[k] for x in lst])) for k in keys}

    result = {
        "args": vars(args),
        "floor_batched_vs_serial": agg(floors),
        "floor_per_set": floors,
        "settings": [{"mode": m, "k0": k0, "steps": s, **agg(v), "per_set": v} for (m, k0, s), v in records.items()],
        "env": env_info(),
    }
    save_json(result, out / "e6_result.json")

    hdr = f"{'mode':7s} {'k0':>3s} {'steps':6s} {'dA_max':>8s} {'dA_mean':>8s} {'dV_max':>8s} {'rho_V':>6s} {'top1':>5s} {'div':>6s} {'fut_pri':>8s} {'fut_wri':>8s}"
    print(hdr)

    def line(name, k0, s, m):
        print(f"{name:7s} {k0:>3} {s:6s} {m['action_max_abs']:8.2e} {m['action_mean_abs']:8.2e} {m['value_max_abs']:8.2e} "
              f"{m['value_spearman']:6.2f} {m['top1_same']:5.2f} {m['action_diversity_ratio']:6.3f} "
              f"{m['fut_primary_latent_rel']:8.2e} {m['fut_wrist_latent_rel']:8.2e}")

    line("floor", "-", "-", result["floor_batched_vs_serial"])
    for s in result["settings"]:
        line(s["mode"], s["k0"], s["steps"], s)
    print("saved", out / "e6_result.json")


if __name__ == "__main__":
    main()
