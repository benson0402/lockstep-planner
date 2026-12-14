"""H0: does the Joint value discriminate between candidate actions at real rollout states?

Snapshot-replay protocol (as in P04):

  1. Run the official base policy (N=1, seed 195, same settings as the official LIBERO eval)
     and save full simulator snapshots at some decision points.
  2. At each snapshot, generate N candidates (official per-candidate seeds base+i, dense batch,
     Joint value read from the latent).
  3. For every candidate: restore the snapshot, execute its 16-step chunk, then let the base
     policy (fixed continuation seed) finish the episode. Record success and the step of success.
  4. Realized return of candidate i:  G_i = 0.99^(t_success - t'),  t' = t_snapshot + 16
     (0 on failure). This is exactly what the value head was trained to predict
     (per-step gamma 0.99, value of the state after the chunk; datasets/libero_dataset.py).

Snapshot restore is exact (verified): MuJoCo mjSTATE_INTEGRATION + gripper accumulator +
env timestep/cur_time + observable reset; two restores replay bit-identically.

Usage:
  third_party/cosmos-policy/.venv/bin/python experiments/h0_value_discrimination.py \
      --suite libero_10 --tasks 0-9 --episodes 0 --n 8 --snap-every 3
  ... --analyze-only   # recompute metrics from outputs/h0/<run>/snapshots.jsonl
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")

from common import env_info, load_libero, out_dir, save_json  # noqa: E402
from fastpath import EncodeCache, joint_values  # noqa: E402

import numpy as np  # noqa: E402

GAMMA = 0.99
NUM_STEPS_WAIT = 10


# --------------------------------------------------------------------------------------
# Simulator snapshot
# --------------------------------------------------------------------------------------
class Snapshot:
    """Exact save/restore of a LIBERO OffScreenRenderEnv."""

    def __init__(self, env):
        import mujoco

        self.mujoco = mujoco
        self.env = env
        self.spec = mujoco.mjtState.mjSTATE_INTEGRATION

    # env.reset() rebuilds the robosuite env's MjSim (hard reset), so never cache sim handles.
    @property
    def renv(self):
        return self.env.env

    @property
    def m(self):
        return self.renv.sim.model._model

    @property
    def d(self):
        return self.renv.sim.data._data

    def save(self):
        st = np.empty(self.mujoco.mj_stateSize(self.m, self.spec))
        self.mujoco.mj_getState(self.m, self.d, st, self.spec)
        robot = self.renv.robots[0]
        return {
            "state": st,
            "qpos": self.renv.sim.data.qpos.copy(),
            "gripper": copy.deepcopy(getattr(robot.gripper, "current_action", None)),
            "timestep": self.renv.timestep,
            "cur_time": self.renv.cur_time,
        }

    def load(self, snap):
        self.mujoco.mj_setState(self.m, self.d, snap["state"], self.spec)
        self.mujoco.mj_forward(self.m, self.d)
        robot = self.renv.robots[0]
        if snap["gripper"] is not None:
            robot.gripper.current_action = copy.deepcopy(snap["gripper"])
        self.renv.timestep = snap["timestep"]
        self.renv.cur_time = snap["cur_time"]
        robot.controller.update(force=True)
        for ob in self.renv._observables.values():
            ob.reset()
        self.renv._update_observables(force=True)
        assert np.array_equal(self.renv.sim.data.qpos, snap["qpos"]), "snapshot restore did not reach the live sim"
        assert not self.renv._check_success(), "restored state already satisfies the goal"
        return self.renv._get_observations(force_update=True)


# --------------------------------------------------------------------------------------
# Policy
# --------------------------------------------------------------------------------------
class Policy:
    def __init__(self, cfg, model, stats):
        self.cfg, self.model, self.stats = cfg, model, stats
        self.cache = EncodeCache(model)

    def _obs(self, raw):
        from cosmos_policy.experiments.robot.libero.run_libero_eval import prepare_observation

        return prepare_observation(raw, None, self.cfg.flip_images)

    def act(self, raw, task, seed):
        """Official N=1 query (no decode). Returns list of 16 actions."""
        from cosmos_policy.experiments.robot.cosmos_utils import get_action

        r = get_action(self.cfg, self.model, self.stats, self._obs(raw), task, seed=seed,
                       num_denoising_steps_action=self.cfg.num_denoising_steps_action,
                       generate_future_state_and_value_in_parallel=False)
        return [np.asarray(a) for a in r["actions"]], float(joint_values(r["generated_latent"])[0])

    def candidates(self, raw, task, seeds, ar=True):
        """Official serial candidates (bit-identical to the official BoN loop).

        Returns actions (N,16,7), Joint values (N,), AR values (N,) or None.
        AR = official get_future_state_prediction + get_value_prediction on the candidate's own
        action latent (same model; steps from cfg: future 1, value 1), as run_libero_eval does
        with --ar_future_prediction/--ar_value_prediction.
        """
        from cosmos_policy.experiments.robot.cosmos_utils import (
            get_action,
            get_future_state_prediction,
            get_value_prediction,
        )

        obs = self._obs(raw)
        acts, vj, var = [], [], []
        self.cache.reset()
        with self.cache.active():
            for s in seeds:
                r = get_action(self.cfg, self.model, self.stats, obs, task, seed=s,
                               num_denoising_steps_action=self.cfg.num_denoising_steps_action,
                               generate_future_state_and_value_in_parallel=False)
                acts.append(np.asarray(r["actions"]))
                vj.append(float(joint_values(r["generated_latent"])[0]))
                if ar:
                    li = r["latent_indices"]
                    fs = get_future_state_prediction(
                        self.cfg, model=self.model, data_batch=r["data_batch"],
                        generated_latent_with_action=r["generated_latent"],
                        orig_clean_latent_frames=r["orig_clean_latent_frames"],
                        future_proprio_latent_idx=li["future_proprio_latent_idx"],
                        future_wrist_image_latent_idx=li["future_wrist_image_latent_idx"],
                        future_wrist_image2_latent_idx=li["future_wrist_image2_latent_idx"],
                        future_image_latent_idx=li["future_image_latent_idx"],
                        future_image2_latent_idx=li["future_image2_latent_idx"],
                        seed=s, num_denoising_steps_future_state=self.cfg.num_denoising_steps_future_state,
                    )
                    v = get_value_prediction(
                        self.cfg, model=self.model, data_batch=r["data_batch"],
                        future_state_samples_list=fs["future_state_samples_list"],
                        seed=s, num_denoising_steps_value=self.cfg.num_denoising_steps_value,
                    )
                    var.append(float(v["value_prediction"]))
        return np.stack(acts), np.asarray(vj), (np.asarray(var) if ar else None)


def _det_seed():
    # Mirrors run_episode: with DETERMINISTIC=true the global RNGs are reset every env step.
    if os.environ.get("DETERMINISTIC", "").lower() == "true":
        from cosmos_policy.utils.utils import set_seed_everywhere

        set_seed_everywhere(0)


def rollout(env, raw, t, max_t, policy, task, seed, first_chunk=None, on_decision=None):
    """Run from (raw obs, step t) until success or max_t. Returns (success, t_done, n_decisions)."""
    queue = list(first_chunk) if first_chunk is not None else []
    decisions = 0
    while t < max_t:
        _det_seed()
        if not queue:
            if on_decision is not None:
                on_decision(decisions, t, raw)
            queue, _ = policy.act(raw, task, seed)
            decisions += 1
        a = queue.pop(0)
        raw, _r, done, _info = env.step(a.tolist())
        t += 1
        if done:
            return True, t, decisions
    return False, t, decisions


# --------------------------------------------------------------------------------------
# Experiment
# --------------------------------------------------------------------------------------
def parse_range(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def run(args, run_dir):
    from cosmos_policy.experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_env
    from cosmos_policy.experiments.robot.libero.run_libero_eval import TASK_MAX_STEPS
    from cosmos_policy.utils.utils import set_seed_everywhere
    from libero.libero import benchmark

    os.environ["DETERMINISTIC"] = "True"
    set_seed_everywhere(args.seed)
    cfg, model, stats = load_libero()
    policy = Policy(cfg, model, stats)
    suite = benchmark.get_benchmark_dict()[args.suite]()
    max_t = TASK_MAX_STEPS[args.suite] + NUM_STEPS_WAIT

    snaps_path = run_dir / "snapshots.jsonl"
    eps_path = run_dir / "episodes.jsonl"
    done_keys = set()
    if snaps_path.exists():
        for line in snaps_path.read_text().splitlines():
            r = json.loads(line)
            done_keys.add((r["task_id"], r["episode"], r["decision"]))
    done_eps = set()
    if eps_path.exists():
        for line in eps_path.read_text().splitlines():
            r = json.loads(line)
            done_eps.add((r["task_id"], r["episode"]))

    cont_seeds = [int(s) for s in args.cont_seeds.split(",")]
    for task_id in parse_range(args.tasks):
        task = suite.get_task(task_id)
        init_states = suite.get_task_init_states(task_id)
        env, task_desc = get_libero_env(task, "cosmos", resolution=cfg.env_img_res)
        snapper = Snapshot(env)
        for ep in parse_range(args.episodes):
            if (task_id, ep) in done_eps:
                continue
            t_ep = time.time()
            env.reset()
            raw = env.set_init_state(init_states[ep])
            t = 0
            for _ in range(NUM_STEPS_WAIT):
                raw, _, _, _ = env.step(get_libero_dummy_action("cosmos"))
                t += 1

            # 1) base episode, saving snapshots at selected decisions
            saved = []

            def on_decision(k, t_now, raw_now):
                if k % args.snap_every == args.snap_offset and len(saved) < args.max_snaps:
                    saved.append((k, t_now, snapper.save(), copy.deepcopy(raw_now)))

            base_success, base_t, base_dec = rollout(env, raw, t, max_t, policy, task_desc, args.seed,
                                                     on_decision=on_decision)
            ep_rec = {"task_id": task_id, "episode": ep, "task": task_desc, "success": base_success,
                      "t_done": base_t, "decisions": base_dec, "n_snapshots": len(saved)}
            print(f"[task {task_id} ep {ep}] base success={base_success} t={base_t} decisions={base_dec} "
                  f"snapshots={len(saved)}", flush=True)

            # 2-3) candidates + continuations at each snapshot
            for k, t_snap, snap, raw_snap in saved:
                if (task_id, ep, k) in done_keys:
                    continue
                t0 = time.time()
                seeds = [args.seed + i for i in range(args.n)]
                acts, vals, vals_ar = policy.candidates(raw_snap, task_desc, seeds, ar=not args.no_ar)
                outcomes = []
                for i in range(args.n):
                    per_seed = []
                    for cs in cont_seeds:
                        raw_r = snapper.load(snap)
                        succ, t_done, _ = rollout(env, raw_r, t_snap, max_t, policy, task_desc, cs,
                                                  first_chunk=list(acts[i]))
                        t_prime = t_snap + len(acts[i])
                        G = float(min(1.0, GAMMA ** (t_done - t_prime))) if succ else 0.0
                        per_seed.append({"cont_seed": cs, "success": succ, "t_done": t_done, "G": G})
                    outcomes.append(per_seed)
                rec = {
                    "task_id": task_id, "episode": ep, "decision": k, "t_snap": t_snap,
                    "seeds": seeds, "values": vals.tolist(),
                    "values_ar": None if vals_ar is None else vals_ar.tolist(),
                    "action_pairwise_mean_abs": float(np.mean([np.abs(acts[i] - acts[j]).mean()
                                                               for i in range(args.n) for j in range(i + 1, args.n)])),
                    "outcomes": outcomes, "seconds": time.time() - t0,
                }
                with open(snaps_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                G = [np.mean([o["G"] for o in oc]) for oc in outcomes]
                print(f"  snap decision={k} t={t_snap}: V={np.round(vals, 4).tolist()} "
                      f"V_ar={None if vals_ar is None else np.round(vals_ar, 4).tolist()} "
                      f"G={np.round(G, 4).tolist()} ({time.time() - t0:.0f}s)", flush=True)
            ep_rec["seconds"] = time.time() - t_ep
            with open(eps_path, "a") as f:
                f.write(json.dumps(ep_rec) + "\n")
        env.close()


# --------------------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------------------
def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def analyze(run_dir):
    snaps = [json.loads(line) for line in (run_dir / "snapshots.jsonl").read_text().splitlines()]
    eps = [json.loads(line) for line in (run_dir / "episodes.jsonl").read_text().splitlines()] \
        if (run_dir / "episodes.jsonl").exists() else []
    selectors = {"joint": "values", "ar": "values_ar"}
    rows = []
    for s in snaps:
        G = np.asarray([np.mean([o["G"] for o in oc]) for oc in s["outcomes"]])
        S = np.asarray([np.mean([o["success"] for o in oc]) for oc in s["outcomes"]])
        n = len(G)
        best = G.max()
        row = {
            "G_spread": float(G.max() - G.min()),
            "G_mean": float(G.mean()),
            "success_varies": bool(S.min() != S.max()),
            "random_top1_prob": float(np.mean(G >= best - 1e-12)),
            "regret_random": float(best - G.mean()),
            "cont_seed_disagreement": float(np.mean([np.ptp([o["G"] for o in oc]) for oc in s["outcomes"]]))
            if len(s["outcomes"][0]) > 1 else None,
        }
        for name, key in selectors.items():
            if s.get(key) is None:
                continue
            V = np.asarray(s[key])
            sel = int(np.argmax(V))
            order = np.argsort(-V)
            row.update({
                f"{name}_spearman": spearman(V, G),
                f"{name}_regret": float(best - G[sel]),
                f"{name}_gain_vs_random": float(G[sel] - G.mean()),
                f"{name}_top1_is_best": bool(G[sel] >= best - 1e-12),
                f"{name}_top2_recall": bool(any(G[j] >= best - 1e-12 for j in order[:2])),
                f"{name}_top_half_recall": bool(any(G[j] >= best - 1e-12 for j in order[: max(1, n // 2)])),
                f"{name}_V_spread": float(V.max() - V.min()),
            })
        rows.append(row)

    def mean(key, subset):
        vals = [r[key] for r in subset if r.get(key) is not None and not (isinstance(r[key], float) and np.isnan(r[key]))]
        return float(np.mean(vals)) if vals else None

    var = [r for r in rows if r["G_spread"] > 1e-6]
    allG = np.concatenate([[np.mean([o["G"] for o in oc]) for oc in s["outcomes"]] for s in snaps]) if snaps else np.array([])
    summary = {
        "episodes": len(eps),
        "base_success_rate": float(np.mean([e["success"] for e in eps])) if eps else None,
        "snapshots": len(rows),
        "snapshots_with_outcome_variation": len(var),
        "snapshots_with_success_variation": int(sum(r["success_varies"] for r in rows)),
        "outcome": {
            "mean_G_spread": mean("G_spread", var),
            "random_top1_is_best": mean("random_top1_prob", var),
            "mean_regret_random": mean("regret_random", var),
            "cont_seed_disagreement": mean("cont_seed_disagreement", rows),
        },
    }
    for name, key in selectors.items():
        if not any(s.get(key) is not None for s in snaps):
            continue
        allV = np.concatenate([np.asarray(s[key]) for s in snaps if s.get(key) is not None])
        summary[name] = {
            "mean_spearman_V_G": mean(f"{name}_spearman", var),
            "top1_is_best": mean(f"{name}_top1_is_best", var),
            "top2_recall": mean(f"{name}_top2_recall", var),
            "top_half_recall": mean(f"{name}_top_half_recall", var),
            "mean_regret": mean(f"{name}_regret", var),
            "mean_gain_vs_random": mean(f"{name}_gain_vs_random", var),
            "mean_V_spread": mean(f"{name}_V_spread", rows),
            "global_pearson_V_G": float(np.corrcoef(allV, allG)[0, 1]) if len(allV) > 2 and allG.std() > 0 else None,
        }
    save_json({"summary": summary, "per_snapshot": rows}, run_dir / "analysis.json")
    print(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--tasks", default="0-9")
    ap.add_argument("--episodes", default="0", help="initial-state indices, e.g. 0-2")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=195, help="official eval seed; candidate i uses seed+i")
    ap.add_argument("--cont-seeds", default="195", help="continuation policy seeds (R = count)")
    ap.add_argument("--snap-every", type=int, default=3)
    ap.add_argument("--snap-offset", type=int, default=1)
    ap.add_argument("--max-snaps", type=int, default=6)
    ap.add_argument("--no-ar", action="store_true", help="skip AR future/value re-evaluation")
    ap.add_argument("--run", default="pilot")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()

    run_dir = out_dir(f"h0/{args.run}")
    if not args.analyze_only:
        save_json({"args": vars(args), "env": env_info()}, run_dir / f"run_{int(time.time())}.json")
        run(args, run_dir)
    analyze(run_dir)


if __name__ == "__main__":
    main()
