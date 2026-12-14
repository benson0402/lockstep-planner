"""H0 on RoboCasa: does the Joint (and AR) value discriminate between candidates at real states?

Same snapshot-replay protocol and metrics as h0_value_discrimination.py (LIBERO); differences
follow the official RoboCasa eval (run_robocasa_eval.py):

  - env built per episode with robosuite.make(...), seed = 195 * episode * 256, scene from
    episode // 10; task language read after reset; 10 zero-action steps; no per-step reseed
  - chunk_size 32, only the first 16 actions are executed; 7-dim policy actions are padded with
    [0, 0, 0, 0, -1] for the mobile base; success = env._check_success()
  - value target is the state after the full chunk (dataset future_frame_idx = t + chunk_size),
    so G_i = 0.99^(t_success - (t_snapshot + 32)), capped at 1; 0 on failure

robosuite 1.5 keeps controller goals/origins outside MuJoCo state (arm OSC goal_pos/goal_ori,
base/torso goals); the snapshot saves every plain field of every part controller. Two restores
replay bit-identically (qpos and all three camera images; verified on PnPCounterToCab).

The file name contains "robocasa" on purpose: cosmos_policy/constants.py picks the RoboCasa
constants (32-action chunk) by searching sys.argv for that word.

Usage:
  .venv-robocasa python experiments/h0_robocasa.py --tasks PnPCounterToCab,OpenDrawer --episodes 0,10
  ... --analyze-only
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")

from common import env_info, out_dir, save_json  # noqa: E402
from fastpath import EncodeCache, joint_values  # noqa: E402
from h0_value_discrimination import analyze  # noqa: E402  (same metrics as LIBERO)

import numpy as np  # noqa: E402

GAMMA = 0.99
NUM_STEPS_WAIT = 10
BASE_PAD = np.array([0.0, 0.0, 0.0, 0.0, -1.0])


def robocasa_cfg(**overrides):
    """Official RoboCasa eval flags from ROBOCASA.md."""
    from cosmos_policy.experiments.robot.robocasa.run_robocasa_eval import PolicyEvalConfig

    kw = dict(
        config="cosmos_predict2_2b_480p_robocasa_50_demos_per_task__inference",
        ckpt_path="nvidia/Cosmos-Policy-RoboCasa-Predict2-2B",
        config_file="cosmos_policy/config/config.py",
        use_wrist_image=True,
        num_wrist_images=1,
        use_proprio=True,
        normalize_proprio=True,
        unnormalize_actions=True,
        dataset_stats_path="nvidia/Cosmos-Policy-RoboCasa-Predict2-2B/robocasa_dataset_statistics.json",
        t5_text_embeddings_path="nvidia/Cosmos-Policy-RoboCasa-Predict2-2B/robocasa_t5_embeddings.pkl",
        trained_with_image_aug=True,
        chunk_size=32,
        num_open_loop_steps=16,
        seed=195,
        randomize_seed=False,
        deterministic=True,
        use_variance_scale=False,
        use_jpeg_compression=True,
        flip_images=True,
        num_denoising_steps_action=5,
        num_denoising_steps_future_state=1,
        num_denoising_steps_value=1,
    )
    kw.update(overrides)
    return PolicyEvalConfig(**kw)


# --------------------------------------------------------------------------------------
class Snapshot:
    """Exact save/restore of a robosuite 1.5 RoboCasa env (never caches sim handles)."""

    def __init__(self, env):
        import mujoco

        self.mujoco, self.env = mujoco, env
        self.spec = mujoco.mjtState.mjSTATE_INTEGRATION

    @property
    def robot(self):
        return self.env.robots[0]

    def _grippers(self):
        g = self.robot.gripper
        return g if isinstance(g, dict) else {"main": g}

    def _controllers(self):
        cs = list(getattr(self.robot, "part_controllers", {}).values())
        cc = getattr(self.robot, "composite_controller", None)
        return cs + ([cc] if cc is not None else [])

    @staticmethod
    def _plain(v):
        if isinstance(v, np.ndarray):
            return v.dtype != object
        if isinstance(v, (int, float, bool, type(None))):
            return True
        if isinstance(v, (list, tuple)):
            return all(isinstance(x, (int, float, bool, np.ndarray)) for x in v)
        return False

    def save(self):
        m, d = self.env.sim.model._model, self.env.sim.data._data
        st = np.empty(self.mujoco.mj_stateSize(m, self.spec))
        self.mujoco.mj_getState(m, d, st, self.spec)
        return {
            "state": st,
            "qpos": self.env.sim.data.qpos.copy(),
            "grippers": {k: copy.deepcopy(getattr(g, "current_action", None)) for k, g in self._grippers().items()},
            "controllers": [{k: copy.deepcopy(v) for k, v in vars(c).items() if self._plain(v)} for c in self._controllers()],
            "timestep": self.env.timestep,
            "cur_time": self.env.cur_time,
        }

    def load(self, snap):
        m, d = self.env.sim.model._model, self.env.sim.data._data
        self.mujoco.mj_setState(m, d, snap["state"], self.spec)
        self.mujoco.mj_forward(m, d)
        for k, g in self._grippers().items():
            if snap["grippers"][k] is not None:
                g.current_action = copy.deepcopy(snap["grippers"][k])
        for c, saved in zip(self._controllers(), snap["controllers"]):
            for k, v in saved.items():
                setattr(c, k, copy.deepcopy(v))
        self.env.timestep, self.env.cur_time = snap["timestep"], snap["cur_time"]
        for ob in self.env._observables.values():
            ob.reset()
        self.env._update_observables(force=True)
        assert np.array_equal(self.env.sim.data.qpos, snap["qpos"]), "snapshot restore did not reach the live sim"
        assert not self.env._check_success(), "restored state already satisfies the goal"
        return self.env._get_observations(force_update=True)


# --------------------------------------------------------------------------------------
class Policy:
    def __init__(self, cfg, model, stats):
        self.cfg, self.model, self.stats = cfg, model, stats
        self.cache = EncodeCache(model)

    def _obs(self, raw):
        from cosmos_policy.experiments.robot.robocasa.run_robocasa_eval import prepare_observation

        return prepare_observation(raw, self.cfg.flip_images)

    def _query(self, obs, task, seed):
        from cosmos_policy.experiments.robot.cosmos_utils import get_action

        return get_action(self.cfg, self.model, self.stats, obs, task, seed=seed,
                          num_denoising_steps_action=self.cfg.num_denoising_steps_action,
                          generate_future_state_and_value_in_parallel=False)

    def act(self, raw, task, seed):
        r = self._query(self._obs(raw), task, seed)
        return [np.asarray(a) for a in r["actions"]][: self.cfg.num_open_loop_steps]

    def candidates(self, raw, task, seeds, ar=True):
        from cosmos_policy.experiments.robot.cosmos_utils import get_future_state_prediction, get_value_prediction

        obs = self._obs(raw)
        acts, vj, var = [], [], []
        self.cache.reset()
        with self.cache.active():
            for s in seeds:
                r = self._query(obs, task, s)
                acts.append(np.asarray(r["actions"])[: self.cfg.num_open_loop_steps])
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


def step_env(env, a):
    a = np.asarray(a)
    if a.shape[-1] == 7 and env.action_dim == 12:
        a = np.concatenate([a, BASE_PAD])
    return env.step(a)


def rollout(env, raw, t, max_t, policy, task, seed, first_chunk=None, on_decision=None):
    """Official RoboCasa loop from (raw, t). Returns (success, t_done, decisions)."""
    queue = list(first_chunk) if first_chunk is not None else []
    decisions = 0
    while t < max_t:
        if not queue:
            if on_decision is not None:
                on_decision(decisions, t, raw)
            queue = policy.act(raw, task, seed)
            decisions += 1
        raw, _r, _done, _info = step_env(env, queue.pop(0))
        t += 1
        if env._check_success():
            return True, t, decisions
    return False, t, decisions


# --------------------------------------------------------------------------------------
def run(args, run_dir):
    import robocasa  # noqa: F401  (registers the kitchen envs)
    from cosmos_policy.experiments.robot.cosmos_utils import get_model, init_t5_text_embeddings_cache, load_dataset_stats
    from cosmos_policy.experiments.robot.robocasa.run_robocasa_eval import TASK_MAX_STEPS, create_robocasa_env
    from cosmos_policy.utils.utils import set_seed_everywhere

    cfg = robocasa_cfg(seed=args.seed)
    os.environ["DETERMINISTIC"] = "True"
    set_seed_everywhere(cfg.seed)
    stats = load_dataset_stats(cfg.dataset_stats_path)
    init_t5_text_embeddings_cache(cfg.t5_text_embeddings_path)
    model, _ = get_model(cfg)
    policy = Policy(cfg, model, stats)

    snaps_path, eps_path = run_dir / "snapshots.jsonl", run_dir / "episodes.jsonl"
    done_snaps, done_eps = set(), set()
    if snaps_path.exists():
        for line in snaps_path.read_text().splitlines():
            r = json.loads(line)
            done_snaps.add((r["task"], r["episode"], r["decision"]))
    if eps_path.exists():
        for line in eps_path.read_text().splitlines():
            r = json.loads(line)
            done_eps.add((r["task"], r["episode"]))
    cont_seeds = [int(s) for s in args.cont_seeds.split(",")]

    for task_name in args.tasks.split(","):
        max_t = TASK_MAX_STEPS.get(task_name, 500)
        for ep in [int(e) for e in args.episodes.split(",")]:
            if (task_name, ep) in done_eps:
                continue
            t_ep = time.time()
            cfg.task_name = task_name
            env, _ = create_robocasa_env(cfg, seed=cfg.seed * ep * 256, episode_idx=ep)
            raw = env.reset()
            lang = env.get_ep_meta()["lang"]
            for _ in range(NUM_STEPS_WAIT):
                raw, _, _, _ = env.step(np.zeros(env.action_spec[0].shape))
            snapper = Snapshot(env)

            saved = []

            def on_decision(k, t_now, raw_now):
                if k % args.snap_every == args.snap_offset and len(saved) < args.max_snaps:
                    saved.append((k, t_now, snapper.save(), copy.deepcopy(raw_now)))

            base_success, base_t, base_dec = rollout(env, raw, 0, max_t, policy, lang, cfg.seed, on_decision=on_decision)
            ep_rec = {"task": task_name, "task_id": task_name, "episode": ep, "lang": lang, "success": base_success,
                      "t_done": base_t, "decisions": base_dec, "n_snapshots": len(saved)}
            print(f"[{task_name} ep {ep}] '{lang}' base success={base_success} t={base_t} "
                  f"decisions={base_dec} snapshots={len(saved)}", flush=True)

            for k, t_snap, snap, raw_snap in saved:
                if (task_name, ep, k) in done_snaps:
                    continue
                t0 = time.time()
                seeds = [cfg.seed + i for i in range(args.n)]
                acts, vals, vals_ar = policy.candidates(raw_snap, lang, seeds, ar=not args.no_ar)
                outcomes = []
                for i in range(args.n):
                    per_seed = []
                    for cs in cont_seeds:
                        raw_r = snapper.load(snap)
                        succ, t_done, _ = rollout(env, raw_r, t_snap, max_t, policy, lang, cs, first_chunk=list(acts[i]))
                        t_prime = t_snap + cfg.chunk_size
                        G = float(min(1.0, GAMMA ** (t_done - t_prime))) if succ else 0.0
                        per_seed.append({"cont_seed": cs, "success": succ, "t_done": t_done, "G": G})
                    outcomes.append(per_seed)
                rec = {
                    "task": task_name, "task_id": task_name, "episode": ep, "decision": k, "t_snap": t_snap,
                    "seeds": seeds, "values": vals.tolist(),
                    "values_ar": None if vals_ar is None else vals_ar.tolist(),
                    "action_pairwise_mean_abs": float(np.mean([np.abs(acts[i] - acts[j]).mean()
                                                               for i in range(args.n) for j in range(i + 1, args.n)])),
                    "outcomes": outcomes, "seconds": time.time() - t0,
                }
                with open(snaps_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                S = [np.mean([o["success"] for o in oc]) for oc in outcomes]
                G = [np.mean([o["G"] for o in oc]) for oc in outcomes]
                print(f"  snap decision={k} t={t_snap}: V={np.round(vals, 4).tolist()} "
                      f"V_ar={None if vals_ar is None else np.round(vals_ar, 4).tolist()} "
                      f"succ={np.round(S, 2).tolist()} G={np.round(G, 4).tolist()} ({time.time() - t0:.0f}s)", flush=True)
            ep_rec["seconds"] = time.time() - t_ep
            with open(eps_path, "a") as f:
                f.write(json.dumps(ep_rec) + "\n")
            env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="PnPCounterToCab")
    ap.add_argument("--episodes", default="0", help="episode indices (scene = episode // 10 % 5)")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=195)
    ap.add_argument("--cont-seeds", default="195,196")
    ap.add_argument("--snap-every", type=int, default=3)
    ap.add_argument("--snap-offset", type=int, default=1)
    ap.add_argument("--max-snaps", type=int, default=6)
    ap.add_argument("--no-ar", action="store_true")
    ap.add_argument("--run", default="robocasa_pilot")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()

    run_dir = out_dir(f"h0/{args.run}")
    if not args.analyze_only:
        save_json({"args": vars(args), "env": env_info()}, run_dir / f"run_{int(time.time())}.json")
        run(args, run_dir)
    if (run_dir / "snapshots.jsonl").exists():
        analyze(run_dir)
    else:  # screening run (--max-snaps 0): base-policy success only
        eps = [json.loads(l) for l in (run_dir / "episodes.jsonl").read_text().splitlines()]
        print(f"base success {sum(e['success'] for e in eps)}/{len(eps)}")


if __name__ == "__main__":
    main()
