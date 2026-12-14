"""Time matched-budget and MARS baselines on the AR10 confirmation observations.

    HF_HUB_OFFLINE=1 third_party/cosmos-policy/.venv-aloha/bin/python \
        experiments/ar16_aloha_baselines.py --run main

AR10's fresh CRN scores evaluate every arm. Each state gets one timed action
stage per candidate generator. Its wall time is added to each timed planner
call that uses those candidates. Completed states can be resumed.
"""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from ar5_allocation import ACT, ALL, N, boot_ci, plan_cost

ROOT = Path(__file__).resolve().parents[1]
ENGINEERING = ("official", "mars_residual", "one_step", "lockstep")
MATCHED = ("independent_2x1", "crn_2x1", "crn_3x1", "crn_halving")
HALVING = ((1, 4), (2, 2), (4, 1))
ONE_STEP_GRID = len({j for j, _ in ALL}) + len(ALL)
FWD = {
    "official": N * (ACT + plan_cost(ALL)),
    "mars_residual": N * (ACT + ONE_STEP_GRID),
    "one_step": N * (ACT + ONE_STEP_GRID),
    "lockstep": N * (ACT + 6),
    **dict.fromkeys(MATCHED, N * (ACT + 6)),
}


def separated_seeds(obs_id, repeat):
    """Create disjoint future and value seeds outside the archived seed range."""
    draws = sum(draws for draws, _ in HALVING)
    length = draws * 2 * N
    start = (1 << 31) + (int(obs_id) * 2 + repeat) * length
    return np.arange(start, start + length).reshape(draws, 2, N)


def score_future(planner, ctx, candidates, seed_pair, steps, shared):
    future, value = seed_pair
    future_seeds = [int(future[0 if shared else q]) for q in candidates]
    value_seeds = [int(value[0 if shared else q]) for q in candidates]
    latent = planner.futures(ctx, candidates, future_seeds, steps)
    return planner.values(ctx, latent, value_seeds, 1, max_batch=N)


def matched_selection(planner, ctx, variant, seeds):
    shared = variant != "independent_2x1"
    candidates = list(range(N))
    if variant != "crn_halving":
        steps = (1, 1, 1) if variant == "crn_3x1" else (1, 3)
        scores = [score_future(planner, ctx, candidates, seed, step, shared)
                  for seed, step in zip(seeds, steps)]
        return int(np.argmax(np.mean(scores, axis=0)))

    start = 0
    for draws, keep in HALVING:
        scores = [score_future(planner, ctx, candidates, seed, 1, shared)
                  for seed in seeds[start:start + draws]]
        ranking = np.argsort(-np.mean(scores, axis=0), kind="stable")
        candidates = [candidates[i] for i in ranking[:keep]]
        start += draws
    return candidates[0]


def summary(output):
    rows = [row for file in sorted(output.glob("obs_*.json")) for row in json.loads(file.read_text())]
    if not rows:
        raise ValueError(f"No completed states in {output}")

    results = {"n_states": len({r["id"] for r in rows}), "variants": {}, "paired": {}}
    scores_by_arm = {}
    for variant in dict.fromkeys(r["variant"] for r in rows):
        trials = [r for r in rows if r["variant"] == variant]
        states = {r["id"]: [] for r in trials}
        for r in trials:
            states[r["id"]].append(r["captured"])
        state_scores = {k: float(np.mean(v)) for k, v in states.items()}
        scores_by_arm[variant] = state_scores
        cap = list(state_scores.values())
        wall = np.array([r["total_s"] for r in trials])
        results["variants"][variant] = dict(
            n=len(trials), full_block_forwards=FWD[variant],
            captured=float(np.mean(cap)), captured_ci95=boot_ci(cap),
            raw_gain=float(np.mean([r["gain"] for r in trials])),
            mean_s=float(wall.mean()), p50_s=float(np.percentile(wall, 50)), p95_s=float(np.percentile(wall, 95)),
            peak_gib=max(r["peak_gib"] for r in trials),
        )

    for alt, base in (("mars_residual", "one_step"), ("lockstep", "official"),
                      ("crn_2x1", "independent_2x1"), ("crn_3x1", "crn_2x1"), ("crn_halving", "crn_3x1")):
        if alt in scores_by_arm and base in scores_by_arm:
            a, b = scores_by_arm[alt], scores_by_arm[base]
            differences = np.array([a[k] - b[k] for k in a if k in b])
            results["paired"][f"{alt}-{base}"] = dict(
                mean=float(differences.mean()), ci95=boot_ci(differences))
    (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2), flush=True)


def benchmark(args, output):
    import common  # Sets CUDA_HOME and enters the upstream directory before model imports.
    import torch

    from ar0_aloha_planning import PLANNING_CFG, sample_observations
    from ar2_aloha_lossless import FastAR
    from ar5_aloha_pool import Planner, fix_cudnn, run_set
    from ar6_existing_methods import residual_reuse
    from ar10_aloha_scale import action_condshare, members, sync
    from cosmos_policy.experiments.robot.aloha import deploy
    from cosmos_policy.experiments.robot.cosmos_utils import aggregate_value_predictions

    variants = {"all": ENGINEERING + MATCHED, "engineering": ENGINEERING, "matched": MATCHED}[args.suite]
    source = ROOT / "outputs" / "ar5" / args.reference_run
    reference_set = json.loads((source / "config.json").read_text())["args"]["eval_set"]
    if not reference_set.startswith("crn") or int(reference_set.removeprefix("crn")) < args.repeats:
        raise ValueError("AR16 requires an AR10 CRN reference seed set held out from the benchmark decisions")
    observations = sample_observations(args.start + args.n_states, 0)[args.start:]
    pending = [o for o in observations if not (output / f"obs_{o['id']}.json").exists()]
    if not pending:
        return
    for obs in pending:
        for prefix in ("obs", "pipe"):
            path = source / f"{prefix}_{obs['id']}.npz"
            if not path.is_file():
                raise FileNotFoundError(f"AR10 reference required: {path}")

    planner = Planner(FastAR(deploy.PolicyServer(deploy.DeployConfig(**PLANNING_CFG))))
    common.save_json(common.env_info() | {"cudnn_after_load": fix_cudnn(True)}, output / "env.json")

    def observe(obs):
        contexts, timing = {}, {}
        generators = {"serial": planner.action_stage}
        if "lockstep" in variants:
            generators["shared"] = lambda payload: action_condshare(planner, payload)
        for name, generate in generators.items():
            payload = {k: v.copy() if hasattr(v, "copy") else v for k, v in obs["payload"].items()}
            torch.cuda.reset_peak_memory_stats()
            begin = sync()
            contexts[name] = generate(payload)
            timing[name] = (sync() - begin, torch.cuda.max_memory_allocated() / 2**30)
        return contexts, timing

    def select(variant, ctx, repeat, seeds):
        if variant == "lockstep":
            value = members(planner, ctx, f"crn{repeat}", J=(0, 1), I=(0,), share=True)
            return int(value.mean((1, 2)).argmax())
        if variant in MATCHED:
            return matched_selection(planner, ctx, variant, seeds)
        set_name = f"{'s1off' if variant == 'one_step' else 'off'}{repeat}"
        modifier = residual_reuse(planner.fast.plan) if variant == "mars_residual" else nullcontext()
        with modifier:
            values, _ = run_set(planner, ctx, set_name)
        scores = torch.from_numpy(values.reshape(N, -1).T.copy()).float()
        return int(aggregate_value_predictions(list(scores), PLANNING_CFG["value_ensemble_aggregation_scheme"]).argmax())

    def run_state(obs, warmup=False):
        contexts, timing = observe(obs)
        with np.load(source / f"obs_{obs['id']}.npz") as pool, np.load(source / f"pipe_{obs['id']}.npz") as pipe:
            reference = pipe["eval_members"].mean((1, 2))
            archived = dict(serial=pool["actions"], shared=pipe["actions_A"])
        reference_mean = reference[:N].mean()
        headroom = reference[:N].max() - reference_mean
        if headroom <= 0:
            raise ValueError(f"Zero reference headroom for state {obs['id']}")
        for name, ctx in contexts.items():
            if not np.array_equal(ctx["actions"], archived[name]):
                raise RuntimeError(f"{obs['id']} {name} candidates differ from the AR10 reference")
        records = []
        for repeat in range(1 if warmup else args.repeats):
            seeds = separated_seeds(obs["id"], repeat)
            # Rotate the measurement order across states and seed sets.
            offset = (int(obs["id"]) + repeat) % len(variants)
            for variant in variants[offset:] + variants[:offset]:
                pool_id = "shared" if variant == "lockstep" else "serial"
                torch.cuda.reset_peak_memory_stats()
                begin = sync()
                winner = select(variant, contexts[pool_id], repeat, seeds)
                plan_time = sync() - begin
                action_time, action_peak = timing[pool_id]
                start = N if pool_id == "shared" else 0
                gain = float(reference[start + winner] - reference_mean)
                records.append(dict(id=obs["id"], task=obs["task"], repeat=repeat, variant=variant,
                                    winner=winner, gain=gain, captured=float(gain / headroom), plan_s=plan_time,
                                    action_s=action_time, total_s=action_time + plan_time,
                                    peak_gib=max(action_peak, torch.cuda.max_memory_allocated() / 2**30)))
                print(f"{'warm-up' if warmup else obs['id']} seed {repeat} {variant}: "
                      f"{action_time + plan_time:.2f} s, selected {winner}", flush=True)
        return records

    with torch.inference_mode():
        run_state(pending[0], warmup=True)
        for obs in pending:
            records = run_state(obs)
            path = output / f"obs_{obs['id']}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(records, indent=2) + "\n")
            tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="main")
    parser.add_argument("--reference-run", default="scale")
    parser.add_argument("--start", type=int, default=40)
    parser.add_argument("--n-states", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=2, choices=(1, 2))
    parser.add_argument("--suite", choices=("all", "engineering", "matched"), default="all")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    output = ROOT / "outputs" / "ar16" / args.run
    if args.summarize:
        summary(output)
        return
    if args.start < 0 or args.n_states < 1:
        parser.error("start must be nonnegative and n-states must be positive")
    output.mkdir(parents=True, exist_ok=True)
    config_file = output / "config.json"
    config = {k: v for k, v in vars(args).items() if k != "summarize"}
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        parser.error("use the original arguments to resume, or choose a new run name")
    config_file.write_text(json.dumps(config, indent=2) + "\n")
    benchmark(args, output)
    summary(output)


if __name__ == "__main__":
    main()
