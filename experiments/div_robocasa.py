"""DIV: does increasing candidate diversity widen the selection headroom (oracle − random) on RoboCasa?

Background: on H0's 42 snapshots no selector beat random, and the 8 candidates at the same state are
nearly identical (predicted eef positions differ by only 3.4 mm; on AR futures the difference between
candidates equals the seed noise). This experiment tests whether diversity knobs make candidates
genuinely different without hurting base quality.

Inference mode: **parallel decoding** (RoboCasa checkpoint, action 5 steps unless a knob changes it).

Knobs (candidate i always uses seed 195+i):
  base     official settings (control)
  vs       official use_variance_scale: per candidate, sigma_max ×U(1,3), sigma_min ×U(0.1,1)
  noise3   fixed sigma_max ×3 (both the initial noise and the sampling start point)
  tta      different conditioning per candidate: a random 90%-area crop of the current images (the training
           augmentation) replaces the official fixed center crop; crop position derived from the candidate seed
  tta_jit  tta plus mild color jitter (brightness/contrast/saturation 0.1)
  steps1   action with a single denoising step
  a+b      combination of knobs (e.g. vs+tta_jit)
  Sampler-level (see _install_sampler_wrapper): vsw (reproduces vs), smaxr, sminr, smin<f>, churn<c>,
  pg<g> (particle guidance, batched), batch (batched generation with nothing else changed)
  tree<sb>k<K>m<M>: shared prefix + late branching (see Gen._tree); DiT forwards drop from 5N to K+M·N

Stages:
  diversity  no rollouts. Rebuild the observation from C0 and measure action diversity (pairwise mean |Δa|
             over the first 16 executed steps), the spread of predicted future eef positions, and the PD value spread.
  outcomes   snapshot replay (same protocol as H0): rebuild the env, run the base policy to the snapshot,
             execute each candidate's first 16 actions, then continue with the base policy;
             2 continuation seeds per candidate. Outputs success / G to compare oracle − random and mean success.

Output in outputs/div/<run>/
Usage (the filename contains robocasa, so the official constants.py picks the 32-step chunk):
    RC=third_party/cosmos-policy/.venv-robocasa/bin/python
    HF_HUB_OFFLINE=1 $RC experiments/div_robocasa.py --stage diversity --run mixed11
    HF_HUB_OFFLINE=1 $RC experiments/div_robocasa.py --stage outcomes --knobs base,vs --run mixed11
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")

from common import OUTPUTS, env_info, out_dir, save_json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

KNOBS = ["base", "vs", "noise3", "tta", "tta_jit", "steps1"]
GAMMA = 0.99


@contextlib.contextmanager
def knob_ctx(knob, cfg, model, seed_box):
    """Install a knob for the duration of the block. seed_box[0] is the current candidate's seed (used by tta)."""
    from cosmos_policy.experiments.robot import cosmos_utils as CU

    parts = knob.split("+")
    saved = {}
    try:
        if "vs" in parts:
            saved["vs"] = cfg.use_variance_scale
            cfg.use_variance_scale = True
        if "noise3" in parts:
            saved["smax"] = model.sde.sigma_max
            model.sde.sigma_max = model.sde.sigma_max * 3.0
        if "tta" in parts or "tta_jit" in parts:
            import torchvision.transforms.functional as TF

            orig = CU.apply_image_transforms
            saved["tta"] = orig

            def rand_tf(images):
                rng = np.random.default_rng(10_000 + seed_box[0])
                _, H, W, _ = images.shape
                c = int(H * 0.9 ** 0.5)
                x = torch.from_numpy(images).permute(0, 3, 1, 2)
                out = []
                for img in x:  # each view gets its own random crop (as in training)
                    top, left = int(rng.integers(0, H - c + 1)), int(rng.integers(0, W - c + 1))
                    im = TF.resize(TF.crop(img, top, left, c, c), [H, W], antialias=True)
                    if "tta_jit" in parts:
                        im = TF.adjust_brightness(im, float(rng.uniform(0.9, 1.1)))
                        im = TF.adjust_contrast(im, float(rng.uniform(0.9, 1.1)))
                        im = TF.adjust_saturation(im, float(rng.uniform(0.9, 1.1)))
                    out.append(im)
                return torch.stack(out).permute(0, 2, 3, 1).numpy().astype(np.uint8)

            CU.apply_image_transforms = rand_tf
        samp = _sampler_knobs(parts)
        if samp:
            saved["sampler"] = True
            _install_sampler_wrapper(model, samp, seed_box)
        yield
    finally:
        if "sampler" in saved:
            del model.sampler.forward
        if "vs" in saved:
            cfg.use_variance_scale = saved["vs"]
        if "smax" in saved:
            model.sde.sigma_max = saved["smax"]
        if "tta" in saved:
            CU.apply_image_transforms = saved["tta"]


def _sampler_knobs(parts):
    """Parse the sampler-level knobs: vsw / smaxr / sminr / smin<f> / churn<c> / pg<g>."""
    k = {}
    for p in parts:
        if p in ("vsw", "smaxr", "sminr"):
            k[p] = True
        elif p.startswith("smin") and p != "sminr":
            k["smin_fixed"] = float(p[4:])
        elif p.startswith("churn"):
            k["churn"] = float(p[5:])
        elif p.startswith("pg"):
            k["pg"] = float(p[2:])
    return k


ACTION_LATENT_IDX = 5  # RoboCasa: 0 blank, 1 proprio, 2–4 current images, 5 action, 6 future proprio, 7–9 future images, 10 value


def _install_sampler_wrapper(model, k, seed_box):
    """Wrap model.sampler.forward and change only the sampler's sigma range, churn, or x0 prediction (all knobs are training-free).

    vsw    reproduces the official use_variance_scale (same random factors; should be bit-identical to the official vs, as a check)
    smaxr  random sigma_max factor U(1,3) only (initial noise and starting point)
    sminr  random sigma_min factor U(0.1,1) only (the sigma of the final clean step)
    smin<f> every candidate's sigma_min multiplied by a fixed f (all candidates share one schedule, so it can be batched)
    churn<c> official S_churn (inject noise during sampling, eta = min(c/(k+1), sqrt(1.2)-1))
    pg<g>  particle guidance: in batched generation, repel the action frame of the x0 predictions with an RBF kernel
           (median bandwidth), strength g; the final clean step is left untouched. Batch only.
    """
    import math

    orig = model.sampler.forward

    def fwd(x0_fn, x_sigma_max, num_steps=35, sigma_min=0.002, sigma_max=80, **kw):
        fmax = fmin = 1.0
        if k.get("vsw") or k.get("smaxr") or k.get("sminr"):
            g = torch.Generator().manual_seed(int(seed_box[0]))  # same sequence as the official torch.manual_seed(seed); torch.rand twice
            u1, u2 = torch.rand(1, generator=g).item(), torch.rand(1, generator=g).item()
            if k.get("vsw") or k.get("smaxr"):
                fmax = u1 * 2.0 + 1.0
            if k.get("vsw") or k.get("sminr"):
                fmin = u2 * 0.9 + 0.1
        if "smin_fixed" in k:
            fmin = k["smin_fixed"]
        if fmax != 1.0:
            x_sigma_max = x_sigma_max * fmax
            sigma_max = sigma_max * fmax
        sigma_min = sigma_min * fmin
        if "churn" in k:
            kw["S_churn"] = k["churn"]
        if "pg" in k and x_sigma_max.shape[0] > 1:
            gam, smin_eff, inner = k["pg"], sigma_min, x0_fn

            def x0_fn(x, t):
                x0 = inner(x, t)
                if float(t.reshape(-1)[0]) <= smin_eff * 1.001:
                    return x0
                x0 = x0.clone()
                B = x0.shape[0]
                a = x0[:, :, ACTION_LATENT_IDX].float().reshape(B, -1)
                d2 = torch.cdist(a, a) ** 2
                pos = d2[d2 > 0]
                if pos.numel() == 0:
                    return x0
                h = pos.median() / math.log(B + 1)
                K = torch.exp(-d2 / h)
                rep = (K.unsqueeze(-1) * (a.unsqueeze(1) - a.unsqueeze(0))).sum(1) / K.sum(1, keepdim=True)
                x0[:, :, ACTION_LATENT_IDX] += (gam * rep).reshape(x0[:, :, ACTION_LATENT_IDX].shape).to(x0.dtype)
                return x0

        return orig(x0_fn, x_sigma_max, num_steps=num_steps, sigma_min=sigma_min, sigma_max=sigma_max, **kw)

    model.sampler.forward = fwd


def is_batched(knob):
    return any(p == "batch" or p.startswith("pg") for p in knob.split("+"))


class Gen:
    def __init__(self, cfg, model, stats):
        from fastpath import EncodeCache

        self.cfg, self.model, self.stats = cfg, model, stats
        self.cache = EncodeCache(model)

    def candidates(self, obs, lang, seeds, knob):
        """Returns actions (N, 16, 7), PD values (N,), predicted future proprio (N, 9)."""
        from cosmos_policy.experiments.robot.cosmos_utils import get_action
        from fastpath import joint_values
        from geobon_ar_robocasa import latent_proprio

        if any(q.startswith("tree") for q in knob.split("+")):
            return self._tree(obs, lang, seeds, knob)
        if is_batched(knob):
            return self._batched(obs, lang, seeds, knob)
        acts, vals, props = [], [], []
        box = [0]
        self.cache.reset()
        with self.cache.active(), knob_ctx(knob, self.cfg, self.model, box):
            for s in seeds:
                box[0] = s
                r = get_action(self.cfg, self.model, self.stats, obs, lang, seed=s,
                               num_denoising_steps_action=1 if "steps1" in knob.split("+") else self.cfg.num_denoising_steps_action,
                               generate_future_state_and_value_in_parallel=False)
                acts.append(np.asarray(r["actions"])[: self.cfg.num_open_loop_steps])
                vals.append(float(joint_values(r["generated_latent"])[0]))
                props.append(latent_proprio(r["generated_latent"], int(r["latent_indices"]["future_proprio_latent_idx"]),
                                            self.stats)[0])
        return np.stack(acts), np.asarray(vals), np.stack(props)

    def _batched(self, obs, lang, seeds, knob):
        """N candidates in one batch (per-candidate noise makes row i match the serial seed's initial noise); particle guidance needs this path."""
        from cosmos_policy.experiments.robot.cosmos_utils import get_action
        from fastpath import joint_values, per_candidate_noise
        from geobon_ar_robocasa import latent_proprio

        n = len(seeds)
        ob = dict(obs, proprio=np.tile(np.asarray(obs["proprio"]), (n, 1)))
        box = [seeds[0]]
        self.cache.reset()
        with self.cache.active(), per_candidate_noise(self.model, list(seeds)), knob_ctx(knob, self.cfg, self.model, box):
            r = get_action(self.cfg, self.model, self.stats, ob, lang, seed=seeds[0],
                           num_denoising_steps_action=self.cfg.num_denoising_steps_action,
                           generate_future_state_and_value_in_parallel=False, batch_size=n)
        li = r["latent_indices"]
        assert int(torch.as_tensor(li["action_latent_idx"]).reshape(-1)[0]) == ACTION_LATENT_IDX
        a = np.asarray(r["actions"]).reshape(n, -1, 7)[:, : self.cfg.num_open_loop_steps]
        vals = joint_values(r["generated_latent"]).float().cpu().numpy().astype(np.float64)
        props = latent_proprio(r["generated_latent"], int(torch.as_tensor(li["future_proprio_latent_idx"]).reshape(-1)[0]),
                               self.stats)
        return a, vals, props


    def _tree(self, obs, lang, seeds, knob):
        """Tree sampling: shared prefix (batch 1) + late branching (batch N).

        Knob format tree<sb>k<K>m<M> (e.g. tree9k3m2), optionally with smin<f> for the final sigma_min (default ×1):
          1. prefix: one trajectory (seed seeds[0]) from sigma_max=80 down to σ_b=sb in K DiT calls, giving x0_b;
          2. branch: candidate i starts from x0_b + σ_b·ε_i (ε_i = that candidate's official initial noise / sigma_max)
             and takes M DiT calls down to sigma_min×f.
        DiT sample-forwards K + M·N (independent sampling is 5·N); conditioning is identical, so encode-once and cond sharing still apply.
        """
        import re

        from cosmos_policy.experiments.robot.cosmos_utils import get_action
        from fastpath import joint_values, per_candidate_noise
        from geobon_ar_robocasa import latent_proprio

        parts = knob.split("+")
        tp = [q for q in parts if q.startswith("tree")][0]
        m_ = re.fullmatch(r"tree([0-9.]+)k(\d+)m(\d+)", tp)
        sb, K, M = float(m_.group(1)), int(m_.group(2)), int(m_.group(3))
        f = next((float(q[4:]) for q in parts if q.startswith("smin") and q != "sminr"), 1.0)
        model, n = self.model, len(seeds)
        orig = model.sampler.forward
        smin0, smax0 = float(model.sde.sigma_min), float(model.sde.sigma_max)
        box = {}

        def prefix_fwd(x0_fn, x_sigma_max, num_steps=35, sigma_min=0.002, sigma_max=80, **kw):
            return orig(x0_fn, x_sigma_max, num_steps=K, sigma_min=sb, sigma_max=sigma_max, **kw)

        def branch_fwd(x0_fn, x_sigma_max, num_steps=35, sigma_min=0.002, sigma_max=80, **kw):
            eps = x_sigma_max / smax0
            x = box["x0"].to(x_sigma_max.dtype).expand_as(x_sigma_max) + sb * eps
            return orig(x0_fn, x, num_steps=M, sigma_min=smin0 * f, sigma_max=sb, **kw)

        self.cache.reset()
        with self.cache.active():
            model.sampler.forward = prefix_fwd
            try:
                r0 = get_action(self.cfg, model, self.stats, obs, lang, seed=seeds[0], num_denoising_steps_action=K,
                                generate_future_state_and_value_in_parallel=False)
            finally:
                del model.sampler.forward
            box["x0"] = r0["generated_latent"][:1].float()
            ob = dict(obs, proprio=np.tile(np.asarray(obs["proprio"]), (n, 1)))
            model.sampler.forward = branch_fwd
            try:
                with per_candidate_noise(model, list(seeds)):
                    r = get_action(self.cfg, model, self.stats, ob, lang, seed=seeds[0], num_denoising_steps_action=M,
                                   generate_future_state_and_value_in_parallel=False, batch_size=n)
            finally:
                del model.sampler.forward
        li = r["latent_indices"]
        a = np.asarray(r["actions"]).reshape(n, -1, 7)[:, : self.cfg.num_open_loop_steps]
        vals = joint_values(r["generated_latent"]).float().cpu().numpy().astype(np.float64)
        props = latent_proprio(r["generated_latent"], int(torch.as_tensor(li["future_proprio_latent_idx"]).reshape(-1)[0]),
                               self.stats)
        return a, vals, props


def diversity_stats(acts, vals, props):
    n = len(acts)
    pair = [np.abs(acts[i] - acts[j]).mean() for i in range(n) for j in range(i + 1, n)]
    pair0 = [np.abs(acts[i, :4] - acts[j, :4]).mean() for i in range(n) for j in range(i + 1, n)]
    return dict(action_pairwise_mean_abs=float(np.mean(pair)), action_pairwise_first4=float(np.mean(pair0)),
                eef_spread_mm=float(np.linalg.norm(props[:, 2:5].std(0)) * 1000),
                value_ptp=float(np.ptp(vals)), value_mean=float(np.mean(vals)))


def load_setup():
    from cosmos_policy.experiments.robot.cosmos_utils import get_model, init_t5_text_embeddings_cache, load_dataset_stats
    from cosmos_policy.utils.utils import set_seed_everywhere
    from h0_robocasa import robocasa_cfg

    cfg = robocasa_cfg()
    os.environ["DETERMINISTIC"] = "True"
    set_seed_everywhere(cfg.seed)
    stats = load_dataset_stats(cfg.dataset_stats_path)
    init_t5_text_embeddings_cache(cfg.t5_text_embeddings_path)
    model, _ = get_model(cfg)
    return cfg, model, stats


def select_points(args):
    h0 = [json.loads(line) for line in open(OUTPUTS / "h0" / args.h0_run / "snapshots.jsonl")]
    c0 = {(r["task"], r["episode"], r["decision"]): r for r in map(json.loads, open(OUTPUTS / "c0" / args.c0_run / "index.jsonl"))}
    pts = []
    for s in h0:
        succ = [np.mean([o["success"] for o in oc]) for oc in s["outcomes"]]
        mixed = np.ptp(succ) > 0
        if args.points == "all" or mixed:
            pts.append(dict(s, mixed=bool(mixed), c0=c0[(s["task"], s["episode"], s["decision"])]))
    return pts


def stage_diversity(args, out):
    from geobon_ar_robocasa import get_langs

    pts = select_points(args)
    if args.limit:
        pts = pts[: args.limit]
    cfg, model, stats = load_setup()
    print(f"[div] sde.sigma_min={model.sde.sigma_min} sigma_max={model.sde.sigma_max}", flush=True)
    langs = get_langs(cfg, sorted({(p["task"], p["episode"]) for p in pts}))
    gen = Gen(cfg, model, stats)
    knobs = args.knobs.split(",")
    rows = []
    with open(out / "diversity.jsonl", "w") as fo:
        for p in pts:
            d = np.load(OUTPUTS / "c0" / args.c0_run / f"{p['c0']['name']}.npz")
            obs = dict(primary_image=d["cur_primary"], secondary_image=d["cur_secondary"], wrist_image=d["cur_wrist"],
                       proprio=d["proprio"])
            for knob in knobs:
                t = time.time()
                acts, vals, props = gen.candidates(obs, langs[(p["task"], p["episode"])], p["seeds"], knob)
                row = dict(name=p["c0"]["name"], knob=knob, mixed=p["mixed"], seconds=time.time() - t,
                           values=vals.tolist(), **diversity_stats(acts, vals, props))
                if knob == "base":
                    row["base_matches_h0"] = bool(np.array_equal(vals, np.asarray(p["values"])))
                rows.append(row)
                fo.write(json.dumps(row) + "\n")
                fo.flush()
                print(f"[div] {row['name']} {knob:8s}: |Δa| {row['action_pairwise_mean_abs']:.4f}, "
                      f"eef {row['eef_spread_mm']:.1f} mm, V ptp {row['value_ptp']:.4f}", flush=True)
    summ = {}
    for knob in knobs:
        rs = [r for r in rows if r["knob"] == knob]
        summ[knob] = {k: float(np.median([r[k] for r in rs])) for k in
                      ("action_pairwise_mean_abs", "action_pairwise_first4", "eef_spread_mm", "value_ptp", "value_mean", "seconds")}
        summ[knob]["x_base_action_div"] = float(np.median([
            r["action_pairwise_mean_abs"] / b["action_pairwise_mean_abs"]
            for r, b in zip(rs, [r for r in rows if r["knob"] == "base"])]))
    summ["base_matches_h0"] = [r.get("base_matches_h0") for r in rows if r["knob"] == "base"].count(True)
    save_json(summ, out / "diversity_summary.json")
    print(json.dumps(summ, indent=2), flush=True)


def stage_outcomes(args, out):
    """Snapshot replay: rebuild the env and run the base policy to the snapshot (same as C0), then roll out each candidate (same as H0)."""
    import robocasa  # noqa: F401
    from cosmos_policy.experiments.robot.robocasa.run_robocasa_eval import TASK_MAX_STEPS, create_robocasa_env
    from h0_robocasa import NUM_STEPS_WAIT, Policy, Snapshot, rollout, step_env

    pts = select_points(args)
    if args.limit:
        pts = pts[: args.limit]
    cfg, model, stats = load_setup()
    pol = Policy(cfg, model, stats)
    gen = Gen(cfg, model, stats)
    knobs = args.knobs.split(",")
    cont_seeds = [int(s) for s in args.cont_seeds.split(",")]
    path = out / "outcomes.jsonl"
    done = set()
    if path.exists():
        for line in open(path):
            r = json.loads(line)
            done.add((r["name"], r["knob"]))
    for p in pts:
        if all((p["c0"]["name"], kn) in done for kn in knobs):
            continue
        task, ep = p["task"], p["episode"]
        # Replay each save point from the episode start (same as C0, no restore along the way), so the state matches H0
        cfg.task_name = task
        max_t = TASK_MAX_STEPS.get(task, 500)
        env, _ = create_robocasa_env(cfg, seed=cfg.seed * ep * 256, episode_idx=ep)
        raw = env.reset()
        lang = env.get_ep_meta()["lang"]
        for _ in range(NUM_STEPS_WAIT):
            raw, _, _, _ = env.step(np.zeros(env.action_spec[0].shape))
        t, k, queue = 0, 0, []
        while t < max_t:
            if not queue:
                if k == p["decision"]:
                    break
                queue = pol.act(raw, lang, cfg.seed)
                k += 1
            raw, _, _, _ = step_env(env, queue.pop(0))
            t += 1
            if env._check_success():
                break
        assert k == p["decision"] and t == p["t_snap"], (p["c0"]["name"], k, t)
        snapper = Snapshot(env)
        snap = snapper.save()
        raw_snap = copy.deepcopy(raw)  # same as H0: candidates come from the original observation at the decision (a restored observation differs by ~1e-4)
        for knob in knobs:
            if (p["c0"]["name"], knob) in done:
                continue
            t0 = time.time()
            acts, vals, props = gen.candidates(pol._obs(raw_snap), lang, p["seeds"], knob)
            reused = knob == "base" and np.array_equal(vals, np.asarray(p["values"]))
            # base candidates bit-identical to H0: rollouts are deterministic too, so reuse H0's outcomes
            outcomes = [[dict(o, success=bool(o["success"])) for o in oc] for oc in p["outcomes"]] if reused else []
            for i in range(0 if reused else len(acts)):
                per = []
                for cs in cont_seeds:
                    raw_c = snapper.load(snap)
                    succ, t_done, _ = rollout(env, raw_c, t, max_t, pol, lang, cs, first_chunk=list(acts[i]))
                    G = float(min(1.0, GAMMA ** (t_done - (t + cfg.chunk_size)))) if succ else 0.0
                    per.append(dict(cont_seed=cs, success=bool(succ), t_done=int(t_done), G=G))
                outcomes.append(per)
            rec = dict(name=p["c0"]["name"], task=task, episode=ep, decision=k, t_snap=t, knob=knob, reused_h0=bool(reused),
                       seeds=p["seeds"], values=vals.tolist(), outcomes=outcomes,
                       base_matches_h0=bool(np.array_equal(vals, np.asarray(p["values"]))) if knob == "base" else None,
                       seconds=time.time() - t0, **diversity_stats(acts, vals, props))
            with open(path, "a") as fo:
                fo.write(json.dumps(rec) + "\n")
            S = [np.mean([o["success"] for o in oc]) for oc in outcomes]
            print(f"[out] {rec['name']} {knob:8s}: succ={np.round(S, 2).tolist()} reused={reused} ({rec['seconds']:.0f} s)", flush=True)
        env.close()
    summarize_outcomes(out, knobs)


def summarize_outcomes(out, knobs):
    """Per knob: mean success, oracle, random, the oracle − random gap, the fraction of mixed points, and PD value's chosen success."""
    recs = [json.loads(line) for line in open(out / "outcomes.jsonl")]
    summ = {}
    for knob in knobs:
        rs = [r for r in recs if r["knob"] == knob]
        if not rs:
            continue
        S = [np.array([np.mean([o["success"] for o in oc]) for oc in r["outcomes"]]) for r in rs]
        summ[knob] = dict(
            n_points=len(rs),
            mean_success=float(np.mean([s.mean() for s in S])),
            oracle=float(np.mean([s.max() for s in S])),
            random=float(np.mean([s.mean() for s in S])),
            headroom=float(np.mean([s.max() - s.mean() for s in S])),
            frac_mixed=float(np.mean([np.ptp(s) > 0 for s in S])),
            pd_value_chosen=float(np.mean([s[int(np.argmax(r["values"]))] for s, r in zip(S, rs)])),
            first_candidate=float(np.mean([s[0] for s in S])),
            action_div=float(np.median([r["action_pairwise_mean_abs"] for r in rs])),
            eef_spread_mm=float(np.median([r["eef_spread_mm"] for r in rs])),
            seconds_per_point=float(np.mean([r["seconds"] for r in rs])),
        )
    save_json(summ, out / "outcomes_summary.json")
    print(json.dumps(summ, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["diversity", "outcomes", "summary"], required=True)
    ap.add_argument("--run", default="mixed11")
    ap.add_argument("--knobs", default=",".join(KNOBS))
    ap.add_argument("--points", default="mixed", choices=["mixed", "all"])
    ap.add_argument("--h0-run", default="robocasa_h0")
    ap.add_argument("--c0-run", default="h0_replay")
    ap.add_argument("--cont-seeds", default="195,196")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = out_dir(f"div/{args.run}")
    save_json(dict(args=vars(args), env=env_info()), out / f"config_{args.stage}.json")
    if args.stage == "diversity":
        stage_diversity(args, out)
    elif args.stage == "outcomes":
        stage_outcomes(args, out)
    else:
        summarize_outcomes(out, args.knobs.split(","))


if __name__ == "__main__":
    main()
