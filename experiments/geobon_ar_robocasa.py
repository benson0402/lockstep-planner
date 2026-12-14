"""GeoBoN on AR futures (initial version): put GeoBoN's geometric evaluator on Cosmos AR action-conditioned futures, offline on the H0-RoboCasa snapshots.

Inference mode: **AR (autoregressive) planning, same checkpoint** (`Cosmos-Policy-RoboCasa-Predict2-2B`;
RoboCasa has no officially released planning model). Candidate actions still come from parallel decoding
(5 steps, seeds 195..202, identical to H0/C0); the AR stage then conditions on each candidate's action to
generate a separate future (1 step, the same setting as H0 `values_ar`) and its value.

Question: GeoBoN's evaluator only looks at the "predicted future primary view + wrist view". Is it more
useful on action-conditioned AR futures than on PD drafts (jointly generated with the action, so the
relationship is looser)? Is it better than the learned value? There is no planning model here, so the
AR value is also the base checkpoint's AR value.

Selectors (higher is better; all use h0_seed_debias's metrics and real H0 outcomes):
  values        PD value (H0)
  values_ar     AR value from 1 future + 1 value (H0; checked here for reproduction)
  ar_val3       mean of the AR values from 3 futures (seeds s, s+1000, s+2000)
  geo_pd / geo_ar          original GeoBoN (VGGT estimates the camera pose). VGGT-1B registers poorly on generated
                           images, about half the scores come out as BIG, and whole save points tie; kept for reference only.
  geo_pd_cal / geo_ar_cal  calibrated variant (geobon_robocasa_score.score_calibrated): pose from simulator calibration
                           plus the predicted future proprio, scale chosen to minimize the error; PD draft / AR future #0
  geo_ar3_cal   mean of the calibrated variant over the 3 AR futures
  ar_consensus  consistency among the 3 AR futures (negative mean pairwise pixel distance; GeoBoN's consensus comparison)
  pd_ar_agree   agreement between the PD draft and AR future #0 (negative pixel distance)

Phases: gen (Cosmos generates the AR futures and stores them with the predicted future proprio)
      → validate (evaluator check on real images: correct pair vs mismatched pair)
      → score (VGGT scoring and evaluation). They can run separately.
Output in outputs/geobon_ar/<run>/: futures/<name>.npz, gen_index.jsonl, validate.json, scores.jsonl, summary.json
Usage (the filename contains robocasa, so the official constants.py picks the 32-step chunk):
    RC=third_party/cosmos-policy/.venv-robocasa/bin/python
    HF_HUB_OFFLINE=1 $RC experiments/geobon_ar_robocasa.py --run h0 --phase all
"""

from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")

from common import OUTPUTS, env_info, out_dir, save_json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

K_FUT = 3
SEED_STRIDE = 1000


def latent_proprio(latent, idx, stats):
    """Read proprio from the generated latent (same layout as the action: the 9 values repeat across the frame, so average them) and un-normalize."""
    fr = latent[:, :, idx].float().reshape(latent.shape[0], -1).cpu().numpy()
    n = fr.shape[1] // 9
    x = fr[:, : n * 9].reshape(-1, n, 9).mean(1)
    lo, hi = np.asarray(stats["proprio_min"]), np.asarray(stats["proprio_max"])
    return (x + 1) / 2 * (hi - lo) + lo


def get_langs(cfg, keys):
    """Task language for each (task, episode) (H0/C0 did not store it; rebuilding the env is enough, no rollout needed)."""
    import robocasa  # noqa: F401
    from cosmos_policy.experiments.robot.robocasa.run_robocasa_eval import create_robocasa_env

    langs = {}
    for task, ep in keys:
        cfg.task_name = task
        env, _ = create_robocasa_env(cfg, seed=cfg.seed * ep * 256, episode_idx=ep)
        env.reset()
        langs[(task, ep)] = env.get_ep_meta()["lang"]
        env.close()
        print(f"[gen] {task} ep{ep}: {langs[(task, ep)]}", flush=True)
    return langs


def phase_gen(args, out, index, h0):
    from cosmos_policy.experiments.robot.cosmos_utils import (get_future_state_prediction, get_model,
                                                              get_value_prediction, init_t5_text_embeddings_cache,
                                                              load_dataset_stats)
    from cosmos_policy.utils.utils import set_seed_everywhere
    from fastpath import joint_values
    from h0_robocasa import Policy, robocasa_cfg

    cfg = robocasa_cfg()
    os.environ["DETERMINISTIC"] = "True"
    set_seed_everywhere(cfg.seed)
    langs = get_langs(cfg, sorted({(r["task"], r["episode"]) for r in index}))
    stats = load_dataset_stats(cfg.dataset_stats_path)
    init_t5_text_embeddings_cache(cfg.t5_text_embeddings_path)
    model, _ = get_model(cfg)
    pol = Policy(cfg, model, stats)
    c0 = OUTPUTS / "c0" / args.c0_run
    fdir = out / "futures"
    fdir.mkdir(exist_ok=True)

    with open(out / "gen_index.jsonl", "w") as fo:
        for rec in index:
            t0 = time.time()
            d = np.load(c0 / f"{rec['name']}.npz")
            s = h0[(rec["task"], rec["episode"], rec["decision"])]
            obs = dict(primary_image=d["cur_primary"], secondary_image=d["cur_secondary"],
                       wrist_image=d["cur_wrist"], proprio=d["proprio"])
            lang = langs[(rec["task"], rec["episode"])]
            pd_vals, ar_vals = [], np.zeros((len(s["seeds"]), K_FUT))
            fut = {k: np.zeros((len(s["seeds"]), K_FUT, 224, 224, 3), np.uint8) for k in ("primary", "secondary", "wrist")}
            pd_prop, ar_prop = np.zeros((len(s["seeds"]), 9)), np.zeros((len(s["seeds"]), K_FUT, 9))
            pol.cache.reset()
            with pol.cache.active():
                for i, seed in enumerate(s["seeds"]):
                    r = pol._query(obs, lang, seed)
                    pd_vals.append(float(joint_values(r["generated_latent"])[0]))
                    li = r["latent_indices"]
                    fpi = int(li["future_proprio_latent_idx"])
                    pd_prop[i] = latent_proprio(r["generated_latent"], fpi, stats)[0]
                    base = dict(r["data_batch"])
                    for k in range(K_FUT):
                        db = r["data_batch"] if k == 0 else dict(base)  # k=0 follows H0's call order exactly
                        fs = get_future_state_prediction(
                            cfg, model=model, data_batch=db, generated_latent_with_action=r["generated_latent"],
                            orig_clean_latent_frames=r["orig_clean_latent_frames"],
                            future_proprio_latent_idx=li["future_proprio_latent_idx"],
                            future_wrist_image_latent_idx=li["future_wrist_image_latent_idx"],
                            future_wrist_image2_latent_idx=li["future_wrist_image2_latent_idx"],
                            future_image_latent_idx=li["future_image_latent_idx"],
                            future_image2_latent_idx=li["future_image2_latent_idx"],
                            seed=seed + SEED_STRIDE * k,
                            num_denoising_steps_future_state=cfg.num_denoising_steps_future_state)
                        v = get_value_prediction(cfg, model=model, data_batch=db,
                                                 future_state_samples_list=fs["future_state_samples_list"],
                                                 seed=seed + SEED_STRIDE * k,
                                                 num_denoising_steps_value=cfg.num_denoising_steps_value)
                        ar_vals[i, k] = float(v["value_prediction"])
                        ar_prop[i, k] = latent_proprio(fs["future_state_samples_list"][0], fpi, stats)[0]
                        p = fs["future_image_predictions"]
                        for name, key in (("primary", "future_image"), ("secondary", "future_image2"),
                                          ("wrist", "future_wrist_image")):
                            if p.get(key) is not None:
                                fut[name][i, k] = np.asarray(p[key])
            pd_vals = np.asarray(pd_vals)
            fpath = fdir / f"{rec['name']}.npz"
            same_prev = None
            if fpath.exists():  # rerun: check the futures match the previous run (determinism)
                old = np.load(fpath)
                same_prev = all(np.array_equal(old[f"ar_{n}"], v) for n, v in fut.items())
            np.savez_compressed(fpath, ar_values=ar_vals, pd_values=pd_vals, pd_fut_proprio=pd_prop,
                                ar_fut_proprio=ar_prop, cur_proprio=d["proprio"], **{f"ar_{n}": v for n, v in fut.items()})
            g = dict(name=rec["name"], task=rec["task"], episode=rec["episode"], decision=rec["decision"],
                     pd_match_h0=bool(np.array_equal(pd_vals, np.asarray(s["values"]))),
                     ar0_match_h0=bool(np.array_equal(ar_vals[:, 0], np.asarray(s["values_ar"]))),
                     ar0_max_abs_diff=float(np.max(np.abs(ar_vals[:, 0] - np.asarray(s["values_ar"])))),
                     images_match_previous_run=same_prev, seconds=time.time() - t0)
            fo.write(json.dumps(g) + "\n")
            fo.flush()
            print(f"[gen] {rec['name']}: PD reproduced={g['pd_match_h0']}, AR value reproduced={g['ar0_match_h0']}"
                  f" (max diff {g['ar0_max_abs_diff']:.1e}), {g['seconds']:.0f} s", flush=True)
    del model
    torch.cuda.empty_cache()


def pix_dist(a, b):
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))) / 255.0)


def phase_validate(args, out, index):
    """Validate the evaluators on real images: the correct current pair (primary + wrist at the same moment, true wrist pose) vs a mismatched pair
    (wrist image from a save point in another episode of the same task). A useful evaluator should give the correct pair a lower e."""
    from geobon_robocasa_score import calib_context, load_vggt, score_batch, score_calibrated

    model = load_vggt()
    c0 = OUTPUTS / "c0" / args.c0_run
    D = {r["name"]: np.load(c0 / f"{r['name']}.npz") for r in index}
    rng = np.random.default_rng(0)
    rows = []
    for r in index:
        d, n = D[r["name"]], r["name"]
        others = [o["name"] for o in index if o["task"] == r["task"] and o["episode"] != r["episode"]]
        o = others[rng.integers(len(others))]
        ctx = calib_context(d)
        row = dict(name=n, mismatched_with=o)
        for tag, wri in (("true", d["cur_wrist"]), ("mis", D[o]["cur_wrist"])):
            row[f"cal_{tag}"] = float(score_calibrated(model, ctx, d["cur_primary"][None], wri[None], ctx["T_w_wri_cur"][None])[0][0])
            row[f"vggt_{tag}"] = float(score_batch(model, d["cur_primary"][None], wri[None])[0][0])
        rows.append(row)
        print(f"[validate] {n}: {row}", flush=True)
    summ = {}
    for a in ("cal", "vggt"):
        t, m = np.asarray([x[f"{a}_true"] for x in rows]), np.asarray([x[f"{a}_mis"] for x in rows])
        summ[a] = dict(median_true=float(np.median(t)), median_mismatched=float(np.median(m)),
                       frac_true_lower=float(np.mean(t < m)), frac_big_true=float(np.mean(t >= 1e3)),
                       frac_big_mismatched=float(np.mean(m >= 1e3)))
    save_json(dict(summary=summ, rows=rows), out / "validate.json")
    print(json.dumps(summ, indent=2), flush=True)


def phase_score(args, out, index, h0):
    import h0_seed_debias as HD
    from geobon_robocasa_score import calib_context, load_vggt, score_batch, score_calibrated, wrist_pose_from_proprio

    model = load_vggt()
    c0 = OUTPUTS / "c0" / args.c0_run
    gen = {json.loads(line)["name"]: json.loads(line) for line in open(out / "gen_index.jsonl")}
    rows, t_vggt, t_cal, n_pairs = [], 0.0, 0.0, 0
    with open(out / "scores.jsonl", "w") as fo:
        for rec in index:
            f = np.load(out / "futures" / f"{rec['name']}.npz")
            d = np.load(c0 / f"{rec['name']}.npz")
            ctx = calib_context(d)
            n = f["ar_primary"].shape[0]
            pri = f["ar_primary"].reshape(n * K_FUT, 224, 224, 3)
            wri = f["ar_wrist"].reshape(n * K_FUT, 224, 224, 3)
            # Original GeoBoN (VGGT estimates the camera pose); for reference
            t = time.perf_counter()
            parts = [score_batch(model, x[0], x[1]) for x in
                     [(pri[j:j + 8], wri[j:j + 8]) for j in range(0, len(pri), 8)] + [(d["fut_primary"], d["fut_wrist"])]]
            e_v = np.concatenate([p[0] for p in parts])
            t_vggt += time.perf_counter() - t
            e_ar_v, e_pd_v = e_v[: n * K_FUT].reshape(n, K_FUT), e_v[n * K_FUT:]
            # Calibrated variant (pose = simulator calibration + predicted future proprio)
            t = time.perf_counter()
            T_ar = np.stack([wrist_pose_from_proprio(ctx, p) for p in f["ar_fut_proprio"].reshape(-1, 9)])
            T_pd = np.stack([wrist_pose_from_proprio(ctx, p) for p in f["pd_fut_proprio"]])
            e_ar_c, vf_ar = score_calibrated(model, ctx, pri, wri, T_ar)
            e_pd_c, vf_pd = score_calibrated(model, ctx, d["fut_primary"], d["fut_wrist"], T_pd)
            t_cal += time.perf_counter() - t
            n_pairs += n * (K_FUT + 1)
            e_ar_c, vf_ar = e_ar_c.reshape(n, K_FUT), vf_ar.reshape(n, K_FUT)
            cons = []
            for i in range(n):
                ds = [pix_dist(f[f"ar_{v}"][i, a], f[f"ar_{v}"][i, b]) for v in ("primary", "wrist")
                      for a in range(K_FUT) for b in range(a + 1, K_FUT)]
                cons.append(-float(np.mean(ds)))
            agree = [-float(np.mean([pix_dist(f[f"ar_{v}"][i, 0], d[f"fut_{v}"][i]) for v in ("primary", "wrist")]))
                     for i in range(n)]
            row = dict(name=rec["name"], e_ar_vggtpose=e_ar_v.tolist(), e_pd_vggtpose=e_pd_v.tolist(),
                       e_ar_cal=e_ar_c.tolist(), e_pd_cal=e_pd_c.tolist(), valid_frac_ar_cal=vf_ar.tolist(),
                       valid_frac_pd_cal=vf_pd.tolist(), ar_values=f["ar_values"].tolist(), ar_consensus=cons,
                       pd_ar_agree=agree, pd_fut_proprio=f["pd_fut_proprio"].tolist(),
                       ar_fut_proprio=f["ar_fut_proprio"].tolist(), ar0_match_h0=gen[rec["name"]]["ar0_match_h0"])
            fo.write(json.dumps(row) + "\n")
            s = dict(h0[(rec["task"], rec["episode"], rec["decision"])])
            s["ar_val3"] = np.mean(f["ar_values"], axis=1).tolist()
            s["geo_pd"] = (-e_pd_v).tolist()
            s["geo_ar"] = (-e_ar_v[:, 0]).tolist()
            s["geo_pd_cal"] = (-e_pd_c).tolist()
            s["geo_ar_cal"] = (-e_ar_c[:, 0]).tolist()
            s["geo_ar3_cal"] = (-e_ar_c.mean(axis=1)).tolist()
            s["ar_consensus"] = cons
            s["pd_ar_agree"] = agree
            rows.append(s)
            print(f"[score] {rec['name']}: e_pd_cal={np.round(e_pd_c, 3).tolist()} e_ar_cal={np.round(e_ar_c[:, 0], 3).tolist()}", flush=True)

    snaps = rows
    G = [np.array([np.mean([o["G"] for o in oc]) for oc in s["outcomes"]]) for s in snaps]
    succ = [np.array([np.mean([o["success"] for o in oc]) for oc in s["outcomes"]]) for s in snaps]
    var_idx = [i for i, g in enumerate(G) if np.ptp(g) > 0]
    mixed_idx = [i for i, x in enumerate(succ) if np.ptp(x) > 0]
    rng = np.random.default_rng(0)
    keys = ["values", "values_ar", "ar_val3", "geo_pd", "geo_ar", "geo_pd_cal", "geo_ar_cal", "geo_ar3_cal",
            "ar_consensus", "pd_ar_agree"]
    HD.KEYS.update({"ar_val3": "AR value (mean of 3 futures)", "geo_pd": "GeoBoN (PD draft, VGGT pose)",
                    "geo_ar": "GeoBoN (AR future, VGGT pose)", "geo_pd_cal": "GeoBoN-cal (PD draft)",
                    "geo_ar_cal": "GeoBoN-cal (AR future)", "geo_ar3_cal": "GeoBoN-cal (mean of 3 AR futures)",
                    "ar_consensus": "AR future consistency", "pd_ar_agree": "PD draft vs AR future agreement"})
    summary = dict(n_snapshots=len(snaps), n_G_varying=len(var_idx), n_mixed=len(mixed_idx),
                   vggtpose_seconds_per_pair=t_vggt / max(n_pairs, 1), cal_seconds_per_pair=t_cal / max(n_pairs, 1),
                   frac_big={k: float(np.mean([np.isclose(np.asarray(x[k]), -1e3).mean() for x in rows]))
                             for k in ("geo_pd", "geo_ar", "geo_pd_cal", "geo_ar_cal")},
                   frac_snapshots_all_tied={k: float(np.mean([np.ptp(x[k]) == 0 for x in rows]))
                                            for k in ("geo_pd", "geo_ar", "geo_pd_cal", "geo_ar_cal")},
                   all_pd_match_h0=all(g["pd_match_h0"] for g in gen.values()),
                   all_ar0_match_h0=all(g["ar0_match_h0"] for g in gen.values()),
                   n_pd_match_h0=sum(g["pd_match_h0"] for g in gen.values()),
                   images_match_previous_run=[g.get("images_match_previous_run") for g in gen.values()].count(True),
                   gen_seconds_per_snapshot=float(np.mean([g["seconds"] for g in gen.values()])))
    for key in keys:
        W, null99, _ = HD.seed_consistency(snaps, key, rng)
        for deb in (False, True):
            r = HD.evaluate(HD.scores(snaps, key, range(len(snaps)), deb), G, succ, var_idx, mixed_idx, rng)
            summary[f"{key}{'_debiased' if deb else ''}"] = dict(r, kendall_w=W, kendall_w_null99=null99)
    summary["random_chosen_success"] = float(np.mean([succ[i].mean() for i in mixed_idx]))
    summary["first_candidate_chosen_success"] = float(np.mean([succ[i][0] for i in mixed_idx]))
    summary["oracle_chosen_success"] = float(np.mean([succ[i].max() for i in mixed_idx]))
    summary["overall_success"] = {k: float(np.mean([succ[i][int(np.argmax(snaps[i][k]))] for i in range(len(snaps))]))
                                  for k in keys}
    summary["overall_success"]["first_candidate"] = float(np.mean([succ[i][0] for i in range(len(snaps))]))
    summary["overall_success"]["random"] = float(np.mean([succ[i].mean() for i in range(len(snaps))]))
    summary["overall_success"]["oracle"] = float(np.mean([succ[i].max() for i in range(len(snaps))]))
    # Pairwise rank correlation between selectors (do they see the same thing?)
    from scipy.stats import spearmanr

    summary["mean_spearman_between_selectors"] = {
        f"{a}~{b}": float(np.nanmean([spearmanr(s[a], s[b])[0] for s in snaps]))
        for key_index, a in enumerate(keys) for b in keys[key_index + 1:]}
    save_json(summary, out / "summary.json")
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="h0")
    ap.add_argument("--c0-run", default="h0_replay")
    ap.add_argument("--h0-run", default="robocasa_h0")
    ap.add_argument("--phase", default="all", choices=["gen", "validate", "score", "all"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out = out_dir(f"geobon_ar/{args.run}")
    save_json(env_info(), out / "env.json")
    index = [json.loads(line) for line in open(OUTPUTS / "c0" / args.c0_run / "index.jsonl")]
    if args.limit:
        index = index[: args.limit]
    h0 = {(s["task"], s["episode"], s["decision"]): s
          for s in (json.loads(line) for line in open(OUTPUTS / "h0" / args.h0_run / "snapshots.jsonl"))}
    if args.phase in ("gen", "all"):
        phase_gen(args, out, index, h0)
    if args.phase in ("validate", "all"):
        phase_validate(args, out, index)
    if args.phase in ("score", "all"):
        phase_score(args, out, index, h0)


if __name__ == "__main__":
    main()
