"""Recompute launch-independent results from saved measurements, without CUDA."""
from collections import Counter
import json
from pathlib import Path
from statistics import fmean

import numpy as np
from ar16_aloha_baselines import FWD, MATCHED
from control_analysis import e2_matched

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs"
GPUS = [("RTX 3090", "scale", "main", "main"),
        ("RTX 5090", "r5090_scale", "r5090", "r5090"),
        ("H100", "rh100b_scale", "rh100b", "rh100")]
IDS = {f"{i:03d}" for i in range(40, 140)}


def read(path):
    return json.loads((DATA / path).read_text())


def require(ok, error):
    if not ok:
        raise ValueError(error)


def close(x, y, label):
    np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-12, equal_nan=False, err_msg=label)


def rows(run):
    records = list(map(json.loads, (DATA / "ar5" / run / "pipeline.jsonl").read_text().splitlines()))
    result = {r["id"]: r for r in records}
    require(len(records) == len(result) and set(result) == IDS, f"{run}: missing or duplicate states")
    require(sorted(Counter(r["task"] for r in records).values()) == [20]*5, "task imbalance")
    return result


def gpu_result(run, quality, timing):
    data = rows(run)
    t = np.array([[r["t"]["action_serial"] + r["t"]["pool_off0"],
                   r["t"]["action_condshare_8"] + r["t"]["plan_final_8"]] for r in data.values()])
    require(np.isfinite(t).all() and (t > 0).all(), "invalid timing")
    a, b = t.mean(axis=0)
    saved = read(f"ar5/{run}/ar10_summary.json")["time_s"]
    close([a, b], [saved["official"], saved["final8"]], run)
    # Pair resampling by state, taking a ratio of means within each sample.
    means = t[np.random.default_rng(38).integers(0, len(t), (10000, len(t)))].mean(axis=1)
    ci = np.percentile(means[:, 0] / means[:, 1], [2.5, 97.5]).tolist()
    q = read(f"ar13/{quality}/summary.json")
    require(q["n_states"] == 100, "AR13 sample size")
    end = q["endtoend_2sets"]
    off, lock = end["official"]["mean"], end["lockstep8"]["mean"]
    close(lock-off, end["diff"]["mean"], "AR13 paired difference")
    for key in ("repro_actions_S", "repro_actions_A", "repro_score_final8"):
        close(q[key], 1, key)
    f = read(f"ar15/{timing}/summary.json")
    require(f["n_states"] == 10, "AR15 sample size")
    full, shared, crn, both = (f[k]["t_total"] for k in
                              ("official_serial", "official_shared", "crn_serial", "crn_shared"))
    close(full / both, f["crn_shared"]["speedup"], "AR15")
    return dict(official_s=a, lockstep_s=b, speedup=a/b, speedup_ci95=ci,
                ar13_C=[off, lock], ar13_exact=int(q["n_states"] * q["repro_score_final8"]),
                ar15_s=[full, shared, crn, both], ar15_vs_shared=shared/both)


def matched():
    trials = {}
    for i in sorted(IDS):
        for row in read(f"ar16/l3090rb/obs_{i}.json"):
            k = (i, row["variant"], row["repeat"])
            require(row["id"] == i and k not in trials, f"invalid trial {k}")
            close(row["total_s"], row["action_s"] + row["plan_s"], str(k))
            trials[k] = row
    require(set(trials) == {(i, v, r) for i in IDS for v in MATCHED for r in (0, 1)}, "trial coverage")
    result = e2_matched(trials)
    rb = read("rb1/l3090rb/summary.json")
    for k, v in result["variants"].items():
        target = rb["e2_matched_budget"]["variants"][k]
        for key in ("mean", "ci"):
            close(v["captured"][key], target["captured"][key], k)
        close(v["total_s"], target["total_s"], k)
    for k, v in result["paired"].items():
        for key in ("mean", "ci"):
            close(v[key], rb["e2_matched_budget"]["paired"][k][key], k)
    split = read("ar13/l3090rb_split/summary.json")["split_control_same_selection"]
    e1 = rb["e1_split_control"]["all"]
    for key, target in [("vs_share", "changed_share_vs_split"), ("vs_noshare", "changed_split_vs_noshare")]:
        close(1 - fmean(split[c][key] for c in ("S", "A")), e1[target], key)
    return result


def verify_3090():
    # The later control run retained official majority_mean choices. Keep both runs separate.
    first, second = rows("scale"), rows("l3090rb_scale")
    side = read("ar5/l3090rb_scale/official_majority.json")["states"]
    cap = []
    for i in sorted(IDS):
        x, y = first[i], second[i]
        require(x["task"] == y["task"], i)
        for stat in ("S_mean", "S_max", "A_mean", "A_max"):
            require(x["V_stats"][stat] == y["V_stats"][stat], i)
        for k in ("serial_crn2x1", "final8"):
            require(x["sel"][k] == y["sel"][k] and x["V_sel"][k] == y["V_sel"][k], i)
        for k in ("official_off0", "official_off1"):
            require(x["sel"][k] == side[i]["raw_mean_sel"][k], i)
            v = side[i]["V_sel"][k]
            s = y["V_stats"]
            cap.append((v - s["S_mean"]) / (s["S_max"] - s["S_mean"]))
    close(fmean(cap), read("ar13/main/summary.json")["endtoend_2sets"]["official"]["mean"], "majority_mean")
    return fmean(cap)


def report():
    pool = read("ar5/scale/allocation_pool_heldout_scale.json")
    noise = pool["noise"]
    reduction = 1 - noise["crn"]["single_member_rel_noise_var"] / noise["off"]["single_member_rel_noise_var"]
    close(reduction, noise["common_mode_fraction_single_member"], "common mode")
    cap = []
    for k in ("official (8 cand, 15 members)", "crn J=(0, 1) I=(0,)"):
        states = pool["policies"][k]["per_obs"]
        require(len(states) == 140, k)
        cap.append(fmean(x["captured"] for x in states))
    return dict(forwards=[FWD["official"], FWD["lockstep"]], reduction=reduction, replay_C=cap,
                gpu={name: gpu_result(*args) for name, *args in GPUS}, matched=matched(),
                control_3090_official_C=verify_3090())


if __name__ == "__main__":
    result = report()
    print("Saved measurements | CPU replay")
    print("DiT forwards:", *result["forwards"], "| noise variance reduction: {:.2%}".format(result["reduction"]))
    print("140 states | same candidates | captured headroom: {:.4f} -> {:.4f}".format(*result["replay_C"]))
    print("100 states | times recomputed from AR10 | C and exact counts from two-seed AR13 summaries")
    for name, g in result["gpu"].items():
        print(f"{name:9s} {g['official_s']:6.2f} -> {g['lockstep_s']:5.2f} s  {g['speedup']:.2f}x  "
              f"C {g['ar13_C'][0]:.3f} -> {g['ar13_C'][1]:.3f}  exact {g['ar13_exact']}/100")
    print("Matched 128 passes | 100 states x 2 repeats | serial actions on a second RTX 3090")
    for k, v in result["matched"]["variants"].items():
        print(f"{k:17s} C {v['captured']['mean']:.4f}  {v['total_s']:.2f} s")
    delta = result["matched"]["paired"]["crn_2x1-independent_2x1"]
    print("CRN minus independent: {:+.4f} (paired 95% CI {:+.4f}, {:+.4f})".format(delta["mean"], *delta["ci"]))
    target = ROOT / "build" / "results.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Wrote build/results.json. C measures model-score headroom, not robot task success.")
