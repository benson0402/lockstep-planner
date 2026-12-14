"""ar5_noise_model.py (Gaussian selection model, two-stage rule), rx1_aloha_aggregate.py (agreement, regret),
and ar10_analysis.py (majority_mean replay saved to official_majority.json)."""

import json
import sys

import numpy as np
import pytest

import ar5_allocation as A
import ar5_noise_model as NM
import rx1_aloha_aggregate as rx1


def _obs(mu_list, seed=0, sets=3, sd=0.0):
    rng = np.random.default_rng(seed)
    obs = []
    for mu in mu_list:
        o = {"_pd": None}
        for r in range(sets):
            o[f"crn{r}"] = np.asarray(mu)[:, None, None] + rng.normal(0, sd, (A.N, 3, 5)) + np.zeros((A.N, 3, 5))
        obs.append(o)
    return obs


def test_gaussian_model_limits():
    mus = [np.linspace(0, 1, A.N), np.linspace(1, 0, A.N) ** 2]
    obs = _obs(mus)
    W = {"crn": 1.0}
    assert NM.predicted_captured(obs, W, [0.0, 0.0]) == pytest.approx(1.0)
    # overwhelming noise -> a random choice, expected captured 0
    assert NM.predicted_captured(obs, W, [1e8, 1e8], n_mc=40000) == pytest.approx(0.0, abs=0.03)
    # monotone in the noise variance
    c = [NM.predicted_captured(obs, W, [v, v]) for v in (0.001, 0.01, 0.1, 1.0)]
    assert all(a >= b for a, b in zip(c, c[1:]))


def test_two_stage_decomposition_recovers_components():
    # member noise = future-level noise (shared by the 5 values of a future) + value-level noise
    rng = np.random.default_rng(3)
    sf, sv = 0.6, 0.3
    obs = []
    for _ in range(40):
        o = {"_pd": None}
        mu = rng.normal(0, 1, A.N)
        for r in range(6):
            fut = rng.normal(0, sf, (A.N, 3, 1))
            val = rng.normal(0, sv, (A.N, 3, 5))
            o[f"crn{r}"] = mu[:, None, None] + fut + val
        obs.append(o)
    ts = NM.two_stage(obs, "crn")
    # candidate-relative noise of one candidate: (N-1)/N of the per-member variance
    k = (A.N - 1) / A.N
    assert ts["future_level_var"] == pytest.approx(k * sf ** 2, rel=0.1)
    assert ts["value_level_var"] == pytest.approx(k * sv ** 2, rel=0.1)
    assert abs(ts["cross_future_cov"]) < 0.02
    # two-stage rule with equal 1-step costs: I* = sqrt(sv^2 / sf^2) = 0.5 < 1 -> one value per future
    istar = np.sqrt(ts["value_level_var"] / ts["future_level_var"])
    assert istar == pytest.approx(sv / sf, rel=0.1)


def _record(V, sel, S=range(8)):
    S = list(S)
    vS = np.asarray(V)[S]
    return dict(V_sel={arm: float(V[q]) for arm, q in sel.items()},
                V_stats=dict(S_max=float(vS.max()), S_mean=float(vS.mean()), A_max=float(vS.max()), A_mean=float(vS.mean())))


def test_rx1_metrics_and_regret_ratio():
    V = np.arange(8, dtype=float)  # candidate 7 is best, mean 3.5
    r_good = _record(V, dict(official_off0=5, serial_crn2x1=7, final8=7))
    r_bad = _record(V, dict(official_off0=3, serial_crn2x1=6, final8=0))
    m = rx1.metrics(r_good)
    assert m["serial_crn2x1"] == (1.0, 0.0, 1.0)
    assert m["official_off0"][0] == 0.0 and m["official_off0"][1] == 2.0
    assert m["official_off0"][2] == pytest.approx((5 - 3.5) / (7 - 3.5))
    ids = ["a", "b"]
    s = rx1.summarize([{"a": rx1.metrics(r_good), "b": rx1.metrics(r_bad)}], ids)
    assert s["official_off0"]["argmax_agree"] == 0.0
    assert s["serial_crn2x1"]["argmax_agree"] == 0.5
    # ratio of summed regrets: CRN (0 + 1) / official (2 + 4)
    assert s["regret_ratio_crn_over_off"] == pytest.approx(1 / 6)
    assert s["n_states"] == 2 and s["n_replicates"] == 1


def _write_fake_run(root, n=5, seed=0):
    """A fake AR10 run whose raw-mean official selection differs from majority_mean on some states."""
    rng = np.random.default_rng(seed)
    run = root / "outputs" / "ar5" / "fake"
    run.mkdir(parents=True)
    with open(run / "pipeline.jsonl", "w") as f:
        for k in range(n):
            i = f"{40 + k:03d}"
            pools = {s: rng.normal(0.3, 0.2, (8, 3, 5)) for s in ("off0", "off1")}
            ev = rng.normal(0.3, 0.01, (24, 3, 5))
            np.savez(run / f"obs_{i}.npz", **{f"members_{s}": p for s, p in pools.items()})
            np.savez(run / f"pipe_{i}.npz", eval_members=ev)
            V, Avals = ev[:8].mean((1, 2)), ev[8:16].mean((1, 2))
            raw = {s: int(p.mean((1, 2)).argmax()) for s, p in pools.items()}
            sel = dict(official_off0=raw["off0"], official_off1=raw["off1"], serial_crn2x1=0, final8=1, final16=2)
            rec = dict(id=i, task=f"t{k % 2}", sel=sel,
                       V_sel=dict(official_off0=float(V[raw["off0"]]), official_off1=float(V[raw["off1"]]),
                                  serial_crn2x1=float(V[0]), final8=float(Avals[1]), final16=float(ev[2].mean())),
                       V_stats=dict(S_max=float(V.max()), S_mean=float(V.mean()), A_max=float(Avals.max()),
                                    A_mean=float(Avals.mean()), AB_max=float(ev[:16].mean((1, 2)).max()),
                                    AB_mean=float(ev[:16].mean((1, 2)).mean())),
                       canonical_shape_invariant=True,
                       t=dict(action_serial=1, pool_off0=2, action_condshare_8=0.5, plan_final_8=0.5,
                              action_condshare_extra8=0.5, plan_final_16=1, state_total=10))
            f.write(json.dumps(rec) + "\n")
    return run


def test_ar10_majority_sidecar_roundtrip(tmp_path, monkeypatch):
    import ar10_analysis

    run = _write_fake_run(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["ar10_analysis.py", "--run", "fake"])
    ar10_analysis.main()
    first = (run / "ar10_summary.json").read_text()
    side = json.loads((run / "official_majority.json").read_text())["states"]
    for i, fix in side.items():
        with np.load(run / f"obs_{i}.npz") as pool:
            for s in ("off0", "off1"):
                assert fix["sel"][f"official_{s}"] == int(A.official_scores(pool[f"members_{s}"]).argmax())
    # without the member pools the summary is reproduced from the sidecar
    for p in run.glob("*.npz"):
        p.unlink()
    ar10_analysis.main()
    assert (run / "ar10_summary.json").read_text() == first
    # rx1 applies the same official selection as ar10_summary.json
    recs = rx1.load("fake")
    summary = json.loads(first)
    caps = [rx1.metrics(recs[i])["official_off0"][2] for i in sorted(recs)]
    assert np.mean(caps) == pytest.approx(summary["captured_per_state"]["official_off0"]["mean"])


def _x4_obs(bias=0.0, n_obs=30, seed=7):
    """X4-style pools: crn0-2 share one noise draw per (set, future, value) across states; iid0-2 are independent."""
    rng = np.random.default_rng(seed)
    crn_noise = rng.normal(0, 0.05, (3, 3, 5))  # same realization on every state (seeds do not depend on the state)
    obs = []
    for _ in range(n_obs):
        mu = rng.normal(0, 1, A.N)
        o = {"_pd": None}
        for r in range(3):
            o[f"crn{r}"] = mu[:, None, None] + crn_noise[r][None] + bias + rng.normal(0, 0.01, (A.N, 3, 5))
            o[f"iid{r}"] = mu[:, None, None] + rng.normal(0, 0.05, (A.N, 3, 5))
        for r in range(2):
            o[f"off{r}"] = mu[:, None, None] + rng.normal(0, 0.05, (A.N, 3, 5))
        obs.append(o)
    return obs


def test_reference_validity_gate_and_seed_level():
    import rx4_aloha_reference_validity as RX4

    biased = RX4.unbiasedness(_x4_obs(bias=0.5))
    assert biased["pooled_ci_excludes_zero"] and biased["pooled_mean"] == pytest.approx(0.5, abs=0.05)
    sl = RX4.placebo(_x4_obs(bias=0.0))["seed_level"]
    # the paper's "CI over seeds": one cluster per CRN (set, future) seed -> 3 x 3 = 9 clusters
    assert sl["n_clusters"] == 9 and sl["df"] == 8
    assert abs(sl["t"]) < 4  # no bias injected: the shared-seed offsets are noise at the seed level
