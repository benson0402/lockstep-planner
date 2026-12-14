"""ar5_allocation.py: pass counts, the official majority_mean rule, and the captured-headroom metric."""

import numpy as np
import pytest

import ar5_allocation as A


def test_pass_counts_match_paper():
    # Section 2: a candidate costs 10 + 9 + 42 = 61 passes, a decision 488.
    assert A.ACT == 10 and A.N == 8
    assert sum(A.FUT_COST) == 9
    assert sum(A.VAL_COST) * len(A.FUT_COST) == 42
    assert A.plan_cost(A.ALL) == 51
    assert A.N * (A.ACT + A.plan_cost(A.ALL)) == 488
    # Section 4.2: two futures (1 and 3 steps) with one 1-step value each = 6 planning passes, 128 per decision.
    lockstep = [(0, 0), (1, 0)]
    assert A.plan_cost(lockstep) == 6
    assert A.N * (A.ACT + A.plan_cost(lockstep)) == 128
    # Figure 1: 16 passes per candidate (10 action + 4 future + 2 value).
    assert A.ACT + sum(A.FUT_COST[j] for j in (0, 1)) + 2 * A.VAL_COST[0] == 16


def test_shared_future_is_paid_once():
    # A future shared by several values costs its denoising steps once.
    assert A.plan_cost([(2, 0), (2, 1), (2, 4)]) == A.FUT_COST[2] + A.VAL_COST[0] + A.VAL_COST[1] + A.VAL_COST[4]


def test_official_scores_majority_mean():
    # Same rule as upstream cosmos_utils.py (majority_mean at commit 18a2acc): success ratio >= 0.5 -> mean of the
    # values above 0.05, else 0 (upstream also clamps to [0, 1], which cannot change an argmax).
    m = np.zeros((3, 3, 5), dtype=np.float32)
    # candidate 0: 8 of 15 members above 0.05 -> mean of those 8
    m[0].flat[:8] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    # candidate 1: only 7 above the threshold -> 0, even though its raw mean is larger
    m[1].flat[:7] = 0.9
    # candidate 2: members at exactly 0.05 do not count as successes
    m[2] = 0.05
    s = A.official_scores(m)
    assert s[0] == pytest.approx(0.45)
    assert s[1] == 0
    assert s[2] == 0
    assert m.reshape(3, -1).mean(1).argmax() == 1  # the raw mean would pick candidate 1
    assert s.argmax() == 0


def test_static_selects_argmax_of_selected_members():
    rng = np.random.default_rng(0)
    pool = rng.normal(size=(A.N, 3, 5))
    members = [(0, 0), (1, 0)]
    pool[5][0, 0] = pool[5][1, 0] = 10.0
    q, cost, ncand = A.static(pool, members)
    assert q == 5 and ncand == A.N and cost == 128
    # one candidate needs no planning
    assert A.static(pool, members, cands=[3]) == (3, A.ACT, 1)


def _synthetic_obs(n_obs=6, sets=3, seed=0):
    """Per state: true candidate values mu, member sets = mu + common-mode noise + small candidate noise."""
    rng = np.random.default_rng(seed)
    obs = []
    for _ in range(n_obs):
        mu = rng.normal(0, 1, A.N)
        o = {"_pd": None}
        for kind, cand_sd in (("off", 0.5), ("crn", 0.05)):
            for r in range(sets):
                common = rng.normal(0, 2, (1, 3, 5))
                o[f"{kind}{r}"] = mu[:, None, None] + common + rng.normal(0, cand_sd, (A.N, 3, 5))
        obs.append(o)
    return obs


def test_reference_is_cross_fitted():
    obs = _synthetic_obs(1)
    o = obs[0]
    W = {"off": 1.0, "crn": 1.0}
    ref = A.reference(o, {"crn0"}, W)
    expected = np.mean([o[k].mean((1, 2)) for k in o if not k.startswith("_") and k != "crn0"], axis=0)
    np.testing.assert_allclose(ref, expected)
    # weights only scale kinds against each other
    ref_w = A.reference(o, set(), {"off": 1.0, "crn": 3.0})
    expected_w = (sum(o[f"off{r}"].mean((1, 2)) for r in range(3)) + 3 * sum(o[f"crn{r}"].mean((1, 2)) for r in range(3))) / 12
    np.testing.assert_allclose(ref_w, expected_w)


def test_captured_headroom_bounds():
    obs = _synthetic_obs()
    W = A.ref_weights(obs)

    def oracle(S):  # picks the full-reference argmax: captured == 1
        return int(np.argmax(A.reference(S["_o"], set(), W))), 0, A.N

    def worst(S):
        return int(np.argmin(A.reference(S["_o"], set(), W))), 0, A.N

    best = A.evaluate(obs, oracle, ["crn"], W)
    assert best["n"] == len(obs) * 3
    assert 0.8 < best["captured"] <= 1.0 + 1e-9  # cross-fitted references can rank slightly differently
    assert A.evaluate(obs, worst, ["crn"], W)["captured"] < 0
    # every candidate chosen equally often -> expected captured 0
    rows = [A.evaluate(obs, lambda S, q=q: (q, 0, A.N), ["crn"], W)["captured"] for q in range(A.N)]
    assert np.mean(rows) == pytest.approx(0.0, abs=1e-12)


def test_crn_beats_shifted_on_common_mode_noise():
    obs = _synthetic_obs(n_obs=10, sets=4, seed=1)
    W = A.ref_weights(obs)
    one = [(0, 0)]
    off = A.evaluate(obs, lambda S: A.static(S["off"], one), ["off"], W)
    crn = A.evaluate(obs, lambda S: A.static(S["crn"], one), ["crn"], W)
    assert crn["captured"] > off["captured"]
    d, lo, hi = A.paired_ci(crn, off)
    assert d == pytest.approx(crn["captured"] - off["captured"])
    assert lo <= d <= hi


def test_paired_ci_constant_difference():
    a = {"per_obs": [{"captured": x + 0.1} for x in np.linspace(0, 1, 20)]}
    b = {"per_obs": [{"captured": x} for x in np.linspace(0, 1, 20)]}
    d, lo, hi = A.paired_ci(a, b)
    assert d == pytest.approx(0.1) and lo == pytest.approx(0.1) and hi == pytest.approx(0.1)


def test_states_weigh_equally_with_unequal_set_counts():
    # state 0 has 3 decisions per kind, state 1 only 1: the point estimate must match the per-state CI and
    # paired differences, which weight states equally
    obs = _synthetic_obs(n_obs=2, sets=3, seed=4)
    for k in ("off1", "off2", "crn1", "crn2"):
        del obs[1][k]
    W = {"off": 1.0, "crn": 1.0}
    res = A.evaluate(obs, lambda S: A.static(S["crn"], [(0, 0)]), ["crn"], W)
    assert res["n"] == 4
    assert res["captured"] == pytest.approx(np.mean([x["captured"] for x in res["per_obs"]]))
    assert all("_n" not in x for x in res["per_obs"])


def test_one_step_shifted_sets_are_excluded_with_their_seed_twins():
    # s1off<r> shares seeds with off<r>, so the reference for a decision on s1off<r> must not contain off<r>
    obs = _synthetic_obs(n_obs=1, sets=3, seed=5)
    o = obs[0]
    o["s1off0"] = o["off0"].copy()  # same seeds: identical (q, 0, 0) member
    seen = []
    real = A.reference

    def spy(o_, exclude, weights):
        seen.append(set(exclude))
        return real(o_, exclude, weights)

    A.reference, saved = spy, A.reference
    try:
        A.evaluate(obs, lambda S: A.static(S["s1off"], [(0, 0)], fc=[1] * 3, vc=[1] * 5), ["s1off"],
                   {"off": 1.0, "crn": 1.0})
    finally:
        A.reference = saved
    assert {"s1off0", "off0"} in seen
    # s1crn<r> has its own seeds (base+7000), so crn<r> stays in its reference
    o["s1crn0"] = o["crn0"] + 1.0
    seen.clear()
    A.reference = spy
    try:
        A.evaluate(obs, lambda S: A.static(S["s1crn"], [(0, 0)], fc=[1] * 3, vc=[1] * 5), ["s1crn"],
                   {"off": 1.0, "crn": 1.0})
    finally:
        A.reference = saved
    assert {"s1crn0"} in seen and not any("crn0" in s for s in seen)


def test_official_self_agreement_uses_majority_mean():
    # two shifted sets whose raw means pick different candidates but whose majority_mean picks agree
    o = {"_pd": None}
    base = np.full((A.N, 3, 5), 0.2)
    a, b = base.copy(), base.copy()
    a[1] = 0.0
    a[1].flat[:7] = 1.0   # raw mean of candidate 1 is high, but only 7 of 15 members succeed -> official score 0
    b[2] = 0.0
    b[2].flat[:7] = 1.0
    a[3] += 0.01
    b[3] += 0.01          # candidate 3 is the official choice in both sets
    o.update(off0=a, off1=b, crn0=base.copy(), crn1=base.copy())
    assert a.reshape(A.N, -1).mean(1).argmax() == 1 and b.reshape(A.N, -1).mean(1).argmax() == 2
    noise = A.noise_structure([o, o], {"off": 1.0, "crn": 1.0})
    assert noise["off"]["self_agree"] == 1.0
