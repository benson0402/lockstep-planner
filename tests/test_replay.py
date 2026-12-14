"""Regression checks for the archived decisions, coverage and run wrappers."""
import subprocess
import json
import pytest
import numpy as np
from conftest import ROOT
from ar16_aloha_baselines import FWD, MATCHED
import replay


@pytest.fixture(scope="module")
def results():
    return replay.report()


def test_replay_noise_and_cost(results):
    assert results["forwards"] == [488, 128]
    assert all(FWD[m] == 128 for m in MATCHED)
    assert results["reduction"] == pytest.approx(.92272915)
    np.testing.assert_allclose(results["replay_C"], [.656895, .940552], atol=.000001)


def test_timing_and_accuracy_are_separate_experiments(results):
    for name, speed, control in [("RTX 3090", 5.283, 4.615), ("RTX 5090", 5.191, 4.536), ("H100", 5.111, 4.235)]:
        g = results["gpu"][name]
        assert g["speedup"] == pytest.approx(speed, abs=.0006)
        assert g["ar15_vs_shared"] == pytest.approx(control, abs=.0006)
        assert g["ar13_exact"] == 100
        assert g["speedup_ci95"][0] < g["speedup"] < g["speedup_ci95"][1]
    assert results["control_3090_official_C"] == pytest.approx(.6549828)


def test_budget_and_share_controls(results):
    e2 = results["matched"]
    assert e2["n_states"] == 100
    assert e2["paired"]["crn_2x1-independent_2x1"]["mean"] == pytest.approx(.205559425)
    assert e2["paired"]["crn_halving-crn_2x1"]["ci"][0] > 0
    e1 = replay.read("rb1/l3090rb/summary.json")["e1_split_control"]
    s = e1["all"]
    assert s["n_decisions"] == 400 and s["changed_share_vs_split"] == .2675
    # outside the reference row, the 1+7 split reproduces the 8-row batch bitwise in every decision
    assert e1["rowwise_split_vs_noshare"] == {"n_decisions": 400, "rows_1_7_bitwise_equal": 400, "row0_differs": 398}


def test_reject_duplicate_state(tmp_path, monkeypatch):
    p = tmp_path / "ar5" / "bad"
    p.mkdir(parents=True)
    payload = [json.dumps({"id": k}) for k in sorted(replay.IDS)]
    (p / "pipeline.jsonl").write_text("\n".join(payload + payload[:1]))
    monkeypatch.setattr(replay, "DATA", tmp_path)
    with pytest.raises(ValueError, match="duplicate"):
        replay.rows("bad")


@pytest.mark.parametrize("script", ["./build.sh", "./run.sh"])
def test_invalid_mode(script):
    proc = subprocess.run([script, "unknown"], cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 2
    assert "usage:" in proc.stderr
