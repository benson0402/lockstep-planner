"""Check numerical macros and every paper plot against the archived measurements."""

import os
import subprocess
import sys

import pytest

from conftest import ROOT

import paper_numbers as PN

TODO_ = PN.TODO_MARK

def _read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return f.read()


def test_no_todo_placeholders_in_numbers():
    assert PN.TODO_MARK not in _read("paper/numbers.tex")


def test_carry_over_keeps_previous_order(monkeypatch):
    old = "\n".join([PN.HEADER, r"\newcommand{\A}{\ensuremath{1}}", r"\newcommand{\B}{\ensuremath{2}}",
                     r"\newcommand{\C}{\ensuremath{3}}"]) + "\n"
    new = [("A", r"\newcommand{\A}{\ensuremath{1}}"), ("C", r"\newcommand{\C}{\ensuremath{3}}")]
    monkeypatch.setattr(PN, "CARRY_OK", set())
    assert PN.carry_over(new, old) == (new, [])  # nothing registered as missing: B was removed on purpose
    monkeypatch.setattr(PN, "CARRY_OK", {"B"})
    out, carried = PN.carry_over(new, old)
    assert [n for n, _ in out] == ["A", "B", "C"] and carried == ["B"]
    todo = [("A", r"\newcommand{\A}{\textcolor{red}{[A]}}"), ("C", r"\newcommand{\C}{\ensuremath{3}}")]
    out, carried = PN.carry_over(todo, old)  # A is not registered: its TODO stays and the check fails
    assert TODO_ in out[0][1] and carried == ["B"]
    monkeypatch.setattr(PN, "CARRY_OK", {"A", "B"})
    out, carried = PN.carry_over(todo, old)
    assert out[0][1] == r"\newcommand{\A}{\ensuremath{1}}" and set(carried) == {"A", "B"}


def test_numbers_tex_is_up_to_date():
    """Same as `python experiments/paper_numbers.py --check`: numbers.tex matches what outputs/ produce."""
    r = subprocess.run([sys.executable, "experiments/paper_numbers.py", "--check", "--strict"], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]


def test_figures_draw_without_tex(monkeypatch):
    """Every figure function runs on the tracked outputs and keeps its print width (PPoPP: fonts >= 8 pt only hold if
    the figure is drawn at column or text width and included unscaled). Saving needs TeX (pgf), so it is stubbed;
    drawing with Agg still exercises data loading, plotting, and layout."""
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    import paper_figs as PF

    made = {}

    def fake_save(fig, name):
        fig.canvas.draw()
        made[name] = tuple(round(x, 3) for x in fig.get_size_inches())
        plt.close(fig)

    monkeypatch.setattr(PF, "save", fake_save)
    monkeypatch.chdir(ROOT)
    for fn in PF.FIGS.values():
        fn()  # raises if an input file is missing (main() would only print "skip")
    assert set(made) == {"fig_compute", "fig_noise_model", "fig_frontier", "fig_latency", "fig_determinism",
                         "fig_scaling", "fig_per_state"}
    for name, (w, _) in made.items():
        assert w in (PF.COL, PF.FULL), (name, w)


PAPER = "paper/ppopp/main.tex"
needs_paper = pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, PAPER)), reason="no paper source in this checkout")


@needs_paper
def test_every_number_macro_in_the_paper_is_defined():
    """A macro that looks like a numbers.tex name but is not defined is a typo or a dropped input (for example the
    RTX 5090 kernel-trace macros that this release no longer generates)."""
    import re
    tex = _read(PAPER) + _read("paper/ppopp/authors.tex")
    defined = {n for n, _ in PN.parse_macros(_read("paper/numbers.tex"))} | set(re.findall(r"\\newcommand\{\\(\w+)\}", tex))
    generated_style = re.compile(r"^(Bw|Hp|Tab|Ps|Pss|Iid|Ref|Lat|Rc|Flip|Fact|Act|Fut|Nm|Det|Share|Agree|Regret|"
                                 r"Review|Ete|Repro|Conf|All|Dev|Held|Task|Replay|Istar|Gemm|Util|Tput|Ms|Batch|Mb|Split|"
                                 r"Shift|T[A-Z]|Speed|Gain|GpuHours|Cudnn|Reseed|Est|AMinus|Cap|Canon|Official|Fwd|Sixteen|Snr)")
    used = set(re.findall(r"\\([A-Za-z]+)", tex))
    missing = sorted(n for n in used if generated_style.match(n) and n not in defined)
    assert not missing, f"undefined macros in {PAPER}: {missing}"


@needs_paper
def test_openreview_abstract_is_up_to_date():
    """paper/openreview.txt (plain-text title, keywords, abstract for the submission form) matches main.tex."""
    r = subprocess.run([sys.executable, "experiments/paper_abstract.py", "--check"], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
