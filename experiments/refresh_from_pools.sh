#!/usr/bin/env bash
# Rerun the CPU analyses that need the member-pool .npz files (not in git), then regenerate the paper's numbers and
# figures and show which macros changed. Run on the machine that has outputs/ar5/{pool,heldout,scale}/obs_*.npz
# (the RTX 3090 machine), from the repo root:
#
#   PY=third_party/cosmos-policy/.venv-aloha/bin/python bash experiments/refresh_from_pools.sh
#
# Why: the 3090 AR10 records and the dev/held-out/confirmation allocation JSONs predate the official majority_mean
# rule (see "Provenance and limits" in ARTIFACT.md). This replays them with the current code. Nothing is
# committed; review the diff, then commit outputs/ar5/scale/official_majority.json, the allocation/noise-model JSONs
# and paper/numbers.tex (with the paper source checked out, also paper/figures and paper/openreview.txt).
set -euo pipefail
PY=${PY:-python}
cd "$(dirname "$0")/.."

shopt -s nullglob
for run in pool heldout scale; do
  pools=(outputs/ar5/$run/obs_*.npz)
  [ ${#pools[@]} -gt 0 ] || { echo "outputs/ar5/$run/obs_*.npz not found: run this on the machine with the member pools"; exit 1; }
  echo "outputs/ar5/$run: ${#pools[@]} member pools"
done
pipes=(outputs/ar5/scale/pipe_*.npz)
[ ${#pipes[@]} -gt 0 ] || { echo "outputs/ar5/scale/pipe_*.npz not found"; exit 1; }
shopt -u nullglob

BEFORE=$(mktemp)
cp paper/numbers.tex "$BEFORE"
set -x
$PY experiments/ar10_analysis.py --run scale                               # writes official_majority.json
$PY experiments/ar5_allocation.py --run pool
$PY experiments/ar5_allocation.py --run heldout
$PY experiments/ar5_allocation.py --run scale --runs scale
$PY experiments/ar5_allocation.py --run scale --runs pool heldout scale
$PY experiments/ar5_noise_model.py --run pool
$PY experiments/ar5_noise_model.py --run scale --alloc allocation_scale.json
$PY experiments/paper_numbers.py
[ ! -f experiments/paper_abstract.py ] || $PY experiments/paper_abstract.py >/dev/null   # only with the paper source
$PY experiments/paper_figs.py
set +x

echo
echo "Macros that changed (old -> new):"
diff <(grep -o '\\newcommand{\\[A-Za-z]*}{.*}' "$BEFORE" | sort) \
     <(grep -o '\\newcommand{\\[A-Za-z]*}{.*}' paper/numbers.tex | sort) | grep '^[<>]' || echo "  (none)"
rm -f "$BEFORE"
echo
echo "Expected: the paper_numbers.py warnings about raw-mean official selections are gone; the 3090 AgreeOff /"
echo "RegretRatio (the 45-47% / 26-31% ranges in Section 5.3) may move by a point or two. Next:"
echo "  ./run.sh check   # CPU tests and the numerical macros (--strict)"
echo "  then commit the regenerated summaries and paper/numbers.tex."
