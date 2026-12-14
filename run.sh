#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-cpu}
py=.venv/bin/python
gpu=third_party/cosmos-policy/.venv-aloha/bin/python
case "$mode" in
  cpu|check|figures)
    [[ -x $py ]] || { echo "Run ./build.sh first." >&2; exit 2; }
    export MPLBACKEND=Agg
    case "$mode" in
      check)
        "$py" -m pytest -q tests
        "$py" experiments/paper_numbers.py --check --strict
        ;;
      figures) "$py" experiments/paper_figs.py --portable ;;
      cpu) "$py" experiments/replay.py ;;
    esac ;;
  smoke|factorial|confirm|controls)
    [[ -x $gpu ]] || { echo "Run ./build.sh gpu on a CUDA host first." >&2; exit 2; }
    # Never mix new measurements with archived runs.
    tag=rerun_${mode}_${2:-$(date +%Y%m%d_%H%M%S)}
    [[ "$tag" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Invalid run label' >&2; exit 2; }
    echo "Run tag $tag"
    if [[ $mode == factorial ]]; then
      exec "$gpu" experiments/ar15_aloha_factorial.py --run "$tag" --n 10 --legacy-order
    fi
    args=(--start 40 --n-obs 140)
    if [[ $mode == smoke ]]; then args=(--start 40 --n-obs 41 --pool-sets off0,off1,crn0 --no-n16); fi
    if [[ $mode == controls ]]; then args+=(--pool-sets off0,off1,crn0 --no-n16); fi
    "$gpu" experiments/ar10_aloha_scale.py --run "${tag}_scale" "${args[@]}"
    "$gpu" experiments/ar10_analysis.py --run "${tag}_scale"
    if [[ $mode == controls || $mode == confirm ]]; then
      "$gpu" experiments/ar13_aloha_share_ablation.py --run "${tag}_split" --ar10-run "${tag}_scale" --start 40 --n-obs 140 --split-control
    fi
    if [[ $mode == controls ]]; then
      "$gpu" experiments/ar16_aloha_baselines.py --run "$tag" --reference-run "${tag}_scale" --suite matched --start 40 --n-states 100
      "$gpu" experiments/control_analysis.py --tag "$tag"
    fi ;;
  *) echo 'usage: ./run.sh [cpu|check|figures|smoke|factorial|confirm|controls] [run_label]' >&2; exit 2 ;;
esac
