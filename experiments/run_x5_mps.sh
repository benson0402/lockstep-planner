#!/bin/bash
# X5：在 CUDA MPS 下限制 active thread percentage（也就是可用的 SM 比例），跑一次 x5_aloha_smcount.py。
# 用法：bash experiments/run_x5_mps.sh <run> <percent> <tag> [其他 x5 參數]
#   bash experiments/run_x5_mps.sh local3090 50 mps50
# 只有設了同一個 CUDA_MPS_PIPE_DIRECTORY 的 process 會走 MPS，其他 CUDA 程式不受影響。
# MPS 的 control socket 路徑要短於 108 字元，所以預設放在 repo 根目錄的 .mps/（已在 .gitignore）。
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
RUN=$1; PCT=$2; TAG=$3; shift 3
AL=$ROOT/third_party/cosmos-policy/.venv-aloha/bin/python
MPS_DIR=${X5_MPS_DIR:-$ROOT/.mps}
export CUDA_MPS_PIPE_DIRECTORY=$MPS_DIR/pipe
export CUDA_MPS_LOG_DIRECTORY=$MPS_DIR/log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d
trap 'echo quit | nvidia-cuda-mps-control' EXIT
CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$PCT HF_HUB_OFFLINE=1 "$AL" "$ROOT/experiments/x5_aloha_smcount.py" \
  --run "$RUN" --tag "$TAG" "$@"
