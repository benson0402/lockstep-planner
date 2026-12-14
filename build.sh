#!/usr/bin/env bash
# CPU replay is self-contained apart from the Python packages.
set -euo pipefail
cd "$(dirname "$0")"
case ${1:-cpu} in
  cpu)
    if command -v uv >/dev/null 2>&1; then
      if [[ ! -x .venv/bin/python ]]; then uv venv --python "${PYTHON:-3.12}" .venv; fi
      uv pip install --python .venv/bin/python -r tests/requirements.txt
    else
      "${PYTHON:-python3}" -m venv .venv
      .venv/bin/python -m pip install -r tests/requirements.txt
    fi
    .venv/bin/python -m compileall -q experiments tests
    ;;
  gpu)
    [[ $(uname -s) == Linux ]] || { echo "GPU reproduction needs Linux and NVIDIA CUDA." >&2; exit 2; }
    command -v uv >/dev/null || { echo "Install uv (tested upstream with 0.8.12)." >&2; exit 2; }
    git submodule update --init third_party/cosmos-policy
    cd third_party/cosmos-policy
    [[ $(git rev-parse HEAD) == 18a2accadf4e7a3531e56754102af5a24d2316da ]] || exit 1
    UV_PROJECT_ENVIRONMENT=.venv-aloha uv sync --frozen --extra cu128 --group aloha --python 3.10
    .venv-aloha/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
    ;;
  *) echo "usage: ./build.sh [cpu|gpu]" >&2; exit 2 ;;
esac
