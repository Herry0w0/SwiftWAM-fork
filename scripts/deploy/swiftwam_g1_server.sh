#!/usr/bin/env bash
# One-click SwiftWAM GPU policy server launcher for Galbot G1 (SANAROBT binary protocol).
#
# Usage:
#   # 1. Default fast async profile (GPU 4, port 8000, P=6, d=4, fsteps=4, blend=3, 3-seed IDM):
#   bash scripts/deploy/swiftwam_g1_server.sh
#
#   # 2. Ultra-smooth profile (P=8, d=4, fsteps=10, blend=3, JerkRatio~1.06):
#   bash scripts/deploy/swiftwam_g1_server.sh --profile smooth
#
#   # 3. Custom GPU / port / torch.compile:
#   GPU=5 PORT=8001 bash scripts/deploy/swiftwam_g1_server.sh --profile smooth --compile

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PY="${SWIFTWAM_PYTHON:-/mnt/data3/jiangxirui/conda_envs/sana-robot/bin/python}"
GPU="${GPU:-${CUDA_VISIBLE_DEVICES:-4}}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
RUN_DIR="${SWIFTWAM_RUN_DIR:-/mnt/data3/jiangxirui/train_outputs/swiftwam_move_packages_apart_156_5}"
DATA_ROOT="${SWIFTWAM_DATA_ROOT:-/mnt/data3/jiangxirui/datasets/swiftwam_roots/move_the_packages_apart_156_5}"
WEIGHTS_DIR="${SWIFTWAM_WEIGHTS:-/mnt/data3/jiangxirui/models/pretrained/swiftwam_weights}"

# Check if caller already specified --host / --port / --run-dir / --wm-data
HAS_HOST=0
HAS_PORT=0
HAS_RUN=0
HAS_DATA=0
for arg in "$@"; do
    case "${arg}" in
        --host|--host=*) HAS_HOST=1 ;;
        --port|--port=*) HAS_PORT=1 ;;
        --run-dir|--run-dir=*) HAS_RUN=1 ;;
        --wm-data|--wm-data=*) HAS_DATA=1 ;;
    esac
done

DEFAULT_ARGS=()
[ "${HAS_HOST}" -eq 0 ] && DEFAULT_ARGS+=(--host "${HOST}")
[ "${HAS_PORT}" -eq 0 ] && DEFAULT_ARGS+=(--port "${PORT}")
[ "${HAS_RUN}" -eq 0 ] && DEFAULT_ARGS+=(--run-dir "${RUN_DIR}")
[ "${HAS_DATA}" -eq 0 ] && DEFAULT_ARGS+=(--wm-data "${DATA_ROOT}")

export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export SWIFTWAM_WEIGHTS="${WEIGHTS_DIR}"
export HF_HOME="${HF_HOME:-/mnt/data3/jiangxirui/.cache/huggingface}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

echo "[SwiftWAM Server] GPU=${CUDA_VISIBLE_DEVICES} | run=${RUN_DIR} | python=${PY}" >&2
cd "${REPO_ROOT}"
exec "${PY}" -m deploy.galbot_g1.server "${DEFAULT_ARGS[@]}" "$@"
