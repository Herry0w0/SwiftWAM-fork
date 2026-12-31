#!/usr/bin/env bash
# End-to-end 2-GPU from-scratch SwiftWAM training pipeline for Galbot G1:
#   Stage 1 WM (2-GPU DDP) -> Stage 2 WM (+ 2 wrists, 2-GPU DDP) -> 2-Seed Flow-IDM (parallel across the 2 GPUs)
set -euo pipefail

: "${DATA:?set DATA to SwiftWAM feature root}"
: "${OUT:?set OUT to run output directory}"
: "${GPU0:?set GPU0 (e.g. 4 or 6)}"
: "${GPU1:?set GPU1 (e.g. 5 or 7)}"
: "${MASTER_PORT:?set MASTER_PORT (e.g. 29504 or 29506)}"

PY=${PY:-/mnt/data3/jiangxirui/uv_envs/swiftwam/bin/python}
TORCHRUN=${TORCHRUN:-/mnt/data3/jiangxirui/uv_envs/swiftwam/bin/torchrun}
REPO=/home/jiangxirui/g1/SwiftWAM
export SWIFTWAM_WEIGHTS=${SWIFTWAM_WEIGHTS:-/mnt/data3/jiangxirui/models/pretrained/swiftwam_weights}
export SWIFTWAM_FEATS_MMAP=1
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1

S1_STEPS=${S1_STEPS:-8000}
S1_WARMUP=${S1_WARMUP:-300}
S1_EMA=${S1_EMA:-0.9985}
S1_LOG=${S1_LOG:-200}
S1_SAVE=${S1_SAVE:-2000}
S1_KEEP=${S1_KEEP:-4000,6000,8000}

S2_STEPS=${S2_STEPS:-3000}
S2_WARMUP=${S2_WARMUP:-150}
S2_EMA=${S2_EMA:-0.998}
S2_LOG=${S2_LOG:-150}
S2_SAVE=${S2_SAVE:-1000}
S2_KEEP=${S2_KEEP:-1500,3000}

IDM_STEPS=${IDM_STEPS:-5500}
IDM_BS=${IDM_BS:-128}
IDM_LR=${IDM_LR:-4e-4}
IDM_LOG=${IDM_LOG:-250}

EXTRA_WM_FLAGS=()
EXTRA_IDM_FLAGS=()
if [ -n "${BAL:-}" ]; then
  EXTRA_WM_FLAGS+=(--bal "$BAL")
  EXTRA_IDM_FLAGS+=(--bal "$BAL")
fi

OUT_BASE="$OUT"
mkdir -p "$OUT_BASE/logs"
cd "$REPO"

echo "=== [1/3] WM Stage 1 on GPUs $GPU0,$GPU1 -> $OUT_BASE/wm_stage1 (steps=$S1_STEPS) ==="
NGPU=2
OUT="$OUT_BASE"
source configs/galbot_g1/wm_stage1.sh
CUDA_VISIBLE_DEVICES="${GPU0},${GPU1}" "$TORCHRUN" \
  --nnodes=1 --nproc_per_node=2 --rdzv_backend=c10d --rdzv_endpoint="127.0.0.1:${MASTER_PORT}" \
  -m swiftwam.train "${ARGS[@]}" \
  --steps "$S1_STEPS" --warmup "$S1_WARMUP" --ema "$S1_EMA" \
  --log "$S1_LOG" --save "$S1_SAVE" --keep "$S1_KEEP" --resume_every 1000 \
  "${EXTRA_WM_FLAGS[@]}" \
  2>&1 | tee "$OUT_BASE/logs/wm_stage1.log"

echo "=== [2/3] WM Stage 2 (+wrists) on GPUs $GPU0,$GPU1 -> $OUT_BASE/wm_stage2 (steps=$S2_STEPS) ==="
OUT="$OUT_BASE"
S1="$OUT_BASE/wm_stage1/ckpt.pt"
source configs/galbot_g1/wm_stage2.sh
CUDA_VISIBLE_DEVICES="${GPU0},${GPU1}" "$TORCHRUN" \
  --nnodes=1 --nproc_per_node=2 --rdzv_backend=c10d --rdzv_endpoint="127.0.0.1:${MASTER_PORT}" \
  -m swiftwam.train "${ARGS[@]}" \
  --steps "$S2_STEPS" --warmup "$S2_WARMUP" --ema "$S2_EMA" \
  --log "$S2_LOG" --save "$S2_SAVE" --keep "$S2_KEEP" --resume_every 500 \
  "${EXTRA_WM_FLAGS[@]}" \
  2>&1 | tee "$OUT_BASE/logs/wm_stage2.log"

echo "=== [3/3] Wrist Flow-IDM (seed 0 on GPU $GPU0, seed 1 on GPU $GPU1 in parallel; steps=$IDM_STEPS, bs=$IDM_BS) ==="
OUT="$OUT_BASE"
S1="$OUT_BASE/wm_stage1/ckpt.pt"
source configs/galbot_g1/idm.sh 0
ARGS_S0=("${ARGS[@]}" --steps "$IDM_STEPS" --bs "$IDM_BS" --lr "$IDM_LR" --log "$IDM_LOG" "${EXTRA_IDM_FLAGS[@]}")

OUT="$OUT_BASE"
S1="$OUT_BASE/wm_stage1/ckpt.pt"
source configs/galbot_g1/idm.sh 1
ARGS_S1=("${ARGS[@]}" --steps "$IDM_STEPS" --bs "$IDM_BS" --lr "$IDM_LR" --log "$IDM_LOG" "${EXTRA_IDM_FLAGS[@]}")

CUDA_VISIBLE_DEVICES="$GPU0" "$PY" -m swiftwam.idm "${ARGS_S0[@]}" > "$OUT_BASE/logs/idm_s0.log" 2>&1 &
PID0=$!
CUDA_VISIBLE_DEVICES="$GPU1" "$PY" -m swiftwam.idm "${ARGS_S1[@]}" > "$OUT_BASE/logs/idm_s1.log" 2>&1 &
PID1=$!

wait "$PID0"
echo "--- IDM seed 0 finished ---"
tail -n 5 "$OUT_BASE/logs/idm_s0.log"
wait "$PID1"
echo "--- IDM seed 1 finished ---"
tail -n 5 "$OUT_BASE/logs/idm_s1.log"

echo "=== ALL 3 STAGES COMPLETE for $OUT_BASE ==="
