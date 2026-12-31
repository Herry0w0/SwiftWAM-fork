#!/usr/bin/env bash
# End-to-end 1-GPU SwiftWAM training & zero-leakage 5-ep held-out evaluation on GPU 4.
#   Stage 1 WM (8,400 steps, ~7.7 ep) -> Stage 2 WM (+2 wrists, 2,200 steps, ~2.0 ep)
#   -> 3-Seed Wrist Flow-IDM (s0, s1, s2; 5,500 steps ≈ 10.1 ep each) -> Full Eval (2-seed ablations + 3-seed)
set -euo pipefail

PY=/mnt/data3/jiangxirui/conda_envs/sana-robot/bin/python
REPO=/home/jiangxirui/g1/SwiftWAM
DATA="/mnt/data3/jiangxirui/datasets/swiftwam_roots/move_the_packages_apart_156_5"
SPLIT="/mnt/data3/jiangxirui/datasets/galbot_g1_move_packages_apart_split_156_5.json"
OUT_BASE="/mnt/data3/jiangxirui/train_outputs/swiftwam_move_packages_apart_156_5"

export CUDA_VISIBLE_DEVICES=4
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export HF_HOME=/mnt/data3/jiangxirui/.cache/huggingface
export SWIFTWAM_WEIGHTS=/mnt/data3/jiangxirui/models/pretrained/swiftwam_weights
export SWIFTWAM_FEATS_MMAP=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TRITON_DEFAULT_FP_FUSION=1
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1

mkdir -p "${OUT_BASE}/logs"
cd "${REPO}"

# Official single-GPU batch parity: NGPU=1, ACC=4 -> bs=16 x accum=4 = global batch 64 (46-47 GiB compiled)
NGPU=1
ACC=4

echo "=== [1/4] SwiftWAM WM Stage 1 on GPU 4 (8,400 steps, bs=16x4=64, --compile) ==="
date
OUT="${OUT_BASE}"
source configs/galbot_g1/wm_stage1.sh
"${PY}" -m swiftwam.train "${ARGS[@]}" \
  --steps 8400 --warmup 300 --ema 0.9985 \
  --log 200 --save 2100 --keep 4200,6300,8400 --resume_every 1000 \
  2>&1 | tee -a "${OUT_BASE}/logs/wm_stage1.log"

echo "=== [2/4] SwiftWAM WM Stage 2 (+2 wrists) on GPU 4 (2,200 steps, bs=16x4=64, --compile) ==="
date
OUT="${OUT_BASE}"
S1="${OUT_BASE}/wm_stage1/ckpt.pt"
source configs/galbot_g1/wm_stage2.sh
"${PY}" -m swiftwam.train "${ARGS[@]}" \
  --steps 2200 --warmup 150 --ema 0.997 \
  --log 100 --save 1100 --keep 1100,2200 --resume_every 500 \
  2>&1 | tee -a "${OUT_BASE}/logs/wm_stage2.log"

echo "=== [3/4] SwiftWAM Wrist Flow-IDM 3 Seeds (s0, s1, s2; 5,500 steps each, bs=128) ==="
for s in 0 1 2; do
  echo "--- Training IDM seed ${s} ---"
  date
  OUT="${OUT_BASE}"
  S1="${OUT_BASE}/wm_stage1/ckpt.pt"
  source configs/galbot_g1/idm.sh "${s}"
  "${PY}" -m swiftwam.idm "${ARGS[@]}" \
    --steps 5500 --bs 128 --lr 4e-4 --log 250 --save_every 2000 \
    2>&1 | tee -a "${OUT_BASE}/logs/idm_s${s}.log"
done

echo "=== [4/4] SwiftWAM Held-Out 5-Episode Offline Evaluation (2-seed full ablations + 3-seed) ==="
date
"${PY}" scripts/eval_galbot_g1_swiftwam.py \
  --name b1 \
  --root "${DATA}" \
  --split "${SPLIT}" \
  --run_dir "${OUT_BASE}" \
  --out_json "${OUT_BASE}/eval_val5_swiftwam_full.json" \
  2>&1 | tee -a "${OUT_BASE}/logs/eval_full.log"

"${PY}" scripts/eval_galbot_g1_swiftwam_ens3.py \
  --root "${DATA}" \
  --split "${SPLIT}" \
  --run_dir "${OUT_BASE}" \
  --out_json "${OUT_BASE}/eval_val5_swiftwam_ens3.json" \
  2>&1 | tee -a "${OUT_BASE}/logs/eval_ens3.log"

echo "=== SwiftWAM PIPELINE COMPLETE ==="
date
