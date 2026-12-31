# SwiftWAM zero-leakage recipe for bimanual Galbot G1 (head + 2 wrists, 46-D proprio, 35-D action).
# Adapted from configs/robotwin/common.sh & docs/DATA.md ("Your own robot or dataset"):
#   - NO --trainval (strictly zero leakage of split==1 held-out validation episodes!)
#   - NO --canon_slot (no synthetic clean/randomized pairs on real-robot trajectories)
: "${DATA:?set DATA to a feature root}"
OUT=${OUT:-$RUN_ROOT/galbot_g1}
ENC=${ENC:-dinov2_vits14}
TEXT=${TEXT:-flan-t5-large_para64}
WM_COMMON=(--text "$TEXT" --mode abs --K 4 --delta 1
  --d 1024 --depth 12 --heads 16 --ctx_depth 2 --head_w 1024
  --alpha 13 --p_uni 0.3 --p_drop 0.1 --txt_noise 0.3
  --roll 0.5 --roll_sort --hw 0.5 --far_clamp 8
  --wd 0.01 --compile --prefetch --seed "${SEED:-0}")
# Global WM batch 64 = NGPU * BS * ACC
ACC=${ACC:-2}
(( 64 % (NGPU * ACC) == 0 )) || { echo "NGPU*ACC must divide 64" >&2; exit 2; }
BS=$((64 / NGPU / ACC))
export SWIFTWAM_FEATS_MMAP=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_DEFAULT_FP_FUSION=1
