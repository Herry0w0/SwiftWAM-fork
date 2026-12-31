# Stage 2: warm-start from stage 1, add both current wrist cameras as context (--xin_zero --xtok_last),
# motion-weighted loss (--lw_motion 3 --lw_slot), camera dropout (--cam_drop 0.1,0.1), and Stage-1 1D norm (--norm_from $S1).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
MODULE=swiftwam.train
S1=${S1:-$OUT/wm_stage1/ckpt.pt}
OUT=$OUT/wm_stage2
ARGS=(--data "$DATA" --encoder "${ENC}hwf" --tgt_tok 256 --xin_zero --xtok_last "${WM_COMMON[@]}"
  --n_fut 11 --tgt_offs 1,2,3,4,5,6,7,8,16,24,32
  --lw_motion 3 --lw_slot --cam_drop 0.1,0.1
  --init "$S1" --norm_from "$S1"
  --lr 6e-5 --warmup 100 --ema 0.997 --steps 1700 --log 100 --save 850 --resume_every 500
  --bs "$BS" --accum "$ACC" --out "$OUT")
