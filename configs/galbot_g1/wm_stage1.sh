# Stage 1: world model on head camera + language from scratch (11 slots: dense t+1..t+8 + sparse 16,24,32).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
MODULE=swiftwam.train
OUT=$OUT/wm_stage1
ARGS=(--data "$DATA" --encoder "$ENC" "${WM_COMMON[@]}"
  --n_fut 11 --tgt_offs 1,2,3,4,5,6,7,8,16,24,32
  --lr 3e-4 --warmup 300 --ema 0.9985 --steps 6800 --log 200 --save 1700 --resume_every 1000
  --bs "$BS" --accum "$ACC" --out "$OUT")
