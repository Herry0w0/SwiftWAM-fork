# Language-blind wrist Flow-IDM (768 x 6, ~127M) on Galbot G1 (46-D proprio + 2 wrists -> 16 x 35-D actions).
# Strictly zero val leakage (NO --trainval).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
SEED_IDM=${1:?seed}
MODULE=swiftwam.idm
S1=${S1:-$OUT/wm_stage1/ckpt.pt}
OUT=$OUT/idm_s$SEED_IDM.pt
ARGS=(--ih 3 --H 8 --d 768 --depth 6
  --wrist 1 --wkeys wl,wr --proprio state46 --cam_drop 0.1,0.1
  --steps 5500 --bs 128 --lr 4e-4 --wd 0.05 --noise 0.1 --fsteps 10 --log 250 --prefetch
  --wm "$S1" --data "$DATA" --h5 "$DATA/h5" --seed "$SEED_IDM" --out "$OUT")
