#!/bin/zsh
# Long MoE runs (plan, V7): the whole corpus (514M tokens, one pass), 5x192, NoPE, shared 192 + 24 experts of 192,
# 2 active, lr 5e-3, the default schedule (40% 1 - sqrt decay), seed 0.
#   h32  GDN heads 32x32 (3 value heads): the board candidate (+14% speed, ~80 KB of SRAM)
#   h64  GDN heads 64x64: what the 32x32 heads cost after a long training
cd "$(dirname "$0")/.."
PY=${PY:-python}
typeset -A V
V=(h32 "gdn_key_dim=32 gdn_value_dim=32" h64 "")
for NAME in h32 h64; do
  SETS=(--set rotary_dim=0 --set num_experts=24 --set experts_per_token=2 --set expert_size=192 --set shared_expert_size=192)
  for S in ${=V[$NAME]}; do SETS+=(--set $S); done
  OUT=runs/long-moe-s192e24-$NAME
  [ -f $OUT/eval.json ] && continue
  echo "=== $OUT $(date +%H:%M)"
  PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $OUT --tokens 514e6 --lr 5e-3 \
    "${SETS[@]}" > $OUT.log 2>&1 || echo "FAILED $OUT"
  grep -E "final|done" $OUT.log
done
echo "=== long1 done $(date +%H:%M)"
