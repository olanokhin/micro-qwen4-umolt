#!/bin/zsh
# Learning-rate sweep (bf16 compute, fp32 master weights; runs before 2026-11-29 0:10 were fp32, named *-fp32):
# 50M tokens each, one seed, one run at a time (never two at once: RAM).
#   scripts/sweep_lr.sh 3e-3 5e-3 8e-3               # 5x192 (the base)
#   SHAPE=12x128 scripts/sweep_lr.sh 3e-3 5e-3 8e-3  # other layouts, see the case below
# Adaptive: start with a bracket, add points where the result points.
cd "$(dirname "$0")/.."
PY=${PY:-python}
SHAPE=${SHAPE:-5x192}
case $SHAPE in
  5x192)  SET=() ;;
  12x128) SET=(--set hidden_size=128 --set num_layers=12 --set 'full_attention_layers=[6]' --set gdn_value_heads=2
               --set intermediate_size=384) ;;
  3x256)  SET=(--set hidden_size=256 --set num_layers=3 --set gdn_value_heads=4 --set intermediate_size=768) ;;
  *) echo "unknown SHAPE $SHAPE"; exit 1 ;;
esac
LRS=(${@:-3e-3 1e-3 5e-3})
for LR in ${=LRS}; do
  OUT=runs/lr-$SHAPE-$LR
  [ -f $OUT/eval.json ] && continue
  echo "=== $OUT $(date +%H:%M)"
  PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $OUT --tokens 50e6 --lr $LR "${SET[@]}" > $OUT.log 2>&1 \
    || echo "FAILED $OUT"
  grep -E "final|done" $OUT.log
done
echo "=== sweep done $(date +%H:%M)"
