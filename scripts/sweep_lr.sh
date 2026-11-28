#!/bin/zsh
# Learning-rate sweep on the 5x192 base: 50M tokens each, one seed, one run at a time (never two at once: RAM).
cd "$(dirname "$0")/.."
PY=${PY:-python}
for LR in 3e-3 1e-3 5e-3 2e-3 8e-3; do
  OUT=runs/lr-5x192-$LR
  [ -f $OUT/eval.json ] && continue
  echo "=== $OUT $(date +%H:%M)"
  PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $OUT --tokens 50e6 --lr $LR > $OUT.log 2>&1 \
    || echo "FAILED $OUT"
  grep -E "final|done" $OUT.log
done
echo "=== sweep done $(date +%H:%M)"
