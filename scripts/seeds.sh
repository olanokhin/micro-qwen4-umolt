#!/bin/zsh
# Seed noise of the working base (plan, section G, step 4): 5x192, 120M tokens, lr 5e-3, the default decay
# (40%, 1 - sqrt). Seed 0 is runs/decay2-5x192-120M (same recipe, its branches do not touch the main run): 0.5218.
# The seed changes both the initial weights and the order of the batches.
cd "$(dirname "$0")/.."
PY=${PY:-python}
SEEDS=(${@:-1 2})
for SEED in ${=SEEDS}; do
  OUT=runs/base-5x192-120M-s$SEED
  [ -f $OUT/eval.json ] && continue
  echo "=== $OUT $(date +%H:%M)"
  PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $OUT --tokens 120e6 --lr 5e-3 \
    --seed $SEED > $OUT.log 2>&1 || echo "FAILED $OUT"
  grep -E "eval final|done" $OUT.log
done
echo "=== seeds done $(date +%H:%M)"
