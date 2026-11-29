#!/bin/zsh
# Decay length and shape (plan, section G): 5x192, every variant ends at the same budget, 120M tokens.
# Main run: linear decay over the last 20% (96M -> 120M). Branches from the same run at 72M (40% decay), 84M (30%),
# 96M (20%, the same as the main run but on its own batches: a measure of the data noise), each linear and 1 - sqrt;
# all branches at one point read the same batches.
cd "$(dirname "$0")/.."
OUT=runs/decay-5x192-120M
[ -f $OUT/eval.json ] && exit 0
echo "=== $OUT $(date +%H:%M)"
PYTHONPATH=. ${PY:-python} scripts/train.py --data data-hot/ts2-v4096-w512 \
  --out $OUT --tokens 120e6 --lr 5e-3 --branches 72e6,84e6,96e6 --branch-end 120e6 --branch-shapes linear,sqrt \
  > $OUT.log 2>&1 || echo "FAILED $OUT"
grep -E "eval (branch|final)|done" $OUT.log
