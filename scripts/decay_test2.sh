#!/bin/zsh
# Decay length, part 2 (plan, section G): is 40% the limit? 5x192, everything ends at 120M tokens, 1 - sqrt shape.
# Main run: the new default, 40% (72M -> 120M); it matches the earlier run up to 72M and should land near its
# 40% sqrt branch (0.5197). Branches at 60M (50% decay) and 48M (60%).
cd "$(dirname "$0")/.."
OUT=runs/decay2-5x192-120M
[ -f $OUT/eval.json ] && exit 0
echo "=== $OUT $(date +%H:%M)"
PYTHONPATH=. ${PY:-python} scripts/train.py --data data-hot/ts2-v4096-w512 \
  --out $OUT --tokens 120e6 --lr 5e-3 --decay-frac 0.4 --decay-shape sqrt \
  --branches 48e6,60e6 --branch-end 120e6 --branch-shapes sqrt \
  > $OUT.log 2>&1 || echo "FAILED $OUT"
grep -E "eval (branch|final)|done" $OUT.log
