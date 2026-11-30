#!/bin/zsh
# Vocabulary (plan, V12): 5x192 NoPE dense, lr 5e-3, seed 0, the same text as the 4096 base (grid-5x192-nope:
# 120M tokens x 4.039 bytes = 485 MB): 2048 at 3.732 bytes per token -> 129.9M tokens, 3072 at 3.927 -> 123.4M.
# Then all three on the same held-out stories (scripts/eval_common.py).
cd "$(dirname "$0")/.."
PY=${PY:-python}
for V in "2048 2080 129.9e6" "3072 3104 123.4e6"; do
  T=(${=V})
  OUT=runs/vocab-5x192-v${T[1]}
  [ -f $OUT/eval.json ] && continue
  echo "=== $OUT $(date +%H:%M)"
  PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v${T[1]}-w512 --out $OUT --tokens ${T[3]} --lr 5e-3 \
    --set rotary_dim=0 --set vocab_size=${T[2]} > $OUT.log 2>&1 || echo "FAILED $OUT"
  grep -E "final|done" $OUT.log
done
PYTHONPATH=.:scripts $PY scripts/eval_common.py runs/vocab-5x192-v2048 runs/vocab-5x192-v3072 runs/grid-5x192-nope --docs 5000
echo "=== vocab1 done $(date +%H:%M)"
