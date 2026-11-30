#!/bin/zsh
# N-gram layer, third run (plan, V5): the first grid's {2,3,4} layer (32K + 64K + 64K rows per head; 0.4703 vs 0.4662
# without) trained its table with weight decay, which hits rare rows hardest, and most 4-gram rows are rare.
#   ng234-nowd  orders {2,3,4}, 64K + 64K + 64K rows per head = 384K rows, the same budget as ng23-nowd (0.4638),
#               table without weight decay
# Base: 5x192, NoPE, shared 192 + 24 experts of 192, 2 active, GDN heads 64x64, Muon 2.5e-3, 120M, seed 0.
cd "$(dirname "$0")/.."
PY=${PY:-python}
NAME=ng234-nowd
SETS=(--set rotary_dim=0 --set num_experts=24 --set experts_per_token=2 --set expert_size=192 --set shared_expert_size=192
  --set "ngram_orders=[2,3,4]" --set "ngram_rows=[65536,65536,65536]")
OUT=runs/ngram-5x192-muon-$NAME
[ -f $OUT/eval.json ] && exit 0
echo "=== $OUT $(date +%H:%M)"
PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $OUT --tokens 120e6 --lr 5e-3 --opt muon \
  --muon-lr 2.5e-3 "${SETS[@]}" > $OUT.log 2>&1
RC=$?; [ $RC -ne 0 ] && echo "FAILED $OUT (exit $RC)"
grep -E "final|done" $OUT.log
echo "=== ngram3 done $(date +%H:%M)"
