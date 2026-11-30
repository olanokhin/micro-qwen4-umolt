#!/bin/zsh
# N-gram layer (plan, V5) on the Muon base: 5x192, NoPE, shared 192 + 24 experts of 192, 2 active, GDN heads 64x64,
# Muon 2.5e-3, 120M, seed 0; without the layer 0.4662 (runs/muon-5x192-s192e24k2-2.5e-3). Tables within the flash
# budget of the board (~6 MB at int8, rows of 16), before layer 1, 2 hash heads per order
# (experiments/ngram-corpus/measure.log):
#   ng23   2-grams 64K + 3-grams 128K rows per head: 384K rows, 6.3 MB
#   ng234  2-grams 32K + 3-grams 64K + 4-grams 64K rows per head: 320K rows, 5.2 MB
cd "$(dirname "$0")/.."
PY=${PY:-python}
typeset -A V
V=(ng23 "ngram_orders=[2,3] ngram_rows=[65536,131072]" ng234 "ngram_orders=[2,3,4] ngram_rows=[32768,65536,65536]")
for NAME in ng23 ng234; do
  SETS=(--set rotary_dim=0 --set num_experts=24 --set experts_per_token=2 --set expert_size=192 --set shared_expert_size=192)
  for S in ${=V[$NAME]}; do SETS+=(--set $S); done
  OUT=runs/ngram-5x192-muon-$NAME
  [ -f $OUT/eval.json ] && continue
  echo "=== $OUT $(date +%H:%M)"
  PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $OUT --tokens 120e6 --lr 5e-3 --opt muon \
    --muon-lr 2.5e-3 "${SETS[@]}" > $OUT.log 2>&1 || echo "FAILED $OUT"
  grep -E "final|done" $OUT.log
done
echo "=== ngram1 done $(date +%H:%M)"
