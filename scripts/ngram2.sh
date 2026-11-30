#!/bin/zsh
# N-gram layer, second grid (plan, V5): the first grid's {2,3} layer (64K + 128K rows per head, 2 heads, 16 dims,
# before layer 1; 0.4666 vs 0.4662 without) trained its table with AdamW weight decay 0.1, which wipes rows that get
# a gradient rarely; the original (Qwen3.8-Flash-Next) keeps the table on Adam without decay. scripts/train.py now
# never decays the table.
#   ng23-nowd  the same layer, table without weight decay
#   ng23-full  + the rest of the original PLE layer: context before the story start is <|endoftext|>, gate
#              sigmoid(sign sqrt), short depthwise conv 4 with dilation 3 on the gated value, key/value on Muon
# Base: 5x192, NoPE, shared 192 + 24 experts of 192, 2 active, GDN heads 64x64, Muon 2.5e-3, 120M, seed 0.
cd "$(dirname "$0")/.."
PY=${PY:-python}
NG="ngram_orders=[2,3] ngram_rows=[65536,131072]"
typeset -A V
V=(ng23-nowd "$NG" ng23-full "$NG ngram_pad=true ngram_sqrt_gate=true ngram_conv=4 ngram_muon=true")
for NAME in ng23-nowd ng23-full; do
  SETS=(--set rotary_dim=0 --set num_experts=24 --set experts_per_token=2 --set expert_size=192 --set shared_expert_size=192)
  for S in ${=V[$NAME]}; do SETS+=(--set $S); done
  OUT=runs/ngram-5x192-muon-$NAME
  [ -f $OUT/eval.json ] && continue
  echo "=== $OUT $(date +%H:%M)"
  PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $OUT --tokens 120e6 --lr 5e-3 --opt muon \
    --muon-lr 2.5e-3 "${SETS[@]}" > $OUT.log 2>&1
  RC=$?; [ $RC -ne 0 ] && echo "FAILED $OUT (exit $RC)"
  grep -E "final|done" $OUT.log
done
echo "=== ngram2 done $(date +%H:%M)"
