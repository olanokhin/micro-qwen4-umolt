#!/bin/zsh
# GDN head shape on the base of the long run (plan, V4): where the quality of 64x64 heads comes from, the key size
# or the value width. Value width sets most of the weights read per token (v, gate, output projections); the state
# is key x value. Base: 5x192, NoPE, shared 192 + 24 experts of 192, 2 active, 1 key head on 3 value heads,
# Muon 2.5e-3, n-gram {2,3} without decay, 120M, seed 0. 64x64: 0.4638 (ng23-nowd), 32x32: 0.4716 (key3.sh).
#   h64x32  key 64, value 32: weights near 32x32, state half of 64x64
cd "$(dirname "$0")/.."
PY=${PY:-python}
NAME=h64x32
SETS=(--set rotary_dim=0 --set num_experts=24 --set experts_per_token=2 --set expert_size=192 --set shared_expert_size=192
  --set gdn_key_dim=64 --set gdn_value_dim=32 --set "ngram_orders=[2,3]" --set "ngram_rows=[65536,131072]")
OUT=runs/heads-5x192-muon-ng23-$NAME
[ -f $OUT/eval.json ] && exit 0
echo "=== $OUT $(date +%H:%M)"
PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $OUT --tokens 120e6 --lr 5e-3 --opt muon \
  --muon-lr 2.5e-3 "${SETS[@]}" > $OUT.log 2>&1
RC=$?; [ $RC -ne 0 ] && echo "FAILED $OUT (exit $RC)"
grep -E "final|done" $OUT.log
echo "=== heads done $(date +%H:%M)"
