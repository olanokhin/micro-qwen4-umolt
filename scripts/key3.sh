#!/bin/zsh
# GDN key heads on the base of the long run (plan, V2): key = value heads (3 and 3) gave -0.0066 on the old base
# (dense, AdamW, RoPE, heads 64x64, 120M, seed 0); never checked since. Base here = the next long run at 120M:
# 5x192, NoPE, shared 192 + 24 experts of 192, 2 active, GDN heads 32x32, Muon 2.5e-3, n-gram {2,3} without decay.
#   h32-key1  1 key head for the 3 value heads (as now)
#   h32-key3  3 key heads (q and k 32 -> 96 per GDN layer, ~+100K parameters; state size unchanged)
cd "$(dirname "$0")/.."
PY=${PY:-python}
typeset -A V
V=(h32-key1 "" h32-key3 "gdn_key_heads=3")
for NAME in h32-key1 h32-key3; do
  SETS=(--set rotary_dim=0 --set num_experts=24 --set experts_per_token=2 --set expert_size=192 --set shared_expert_size=192
    --set gdn_key_dim=32 --set gdn_value_dim=32 --set "ngram_orders=[2,3]" --set "ngram_rows=[65536,131072]")
  for S in ${=V[$NAME]}; do SETS+=(--set $S); done
  OUT=runs/key-5x192-muon-ng23-$NAME
  [ -f $OUT/eval.json ] && continue
  echo "=== $OUT $(date +%H:%M)"
  PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $OUT --tokens 120e6 --lr 5e-3 --opt muon \
    --muon-lr 2.5e-3 "${SETS[@]}" > $OUT.log 2>&1
  RC=$?; [ $RC -ne 0 ] && echo "FAILED $OUT (exit $RC)"
  grep -E "final|done" $OUT.log
done
echo "=== key3 done $(date +%H:%M)"
