#!/bin/zsh
# First grids on the 5x192 base (plan V2-V4), 120M tokens, lr 5e-3, the default schedule (40% sqrt decay), seed 0.
# Base: 0.5217 bpb (3 seeds, +-0.0007); a variant counts on one seed if it moves by more than 0.002.
#   attn13  two full attention layers (1 and 3) instead of one (3); on the board 18.8 tok/s vs 17.6 now
#   key3    GDN key heads = value heads (3 and 3) instead of one key head for all
#   head32  GDN heads 32x32 (state 4x smaller) instead of 64x64
#   nope    attention without RoPE
# SMOKE=1: a few steps of each, to check they run.
cd "$(dirname "$0")/.."
PY=${PY:-python}
typeset -A V
V=(attn13 "full_attention_layers=[1,3]" key3 "gdn_key_heads=3" head32 "gdn_key_dim=32 gdn_value_dim=32" nope "rotary_dim=0")
for NAME in attn13 key3 head32 nope; do
  SETS=(); for S in ${=V[$NAME]}; do SETS+=(--set $S); done
  if [ -n "$SMOKE" ]; then
    OUT=runs/smoke-$NAME; rm -rf $OUT
    PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $OUT --tokens 2e5 --eval-every 1e5 \
      --eval-docs 20 --final-docs 20 --warmup 2 "${SETS[@]}" > $OUT.log 2>&1 && echo "ok $NAME" || { echo "FAILED $NAME"; tail -5 $OUT.log; }
    continue
  fi
  OUT=runs/grid-5x192-$NAME
  [ -f $OUT/eval.json ] && continue
  echo "=== $OUT $(date +%H:%M)"
  PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $OUT --tokens 120e6 --lr 5e-3 \
    "${SETS[@]}" > $OUT.log 2>&1 || echo "FAILED $OUT"
  grep -E "final|done" $OUT.log
done
echo "=== grids1 done $(date +%H:%M)"
