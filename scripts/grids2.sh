#!/bin/zsh
# Checks of the first grids (plan V2, V3): key = value heads and NoPE together, and a second seed of each.
# Seed 0 (grids1): key3 0.5151, nope 0.5188, base 0.5217 +- 0.0007.
#   key3nope  both changes, seed 0
#   key3 s1, nope s1  second seeds
# SMOKE=1: a few steps of each, to check they run.
cd "$(dirname "$0")/.."
PY=${PY:-python}
typeset -A V
V=(key3nope "gdn_key_heads=3 rotary_dim=0 --seed 0" key3-s1 "gdn_key_heads=3 --seed 1" nope-s1 "rotary_dim=0 --seed 1")
for NAME in key3nope key3-s1 nope-s1; do
  SEED=${V[$NAME]##*--seed }; SPEC=${V[$NAME]% --seed *}
  SETS=(--seed $SEED); for S in ${=SPEC}; do SETS+=(--set $S); done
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
echo "=== grids2 done $(date +%H:%M)"
