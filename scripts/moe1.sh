#!/bin/zsh
# MoE on the 5x192 NoPE base (plan V7), 120M tokens, lr 5e-3, seed 0. Base: NoPE 0.5188 (dense MLP 576).
# The active MLP per token stays 576 wide (same weight bytes read per token on the board); total weights grow.
#   e8k2     8 experts of 288, 2 active                        (MLP weights x4)
#   e4k1     4 experts of 576, 1 active                        (x4)
#   e8k1s    a shared expert of 288 + 8 experts of 288, 1 active (x4.5)
#   e16k2    16 experts of 288, 2 active                       (x8)
# SMOKE=1: a few steps of each, to check they run.
cd "$(dirname "$0")/.."
PY=${PY:-python}
typeset -A V
V=(e8k2 "num_experts=8 experts_per_token=2 expert_size=288"
   e4k1 "num_experts=4 experts_per_token=1 expert_size=576"
   e8k1s "num_experts=8 experts_per_token=1 expert_size=288 shared_expert_size=288"
   e16k2 "num_experts=16 experts_per_token=2 expert_size=288")
for NAME in e8k2 e4k1 e8k1s e16k2; do
  SETS=(--set rotary_dim=0); for S in ${=V[$NAME]}; do SETS+=(--set $S); done
  if [ -n "$SMOKE" ]; then
    OUT=runs/smoke-$NAME; rm -rf $OUT
    PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $OUT --tokens 2e5 --eval-every 1e5 \
      --eval-docs 20 --final-docs 20 --warmup 2 "${SETS[@]}" > $OUT.log 2>&1 && echo "ok $NAME $(grep -oE '[0-9.]+K tok/s' $OUT.log | tail -1)" || { echo "FAILED $NAME"; tail -5 $OUT.log; }
    continue
  fi
  OUT=runs/moe-5x192-$NAME
  [ -f $OUT/eval.json ] && continue
  echo "=== $OUT $(date +%H:%M)"
  PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $OUT --tokens 120e6 --lr 5e-3 \
    "${SETS[@]}" > $OUT.log 2>&1 || echo "FAILED $OUT"
  grep -E "final|done" $OUT.log
done
echo "=== moe1 done $(date +%H:%M)"
