#!/bin/zsh
# Loops, first grid (plan, V6; MoLT-KV, arXiv 2611.34923), DRAFT: base = the winner of the long run
# (NG=1: with the n-gram layer {2,3}, else without). 5x192, NoPE, layers GDN 0-2, attention 3, GDN 4; shared 192 +
# 24 experts of 192, 2 active, GDN heads 32x32, 1 key head, Muon 2.5e-3, 120M, seed 0.
# Every loop restarts from the embeddings; the attention layer of loops 2+ reads memory keys/values projected from
# the previous loop's output at j < t plus its own key/value at t. Generation: one pass per token, so the board
# cost is only the memory projections (~25K parameters). Training costs `loops` times more.
#   l2       2 loops, loss 1:1, memory from the final output
#   l2w12    2 loops, loss 1:2 (MoLT code default)
#   l3       3 loops, loss 1:1:1
#   l2x3     2 loops, memory from the output after layer 3 (right after attention, before the last GDN layer)
#   res2     plain loop by the residual stream, 2 loops (reference: 2 passes per token on the board)
# Base without loops at 120M: NG=1 runs/key-5x192-muon-ng23-h32-key1 (0.4716); NG=0 runs base-h32 here.
# The final eval also unrolls 4 and 8 loops: generation is the recurrence in token order, which the unroll
# approaches; the 8-loop bpb is the one to compare.
# SMOKE=1: a few steps of each, to check they run.
cd "$(dirname "$0")/.."
PY=${PY:-python}
BASE=(--set rotary_dim=0 --set num_experts=24 --set experts_per_token=2 --set expert_size=192 --set shared_expert_size=192
  --set gdn_key_dim=32 --set gdn_value_dim=32)
TAG=h32
if [ "${NG:-1}" = 1 ]; then BASE+=(--set "ngram_orders=[2,3]" --set "ngram_rows=[65536,131072]"); TAG=h32-ng23; fi
typeset -A V
V=(base-h32 "" l2 "loops=2" l2w12 "loops=2 loop_weights=[1,2]" l3 "loops=3" l2x3 "loops=2 loop_exit=3"
   res2 "loops=2 loop_mode=residual")
NAMES=(l2 l2w12 l3 l2x3 res2)
[ "${NG:-1}" = 1 ] || NAMES=(base-h32 $NAMES)
for NAME in $NAMES; do
  SETS=($BASE); for S in ${=V[$NAME]}; do SETS+=(--set $S); done
  if [ -n "$SMOKE" ]; then
    OUT=runs/smoke-loops-$NAME; rm -rf $OUT
    PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $OUT --tokens 2e5 --eval-every 1e5 \
      --eval-docs 20 --final-docs 20 --warmup 2 --batch 4 --opt muon --muon-lr 2.5e-3 "${SETS[@]}" > $OUT.log 2>&1 \
      && echo "ok $NAME $(grep -E 'final|loops' $OUT.log | tr '\n' ' ')" || { echo "FAILED $NAME"; tail -5 $OUT.log; }
    continue
  fi
  OUT=runs/loops-5x192-muon-$TAG-$NAME
  [ -f $OUT/eval.json ] && continue
  echo "=== $OUT $(date +%H:%M)"
  PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $OUT --tokens 120e6 --lr 5e-3 --opt muon \
    --muon-lr 2.5e-3 "${SETS[@]}" > $OUT.log 2>&1
  RC=$?; [ $RC -ne 0 ] && echo "FAILED $OUT (exit $RC)"
  grep -E "final|done|loops" $OUT.log
done
echo "=== loops1 done $(date +%H:%M)"
