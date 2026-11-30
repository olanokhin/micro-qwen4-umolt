#!/bin/zsh
# MoE, second grid (plan V7), the NoPE 5x192 base, 120M, lr 5e-3, seed 0; active MLP 576 as in moe1.
#   s192e24k2  shared 192 + 24 experts of 192, 2 active: the Qwen3.8-Flash-Next pattern (shared expert of the experts'
#              width, picked weights renormalized) at the size of 16 experts of 288 (~1.4 MB of experts per layer in
#              W4R, fits the PSRAM); compare with moe1's e16k2 (no shared expert)
cd "$(dirname "$0")/.."
PY=${PY:-python}
typeset -A V
V=(s192e24k2 "num_experts=24 experts_per_token=2 expert_size=192 shared_expert_size=192")
for NAME in s192e24k2; do
  SETS=(--set rotary_dim=0); for S in ${=V[$NAME]}; do SETS+=(--set $S); done
  OUT=runs/moe-5x192-$NAME
  [ -f $OUT/eval.json ] && continue
  echo "=== $OUT $(date +%H:%M)"
  PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $OUT --tokens 120e6 --lr 5e-3 \
    "${SETS[@]}" > $OUT.log 2>&1 || echo "FAILED $OUT"
  grep -E "final|done" $OUT.log
done
echo "=== moe2 done $(date +%H:%M)"
