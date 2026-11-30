#!/bin/zsh
# MoE, third grid (plan V7), the NoPE 5x192 base, 120M, lr 5e-3, seed 0.
#   s128e32k3  shared 128 + 32 experts of 128, 3 active: active MLP 512 (vs 576: ~95 KB less read per token on the
#              board, about what the two extra expert calls per layer cost, so about the speed of 16 x 288, 2 active);
#              ~1.28 MB of experts per layer in W4R (16 x 288: ~1.37 MB)
cd "$(dirname "$0")/.."
PY=${PY:-python}
OUT=runs/moe-5x192-s128e32k3
[ -f $OUT/eval.json ] && exit 0
echo "=== $OUT $(date +%H:%M)"
PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $OUT --tokens 120e6 --lr 5e-3 --set rotary_dim=0 \
  --set num_experts=32 --set experts_per_token=3 --set expert_size=128 --set shared_expert_size=128 > $OUT.log 2>&1 || echo "FAILED $OUT"
grep -E "final|done" $OUT.log
echo "=== moe3 done $(date +%H:%M)"
