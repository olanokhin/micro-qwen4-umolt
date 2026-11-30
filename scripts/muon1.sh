#!/bin/zsh
# Muon (plan, V9) on the MoE of the grid: 5x192, NoPE, shared 192 + 24 experts of 192, 2 active, 120M, seed 0;
# AdamW at lr 5e-3: 0.4913 (runs/moe-5x192-s192e24k2). Muon (Moonlight scaling, micro_qwen4/muon.py) on the hidden
# matrices at three peak learning rates; AdamW stays at 5e-3 for embeddings, norms, conv, router.
cd "$(dirname "$0")/.."
PY=${PY:-python}
for LR in 2.5e-3 5e-3 1e-2; do
  OUT=runs/muon-5x192-s192e24k2-$LR
  [ -f $OUT/eval.json ] && continue
  echo "=== $OUT $(date +%H:%M)"
  PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $OUT --tokens 120e6 --lr 5e-3 --opt muon \
    --muon-lr $LR --set rotary_dim=0 --set num_experts=24 --set experts_per_token=2 --set expert_size=192 \
    --set shared_expert_size=192 > $OUT.log 2>&1 || echo "FAILED $OUT"
  grep -E "final|done" $OUT.log
done
echo "=== muon1 done $(date +%H:%M)"
