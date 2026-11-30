#!/bin/zsh
# Muon (plan, V9): find the step's optimum, then the long run. The step is halved while it improves bpb by more than 0.002 (the threshold rule),
# then the long MoE run (514M tokens, GDN heads 32x32) with the best step of the grid.
cd "$(dirname "$0")/.."
PY=${PY:-python}
MOE=(--set rotary_dim=0 --set num_experts=24 --set experts_per_token=2 --set expert_size=192 --set shared_expert_size=192)
bpb() { $PY -c "import json; print(json.load(open('runs/muon-5x192-s192e24k2-$1/eval.json'))['bpb'])"; }
PREV=$(bpb 2.5e-3)
for LR in 1.25e-3 6.25e-4 3.125e-4 1.5625e-4; do
  OUT=runs/muon-5x192-s192e24k2-$LR
  if [ ! -f $OUT/eval.json ]; then
    echo "=== $OUT $(date +%H:%M)"
    PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $OUT --tokens 120e6 --lr 5e-3 --opt muon \
      --muon-lr $LR "${MOE[@]}" > $OUT.log 2>&1 || { echo "FAILED $OUT"; exit 1; }
  fi
  CUR=$(bpb $LR); echo "step $LR: bpb $CUR (the step twice larger: $PREV)"
  $PY -c "import sys; sys.exit(0 if $PREV - $CUR > 0.002 else 1)" || break
  PREV=$CUR
done
BEST=$($PY -c "
import json, glob, sys
r = {json.load(open(d + 'recipe.json'))['muon_lr']: json.load(open(d + 'eval.json'))['bpb'] for d in glob.glob('runs/muon-5x192-s192e24k2-*/')}
for k, v in sorted(r.items()): print(k, round(v, 4), file=sys.stderr)
print(min(r, key=r.get))")
echo "=== best Muon step $BEST"
OUT=runs/long-moe-s192e24-h32-muon
[ -f $OUT/eval.json ] && exit 0
echo "=== $OUT $(date +%H:%M)"
PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $OUT --tokens 514e6 --lr 5e-3 --opt muon \
  --muon-lr $BEST "${MOE[@]}" --set gdn_key_dim=32 --set gdn_value_dim=32 > $OUT.log 2>&1 || echo "FAILED $OUT"
grep -E "final|done" $OUT.log
echo "=== muon3 done $(date +%H:%M)"
