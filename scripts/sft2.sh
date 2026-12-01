#!/bin/zsh
# ADR-032 run 2: the instruction stage of run 1 (ADR-031) with foreshadowing and conflict left out of the orders, then
# the instruction metrics (ADR-030) on the same 2,000 stories as run 1. One job at a time.
cd "$(dirname "$0")/.."
PY=${PY:-python}
BASE=runs/long-moe-s192e24-h32-muon-umolt32
OUT=runs/sft-umolt32-ds-noFC-120M
D=data-hot/instruct-v4096-w512-noFC
echo "=== instruction stage $(date +%H:%M)"
PYTHONPATH=. $PY scripts/train.py --base-run $BASE --data $D --out $OUT --answer-only --init-service \
  --tokens 120e6 --warmup 100 --lr 1e-3 --opt muon --muon-lr 5e-4 --eval-every 20e6 --eval-docs 1000 \
  --final-docs 4000 --final-loops "" --v2-valid data-hot/ts2-v4096-w512 > $OUT.log 2>&1
tail -3 $OUT.log
echo "=== metrics $(date +%H:%M)"
PYTHONPATH=. $PY scripts/instruct_eval.py $OUT --data $D --n 2000 --out $OUT/instruct_eval_n2000.json > runs/instruct-eval-sft2.log 2>&1
tail -3 runs/instruct-eval-sft2.log
echo "=== sft2 done $(date +%H:%M)"
