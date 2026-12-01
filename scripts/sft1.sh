#!/bin/zsh
# ADR-031 run 1: zero level of the base, then the instruction stage on the fields as in the dataset (120M window
# tokens, no QAT), then its instruction metrics (ADR-030). One job at a time.
cd "$(dirname "$0")/.."
PY=${PY:-python}
BASE=runs/long-moe-s192e24-h32-muon-umolt32
OUT=runs/sft-umolt32-ds-120M
D=data-hot/instruct-v4096-w512
echo "=== zero level $(date +%H:%M)"
PYTHONPATH=. $PY scripts/instruct_eval.py $BASE --data $D --n 600 --out $BASE/instruct_eval.json > runs/instruct-eval-base.log 2>&1
tail -3 runs/instruct-eval-base.log
echo "=== instruction stage $(date +%H:%M)"
PYTHONPATH=. $PY scripts/train.py --base-run $BASE --data $D --out $OUT --answer-only --init-service \
  --tokens 120e6 --warmup 100 --lr 1e-3 --opt muon --muon-lr 5e-4 --eval-every 20e6 --eval-docs 1000 \
  --final-docs 4000 --final-loops "" --v2-valid data-hot/ts2-v4096-w512 > $OUT.log 2>&1
tail -3 $OUT.log
echo "=== metrics $(date +%H:%M)"
PYTHONPATH=. $PY scripts/instruct_eval.py $OUT --data $D --n 600 > runs/instruct-eval-sft1.log 2>&1
tail -3 runs/instruct-eval-sft1.log
echo "=== sft1 done $(date +%H:%M)"
