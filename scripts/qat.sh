#!/bin/zsh
# ADR-037: QAT W4R of the instruction model (replay 3, seed 0), then board-math bpb before and after.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
SRC=runs/sft-umolt32-rp3-120M-s0
OUT=runs/sft-umolt32-rp3-qat-30M
echo "=== QAT $(date +%H:%M)"
if [[ ! -f $OUT/model.safetensors ]]; then
  PYTHONPATH=. $PY scripts/train.py --base-run $SRC --data data-hot/instruct-v4096-w512-noFC --out $OUT --answer-only \
    --seed 100 --tokens 30e6 --warmup 10 --lr 1e-4 --opt muon --muon-lr 5e-5 --eval-every 10e6 --eval-docs 1000 \
    --final-docs 4000 --final-loops "" --v2-valid data-hot/ts2-v4096-w512 \
    --replay data-hot/ts2-v4096-w512 --replay-windows 3 --qat w4r > $OUT.log 2>&1
fi
tail -2 $OUT.log
echo "=== board math $(date +%H:%M)"
PYTHONPATH=. $PY scripts/export_mq4.py $OUT build/mq4/rp3-qat.f32 --tokens 48
PYTHONPATH=.:scripts $PY scripts/bpb_host.py build/mq4/rp3-qat.f32 --docs 2000
echo "=== done $(date +%H:%M)"
