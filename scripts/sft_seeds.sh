#!/bin/zsh
# ADR-033 applied to ADR-032: seeds 1 and 2 of both instruction runs (seed 0 is runs 1 and 2), the training seed (data
# order) and the eval sampling seed equal. First the runs on the working copy now on the SSD (without foreshadowing
# and conflict), then the SSD copy is swapped for the full set (the masters stay on the HDD). One job at a time.
cd "$(dirname "$0")/.."
PY=${PY:-python}
BASE=runs/long-moe-s192e24-h32-muon-umolt32
HDD=data
run() {   # $1 dataset name, $2 run name, $3 seed
  local D=data-hot/$1 OUT=runs/$2-s$3
  echo "=== $2 seed $3 training $(date +%H:%M)"
  PYTHONPATH=. $PY scripts/train.py --base-run $BASE --data $D --out $OUT --answer-only --init-service --seed $3 \
    --tokens 120e6 --warmup 100 --lr 1e-3 --opt muon --muon-lr 5e-4 --eval-every 20e6 --eval-docs 1000 \
    --final-docs 4000 --final-loops "" --v2-valid data-hot/ts2-v4096-w512 > $OUT.log 2>&1 || return 1
  tail -2 $OUT.log
  echo "=== $2 seed $3 metrics $(date +%H:%M)"
  PYTHONPATH=. $PY scripts/instruct_eval.py $OUT --data $D --n 2000 --seed $3 --out $OUT/instruct_eval_n2000.json \
    > runs/instruct-eval-$2-s$3.log 2>&1 || return 1
  tail -1 runs/instruct-eval-$2-s$3.log
}
for s in 1 2; do run instruct-v4096-w512-noFC sft-umolt32-ds-noFC-120M $s || exit 1; done
echo "=== swap the SSD copy $(date +%H:%M)"
rm -rf data-hot/instruct-v4096-w512-noFC && cp -R $HDD/instruct-v4096-w512 data-hot/ || exit 1
cmp data-hot/instruct-v4096-w512/train.bin $HDD/instruct-v4096-w512/train.bin || exit 1
for s in 1 2; do run instruct-v4096-w512 sft-umolt32-ds-120M $s || exit 1; done
echo "=== seeds done $(date +%H:%M)"
