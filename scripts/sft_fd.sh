#!/bin/zsh
# ADR-034: field dropout 0.5 on top of ADR-032 run 2 (no foreshadowing, no conflict), three seeds (ADR-033), the
# training seed and the eval sampling seed equal, so each seed sees the control's 2,000 stories. The dataset is built
# on the HDD, then the SSD working copy is swapped for it (the masters stay on the HDD). One job at a time.
cd "$(dirname "$0")/.."
PY=${PY:-python}
BASE=runs/long-moe-s192e24-h32-muon-umolt32
HDD=data
NAME=instruct-v4096-w512-noFC-fd50
echo "=== dataset $(date +%H:%M)"
$PY scripts/prepare_instruct.py --base data-hot/ts2-v4096-w512 --out $HDD/$NAME \
  --drop-features Foreshadowing,Conflict --field-dropout 0.5 > $HDD/$NAME.log 2>&1 || exit 1
tail -1 $HDD/$NAME.log
cmp $HDD/$NAME/valid.jsonl $HDD/instruct-v4096-w512-noFC/valid.jsonl || exit 1
echo "=== swap the SSD copy $(date +%H:%M)"
cmp data-hot/instruct-v4096-w512/train.bin $HDD/instruct-v4096-w512/train.bin || exit 1
rm -rf data-hot/instruct-v4096-w512 && cp -R $HDD/$NAME data-hot/ || exit 1
cmp data-hot/$NAME/train.bin $HDD/$NAME/train.bin || exit 1
run() {   # $1 seed
  local D=data-hot/$NAME OUT=runs/sft-umolt32-ds-noFC-fd50-120M-s$1
  echo "=== seed $1 training $(date +%H:%M)"
  PYTHONPATH=. $PY scripts/train.py --base-run $BASE --data $D --out $OUT --answer-only --init-service --seed $1 \
    --tokens 120e6 --warmup 100 --lr 1e-3 --opt muon --muon-lr 5e-4 --eval-every 20e6 --eval-docs 1000 \
    --final-docs 4000 --final-loops "" --v2-valid data-hot/ts2-v4096-w512 > $OUT.log 2>&1 || return 1
  tail -2 $OUT.log
  echo "=== seed $1 metrics $(date +%H:%M)"
  PYTHONPATH=. $PY scripts/instruct_eval.py $OUT --data $D --n 2000 --seed $1 --out $OUT/instruct_eval_n2000.json \
    > runs/instruct-eval-sft-fd50-s$1.log 2>&1 || return 1
  tail -1 runs/instruct-eval-sft-fd50-s$1.log
}
for s in 0 1 2; do run $s || exit 1; done
echo "=== field dropout done $(date +%H:%M)"
