#!/bin/zsh
# ADR-035: orders in the studio's format (words, features, sentence; no plot, no summarize task), three seeds
# (ADR-033), against run 2 of ADR-032 on the same 2,000 stories per seed. The control is measured on the sentence
# order first. The dataset is built on the HDD, the SSD working copy swapped for it. One job at a time.
cd "$(dirname "$0")/.."
PY=${PY:-python}
BASE=runs/long-moe-s192e24-h32-muon-umolt32
HDD=data
NAME=instruct-v4096-w512-studio
CTRL=data-hot/noFC-valid      # the control's valid.jsonl, meta and tokenizer (copied from the HDD master)
for s in 0 1 2; do
  R=runs/sft-umolt32-ds-noFC-120M; [[ $s != 0 ]] && R=$R-s$s
  echo "=== control seed $s, sentence order $(date +%H:%M)"
  PYTHONPATH=. $PY scripts/instruct_eval.py $R --data $CTRL --n 2000 --seed $s --bpb-pairs 0 --kinds sentence \
    --out $R/instruct_eval_sentence_n2000.json > runs/instruct-eval-ctrl-sentence-s$s.log 2>&1 || exit 1
  tail -1 runs/instruct-eval-ctrl-sentence-s$s.log
done
echo "=== dataset $(date +%H:%M)"
$PY scripts/prepare_instruct.py --base data-hot/ts2-v4096-w512 --out $HDD/$NAME \
  --drop-features Foreshadowing,Conflict --drop-fields plot --tasks write > $HDD/$NAME.log 2>&1 || exit 1
tail -1 $HDD/$NAME.log
echo "=== swap the SSD copy $(date +%H:%M)"
cmp data-hot/instruct-v4096-w512-noFC-fd50/train.bin $HDD/instruct-v4096-w512-noFC-fd50/train.bin || exit 1
rm -rf data-hot/instruct-v4096-w512-noFC-fd50 && cp -R $HDD/$NAME data-hot/ || exit 1
cmp data-hot/$NAME/train.bin $HDD/$NAME/train.bin || exit 1
for s in 0 1 2; do
  D=data-hot/$NAME OUT=runs/sft-umolt32-studio-120M-s$s
  echo "=== seed $s training $(date +%H:%M)"
  PYTHONPATH=. $PY scripts/train.py --base-run $BASE --data $D --out $OUT --answer-only --init-service --seed $s \
    --tokens 120e6 --warmup 100 --lr 1e-3 --opt muon --muon-lr 5e-4 --eval-every 20e6 --eval-docs 1000 \
    --final-docs 4000 --final-loops "" --v2-valid data-hot/ts2-v4096-w512 > $OUT.log 2>&1 || exit 1
  tail -2 $OUT.log
  echo "=== seed $s metrics $(date +%H:%M)"
  PYTHONPATH=. $PY scripts/instruct_eval.py $OUT --data $D --pick-from $CTRL/valid.jsonl --n 2000 --seed $s \
    --kinds studio,sentence --out $OUT/instruct_eval_n2000.json > runs/instruct-eval-studio-s$s.log 2>&1 || exit 1
  tail -1 runs/instruct-eval-studio-s$s.log
done
echo "=== studio format done $(date +%H:%M)"
