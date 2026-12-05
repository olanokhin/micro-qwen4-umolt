#!/bin/zsh
# ADR-036: the studio's word bonus measured on the control and the ADR-035 runs, then replay of the base pretraining
# text at 3 and 10 of 32 windows, three seeds each (ADR-033), against run 2 of ADR-032 on the same 2,000 stories per
# seed. One job at a time. Resumable: a step whose output exists is skipped (start it detached, see the ADR).
cd "$(dirname "$0")/.."
PY=${PY:-python}
BASE=runs/long-moe-s192e24-h32-muon-umolt32
D=data-hot/instruct-v4096-w512-noFC
CTRL=data-hot/noFC-valid
EV=(--pick-from $CTRL/valid.jsonl --n 2000)
CTRL_RUNS=(runs/sft-umolt32-ds-noFC-120M runs/sft-umolt32-ds-noFC-120M-s1 runs/sft-umolt32-ds-noFC-120M-s2)
for s in 0 1 2; do
  for R in ${CTRL_RUNS[$((s + 1))]} runs/sft-umolt32-wf-120M-s$s; do
    V=$CTRL; [[ $R == *wf* ]] && V=data-hot/wf-valid
    [[ -f $R/instruct_eval_bonus_n2000.json ]] && continue      # resumable: done steps are skipped
    echo "=== bonus $R $(date +%H:%M)"
    PYTHONPATH=. $PY scripts/instruct_eval.py $R --data $V "${EV[@]}" --seed $s --bpb-pairs 0 --kinds studio-bonus \
      --out $R/instruct_eval_bonus_n2000.json > $R.bonus.log 2>&1 || exit 1
    tail -1 $R.bonus.log
  done
done
for k in 3 10; do
  for s in 0 1 2; do
    OUT=runs/sft-umolt32-rp$k-120M-s$s
    if [[ ! -f $OUT/model.safetensors ]]; then
    echo "=== replay $k seed $s training $(date +%H:%M)"
    PYTHONPATH=. $PY scripts/train.py --base-run $BASE --data $D --out $OUT --answer-only --init-service --seed $s \
      --tokens 120e6 --warmup 100 --lr 1e-3 --opt muon --muon-lr 5e-4 --eval-every 20e6 --eval-docs 1000 \
      --final-docs 4000 --final-loops "" --v2-valid data-hot/ts2-v4096-w512 \
      --replay data-hot/ts2-v4096-w512 --replay-windows $k > $OUT.log 2>&1 || exit 1
    tail -2 $OUT.log
    fi
    [[ -f $OUT/instruct_eval_n2000.json ]] && continue
    echo "=== replay $k seed $s metrics $(date +%H:%M)"
    PYTHONPATH=. $PY scripts/instruct_eval.py $OUT --data $D "${EV[@]}" --seed $s --kinds studio,studio-bonus \
      --out $OUT/instruct_eval_n2000.json > $OUT.eval.log 2>&1 || exit 1
    tail -1 $OUT.eval.log
  done
done
echo "=== replay done $(date +%H:%M)"
