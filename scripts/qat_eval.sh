#!/bin/zsh
# ADR-037 follow-up: the board image of the QAT model, then the instruction metrics of the weights the board runs
# (W4R rounding, --w4r) against the studio model in f32 (replay 3, seed 0), on the same 2,000 stories per eval seed,
# three eval seeds (ADR-033; one training seed: QAT was run from seed 0 only). One job at a time. Resumable.
cd "$(dirname "$0")/.."
PY=${PY:-../micro-qwen3/.venv/bin/python}
D=data-hot/instruct-v4096-w512-noFC
EV=(--pick-from data-hot/noFC-valid/valid.jsonl --n 2000 --kinds studio,studio-bonus)
QAT=runs/sft-umolt32-rp3-qat-30M
CTRL=runs/sft-umolt32-rp3-120M-s0
if [[ ! -f build/mq4/rp3-qat.mq4w ]]; then
  echo "=== pack $(date +%H:%M)"
  PYTHONPATH=. $PY scripts/pack_mq4w.py build/mq4/rp3-qat.f32 build/mq4/rp3-qat.mq4w || exit 1
  shasum -a 256 build/mq4/rp3-qat.mq4w
fi
for s in 0 1 2; do
  OUT=$QAT/instruct_eval_w4r_n2000_s$s.json
  if [[ ! -f $OUT ]]; then
    echo "=== QAT W4R seed $s $(date +%H:%M)"
    PYTHONPATH=. $PY scripts/instruct_eval.py $QAT --data $D "${EV[@]}" --seed $s --w4r --out $OUT > $OUT.log 2>&1 || exit 1
    tail -1 $OUT.log
  fi
  OUT=$CTRL/instruct_eval_n2000_s$s.json
  [[ $s == 0 && -f $CTRL/instruct_eval_n2000.json ]] && continue      # seed 0 of the control: ADR-036
  if [[ ! -f $OUT ]]; then
    echo "=== control f32 seed $s $(date +%H:%M)"
    PYTHONPATH=. $PY scripts/instruct_eval.py $CTRL --data $D "${EV[@]}" --seed $s --out $OUT > $OUT.log 2>&1 || exit 1
    tail -1 $OUT.log
  fi
done
echo "=== done $(date +%H:%M)"
