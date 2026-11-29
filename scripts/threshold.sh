#!/bin/zsh
# Trust threshold (plan, section G, step 3): 200M tokens each with WSD decay branches at 25M, 50M, 100M (they report
# at 30M, 60M, 120M), lr 5e-3 (the sweep's optimum for 5x192, 12x128 and 3x256). One run at a time.
cd "$(dirname "$0")/.."
PY=${PY:-python}
SHAPES=(${@:-5x192 12x128 3x256})
for SHAPE in ${=SHAPES}; do
  case $SHAPE in
    5x192)  SET=() ;;
    12x128) SET=(--set hidden_size=128 --set num_layers=12 --set 'full_attention_layers=[6]' --set gdn_value_heads=2
                 --set intermediate_size=384) ;;
    3x256)  SET=(--set hidden_size=256 --set num_layers=3 --set gdn_value_heads=4 --set intermediate_size=768) ;;
  esac
  OUT=runs/thr-$SHAPE-200M
  [ -f $OUT/eval.json ] && continue
  echo "=== $OUT $(date +%H:%M)"
  PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $OUT --tokens 200e6 --lr 5e-3 \
    --branches 25e6,50e6,100e6 "${SET[@]}" > $OUT.log 2>&1 || echo "FAILED $OUT"
  grep -E "eval (branch|final)|done" $OUT.log
done
echo "=== threshold done $(date +%H:%M)"
