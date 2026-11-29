#!/bin/zsh
# Where the full-attention layer goes in 12x128 (plan, V3): 50M tokens, lr 5e-3, like the LR sweep run with the
# attention in the middle (runs/lr-12x128-5e-3, layer 6, 0.5681 bpb). Last layer, second to last, and the Qwen
# pattern (every 4th, three layers; +128 KB of KV cache, does not fit the board's SRAM).
cd "$(dirname "$0")/.."
PY=${PY:-python}
BASE=(--set hidden_size=128 --set num_layers=12 --set gdn_value_heads=2 --set intermediate_size=384)
for V in "L11 [11]" "L10 [10]" "qwen [3,7,11]"; do
  NAME=${V%% *}; LAYERS=${V#* }
  OUT=runs/place-12x128-$NAME
  [ -f $OUT/eval.json ] && continue
  echo "=== $OUT $(date +%H:%M)"
  PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $OUT --tokens 50e6 --lr 5e-3 \
    "${BASE[@]}" --set "full_attention_layers=$LAYERS" > $OUT.log 2>&1 || echo "FAILED $OUT"
  grep -E "final|done" $OUT.log
done
echo "=== placement done $(date +%H:%M)"
