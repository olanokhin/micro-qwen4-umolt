#!/bin/zsh
# The long run with the n-gram layer (plan, V5): the whole corpus (514M tokens, one pass), 5x192, NoPE, shared 192 +
# 24 experts of 192, 2 active, GDN heads 32x32 with 1 key head, Muon 2.5e-3, n-gram {2,3} (64K + 128K rows per head,
# 2 heads, 16 dims), table without weight decay. The same as long-moe-s192e24-h32-muon (0.4264) plus the layer.
cd "$(dirname "$0")/.."
PY=${PY:-python}
OUT=runs/long-moe-s192e24-h32-muon-ng23
[ -f $OUT/eval.json ] && exit 0
echo "=== $OUT $(date +%H:%M)"
PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $OUT --tokens 514e6 --lr 5e-3 --opt muon \
  --muon-lr 2.5e-3 --set rotary_dim=0 --set num_experts=24 --set experts_per_token=2 --set expert_size=192 \
  --set shared_expert_size=192 --set gdn_key_dim=32 --set gdn_value_dim=32 \
  --set "ngram_orders=[2,3]" --set "ngram_rows=[65536,131072]" > $OUT.log 2>&1
RC=$?; [ $RC -ne 0 ] && echo "FAILED $OUT (exit $RC)"
grep -E "final|done" $OUT.log
echo "=== long2 done $(date +%H:%M)"
