#!/bin/zsh
# Loops, first grid and the full run of its winner (plan, V6), overnight. Base: 5x192, NoPE, shared 192 + 24 experts
# of 192, 2 active, GDN heads 32x32 with 1 key head, Muon 2.5e-3, no n-gram layer (the long runs tied: 0.4270 with
# the layer vs 0.4264 without). Grid at 120M, seed 0:
#   base     no loops (the 120M point of this base; the 514M run has a different schedule)
#   attn1    no loops, attention at layer 1 (control for umolt32, which moves attention there)
#   kv       MoLT-KV, 2 loops 1:1: the attention layer reads memory of earlier tokens (board -1%)
#   umolt41  U-MoLT 4+1: encoder GGGA (attention reads memory), decoder = layer 4 as cross-only attention (-5.6%)
#   umolt32  U-MoLT 3+2: encoder GAG, decoder = GDN + cross-only attention (one extra KV cache)
# Looped runs end with an eval unrolled to 4 and 8 loops; eval.json holds the 8-loop bpb (closest to the board's
# one pass per token). Then the best looped variant runs on the whole corpus (514M) unless it is worse than base by
# more than the 0.002 threshold; compare with long-moe-s192e24-h32-muon (0.4264).
# SMOKE=1: a few steps of each, to check they run.
cd "$(dirname "$0")/.."
PY=${PY:-python}
BASE=(--set rotary_dim=0 --set num_experts=24 --set experts_per_token=2 --set expert_size=192 --set shared_expert_size=192
  --set gdn_key_dim=32 --set gdn_value_dim=32)
typeset -A V
V=(base "" attn1 "full_attention_layers=[1]" kv "loops=2"
   umolt41 "loops=2 loop_decoder=1 full_attention_layers=[3,4]"
   umolt32 "loops=2 loop_decoder=2 full_attention_layers=[1,4]")
NAMES=(base attn1 kv umolt41 umolt32)
run() {   # name tokens out
  local SETS=($BASE); for S in ${=V[$1]}; do SETS+=(--set $S); done
  if [ -n "$SMOKE" ]; then
    rm -rf $3
    PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $3 --tokens 2e5 --eval-every 1e5 \
      --eval-docs 20 --final-docs 20 --warmup 2 --batch 4 --opt muon --muon-lr 2.5e-3 "${SETS[@]}" > $3.log 2>&1 \
      && echo "ok $1: $(grep -E 'final|loops' $3.log | tr '\n' ' ')" || { echo "FAILED $1"; tail -5 $3.log; }
    return
  fi
  [ -f $3/eval.json ] && return
  local FREE=$(df -g . | awk 'NR==2 {print $4}')
  if [ "$FREE" -lt 1 ]; then echo "STOP: only ${FREE} GB free on the disk"; exit 1; fi
  echo "=== $3 $(date +%H:%M) (${FREE} GB free)"
  PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $3 --tokens $2 --lr 5e-3 --opt muon \
    --muon-lr 2.5e-3 "${SETS[@]}" > $3.log 2>&1
  RC=$?; [ $RC -ne 0 ] && echo "FAILED $3 (exit $RC)"
  grep -E "final|done|loops" $3.log
}
for N in $NAMES; do run $N 120e6 runs/loops-5x192-h32-$([ -n "$SMOKE" ] && echo smoke-)$N; done
[ -n "$SMOKE" ] && exit 0
BEST=$($PY -c "
import json
r = {n: json.load(open(f'runs/loops-5x192-h32-{n}/eval.json'))['bpb'] for n in ('base', 'kv', 'umolt41', 'umolt32')}
print(' '.join(f'{k}={v:.4f}' for k, v in r.items()), file=__import__('sys').stderr)
best = min(('kv', 'umolt41', 'umolt32'), key=r.get)
print(best if r[best] <= r['base'] + 0.002 else '')")
echo "=== best looped variant: ${BEST:-none within the threshold}"
[ -n "$BEST" ] && run $BEST 514e6 runs/long-moe-s192e24-h32-muon-$BEST
echo "=== loops2 done $(date +%H:%M)"
