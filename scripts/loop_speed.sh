#!/bin/zsh
# Training speed of the loop variants on this Mac (plan, V6): 150 steps of the real recipe, tok/s and peak memory
# from status.json after the warm-up; MEMREF=1 also runs the looped ones with the explicit fp32 memory read.
cd "$(dirname "$0")/.."
PY=${PY:-python}
BASE=(--set rotary_dim=0 --set num_experts=24 --set experts_per_token=2 --set expert_size=192 --set shared_expert_size=192
  --set gdn_key_dim=32 --set gdn_value_dim=32)
typeset -A V
V=(base "" kv "loops=2" umolt41 "loops=2 loop_decoder=1 full_attention_layers=[3,4]"
   umolt32 "loops=2 loop_decoder=2 full_attention_layers=[1,4]")
for N in ${=NAMES:-base kv umolt41 umolt32}; do
  for REF in 0 ${MEMREF:+1}; do
    [ $N = base ] && [ $REF = 1 ] && continue
    SETS=($BASE); for S in ${=V[$N]}; do SETS+=(--set $S); done
    OUT=runs/speed-$N-ref$REF; rm -rf $OUT
    MQ4_MEM_REF=$REF PYTHONPATH=. $PY scripts/train.py --data data-hot/ts2-v4096-w512 --out $OUT --tokens 2.5e6 \
      --eval-every 1e9 --eval-docs 10 --final-docs 10 --lr 5e-3 --opt muon --muon-lr 2.5e-3 "${SETS[@]}" > $OUT.log 2>&1
    $PY -c "import json; s=json.load(open('$OUT/status.json')); print(f'$N memref=$REF: {s[\"tok_s\"]:,.0f} tok/s, peak {s[\"peak_mem_mb\"]/1024:.1f} GB')"
    rm -rf $OUT $OUT.log
  done
done
