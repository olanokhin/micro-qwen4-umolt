"""Export a trained micro-qwen4 run to the f32 file the C engine (esp/mq4.c) reads, plus reference logits from
Model.step for a few tokens of a validation story, so esp/host_check.c can compare the engine with MLX.

    PYTHONPATH=. python scripts/export_mq4.py runs/thr-5x192-200M build/mq4/5x192.f32 --tokens 48

File: b"MQ4F", int32 version=5, int32 config [vocab dim layers inter nk nv dk dv conv_k heads kv_heads hd rot max_pos],
f32 [theta eps], int32 full[layers], int32 MoE [n_exp top_k exp_inter shared_inter norm_topk] (zeros: dense MLP),
int32 n-gram [n orders[4] rows[4] heads dim layer pad sqrt conv] (n 0: no layer), then f32 tensors in the order
of write_model (n-gram: table [rows][dim], key, value, hnorm, knorm, then cnorm and conv [dim][K] with the conv),
version 5: full[l] 2 is a U-MoLT decoder layer (its mixer: q rows, q norm, k norm, out, then k+v rows); after the
n-gram ints int32 loops [loops mode exit] (mode 0 kv, 1 residual; exit -1: the final output) and int32 flags[layers]
(bit 0 memory reader, bit 1 MoDA writer); tensors after the n-gram layer: per reader layer, attention: memory k+v rows
[2·kv·hd][dim] and the memory key norm [hd]; GDN: memory k v b a rows, A_log, dt_bias; per writer: k+v rows and the
key norm; then the memory norm [dim] when exit >= 0,
then int32 n, int32 tokens[n], f32 logits[n][vocab].
MoE layers: router [n_exp][dim], then per expert gate+up [2·exp_inter][dim] and down [dim][exp_inter], then the shared
expert's gate+up, down and its gate [dim]. Norm weights are written as the effective ones (1 + w for the zero-centered RMSNorms).
"""
import argparse
import json
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np

from micro_qwen4.model import Config, Model


def f32(a):
    return np.asarray(a.astype(mx.float32) if isinstance(a, mx.array) else a, dtype=np.float32)


def write_model(f, m: Model, c: Config):
    put = lambda a: f.write(np.ascontiguousarray(f32(a)).tobytes())
    put(m.embed_tokens.weight); put(1 + m.norm.weight)
    for blk in m.layers:
        put(1 + blk.input_layernorm.weight); put(1 + blk.post_attention_layernorm.weight)
        mx_ = blk.mixer
        if blk.kind == "gdn":
            put(mx.concatenate([mx_.in_proj_qkv.weight, mx_.in_proj_z.weight, mx_.in_proj_b.weight,
                                mx_.in_proj_a.weight], axis=0))
            put(mx_.conv_weight); put(mx_.A_log); put(mx_.dt_bias); put(mx_.norm.weight)
            put(mx_.out_proj.weight)
        elif blk.kind == "cross":
            put(mx_.q_proj.weight); put(1 + mx_.q_norm.weight); put(1 + mx_.k_norm.weight); put(mx_.o_proj.weight)
            put(mx.concatenate([mx_.k_proj.weight, mx_.v_proj.weight], axis=0))
        else:
            put(mx.concatenate([mx_.q_proj.weight, mx_.k_proj.weight, mx_.v_proj.weight], axis=0))
            put(1 + mx_.q_norm.weight); put(1 + mx_.k_norm.weight)
            put(mx_.o_proj.weight)
        if c.num_experts:
            sw = blk.mlp.switch_mlp
            put(blk.mlp.gate.weight)
            for e in range(c.num_experts):
                put(mx.concatenate([sw.gate_proj.weight[e], sw.up_proj.weight[e]], axis=0)); put(sw.down_proj.weight[e])
            if c.shared_expert_size:
                se = blk.mlp.shared_expert
                put(mx.concatenate([se.gate_proj.weight, se.up_proj.weight], axis=0)); put(se.down_proj.weight)
                put(blk.mlp.shared_expert_gate.weight)
        else:
            put(mx.concatenate([blk.mlp.gate_proj.weight, blk.mlp.up_proj.weight], axis=0)); put(blk.mlp.down_proj.weight)
    if c.ngram_orders:
        ng = m.ngram
        put(ng.table.weight); put(ng.key.weight); put(ng.value.weight); put(1 + ng.hnorm.weight); put(1 + ng.knorm.weight)
        if c.ngram_conv:
            put(1 + ng.cnorm.weight); put(ng.conv_weight)
    for i in m.readers:
        a = m.layers[i].mixer
        if m.types[i] == "gdn":
            put(a.mem_in.weight); put(a.mem_A_log); put(a.mem_dt_bias)
        else:
            put(mx.concatenate([a.mem_k_proj.weight, a.mem_v_proj.weight], axis=0)); put(1 + a.mem_k_norm.weight)
    for i in m.writers:
        b = m.layers[i]
        put(mx.concatenate([b.depth_k_proj.weight, b.depth_v_proj.weight], axis=0)); put(1 + b.depth_k_norm.weight)
    if m.exit is not None:
        put(1 + m.mem_norm.weight)


def ngram_header(c: Config):
    o = list(c.ngram_orders or [])
    r = list(c.ngram_rows or [])
    return struct.pack("<15i", len(o), *(o + [0] * (4 - len(o))), *(r + [0] * (4 - len(r))), c.ngram_heads,
                       c.ngram_dim, c.ngram_layer, int(c.ngram_pad), int(c.ngram_sqrt_gate), c.ngram_conv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--data", default="data-hot/ts2-v4096-w512")
    a = ap.parse_args()
    cfg = json.load(open(Path(a.run) / "config.json"))
    c = Config(**{k: v for k, v in cfg.items() if k in Config.__dataclass_fields__})
    c.gdn_kernel = False
    m = Model(c)
    m.load_weights(str(Path(a.run) / "model.safetensors"))
    m.set_dtype(mx.float32)
    # tokens: the start of the first validation story
    doc = json.loads(open(Path(a.data) / "valid.jsonl").readline())
    toks = doc["ids"][: a.tokens]
    caches = [dict() for _ in m.layers]
    ref = []
    if c.loops > 1 and c.loop_mode == "residual":     # no one-pass generation: the parallel forward of the prompt
        pos = list(range(len(toks)))
        ref = list(np.array(m(mx.array([toks]), mx.array([pos]))[0], dtype=np.float32))
    for p, t in enumerate(toks if not ref else []):
        lg = m.step(int(t), p, caches)
        mx.eval(lg)
        ref.append(np.array(lg, dtype=np.float32))
    types = c.layer_types()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "wb") as f:
        f.write(b"MQ4F"); f.write(struct.pack("<i", 5))
        f.write(struct.pack("<14i", c.vocab_size, c.hidden_size, c.num_layers, c.intermediate_size, c.gdn_key_heads,
                            c.gdn_value_heads, c.gdn_key_dim, c.gdn_value_dim, c.conv_kernel, c.attn_heads,
                            c.attn_kv_heads, c.head_dim, c.rotary_dim, 512))
        f.write(struct.pack("<2f", c.rope_theta, c.rms_eps))
        f.write(struct.pack(f"<{c.num_layers}i", *[{"gdn": 0, "full": 1, "cross": 2}[t] for t in types]))
        f.write(struct.pack("<5i", c.num_experts, c.experts_per_token if c.num_experts else 0,
                            c.expert_size if c.num_experts else 0, c.shared_expert_size if c.num_experts else 0,
                            int(c.norm_topk_prob)))
        f.write(ngram_header(c))
        f.write(struct.pack("<3i", c.loops, int(c.loop_mode == "residual"), -1 if m.exit is None else m.exit))
        f.write(struct.pack(f"<{c.num_layers}i", *[(i in m.readers) | (i in m.writers) << 1 for i in range(c.num_layers)]))
        write_model(f, m, c)
        f.write(struct.pack("<i", len(toks))); f.write(np.asarray(toks, np.int32).tobytes())
        f.write(np.stack(ref).astype(np.float32).tobytes())
    print(f"{a.out}: {''.join('A' if t == 'full' else 'G' for t in types)}, {len(toks)} reference tokens")


if __name__ == "__main__":
    main()
