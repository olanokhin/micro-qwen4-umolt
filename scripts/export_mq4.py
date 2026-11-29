"""Export a trained micro-qwen4 run to the f32 file the C engine (esp/mq4.c) reads, plus reference logits from
Model.step for a few tokens of a validation story, so esp/host_check.c can compare the engine with MLX.

    PYTHONPATH=. python scripts/export_mq4.py runs/thr-5x192-200M build/mq4/5x192.f32 --tokens 48

File: b"MQ4F", int32 version=1, int32 config [vocab dim layers inter nk nv dk dv conv_k heads kv_heads hd rot max_pos],
f32 [theta eps], int32 full[layers], then f32 tensors in the order of write_model, then int32 n, int32 tokens[n],
f32 logits[n][vocab]. Norm weights are written as the effective ones (1 + w for the zero-centered RMSNorms).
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
        else:
            put(mx.concatenate([mx_.q_proj.weight, mx_.k_proj.weight, mx_.v_proj.weight], axis=0))
            put(1 + mx_.q_norm.weight); put(1 + mx_.k_norm.weight)
            put(mx_.o_proj.weight)
        put(mx.concatenate([blk.mlp.gate_proj.weight, blk.mlp.up_proj.weight], axis=0)); put(blk.mlp.down_proj.weight)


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
    for p, t in enumerate(toks):
        lg = m.step(int(t), p, caches)
        mx.eval(lg)
        ref.append(np.array(lg, dtype=np.float32))
    types = c.layer_types()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "wb") as f:
        f.write(b"MQ4F"); f.write(struct.pack("<i", 1))
        f.write(struct.pack("<14i", c.vocab_size, c.hidden_size, c.num_layers, c.intermediate_size, c.gdn_key_heads,
                            c.gdn_value_heads, c.gdn_key_dim, c.gdn_value_dim, c.conv_kernel, c.attn_heads,
                            c.attn_kv_heads, c.head_dim, c.rotary_dim, 512))
        f.write(struct.pack("<2f", c.rope_theta, c.rms_eps))
        f.write(struct.pack(f"<{c.num_layers}i", *[t == "full" for t in types]))
        write_model(f, m, c)
        f.write(struct.pack("<i", len(toks))); f.write(np.asarray(toks, np.int32).tobytes())
        f.write(np.stack(ref).astype(np.float32).tobytes())
    print(f"{a.out}: {''.join('A' if t == 'full' else 'G' for t in types)}, {len(toks)} reference tokens")


if __name__ == "__main__":
    main()
