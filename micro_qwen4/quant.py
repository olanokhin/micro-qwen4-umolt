"""Board rounding of the weights, shared by QAT (scripts/train.py --qat w4r) and the eval of the board model
(scripts/instruct_eval.py --w4r)."""
import mlx.core as mx


def fake_quant(path, w):
    """The weight as the board sees it (esp/host_check.c, esp/mq4_build.c mq4_quant_w4r): matrices whose rows are a
    multiple of 32 go to W4R (one scale per row, max|row| / 7, round to nearest even, clamp to [-8, 7]); the MoE router
    to int8 rows (max|row| / 127); the GDN conv, the shared expert's gate, norms and vectors stay f32."""
    if w.ndim < 2 or w.shape[-1] % 32 or "conv_weight" in path or path.endswith("shared_expert_gate.weight"):
        return w
    levels, lo, hi = (127.0, -127.0, 127.0) if path.endswith("mlp.gate.weight") else (7.0, -8.0, 7.0)
    s = mx.max(mx.abs(w), axis=-1, keepdims=True) / levels + 1e-12
    return mx.clip(mx.round(w / s), lo, hi) * s
