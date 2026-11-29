"""The fused Metal GDN kernel against the chunked MLX version: outputs and all five gradients.

    PYTHONPATH=. ../micro-qwen3/.venv/bin/python -m pytest -q tests/test_gdn_kernel.py
"""
import mlx.core as mx

from micro_qwen4.gdn_kernel import gdn_fused
from micro_qwen4.model import RESET_G, gdn_chunk, l2norm


def inputs(B=2, T=100, H=3, Dk=64, Dv=64, seed=0, resets=(0, 41)):
    mx.random.seed(seed)
    q = l2norm(mx.random.normal((B, T, H, Dk))); k = l2norm(mx.random.normal((B, T, H, Dk)))
    v = mx.random.normal((B, T, H, Dv)); g = -mx.random.uniform(0.0, 0.5, (B, T, H))
    beta = mx.random.uniform(0.0, 1.0, (B, T, H))
    for t in resets:
        g[:, t] = RESET_G
    w = mx.random.normal((B, T, H, Dv))               # a random upstream gradient
    return q, k, v, g, beta, w


def fused(q, k, v, g, beta):
    return gdn_fused(q * q.shape[-1] ** -0.5, k, v, g, beta)


def check(B, T, H, Dk, Dv):
    q, k, v, g, beta, w = inputs(B, T, H, Dk, Dv)
    ref, new = gdn_chunk(q, k, v, g, beta, 16), fused(q, k, v, g, beta)
    assert float(mx.max(mx.abs(ref - new))) < 1e-4
    lr = lambda *a: mx.sum(gdn_chunk(*a, 16) * w)
    ln = lambda *a: mx.sum(fused(*a) * w)
    gr = mx.grad(lr, argnums=(0, 1, 2, 3, 4))(q, k, v, g, beta)
    gn = mx.grad(ln, argnums=(0, 1, 2, 3, 4))(q, k, v, g, beta)
    for name, a, b in zip("q k v g beta".split(), gr, gn):
        scale = float(mx.max(mx.abs(a))) + 1e-6
        assert float(mx.max(mx.abs(a - b))) / scale < 1e-3, (name, B, T, H, Dk, Dv, float(mx.max(mx.abs(a - b))), scale)


def test_shapes():
    check(2, 100, 3, 64, 64)     # 5x192 heads, T not a multiple of the checkpoint step
    check(1, 512, 2, 64, 64)     # 12x128 heads, full window
    check(2, 70, 3, 32, 32)      # small heads of the V4 grid
    check(1, 64, 2, 32, 64)


def test_full_model_kernel_equals_chunked():
    """The whole model with the fused kernel: same logits and same gradients as with the chunked GDN."""
    import mlx.nn as nn
    import numpy as np
    from mlx.utils import tree_flatten
    from micro_qwen4.model import Config, Model, init_weights
    rng = np.random.default_rng(0)
    toks = [0] + [int(t) for t in rng.integers(1, 300, 60)] + [0] + [int(t) for t in rng.integers(1, 300, 40)]
    pos, p = [], 0
    for t in toks:
        p = 0 if t == 0 else p + 1; pos.append(p)
    x, ps = mx.array([toks, toks[::-1]]), mx.array([pos, pos])
    ps = mx.array([pos, [0] + list(range(1, len(toks)))])
    # reference: the step-by-step GDN (the chunked one loses precision on tiny decay gradients, ~1e-7, through
    # cancellation in its cumulative sums; the fused kernel walks the tokens like the reference)
    out = {}
    for kern, rec in ((False, True), (True, False)):
        mx.random.seed(3)                          # the conv and decay are drawn in the constructor
        m = init_weights(Model(Config(hidden_size=128, num_layers=4, gdn_value_heads=2, intermediate_size=256,
                                      vocab_size=300, gdn_kernel=kern)), seed=3)
        loss = lambda m: nn.losses.cross_entropy(m(x, ps, recurrent=rec), x, reduction="mean")
        l, g = nn.value_and_grad(m, loss)(m)
        out[kern] = (m(x, ps, recurrent=rec), dict(tree_flatten(g)))
    assert float(mx.max(mx.abs(out[False][0] - out[True][0]))) < 1e-4
    for name, a in out[False][1].items():
        b = out[True][1][name]
        assert float(mx.max(mx.abs(a - b))) <= 1e-3 * (float(mx.max(mx.abs(a))) + 1e-6), name


def test_conv_kernel_equals_ops():
    """conv + story mask + SiLU kernel: output and gradients (input, weights) equal the MLX ops version."""
    from micro_qwen4.gdn_kernel import conv_silu
    from micro_qwen4.model import Config, GatedDeltaNet
    mx.random.seed(5)
    layer = GatedDeltaNet(Config(hidden_size=64, gdn_value_heads=2, gdn_key_dim=32, gdn_value_dim=32))
    B, T, C = 2, 90, layer.conv_dim
    raw = mx.random.normal((B, T, C))
    pos = mx.array([[0] + list(range(1, 40)) + [0] + list(range(1, 50)), list(range(T))])
    w = mx.random.normal((B, T, C))
    ops = lambda raw, cw: mx.sum(GatedDeltaNet._conv(type("L", (), {"c": layer.c, "conv_weight": cw})(), raw, pos) * w)
    ker = lambda raw, cw: mx.sum(conv_silu(raw, cw, pos) * w)
    assert abs(float(ops(raw, layer.conv_weight) - ker(raw, layer.conv_weight))) < 1e-3
    for a, b in zip(mx.grad(ops, argnums=(0, 1))(raw, layer.conv_weight), mx.grad(ker, argnums=(0, 1))(raw, layer.conv_weight)):
        assert float(mx.max(mx.abs(a - b))) <= 1e-4 * (float(mx.max(mx.abs(a))) + 1e-6)


def test_key_heads_shared():
    """q, k per key head (one key head for three value heads) = the same heads repeated."""
    q, k, v, g, beta, w = inputs(B=2, T=80, H=3)
    q1, k1 = q[:, :, :1], k[:, :, :1]
    rep = lambda a: mx.repeat(a, 3, axis=2)
    f1 = lambda q, k: mx.sum(gdn_fused(q * 0.125, k, v, g, beta) * w)
    fr = lambda q, k: mx.sum(gdn_fused(rep(q) * 0.125, rep(k), v, g, beta) * w)
    assert abs(float(f1(q1, k1) - fr(q1, k1))) < 1e-3
    for a, b in zip(mx.grad(f1, argnums=(0, 1))(q1, k1), mx.grad(fr, argnums=(0, 1))(q1, k1)):
        assert float(mx.max(mx.abs(a - b))) <= 1e-4 * (float(mx.max(mx.abs(a))) + 1e-6)
