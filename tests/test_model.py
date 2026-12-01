"""Checks of the micro-qwen4 MLX model.

    PYTHONPATH=. ../micro-qwen3/.venv/bin/python -m pytest -q tests/test_model.py
"""
import mlx.core as mx
import numpy as np
from mlx_lm.models.gated_delta import gated_delta_kernel, gated_delta_ops

from micro_qwen4.model import Config, Model, RESET_G, gdn_chunk, gdn_recurrent, init_weights, l2norm


def rand_gdn(B=2, T=150, H=3, Dk=64, Dv=64, seed=0, resets=()):
    mx.random.seed(seed)
    q = l2norm(mx.random.normal((B, T, H, Dk)))
    k = l2norm(mx.random.normal((B, T, H, Dk)))
    v = mx.random.normal((B, T, H, Dv))
    g = -mx.random.uniform(0.0, 0.5, (B, T, H))
    beta = mx.random.uniform(0.0, 1.0, (B, T, H))
    for t in resets:
        g[:, t] = RESET_G
    return q, k, v, g, beta


def maxdiff(a, b):
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))))


def test_chunk_equals_recurrent():
    for T in (64, 150, 512):
        q, k, v, g, beta = rand_gdn(T=T, resets=(0, 37, 101) if T > 101 else (0,))
        ref = gdn_recurrent(q, k, v, g, beta)[0]
        for chunk in (16, 64):
            assert maxdiff(gdn_chunk(q, k, v, g, beta, chunk), ref) < 2e-4, (T, chunk)


def test_recurrent_equals_mlx_lm():
    """mlx-lm's Qwen3-Next gated delta rule: multiplicative decay, q already scaled, state (B, H, Dv, Dk)."""
    q, k, v, g, beta = rand_gdn(T=100)
    ours = gdn_recurrent(q, k, v, g, beta)[0]
    theirs = gated_delta_ops(q * 64 ** -0.5, k, v, mx.exp(g), beta)[0]
    assert maxdiff(ours, theirs) < 1e-4
    kernel = gated_delta_kernel(q * 64 ** -0.5, k, v, mx.exp(g), beta, mx.zeros((2, 3, 64, 64)))[0]
    assert maxdiff(ours, kernel) < 1e-3


def test_reset_isolates_stories():
    """A reset at t wipes the state: the output after it equals running the second part alone."""
    q, k, v, g, beta = rand_gdn(T=120, resets=(0, 50))
    whole = gdn_chunk(q, k, v, g, beta)
    alone = gdn_chunk(q[:, 50:], k[:, 50:], v[:, 50:], g[:, 50:], beta[:, 50:])
    assert maxdiff(whole[:, 50:], alone) < 2e-4


def small_model(**kw):
    c = Config(hidden_size=64, num_layers=4, gdn_key_heads=1, gdn_value_heads=2, gdn_key_dim=32, gdn_value_dim=32,
               attn_heads=2, head_dim=32, rotary_dim=16, intermediate_size=128, vocab_size=300, chunk_size=16, **kw)
    m = init_weights(Model(c), seed=1)
    # bigger random norms and decay so the checks are not trivially near zero
    return m


def positions(tokens, eot=0):
    pos, p = [], 0
    for t in tokens:
        p = 0 if t == eot else p + 1
        pos.append(p)
    return pos


def test_model_paths_agree_and_stories_are_isolated():
    ng = {"ngram_orders": [2, 3], "ngram_rows": [64, 128], "ngram_heads": 2, "ngram_dim": 8}
    for kw in ({}, {"num_experts": 4, "experts_per_token": 2, "expert_size": 32, "shared_expert_size": 32}, ng,
               {**ng, "ngram_pad": True, "ngram_sqrt_gate": True, "ngram_conv": 4}):
        m = small_model(**kw)
        if kw.get("ngram_orders"):                   # tables and conv big enough to matter
            m.ngram.table.weight = mx.random.normal(m.ngram.table.weight.shape)
            if kw.get("ngram_conv"):
                m.ngram.conv_weight = mx.random.normal(m.ngram.conv_weight.shape)
        rng = np.random.default_rng(0)
        a = [0] + [int(t) for t in rng.integers(1, 300, 40)]
        b = [0] + [int(t) for t in rng.integers(1, 300, 30)]
        toks = a + b
        x = mx.array([toks]); p = mx.array([positions(toks)])
        chunk = m(x, p)
        rec = m(x, p, recurrent=True)
        assert maxdiff(chunk, rec) < 2e-3
        caches = [dict() for _ in m.layers]
        steps = mx.stack([m.step(t, pp, caches) for t, pp in zip(toks, positions(toks))])
        assert maxdiff(steps, chunk[0]) < 2e-3
        alone = m(mx.array([b]), mx.array([positions(b)]))
        assert maxdiff(chunk[0, len(a):], alone[0]) < 2e-3     # the second story does not see the first


def test_causal():
    m = small_model()
    toks = [0] + list(range(1, 60))
    x1 = mx.array([toks]); x2 = mx.array([toks[:40] + [7] * 20])
    p = mx.array([positions(toks)])
    assert maxdiff(m(x1, p)[:, :40], m(x2, p)[:, :40]) < 1e-5


def test_loops_one_equals_plain():
    """loops=1 through forward_loops is the plain model."""
    m = small_model()
    toks = [0] + list(range(1, 40))
    x = mx.array([toks]); p = mx.array([positions(toks)])
    assert maxdiff(m.forward_loops(x, p, loops=1)[0][-1], m(x, p)) < 1e-6


def test_loop_kv_generation_is_the_recurrence():
    """MoLT-KV: one pass per token with cached memory equals the parallel unroll with as many loops as tokens
    (token t settles at loop t + 1), stories stay isolated, and the n-gram layer and MoE work inside the loops."""
    moe = {"num_experts": 4, "experts_per_token": 2, "expert_size": 32, "shared_expert_size": 32}
    ng = {"ngram_orders": [2, 3], "ngram_rows": [64, 128], "ngram_heads": 2, "ngram_dim": 8}
    for kw in ({}, {"loop_exit": 2}, {**moe, **ng}, {"loop_readers": [1, 3]}, {"loop_depth": True},
               {"full_attention_layers": [1], "loop_decoder": 1}, {"loop_readers": [0, 1, 2], "full_attention_layers": [3],
               "loop_depth": False, "loop_decoder": 1}):
        m = small_model(loops=2, **kw)
        if kw.get("ngram_orders"):
            m.ngram.table.weight = mx.random.normal(m.ngram.table.weight.shape)
        for i in m.readers:                          # memory big enough to matter
            mxr = m.layers[i].mixer
            if hasattr(mxr, "mem_v_proj"):
                mxr.mem_v_proj.weight = mx.random.normal(mxr.mem_v_proj.weight.shape) * 0.3
            else:
                mxr.mem_in.weight = mx.random.normal(mxr.mem_in.weight.shape) * 0.3
        rng = np.random.default_rng(1)
        a = [0] + [int(t) for t in rng.integers(1, 300, 9)]
        b = [0] + [int(t) for t in rng.integers(1, 300, 7)]
        toks = a + b
        x = mx.array([toks]); p = mx.array([positions(toks)])
        unroll = m(x, p, loops=len(a))
        caches = [dict() for _ in m.layers]
        steps = mx.stack([m.step(t, pp, caches) for t, pp in zip(toks, positions(toks))])
        assert maxdiff(steps, unroll[0]) < 2e-3, kw
        one = m(x, p, loops=1)                       # the memory changes the predictions
        assert maxdiff(one[0, :1], unroll[0, :1]) < 2e-3 and maxdiff(one[0, :len(a)], unroll[0, :len(a)]) > 1e-3
        alone = m(mx.array([b]), mx.array([positions(b)]), loops=len(a))
        assert maxdiff(unroll[0, len(a):], alone[0]) < 2e-3, kw


def test_loop_residual_runs():
    m = small_model(loops=2, loop_mode="residual")
    toks = [0] + list(range(1, 30))
    x = mx.array([toks]); p = mx.array([positions(toks)])
    logits, aux = m.forward_loops(x, p)
    assert len(logits) == 2 and maxdiff(logits[0], logits[1]) > 1e-3


def test_fused_memory_read_equals_reference():
    """The training path of the memory read (fused attention, diagonal blocks) equals the explicit softmax."""
    from micro_qwen4.model import Attention
    m = small_model(loops=2)
    a = m.layers[3].mixer
    B, H, G, T, D = 2, 2, 1, 40, 32
    mx.random.seed(5)
    q = mx.random.normal((B, H, T, D)); k, v, mk, mv = (mx.random.normal((B, G, T, D)) for _ in range(4))
    depth = [(mx.random.normal((B, G, T, D)), mx.random.normal((B, G, T, D))) for _ in range(2)]
    toks = [0] + list(range(1, 20)) + [0] + list(range(1, 20))
    smask = Model.doc_mask(mx.array([positions(toks)] * B), 1)
    for dep in ((), depth):
        assert maxdiff(a._read_memory(q, k, v, mk, mv, smask, dep), a._read_memory_ref(q, k, v, mk, mv, smask, dep)) < 1e-4
