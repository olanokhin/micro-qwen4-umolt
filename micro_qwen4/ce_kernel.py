"""Cross-entropy straight from bf16 logits, math in fp32 (Metal kernels, forward and backward).

The plain path casts the whole logits matrix (tokens x vocabulary, 16384 x 4128 per step) to fp32 and back for the
gradient, ~0.8 GB of extra memory traffic per step. Here one threadgroup per token row reads the bf16 logits once,
finds max and log-sum-exp in fp32 and writes the loss and the log-sum-exp; the backward reads the logits again and
writes the gradient softmax - one_hot directly in the logits' dtype.
"""
import mlx.core as mx

TG = 256

_FWD = """
    const uint row = threadgroup_position_in_grid.x, tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup, ln = thread_index_in_simdgroup;
    threadgroup float red[TG / 32];
    const size_t base = (size_t)row * V;
    float m = -INFINITY;
    for (int v = tid; v < V; v += TG) m = metal::max(m, static_cast<float>(logits[base + v]));
    m = simd_max(m);
    if (ln == 0) red[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = red[0];
    for (int i = 1; i < TG / 32; ++i) m = metal::max(m, red[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.0f;
    for (int v = tid; v < V; v += TG) s += metal::exp(static_cast<float>(logits[base + v]) - m);
    s = simd_sum(s);
    if (ln == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < TG / 32; ++i) tot += red[i];
        const float l = m + metal::log(tot);
        lse[row] = l;
        loss[row] = l - static_cast<float>(logits[base + targets[row]]);
    }
"""

_BWD = """
    const uint row = threadgroup_position_in_grid.x, tid = thread_position_in_threadgroup.x;
    const size_t base = (size_t)row * V;
    const float l = lse[row], gr = dloss[row];
    const int t = targets[row];
    for (int v = tid; v < V; v += TG) {
        const float p = metal::exp(static_cast<float>(logits[base + v]) - l);
        dlogits[base + v] = static_cast<OutT>((p - (v == t ? 1.0f : 0.0f)) * gr);
    }
"""

_fwd = mx.fast.metal_kernel(name="mq4_ce_fwd", input_names=["logits", "targets"], output_names=["loss", "lse"], source=_FWD)
_bwd = mx.fast.metal_kernel(name="mq4_ce_bwd", input_names=["logits", "targets", "lse", "dloss"],
                            output_names=["dlogits"], source=_BWD)


@mx.custom_function
def _ce_core(logits, targets):
    N, V = logits.shape
    return _fwd(inputs=[logits, targets.astype(mx.int32)], template=[("V", V), ("TG", TG)],
                grid=(N * TG, 1, 1), threadgroup=(TG, 1, 1),
                output_shapes=[(N,), (N,)], output_dtypes=[mx.float32, mx.float32])


@_ce_core.vjp
def _ce_core_vjp(primals, cotangents, outputs):
    logits, targets = primals
    N, V = logits.shape
    d = _bwd(inputs=[logits, targets.astype(mx.int32), outputs[1], cotangents[0]],
             template=[("V", V), ("TG", TG), ("OutT", logits.dtype)],
             grid=(N * TG, 1, 1), threadgroup=(TG, 1, 1),
             output_shapes=[logits.shape], output_dtypes=[logits.dtype])[0]
    return d, mx.zeros_like(targets)


def cross_entropy_rows(logits, targets):
    """Per-row cross-entropy (fp32) of logits (..., V) in any float dtype; same as nn.losses.cross_entropy(...,
    reduction='none') on fp32 logits, without the fp32 copy."""
    shape = logits.shape[:-1]
    return _ce_core(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))[0].reshape(shape)
