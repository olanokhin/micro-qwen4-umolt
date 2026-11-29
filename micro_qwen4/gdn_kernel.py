"""Fused Metal kernels for the gated delta rule, forward and backward, for training on the Mac (draft).

Same math as model.gdn_recurrent / gdn_chunk. The forward kernel follows mlx-lm's (mlx_lm/models/gated_delta.py):
one SIMD group of 32 threads per (batch, head, value column j); each thread keeps Dk/32 entries of that column of the
state in registers and the loop over tokens runs inside the kernel, so the state never goes to memory. On top of it
the forward pass stores the state every CP tokens (checkpoints) for the backward pass.

Backward: the tokens are walked back chunk by chunk (CP tokens). For each chunk the states are recomputed forward
from its checkpoint into registers, then the chunk is walked backwards. Every value column j has its own recurrence;
the gradients of q and k sum over the columns, which is done inside a threadgroup (TJ columns) through threadgroup
memory, the rest of the sum (Dv / TJ groups) and the sums of dg and dbeta over the columns are done by MLX after the
kernel.

Inputs: q, k (B, T, H, Dk), L2-normalized, repeated to the value heads, q already scaled by Dk^-0.5;
v (B, T, H, Dv); g (B, T, H) log-decay; beta (B, T, H). All float32. The state starts at zero.
"""
import mlx.core as mx

CP = 16          # checkpoint every CP tokens (CP * Dk/32 floats of registers per thread in the backward pass)

_HEADER = ""

_FWD = """
    constexpr int NP = Dk / 32;
    const uint lane = thread_position_in_threadgroup.x;
    const uint j = thread_position_in_grid.y;
    const uint n = thread_position_in_grid.z;
    const uint b = n / H, h = n % H;
    const int NC = (T + CP - 1) / CP;
    float s[NP];
    for (int e = 0; e < NP; ++e) s[e] = 0.0f;
    for (int t = 0; t < T; ++t) {
        if (t % CP == 0) {                       // checkpoint: the state before this chunk
            const int c = t / CP;
            for (int e = 0; e < NP; ++e) ckpt[(((size_t)n * NC + c) * Dv + j) * Dk + lane * NP + e] = s[e];
        }
        const size_t qk = ((size_t)b * T + t) * H * Dk + h * Dk + lane * NP;
        const size_t gi = ((size_t)b * T + t) * H + h;
        const float a = metal::exp(g[gi]);
        float kv = 0.0f;
        for (int e = 0; e < NP; ++e) { s[e] *= a; kv += s[e] * k[qk + e]; }
        kv = simd_sum(kv);
        const size_t vi = ((size_t)b * T + t) * H * Dv + h * Dv + j;
        const float d = (v[vi] - kv) * beta[gi];
        float o = 0.0f;
        for (int e = 0; e < NP; ++e) { s[e] += k[qk + e] * d; o += s[e] * q[qk + e]; }
        o = simd_sum(o);
        if (lane == 0) y[vi] = o;
    }
"""

_BWD = """
    constexpr int NP = Dk / 32;
    const uint lane = thread_position_in_threadgroup.x;
    const uint jj = thread_position_in_threadgroup.y;          // column inside the threadgroup
    const uint yg = threadgroup_position_in_grid.y;            // which group of TJ columns
    const uint j = yg * TJ + jj;
    const uint n = thread_position_in_grid.z;
    const uint b = n / H, h = n % H;
    const int NC = (T + CP - 1) / CP;
    const int G = Dv / TJ;
    const uint tid = jj * 32 + lane;
    threadgroup float red_q[TJ * Dk];
    threadgroup float red_k[TJ * Dk];

    float ds[NP];                                // dL/d(state column j) after the current step
    for (int e = 0; e < NP; ++e) ds[e] = 0.0f;
    float sp[CP][NP];                            // state before each step of the chunk
    for (int c = NC - 1; c >= 0; --c) {
        const int t0 = c * CP, t1 = min(T, t0 + CP);
        float s[NP];
        for (int e = 0; e < NP; ++e) s[e] = ckpt[(((size_t)n * NC + c) * Dv + j) * Dk + lane * NP + e];
        for (int t = t0; t < t1; ++t) {          // recompute the chunk forward
            for (int e = 0; e < NP; ++e) sp[t - t0][e] = s[e];
            const size_t qk = ((size_t)b * T + t) * H * Dk + h * Dk + lane * NP;
            const size_t gi = ((size_t)b * T + t) * H + h;
            const float a = metal::exp(g[gi]);
            float kv = 0.0f;
            for (int e = 0; e < NP; ++e) { s[e] *= a; kv += s[e] * k[qk + e]; }
            kv = simd_sum(kv);
            const float d = (v[((size_t)b * T + t) * H * Dv + h * Dv + j] - kv) * beta[gi];
            for (int e = 0; e < NP; ++e) s[e] += k[qk + e] * d;
        }
        for (int t = t1 - 1; t >= t0; --t) {     // and walk it backwards
            const size_t qk = ((size_t)b * T + t) * H * Dk + h * Dk + lane * NP;
            const size_t gi = ((size_t)b * T + t) * H + h;
            const size_t vi = ((size_t)b * T + t) * H * Dv + h * Dv + j;
            const float a = metal::exp(g[gi]);
            const float bt = beta[gi];
            float st[NP], kk[NP], qq[NP], kv = 0.0f;
            for (int e = 0; e < NP; ++e) { kk[e] = k[qk + e]; qq[e] = q[qk + e]; st[e] = a * sp[t - t0][e]; kv += st[e] * kk[e]; }
            kv = simd_sum(kv);
            const float r = v[vi] - kv;            // v - S~^T k
            const float d = bt * r;
            const float dyj = dy[vi];
            float dsT[NP], dq[NP], dk[NP], dd = 0.0f;
            for (int e = 0; e < NP; ++e) {
                const float snew = st[e] + d * kk[e];
                dq[e] = dyj * snew;                  // y = S_t^T q
                dsT[e] = ds[e] + dyj * qq[e];
                dd += dsT[e] * kk[e];
            }
            dd = simd_sum(dd);                       // dL/d delta
            const float dkv = -dd * bt;
            float da = 0.0f;
            for (int e = 0; e < NP; ++e) {
                dk[e] = d * dsT[e] + dkv * st[e];    // from S_t = S~ + k delta^T and kv = S~^T k
                const float dst = dsT[e] + dkv * kk[e];
                da += dst * sp[t - t0][e];
                ds[e] = a * dst;                     // S~ = a S_{t-1}
            }
            da = simd_sum(da);
            if (lane == 0) {
                dv[vi] = dd * bt;
                dbeta_p[vi] = dd * r;
                dg_p[vi] = da * a;
            }
            for (int e = 0; e < NP; ++e) { red_q[jj * Dk + lane * NP + e] = dq[e]; red_k[jj * Dk + lane * NP + e] = dk[e]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 2 * Dk) {                      // sum over the TJ columns of this threadgroup
                const bool isq = tid < Dk;
                const uint i = isq ? tid : tid - Dk;
                threadgroup float* red = isq ? red_q : red_k;
                float acc = 0.0f;
                for (int c2 = 0; c2 < TJ; ++c2) acc += red[c2 * Dk + i];
                const size_t oi = ((((size_t)b * T + t) * H + h) * G + yg) * Dk + i;
                if (isq) dq_p[oi] = acc; else dk_p[oi] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
"""

_fwd = mx.fast.metal_kernel(name="mq4_gdn_fwd", input_names=["q", "k", "v", "g", "beta"],
                            output_names=["y", "ckpt"], source=_FWD, header=_HEADER)
_bwd = mx.fast.metal_kernel(name="mq4_gdn_bwd", input_names=["q", "k", "v", "g", "beta", "ckpt", "dy"],
                            output_names=["dq_p", "dk_p", "dv", "dg_p", "dbeta_p"], source=_BWD, header=_HEADER)


def _forward(q, k, v, g, beta):
    B, T, H, Dk = q.shape
    Dv = v.shape[-1]
    NC = (T + CP - 1) // CP
    tj = min(32, Dv)
    y, ckpt = _fwd(inputs=[q, k, v, g, beta],
                   template=[("T", T), ("H", H), ("Dk", Dk), ("Dv", Dv), ("CP", CP)],
                   grid=(32, Dv, B * H), threadgroup=(32, tj, 1),
                   output_shapes=[(B, T, H, Dv), (B * H, NC, Dv, Dk)], output_dtypes=[mx.float32, mx.float32])
    return y, ckpt


def _backward(q, k, v, g, beta, ckpt, dy):
    B, T, H, Dk = q.shape
    Dv = v.shape[-1]
    TJ = min(32, Dv)
    G = Dv // TJ
    dq_p, dk_p, dv, dg_p, dbeta_p = _bwd(
        inputs=[q, k, v, g, beta, ckpt, dy],
        template=[("T", T), ("H", H), ("Dk", Dk), ("Dv", Dv), ("CP", CP), ("TJ", TJ)],
        grid=(32, Dv, B * H), threadgroup=(32, TJ, 1),
        output_shapes=[(B, T, H, G, Dk), (B, T, H, G, Dk), (B, T, H, Dv), (B, T, H, Dv), (B, T, H, Dv)],
        output_dtypes=[mx.float32] * 5)
    return dq_p.sum(3), dk_p.sum(3), dv, dg_p.sum(-1), dbeta_p.sum(-1)


@mx.custom_function
def gdn_fused(q, k, v, g, beta):
    """out (B, T, H, Dv). q must already carry the Dk^-0.5 scale."""
    return _forward(q, k, v, g, beta)[0]


@gdn_fused.vjp
def _gdn_fused_vjp(primals, cotangent, output):
    q, k, v, g, beta = primals
    _, ckpt = _forward(q, k, v, g, beta)          # cheap compared with the backward pass; keeps the draft simple
    return _backward(q, k, v, g, beta, ckpt, cotangent)
