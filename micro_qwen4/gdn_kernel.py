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

Inputs: q, k (B, T, Hk, Dk), L2-normalized, per key head (value head h reads key head h / (H / Hk)),
q already scaled by Dk^-0.5;
v (B, T, H, Dv); g (B, T, H) log-decay; beta (B, T, H). All float32. The state starts at zero.
"""
import mlx.core as mx

CP = 32          # checkpoint every CP tokens (clean timing 2026-11-29: 32 best, 16 slowest) (CP * Dk/32 floats of registers per thread in the backward pass)

_HEADER = ""

_FWD = """
    constexpr int NP = Dk / 32;
    const uint lane = thread_position_in_threadgroup.x;
    const uint j = thread_position_in_grid.y;
    const uint n = thread_position_in_grid.z;
    const uint b = n / H, h = n % H, hk = h / (H / Hk);
    const int NC = (T + CP - 1) / CP;
    float s[NP];
    for (int e = 0; e < NP; ++e) s[e] = 0.0f;
    for (int t = 0; t < T; ++t) {
        if (t % CP == 0) {                       // checkpoint: the state before this chunk
            const int c = t / CP;
            for (int e = 0; e < NP; ++e) ckpt[(((size_t)n * NC + c) * Dv + j) * Dk + lane * NP + e] = s[e];
        }
        const size_t qk = ((size_t)b * T + t) * Hk * Dk + hk * Dk + lane * NP;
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
    const uint b = n / H, h = n % H, hk = h / (H / Hk);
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
            const size_t qk = ((size_t)b * T + t) * Hk * Dk + hk * Dk + lane * NP;
            const size_t gi = ((size_t)b * T + t) * H + h;
            const float a = metal::exp(g[gi]);
            float kv = 0.0f;
            for (int e = 0; e < NP; ++e) { s[e] *= a; kv += s[e] * k[qk + e]; }
            kv = simd_sum(kv);
            const float d = (v[((size_t)b * T + t) * H * Dv + h * Dv + j] - kv) * beta[gi];
            for (int e = 0; e < NP; ++e) s[e] += k[qk + e] * d;
        }
        for (int t = t1 - 1; t >= t0; --t) {     // and walk it backwards
            const size_t qk = ((size_t)b * T + t) * Hk * Dk + hk * Dk + lane * NP;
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
            {                                        // sum over the TJ columns of this threadgroup, all threads at once:
                constexpr int O = 2 * Dk;            // outputs (dq and dk entries)
                constexpr int R = (TJ * 32) / O;     // threads per output, neighbours in one SIMD group
                constexpr int COLS = TJ / R;         // columns each of them adds
                const uint o = jj * (32 / R) + lane / R, part = lane % R;
                const bool isq = o < (uint)Dk;
                const uint i = isq ? o : o - Dk;
                threadgroup float* red = isq ? red_q : red_k;
                float acc = 0.0f;
                for (int c2 = 0; c2 < COLS; ++c2) acc += red[(part * COLS + c2) * Dk + i];
                for (int sh = R / 2; sh > 0; sh /= 2) acc += simd_shuffle_xor(acc, (ushort)sh);
                if (part == 0) {
                    const size_t oi = ((((size_t)b * T + t) * H + h) * G + yg) * Dk + i;
                    if (isq) dq_p[oi] = acc; else dk_p[oi] = acc;
                }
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
    B, T, _, Dk = q.shape
    H, Dv = v.shape[2], v.shape[3]
    NC = (T + CP - 1) // CP
    tj = min(32, Dv)
    y, ckpt = _fwd(inputs=[q, k, v, g, beta],
                   template=[("T", T), ("H", H), ("Hk", q.shape[2]), ("Dk", Dk), ("Dv", Dv), ("CP", CP)],
                   grid=(32, Dv, B * H), threadgroup=(32, tj, 1),
                   output_shapes=[(B, T, H, Dv), (B * H, NC, Dv, Dk)], output_dtypes=[mx.float32, mx.float32])
    return y, ckpt


def _backward(q, k, v, g, beta, ckpt, dy):
    B, T, Hk, Dk = q.shape
    H, Dv = v.shape[2], v.shape[3]
    TJ = min(32, Dv)
    G = Dv // TJ
    dq_p, dk_p, dv, dg_p, dbeta_p = _bwd(
        inputs=[q, k, v, g, beta, ckpt, dy],
        template=[("T", T), ("H", H), ("Hk", q.shape[2]), ("Dk", Dk), ("Dv", Dv), ("CP", CP), ("TJ", TJ)],
        grid=(32, Dv, B * H), threadgroup=(32, TJ, 1),
        output_shapes=[(B, T, H, G, Dk), (B, T, H, G, Dk), (B, T, H, Dv), (B, T, H, Dv), (B, T, H, Dv)],
        output_dtypes=[mx.float32] * 5)
    dq = dq_p.sum(3).reshape(B, T, Hk, H // Hk, Dk).sum(3)      # value heads sharing a key head
    dk = dk_p.sum(3).reshape(B, T, Hk, H // Hk, Dk).sum(3)
    return dq, dk, dv, dg_p.sum(-1), dbeta_p.sum(-1)


@mx.custom_function
def _gdn_core(q, k, v, g, beta):
    return _forward(q, k, v, g, beta)            # (out, checkpoints): the backward reuses the checkpoints


@_gdn_core.vjp
def _gdn_core_vjp(primals, cotangents, outputs):
    q, k, v, g, beta = primals
    return _backward(q, k, v, g, beta, outputs[1], cotangents[0])


def gdn_fused(q, k, v, g, beta):
    """out (B, T, H, Dv). q must already carry the Dk^-0.5 scale."""
    return _gdn_core(q, k, v, g, beta)[0]


# ---------------------------------------------------------------- short causal conv + story mask + SiLU
# One thread per (batch, channel) walks the tokens; the last K-1 inputs stay in registers. A tap j steps back is used
# only if the token is at least j into its story (pos >= j), so the conv never reaches into the previous story.
# conv_w (C, K): w[:, K-1] multiplies the current token, w[:, K-1-j] the token j back (PyTorch layout).

_CONV_FWD = """
    const uint c = thread_position_in_grid.x, b = thread_position_in_grid.y;
    if (c >= C) return;
    float w[K], hist[K];
    for (int j = 0; j < K; ++j) { w[j] = conv_w[c * K + j]; hist[j] = 0.0f; }
    for (int t = 0; t < T; ++t) {
        const size_t i = ((size_t)b * T + t) * C + c;
        const int p = pos[(size_t)b * T + t];
        const float r = static_cast<float>(raw[i]);
        float acc = w[K - 1] * r;
        for (int j = 1; j < K; ++j) if (p >= j) acc += w[K - 1 - j] * hist[j - 1];
        for (int j = K - 2; j > 0; --j) hist[j] = hist[j - 1];
        hist[0] = r;
        out[i] = static_cast<OutT>(acc / (1.0f + metal::exp(-acc)));
    }
"""

_CONV_BWD = """
    const uint c = thread_position_in_grid.x, b = thread_position_in_grid.y;
    if (c >= C) return;
    float w[K], dw[K], fut[K];                    // fut[j-1] = dpre at t + j
    for (int j = 0; j < K; ++j) { w[j] = conv_w[c * K + j]; dw[j] = 0.0f; fut[j] = 0.0f; }
    for (int t = T - 1; t >= 0; --t) {
        const size_t bt = (size_t)b * T + t;
        const int p = pos[bt];
        float pre = 0.0f;
        for (int j = 0; j < K; ++j) if (p >= j) pre += w[K - 1 - j] * static_cast<float>(raw[(bt - j) * C + c]);
        const float sg = 1.0f / (1.0f + metal::exp(-pre));
        const float dpre = static_cast<float>(dout[bt * C + c]) * sg * (1.0f + pre * (1.0f - sg));
        float acc = w[K - 1] * dpre;
        for (int j = 1; j < K; ++j)
            if (t + j < T && pos[bt + j] >= j) acc += w[K - 1 - j] * fut[j - 1];
        draw[bt * C + c] = acc;
        for (int j = 0; j < K; ++j) if (p >= j) dw[K - 1 - j] += dpre * static_cast<float>(raw[(bt - j) * C + c]);
        for (int j = K - 2; j > 0; --j) fut[j] = fut[j - 1];
        fut[0] = dpre;
    }
    for (int j = 0; j < K; ++j) dw_p[((size_t)b * C + c) * K + j] = dw[j];
"""

_conv_fwd = mx.fast.metal_kernel(name="mq4_conv_fwd", input_names=["raw", "conv_w", "pos"], output_names=["out"], source=_CONV_FWD)
_conv_bwd = mx.fast.metal_kernel(name="mq4_conv_bwd", input_names=["raw", "conv_w", "pos", "dout"],
                                 output_names=["draw", "dw_p"], source=_CONV_BWD)


def _conv_launch(raw, conv_w, pos):
    B, T, C = raw.shape
    K = conv_w.shape[1]
    return _conv_fwd(inputs=[raw, conv_w.astype(mx.float32), pos.astype(mx.int32)],
                     template=[("T", T), ("C", C), ("K", K), ("OutT", raw.dtype)],
                     grid=(C, B, 1), threadgroup=(min(C, 256), 1, 1),
                     output_shapes=[raw.shape], output_dtypes=[raw.dtype])[0]


@mx.custom_function
def conv_silu(raw, conv_w, pos):
    """SiLU(causal depthwise conv of raw (B, T, C) with conv_w (C, K)), not crossing story starts (pos == 0)."""
    return _conv_launch(raw, conv_w, pos)


@conv_silu.vjp
def _conv_silu_vjp(primals, cotangent, output):
    raw, conv_w, pos = primals
    B, T, C = raw.shape
    K = conv_w.shape[1]
    draw, dw_p = _conv_bwd(inputs=[raw, conv_w.astype(mx.float32), pos.astype(mx.int32), cotangent],
                           template=[("T", T), ("C", C), ("K", K)],
                           grid=(C, B, 1), threadgroup=(min(C, 256), 1, 1),
                           output_shapes=[raw.shape, (B, C, K)], output_dtypes=[mx.float32, mx.float32])
    return draw.astype(raw.dtype), dw_p.sum(0).astype(conv_w.dtype), mx.zeros_like(pos)
