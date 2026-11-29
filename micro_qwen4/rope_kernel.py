"""Partial RoPE as one Metal kernel (forward and backward), positions per token (they restart in every story).

x (B, T, H, D) contiguous, pos (B, T). The first `rd` dims of each head are rotated in the rotate-half layout of
transformers (pairs i and i + rd/2, frequency theta^(-j / (rd/2))), the rest is copied. The backward of a rotation is
the rotation by the opposite angle: the same kernel with the sine's sign flipped.
"""
import math

import mlx.core as mx

_SRC = """
    const uint idx = thread_position_in_grid.x;
    if (idx >= N) return;
    const uint i = idx % D, bt = idx / (H * D);
    if (i >= RD) { out[idx] = x[idx]; return; }
    constexpr uint HALF = RD / 2;
    const uint j = i % HALF;
    const float ang = (float)pos[bt] * metal::exp(-lt[0] * (float)j / (float)HALF);
    const float c = metal::cos(ang), s = SIGN * metal::sin(ang);
    const float xi = static_cast<float>(x[idx]);
    const float r = i < HALF ? xi * c - static_cast<float>(x[idx + HALF]) * s
                             : xi * c + static_cast<float>(x[idx - HALF]) * s;
    out[idx] = static_cast<OutT>(r);
"""
_kern = mx.fast.metal_kernel(name="mq4_rope", input_names=["x", "pos", "lt"], output_names=["out"], source=_SRC)


def _run(x, pos, rd, theta, sign):
    B, T, H, D = x.shape
    N = B * T * H * D
    return _kern(inputs=[x, pos.astype(mx.int32), mx.array([math.log(theta)], mx.float32)],
                 template=[("N", N), ("H", H), ("D", D), ("RD", rd), ("SIGN", sign), ("OutT", x.dtype)],
                 grid=(N, 1, 1), threadgroup=(256, 1, 1), output_shapes=[x.shape], output_dtypes=[x.dtype])[0]


def rope_btHD(x, pos, rd, theta):
    """RoPE on x laid out (B, T, H, D)."""
    @mx.custom_function
    def f(x, pos):
        return _run(x, pos, rd, theta, 1)

    @f.vjp
    def f_vjp(primals, cotangent, output):
        return _run(cotangent, primals[1], rd, theta, -1), mx.zeros_like(primals[1])

    return f(x, pos)
