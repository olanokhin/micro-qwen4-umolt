"""RoPE kernel against the reference rope(): output and gradient, fp32 and bf16."""
import mlx.core as mx

from micro_qwen4.model import rope
from micro_qwen4.rope_kernel import rope_btHD


def test_rope_kernel():
    mx.random.seed(0)
    pos = mx.array([[0] + list(range(1, 30)) + [0] + list(range(1, 20)), list(range(50))])
    for dtype, tol in ((mx.float32, 1e-5), (mx.bfloat16, 2e-2)):
        x = mx.random.normal((2, 50, 4, 64)).astype(dtype)
        w = mx.random.normal((2, 50, 4, 64))
        ref = lambda x: mx.sum(rope(x.transpose(0, 2, 1, 3), pos, 16, 1e4).transpose(0, 2, 1, 3).astype(mx.float32) * w)
        new = lambda x: mx.sum(rope_btHD(x, pos, 16, 1e4).astype(mx.float32) * w)
        assert abs(float(ref(x) - new(x))) <= tol * abs(float(ref(x))) + 1e-3
        a, b = mx.grad(ref)(x).astype(mx.float32), mx.grad(new)(x).astype(mx.float32)
        assert float(mx.max(mx.abs(a - b))) <= tol * float(mx.max(mx.abs(a))) + 1e-5, dtype
