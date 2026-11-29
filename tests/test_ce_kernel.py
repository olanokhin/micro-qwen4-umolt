"""Cross-entropy kernel against MLX's cross_entropy on fp32 logits: loss and gradient, fp32 and bf16 inputs."""
import mlx.core as mx
import mlx.nn as nn

from micro_qwen4.ce_kernel import cross_entropy_rows


def test_ce_matches_fp32_reference():
    mx.random.seed(0)
    for dtype, tol in ((mx.float32, 1e-5), (mx.bfloat16, 2e-2)):
        logits = (mx.random.normal((3, 77, 4128)) * 3).astype(dtype)
        y = mx.random.randint(0, 4128, (3, 77))
        w = mx.random.uniform(0, 1, (3, 77))
        ref = lambda z: mx.sum(nn.losses.cross_entropy(z.astype(mx.float32), y, reduction="none") * w)
        new = lambda z: mx.sum(cross_entropy_rows(z, y) * w)
        assert abs(float(ref(logits)) - float(new(logits))) < 1e-3 * abs(float(ref(logits)))
        gr, gn = mx.grad(ref)(logits).astype(mx.float32), mx.grad(new)(logits).astype(mx.float32)
        assert float(mx.max(mx.abs(gr - gn))) < tol * float(mx.max(mx.abs(gr))), dtype
