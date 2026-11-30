"""Muon for the hidden matrices (plan, V9), Moonlight style (Moonshot, arXiv 2502.16982).

Momentum with Nesterov, then the update is orthogonalized by Newton-Schulz iterations (Keller Jordan's quintic) and
scaled by 0.2 * sqrt(max(rows, cols)), so its RMS matches AdamW's and the AdamW learning rate and weight decay carry
over. Decoupled weight decay. Arrays with more than two dimensions are batches of matrices: the MoE experts
[experts, out, in] are orthogonalized one by one (MLX's own Muon flattens them into one matrix).
"""
import mlx.core as mx
import mlx.optimizers as optim


def newton_schulz(G, steps=5, eps=1e-7):
    """Approximate U V^T of G = U S V^T for every matrix in the last two dimensions."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.astype(mx.float32)
    tall = X.shape[-2] > X.shape[-1]
    if tall:
        X = mx.swapaxes(X, -1, -2)
    X = X / (mx.sqrt(mx.sum(X * X, axis=(-2, -1), keepdims=True)) + eps)
    for _ in range(steps):
        A = X @ mx.swapaxes(X, -1, -2)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if tall:
        X = mx.swapaxes(X, -1, -2)
    return X


class Muon(optim.Optimizer):
    def __init__(self, learning_rate, momentum=0.95, weight_decay=0.1, ns_steps=5):
        super().__init__()
        self._maybe_schedule("learning_rate", learning_rate)
        self.momentum, self.weight_decay, self.ns_steps = momentum, weight_decay, ns_steps

    def init_single(self, parameter, state):
        state["v"] = mx.zeros_like(parameter)

    def apply_single(self, gradient, parameter, state):
        v = self.momentum * state["v"] + gradient
        state["v"] = v
        u = gradient + self.momentum * v                                  # Nesterov
        o = newton_schulz(u, self.ns_steps)
        scale = 0.2 * max(u.shape[-2], u.shape[-1]) ** 0.5
        lr = self.learning_rate.astype(parameter.dtype)
        return parameter * (1 - lr * self.weight_decay) - lr * scale * o.astype(parameter.dtype)
