"""Muon for the hidden matrices (plan, V9), Moonlight style (Moonshot, arXiv 2502.16982).

Momentum with Nesterov, then the update is orthogonalized by Newton-Schulz iterations (Keller Jordan's quintic) and
scaled by 0.2 * sqrt(max(rows, cols)), so its RMS matches AdamW's and the AdamW learning rate and weight decay carry
over. Decoupled weight decay. Arrays with more than two dimensions are batches of matrices: the MoE experts
[experts, out, in] are orthogonalized one by one (MLX's own Muon flattens them into one matrix).
All matrices of the same shape go through Newton-Schulz as one batch (one call per shape instead of one per array:
the per-array calls, not the arithmetic, were most of Muon's cost on the Mac).
"""
from collections import defaultdict

import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten


def _at(tree, path):
    for k in path.split("."):
        tree = tree[int(k)] if isinstance(tree, list) else tree[k]
    return tree


def newton_schulz(G, steps=5, eps=1e-7):
    """Approximate U V^T of G = U S V^T for every matrix in the last two dimensions (bf16 iterations)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    G = G.astype(mx.float32)
    tall = G.shape[-2] > G.shape[-1]
    if tall:
        G = mx.swapaxes(G, -1, -2)
    # the norm in fp32, the iterations in bf16 (as Keller Jordan's Muon: the quintic is robust to it)
    X = (G / (mx.sqrt(mx.sum(G * G, axis=(-2, -1), keepdims=True)) + eps)).astype(mx.bfloat16)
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

    def apply_gradients(self, gradients, parameters):
        if not self._initialized:
            self.init(gradients)
        for param, scheduler in self._schedulers.items():
            self.state[param] = scheduler(self.step)
        self.state["step"] = self.step + 1
        lr = self.learning_rate
        groups = defaultdict(list)                                       # (rows, cols) -> [(path, u as [n, r, c], shape)]
        out = {}
        for path, g in tree_flatten(gradients):
            st, p = _at(self.state, path), _at(parameters, path)
            v = self.momentum * st["v"] + g
            st["v"] = v
            u = g + self.momentum * v                                     # Nesterov
            if u.ndim < 2:                                                # not expected (the filter sends matrices only)
                out[path] = p * (1 - lr.astype(p.dtype) * self.weight_decay) - lr.astype(p.dtype) * u
                continue
            r, c = u.shape[-2], u.shape[-1]
            groups[(r, c)].append((path, u.reshape(-1, r, c), u.shape, p))
        for (r, c), items in groups.items():
            O = newton_schulz(mx.concatenate([it[1] for it in items], axis=0), self.ns_steps)
            scale = 0.2 * max(r, c) ** 0.5
            off = 0
            for path, u3, shape, p in items:
                n = u3.shape[0]
                o = O[off: off + n].reshape(shape); off += n
                lrp = lr.astype(p.dtype)
                out[path] = p * (1 - lrp * self.weight_decay) - lrp * scale * o.astype(p.dtype)
        return tree_unflatten(list(out.items()))

    def apply_single(self, gradient, parameter, state):
        v = self.momentum * state["v"] + gradient
        state["v"] = v
        u = gradient + self.momentum * v                                  # Nesterov
        o = newton_schulz(u, self.ns_steps)
        scale = 0.2 * max(u.shape[-2], u.shape[-1]) ** 0.5
        lr = self.learning_rate.astype(parameter.dtype)
        return parameter * (1 - lr * self.weight_decay) - lr * scale * o.astype(parameter.dtype)
