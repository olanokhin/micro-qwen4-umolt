"""micro-qwen4 on MLX: the text architecture of the Qwen4 preview (Qwen3.8-Flash-Next, transformers `qwen4_exp`),
scaled down for the ESP32-S3. Ported from transformers' modeling_qwen4_exp.py (copy in
micro-qwen3/experiments/board-size/qwen38/transformers-qwen4_exp/).

Kept as in Qwen4: hybrid of Gated DeltaNet (GDN) and gated full attention (every 4th layer full), GDN with a short
causal conv, L2-normalized q/k, decay alpha = exp(-exp(A) softplus(a + dt_bias)), write strength beta = sigmoid,
sigmoid output gate on an RMS-normalized output; full attention with q/k RMSNorm, partial RoPE and a sigmoid output
gate; zero-centered RMSNorm ((1 + w) scale, w starts at 0); SwiGLU MLP or MoE with a shared expert.
Not taken: QSA (budget 2048 > our context), MTP head, gated residual, vision.
Ours: tied embeddings, one KV head, RoPE theta 1e4 (context 512), documents isolated inside a packed window
(the GDN state and the conv reset at each <|endoftext|>, attention never crosses into another story).

Inputs: tokens (B, T) and pos (B, T), the position of each token inside its own story (0 at its <|endoftext|>).
"""
import math
from dataclasses import asdict, dataclass, field

import mlx.core as mx
import mlx.nn as nn


@dataclass
class Config:
    vocab_size: int = 4128                 # 4096 text tokens + <|endoftext|> + reserved order tokens
    hidden_size: int = 192
    num_layers: int = 5
    full_attention_interval: int = 4       # Qwen4: layers 3, 7, ... are full attention
    full_attention_layers: list | None = None   # explicit list overrides the interval
    # Gated DeltaNet
    gdn_key_heads: int = 1
    gdn_value_heads: int = 3
    gdn_key_dim: int = 64
    gdn_value_dim: int = 64
    conv_kernel: int = 4
    chunk_size: int = 64
    gdn_kernel: bool = True                # fused Metal kernel (micro_qwen4/gdn_kernel.py) instead of chunked ops
    # full attention
    attn_heads: int = 4
    attn_kv_heads: int = 1
    head_dim: int = 64
    rotary_dim: int = 16                   # Qwen4: partial_rotary_factor 0.25 of the head
    rope_theta: float = 10000.0
    # MLP: dense SwiGLU, or MoE when num_experts > 0
    intermediate_size: int = 576
    num_experts: int = 0
    experts_per_token: int = 2
    expert_size: int = 192
    shared_expert_size: int = 0
    norm_topk_prob: bool = True             # renormalize the picked weights (Qwen); with one active expert this cuts the router off the loss
    router_aux_coef: float = 0.001
    # n-gram layer (plan, V5; DeepSeek Engram, simplified): hashed tables of n-gram embeddings, read before layer
    # ngram_layer and added to the residual through a gate from the hidden state. None: no layer.
    ngram_orders: list | None = None       # e.g. [2, 3]
    ngram_rows: list | None = None         # rows per hash head for each order (powers of two), e.g. [65536, 131072]
    ngram_heads: int = 2                   # hash heads per order (different hashes, separate rows)
    ngram_dim: int = 16                    # width of a row
    ngram_layer: int = 1
    # parts of the original recipe (Qwen3.8-Flash-Next PLE layer; off = the simplified layer of the first grid)
    ngram_pad: bool = False                # missing context before the story start is <|endoftext|> (else no row)
    ngram_sqrt_gate: bool = False          # gate = sigmoid(sign(s) sqrt|s|) of the match s (else sigmoid(s))
    ngram_conv: int = 0                    # kernel of the short depthwise conv on the gated value (dilation = the
                                           # largest order, SiLU, zero init, added); 0: none
    ngram_muon: bool = False               # key and value projections on Muon (scripts/train.py), else AdamW
    rms_eps: float = 1e-6
    init_std: float = 0.02

    def layer_types(self):
        if self.full_attention_layers is not None:
            full = set(self.full_attention_layers)
        else:
            full = {l for l in range(self.num_layers) if l % self.full_attention_interval == self.full_attention_interval - 1}
            if not full:
                full = {self.num_layers - 1}
        return ["full" if l in full else "gdn" for l in range(self.num_layers)]

    def to_dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    """Zero-centered RMSNorm (Qwen3-Next / Qwen4): y = x / rms(x) * (1 + w), w starts at 0."""

    def __init__(self, dims, eps=1e-6):
        super().__init__()
        self.weight = mx.zeros((dims,))
        self.eps = eps

    def __call__(self, x):
        return mx.fast.rms_norm(x, (1.0 + self.weight).astype(x.dtype), self.eps)


class GatedRMSNorm(nn.Module):
    """GDN output norm: RMSNorm (plain weight, starts at 1) times a sigmoid gate (Qwen4 output_gate_type = sigmoid)."""

    def __init__(self, dims, eps=1e-6):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def __call__(self, x, gate):
        return mx.fast.rms_norm(x, self.weight.astype(x.dtype), self.eps) * mx.sigmoid(gate.astype(mx.float32)).astype(x.dtype)


def l2norm(x, eps=1e-6):
    return x * mx.rsqrt(mx.sum(x * x, axis=-1, keepdims=True) + eps)


def gdn_recurrent(q, k, v, g, beta, state=None):
    """Reference: the gated delta rule token by token (Qwen4 torch_recurrent_gated_delta_rule).
    q, k: (B, T, H, Dk), already L2-normalized and repeated to the value heads; v: (B, T, H, Dv); g, beta: (B, T, H).
    Returns (out (B, T, H, Dv), state (B, H, Dk, Dv))."""
    B, T, H, Dk = k.shape
    Dv = v.shape[-1]
    q = q.astype(mx.float32) * Dk ** -0.5
    k, v, g, beta = (x.astype(mx.float32) for x in (k, v, g, beta))
    S = mx.zeros((B, H, Dk, Dv), mx.float32) if state is None else state
    outs = []
    for t in range(T):
        S = S * mx.exp(g[:, t])[..., None, None]
        kv = mx.sum(S * k[:, t][..., None], axis=-2)                    # S^T k
        delta = (v[:, t] - kv) * beta[:, t][..., None]
        S = S + k[:, t][..., None] * delta[..., None, :]
        outs.append(mx.sum(S * q[:, t][..., None], axis=-2))           # S^T q
    return mx.stack(outs, axis=1), S


def _tri(n, k):
    i = mx.arange(n)
    return i[:, None] - i[None, :] >= k        # k=0: lower triangle with the diagonal, k=1: strictly lower


def gdn_chunk(q, k, v, g, beta, chunk=64):
    """The same rule in chunks (Qwen4 torch_chunk_gated_delta_rule), for training. The triangular solve of the UT
    transform is done as a product of matrix squares, (I + L)^-1 = (I - L)(I + L^2)(I + L^4)..., so it runs on the
    GPU and MLX can take its gradient. Shapes as in gdn_recurrent; returns out (B, T, H, Dv)."""
    B, T, H, Dk = k.shape
    Dv = v.shape[-1]
    q = q.astype(mx.float32) * Dk ** -0.5
    k, v, g, beta = (x.astype(mx.float32) for x in (k, v, g, beta))
    q, k, v = (x.transpose(0, 2, 1, 3) for x in (q, k, v))            # (B, H, T, D)
    g, beta = g.transpose(0, 2, 1), beta.transpose(0, 2, 1)           # (B, H, T)
    pad = (-T) % chunk
    if pad:
        q, k, v = (mx.pad(x, [(0, 0), (0, 0), (0, pad), (0, 0)]) for x in (q, k, v))
        g, beta = (mx.pad(x, [(0, 0), (0, 0), (0, pad)]) for x in (g, beta))
    N = (T + pad) // chunk
    kb, vb = k * beta[..., None], v * beta[..., None]
    q, k, kb, vb = (x.reshape(B, H, N, chunk, -1) for x in (q, k, kb, vb))
    cum = mx.cumsum(g.reshape(B, H, N, chunk), axis=-1)
    low, strict = _tri(chunk, 0), _tri(chunk, 1)
    diff = cum[..., :, None] - cum[..., None, :]
    decay = mx.where(low, mx.exp(mx.where(low, diff, 0.0)), 0.0)        # exp(cum_i - cum_j) for j <= i
    L = mx.where(strict, (kb @ k.swapaxes(-1, -2)) * decay, 0.0)
    eye = mx.eye(chunk)
    Tm, P = eye - L, L
    for _ in range(int(math.log2(chunk)) - 1):
        P = P @ P
        Tm = Tm @ (eye + P)
    new_v = Tm @ vb
    k_cum = Tm @ (kb * mx.exp(cum)[..., None])
    attn = (q @ k.swapaxes(-1, -2)) * decay
    qd = q * mx.exp(cum)[..., None]
    kd = k * mx.exp(cum[..., -1:] - cum)[..., None]
    chunk_decay = mx.exp(cum[..., -1])[..., None, None]
    S = mx.zeros((B, H, Dk, Dv), mx.float32)
    outs = []
    for i in range(N):
        vn = new_v[:, :, i] - k_cum[:, :, i] @ S
        outs.append(qd[:, :, i] @ S + attn[:, :, i] @ vn)
        S = S * chunk_decay[:, :, i] + kd[:, :, i].swapaxes(-1, -2) @ vn
    out = mx.stack(outs, axis=2).reshape(B, H, N * chunk, Dv)[:, :, :T]
    return out.transpose(0, 2, 1, 3)


RESET_G = -60.0        # log-decay at the first token of a story: exp(-60) wipes the state from the previous story


class GatedDeltaNet(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.kd, self.vd = c.gdn_key_heads * c.gdn_key_dim, c.gdn_value_heads * c.gdn_value_dim
        self.conv_dim = 2 * self.kd + self.vd
        self.in_proj_qkv = nn.Linear(c.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(c.hidden_size, self.vd, bias=False)
        self.in_proj_b = nn.Linear(c.hidden_size, c.gdn_value_heads, bias=False)
        self.in_proj_a = nn.Linear(c.hidden_size, c.gdn_value_heads, bias=False)
        bound = 1 / math.sqrt(c.conv_kernel)          # PyTorch's default init for a depthwise conv
        self.conv_weight = mx.random.uniform(-bound, bound, (self.conv_dim, c.conv_kernel))   # tap j looks j-1 back... see _conv
        self.dt_bias = mx.ones((c.gdn_value_heads,))
        self.A_log = mx.log(mx.random.uniform(0.01, 16.0, (c.gdn_value_heads,)))
        self.norm = GatedRMSNorm(c.gdn_value_dim, c.rms_eps)
        self.out_proj = nn.Linear(self.vd, c.hidden_size, bias=False)

    def _conv(self, x, pos):
        """Causal depthwise conv over the kernel's last taps, not crossing into the previous story.
        x: (B, T, C). conv_weight[:, K-1] multiplies the current token, [:, K-1-j] the token j back (as PyTorch)."""
        K = self.c.conv_kernel
        out = x * self.conv_weight[:, K - 1]
        for j in range(1, K):
            xs = mx.pad(x, [(0, 0), (j, 0), (0, 0)])[:, :-j]
            ok = (pos >= j)[..., None]
            out = out + mx.where(ok, xs, 0) * self.conv_weight[:, K - 1 - j]
        return nn.silu(out)

    def _project(self, x, pos):
        c = self.c
        B, T, _ = x.shape
        qkv = self._conv(self.in_proj_qkv(x), pos)
        q, k, v = mx.split(qkv, [self.kd, 2 * self.kd], axis=-1)
        q = l2norm(q.reshape(B, T, c.gdn_key_heads, c.gdn_key_dim).astype(mx.float32))
        k = l2norm(k.reshape(B, T, c.gdn_key_heads, c.gdn_key_dim).astype(mx.float32))
        v = v.reshape(B, T, c.gdn_value_heads, c.gdn_value_dim)
        rep = c.gdn_value_heads // c.gdn_key_heads
        if rep > 1:
            q, k = mx.repeat(q, rep, axis=2), mx.repeat(k, rep, axis=2)
        beta = mx.sigmoid(self.in_proj_b(x).astype(mx.float32))
        g = -mx.exp(self.A_log) * nn.softplus(self.in_proj_a(x).astype(mx.float32) + self.dt_bias)
        g = mx.where((pos == 0)[..., None], RESET_G, g)
        return q, k, v, g, beta

    def _out(self, y, x):
        c = self.c
        B, T, _ = x.shape
        z = self.in_proj_z(x).reshape(B, T, c.gdn_value_heads, c.gdn_value_dim)
        y = self.norm(y.astype(x.dtype), z)
        return self.out_proj(y.reshape(B, T, self.vd))

    def _project_kernel(self, x, pos):
        """The same inputs for the fused kernels: conv + story mask + SiLU in one kernel, L2 norm through the fused
        rms_norm (l2norm(x) = rms_norm(x, eps / D) / sqrt(D)), q carrying the Dk^-0.5 scale, q and k per key head."""
        from micro_qwen4.gdn_kernel import conv_silu
        c = self.c
        B, T, _ = x.shape
        D = c.gdn_key_dim
        qkv = conv_silu(self.in_proj_qkv(x), self.conv_weight, pos)
        q, k, v = mx.split(qkv, [self.kd, 2 * self.kd], axis=-1)
        q = mx.fast.rms_norm(q.reshape(B, T, c.gdn_key_heads, D).astype(mx.float32), None, 1e-6 / D) * (1.0 / D)
        k = mx.fast.rms_norm(k.reshape(B, T, c.gdn_key_heads, D).astype(mx.float32), None, 1e-6 / D) * D ** -0.5
        v = v.reshape(B, T, c.gdn_value_heads, c.gdn_value_dim).astype(mx.float32)
        beta = mx.sigmoid(self.in_proj_b(x).astype(mx.float32))
        g = -mx.exp(self.A_log) * nn.softplus(self.in_proj_a(x).astype(mx.float32) + self.dt_bias)
        g = mx.where((pos == 0)[..., None], RESET_G, g)
        return q, k, v, g, beta

    def __call__(self, x, pos, mask=None, recurrent=False):
        if self.c.gdn_kernel and not recurrent:
            from micro_qwen4.gdn_kernel import gdn_fused
            return self._out(gdn_fused(*self._project_kernel(x, pos)), x)
        q, k, v, g, beta = self._project(x, pos)
        if recurrent:
            y = gdn_recurrent(q, k, v, g, beta)[0]
        else:
            y = gdn_chunk(q, k, v, g, beta, self.c.chunk_size)
        return self._out(y, x)

    def step(self, x, pos, cache):
        """One token (B = 1, T = 1) with cache {"conv": last K-1 pre-conv rows, "S": state}."""
        c = self.c
        K = c.conv_kernel
        raw = self.in_proj_qkv(x)                                       # (1, 1, C)
        hist = cache.get("conv")
        if hist is None or int(pos[0, 0]) == 0:
            hist = mx.zeros((1, K - 1, self.conv_dim), raw.dtype)
        window = mx.concatenate([hist, raw], axis=1)                    # (1, K, C): oldest first
        cache["conv"] = window[:, 1:]
        qkv = nn.silu(mx.sum(window[0] * self.conv_weight.T, axis=0))[None, None]
        q, k, v = mx.split(qkv, [self.kd, 2 * self.kd], axis=-1)
        q = l2norm(q.reshape(1, 1, c.gdn_key_heads, c.gdn_key_dim).astype(mx.float32))
        k = l2norm(k.reshape(1, 1, c.gdn_key_heads, c.gdn_key_dim).astype(mx.float32))
        v = v.reshape(1, 1, c.gdn_value_heads, c.gdn_value_dim)
        rep = c.gdn_value_heads // c.gdn_key_heads
        if rep > 1:
            q, k = mx.repeat(q, rep, axis=2), mx.repeat(k, rep, axis=2)
        beta = mx.sigmoid(self.in_proj_b(x).astype(mx.float32))
        g = -mx.exp(self.A_log) * nn.softplus(self.in_proj_a(x).astype(mx.float32) + self.dt_bias)
        g = mx.where((pos == 0)[..., None], RESET_G, g)
        y, cache["S"] = gdn_recurrent(q, k, v, g, beta, cache.get("S"))
        return self._out(y, x)


def rope(x, pos, rotary_dim, theta):
    """Partial RoPE on the first rotary_dim dims of each head, rotate-half layout (as transformers). x: (B, H, T, D)."""
    half = rotary_dim // 2
    inv = 1.0 / (theta ** (mx.arange(0, half, dtype=mx.float32) / half))
    ang = pos.astype(mx.float32)[:, None, :, None] * inv                # (B, 1, T, half)
    cos, sin = mx.cos(ang).astype(x.dtype), mx.sin(ang).astype(x.dtype)
    x1, x2, rest = x[..., :half], x[..., half:rotary_dim], x[..., rotary_dim:]
    return mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], axis=-1)


class Attention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.q_proj = nn.Linear(c.hidden_size, c.attn_heads * c.head_dim * 2, bias=False)   # query and gate per head
        self.k_proj = nn.Linear(c.hidden_size, c.attn_kv_heads * c.head_dim, bias=False)
        self.v_proj = nn.Linear(c.hidden_size, c.attn_kv_heads * c.head_dim, bias=False)
        self.o_proj = nn.Linear(c.attn_heads * c.head_dim, c.hidden_size, bias=False)
        self.q_norm = RMSNorm(c.head_dim, c.rms_eps)
        self.k_norm = RMSNorm(c.head_dim, c.rms_eps)

    def _qkv(self, x, pos):
        c = self.c
        B, T, _ = x.shape
        qg = self.q_proj(x).reshape(B, T, c.attn_heads, 2 * c.head_dim)
        q, gate = qg[..., : c.head_dim], qg[..., c.head_dim:]
        k = self.k_norm(self.k_proj(x).reshape(B, T, c.attn_kv_heads, c.head_dim))
        if c.gdn_kernel:      # the Metal RoPE kernel on the (B, T, H, D) layout, before the transpose
            from micro_qwen4.rope_kernel import rope_btHD
            q = rope_btHD(self.q_norm(q), pos, c.rotary_dim, c.rope_theta).transpose(0, 2, 1, 3)
            k = rope_btHD(k, pos, c.rotary_dim, c.rope_theta).transpose(0, 2, 1, 3)
        else:
            q = rope(self.q_norm(q).transpose(0, 2, 1, 3), pos, c.rotary_dim, c.rope_theta)
            k = rope(k.transpose(0, 2, 1, 3), pos, c.rotary_dim, c.rope_theta)
        v = self.v_proj(x).reshape(B, T, c.attn_kv_heads, c.head_dim).transpose(0, 2, 1, 3)
        return q, k, v, gate.reshape(B, T, -1)

    def _out(self, o, gate):
        B, H, T, D = o.shape
        o = o.transpose(0, 2, 1, 3).reshape(B, T, H * D)
        return self.o_proj(o * mx.sigmoid(gate))

    def __call__(self, x, pos, mask=None, recurrent=False):
        q, k, v, gate = self._qkv(x, pos)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.c.head_dim ** -0.5, mask=mask)
        return self._out(o, gate)

    def step(self, x, pos, cache):
        q, k, v, gate = self._qkv(x, pos)
        if int(pos[0, 0]) == 0 or "k" not in cache:
            cache["k"], cache["v"] = k, v
        else:
            cache["k"] = mx.concatenate([cache["k"], k], axis=2)
            cache["v"] = mx.concatenate([cache["v"], v], axis=2)
        o = mx.fast.scaled_dot_product_attention(q, cache["k"], cache["v"], scale=self.c.head_dim ** -0.5)
        return self._out(o, gate)


class MLP(nn.Module):
    def __init__(self, dims, hidden):
        super().__init__()
        self.gate_proj = nn.Linear(dims, hidden, bias=False)
        self.up_proj = nn.Linear(dims, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dims, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _Stats:
    """Plain holder for per-call values: MLX treats array attributes of a Module as parameters."""
    aux = None
    inds = None


class MoE(nn.Module):
    """Qwen3-Next style MoE: softmax router, top-k experts with renormalized weights, optional shared expert with a
    sigmoid gate. self.stats.aux holds the load-balancing term of the last call (Switch style: E * sum f_i * P_i),
    self.stats.inds the experts picked."""

    def __init__(self, c: Config):
        super().__init__()
        from mlx_lm.models.switch_layers import SwitchGLU
        self.c = c
        self.gate = nn.Linear(c.hidden_size, c.num_experts, bias=False)
        self.switch_mlp = SwitchGLU(c.hidden_size, c.expert_size, c.num_experts)
        if c.shared_expert_size:
            self.shared_expert = MLP(c.hidden_size, c.shared_expert_size)
            self.shared_expert_gate = nn.Linear(c.hidden_size, 1, bias=False)
        self.stats = _Stats()

    def __call__(self, x):
        c = self.c
        probs = mx.softmax(self.gate(x).astype(mx.float32), axis=-1)
        k = c.experts_per_token
        inds = mx.stop_gradient(mx.argpartition(-probs, kth=k - 1, axis=-1)[..., :k])
        w = mx.take_along_axis(probs, inds, axis=-1)
        if c.norm_topk_prob:
            w = w / mx.sum(w, axis=-1, keepdims=True)
        y = mx.sum(self.switch_mlp(x, inds) * w[..., None].astype(x.dtype), axis=-2)
        if c.shared_expert_size:
            y = y + mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        frac = mx.mean(mx.sum(mx.eye(c.num_experts)[inds], axis=-2), axis=(0, 1)) / k     # share of picks per expert
        self.stats.aux = c.num_experts * mx.sum(mx.stop_gradient(frac) * mx.mean(probs, axis=(0, 1)))
        self.stats.inds = inds
        return y


_NG_MIX = [0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F]   # per position in the n-gram (odd)
_NG_HEAD = [0x165667B1, 0xD3A2646D, 0xFD7046C5, 0xB55A4F09]  # per hash head (odd)


def ngram_rows(tokens, pos, n, R, head, pad=False):
    """Row (in [0, R)) of the n-gram ending at every token, and whether it exists: the n tokens are in the same story
    and none is <|endoftext|> (pos >= n). pad: tokens before the story start count as <|endoftext|> (id 0) and every
    n-gram exists, as in the original. tokens, pos: int arrays [B, T]; same hash in C (esp/mq4.c)."""
    t = tokens.astype(mx.uint32)
    c = t * _NG_MIX[0]
    for j in range(1, n):
        prev = mx.concatenate([mx.zeros_like(t[:, :j]), t[:, :-j]], axis=1)
        if pad:
            prev = mx.where(pos >= j, prev, 0)
        c = c ^ (prev * _NG_MIX[j])
    c = (c ^ (c >> 15)) * _NG_HEAD[head]
    bits = R.bit_length() - 1
    return (c >> (32 - bits)).astype(mx.int32), (pos >= 0) if pad else (pos >= n)


class NGram(nn.Module):
    """Hashed n-gram memory: for every order and hash head, one row of the table; the rows of a token are joined,
    projected to the hidden size (value) and gated by the match of the hidden state with a key projection."""

    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        assert all(r & (r - 1) == 0 for r in c.ngram_rows), "rows must be powers of two"
        self.offsets, off = [], 0
        for n, R in zip(c.ngram_orders, c.ngram_rows):
            for h in range(c.ngram_heads):
                self.offsets.append((n, R, h, off)); off += R
        self.table = nn.Embedding(off, c.ngram_dim)
        width = len(self.offsets) * c.ngram_dim
        self.value = nn.Linear(width, c.hidden_size, bias=False)
        self.key = nn.Linear(width, c.hidden_size, bias=False)
        self.hnorm = RMSNorm(c.hidden_size, c.rms_eps)
        self.knorm = RMSNorm(c.hidden_size, c.rms_eps)
        if c.ngram_conv:
            self.cnorm = RMSNorm(c.hidden_size, c.rms_eps)
            self.conv_weight = mx.zeros((c.hidden_size, c.ngram_conv))   # [:, K-1] the current token, as the GDN conv
            self.dil = max(c.ngram_orders)

    def memory(self, tokens, pos):
        parts = []
        for n, R, head, off in self.offsets:
            r, ok = ngram_rows(tokens, pos, n, R, head, self.c.ngram_pad)
            parts.append(self.table(r + off) * ok[..., None].astype(self.table.weight.dtype))
        return mx.concatenate(parts, axis=-1)

    def __call__(self, h, tokens, pos, e=None, cache=None, p=None):
        """Full pass (tokens, pos [B, T]) or one token (e: its memory, cache: a dict, p: its position)."""
        e = (self.memory(tokens, pos) if e is None else e).astype(h.dtype)
        s = mx.sum(self.hnorm(h) * self.knorm(self.key(e)), axis=-1, keepdims=True) / self.c.hidden_size ** 0.5
        if self.c.ngram_sqrt_gate:
            s = mx.sign(s) * mx.sqrt(mx.maximum(mx.abs(s), 1e-6))
        v = mx.sigmoid(s) * self.value(e)
        if self.c.ngram_conv:
            v = v + self._conv(self.cnorm(v), pos, cache, p)
        return h + v

    def _conv(self, x, pos, cache, p):
        """Causal depthwise conv with dilation dil, SiLU; taps do not cross into the previous story."""
        K, d = self.c.ngram_conv, self.dil
        w = self.conv_weight.astype(x.dtype)
        out = x * w[:, K - 1]
        if cache is None:
            for j in range(1, K):
                xs = mx.pad(x, [(0, 0), (j * d, 0), (0, 0)])[:, :-j * d]
                out = out + mx.where((pos >= j * d)[..., None], xs, 0) * w[:, K - 1 - j]
            return nn.silu(out)
        hist = cache.setdefault("ngram_conv", [])
        if p == 0:
            hist.clear()
        for j in range(1, K):
            if p >= j * d:
                out = out + hist[-j * d] * w[:, K - 1 - j]
        hist.append(x)
        del hist[:-(K - 1) * d]
        return nn.silu(out)


class Block(nn.Module):
    def __init__(self, c: Config, kind: str):
        super().__init__()
        self.kind = kind
        self.input_layernorm = RMSNorm(c.hidden_size, c.rms_eps)
        self.post_attention_layernorm = RMSNorm(c.hidden_size, c.rms_eps)
        self.mixer = GatedDeltaNet(c) if kind == "gdn" else Attention(c)
        self.mlp = MoE(c) if c.num_experts else MLP(c.hidden_size, c.intermediate_size)

    def __call__(self, x, pos, mask, recurrent=False):
        x = x + self.mixer(self.input_layernorm(x), pos, mask, recurrent)
        return x + self.mlp(self.post_attention_layernorm(x))

    def step(self, x, pos, cache):
        x = x + self.mixer.step(self.input_layernorm(x), pos, cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class Model(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = [Block(c, t) for t in c.layer_types()]
        self.norm = RMSNorm(c.hidden_size, c.rms_eps)
        if c.ngram_orders:
            self.ngram = NGram(c)

    @staticmethod
    def doc_mask(pos):
        """(B, 1, T, T) boolean: causal and inside the same story (story id = number of story starts so far)."""
        doc = mx.cumsum((pos == 0).astype(mx.int32), axis=1)
        T = pos.shape[1]
        causal = _tri(T, 0)
        return (causal[None] & (doc[:, :, None] == doc[:, None, :]))[:, None]

    def __call__(self, tokens, pos, recurrent=False):
        h = self.embed_tokens(tokens)
        mask = self.doc_mask(pos) if "full" in self.c.layer_types() else None
        for i, layer in enumerate(self.layers):
            if self.c.ngram_orders and i == self.c.ngram_layer:
                h = self.ngram(h, tokens, pos)
            h = layer(h, pos, mask, recurrent)
        return self.embed_tokens.as_linear(self.norm(h))

    def step(self, token, pos, caches):
        """One token at a time (generation and checks): token, pos are ints; caches is a list of dicts."""
        t = mx.array([[token]]); p = mx.array([[pos]])
        h = self.embed_tokens(t)
        if self.c.ngram_orders:                            # the last tokens of the story, for the n-gram rows
            hist = caches[0].setdefault("ngram_hist", [])
            if pos == 0:
                hist.clear()
            hist.append(token)
            nmax = max(self.c.ngram_orders)
            del hist[:-nmax]
            th = mx.array([[0] * (nmax - len(hist)) + hist]); ph = mx.array([[pos - nmax + 1 + i for i in range(nmax)]])
        for i, (layer, cache) in enumerate(zip(self.layers, caches)):
            if self.c.ngram_orders and i == self.c.ngram_layer:
                h = self.ngram(h, None, None, e=self.ngram.memory(th, ph)[:, -1:], cache=caches[0], p=pos)
            h = layer.step(h, p, cache)
        return self.embed_tokens.as_linear(self.norm(h))[0, -1]

    def aux_loss(self):
        if not self.c.num_experts:
            return mx.array(0.0)
        return self.c.router_aux_coef * sum(l.mlp.stats.aux for l in self.layers) / len(self.layers)


def init_weights(model: Model, seed: int = 0):
    """Normal(0, init_std) for every linear and the embedding (Qwen4 initializer_range); norms, conv and GDN decay
    parameters keep the values set in their constructors."""
    mx.random.seed(seed)
    std = model.c.init_std

    def visit(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            m.weight = mx.random.normal(m.weight.shape) * std
        for child in m.children().values():
            for c in (child if isinstance(child, list) else [child]):
                if isinstance(c, nn.Module):
                    visit(c)
    visit(model)
    from mlx_lm.models.switch_layers import SwitchGLU
    for l in model.layers:
        if isinstance(l.mlp, MoE):
            for proj in (l.mlp.switch_mlp.gate_proj, l.mlp.switch_mlp.up_proj, l.mlp.switch_mlp.down_proj):
                proj.weight = mx.random.normal(proj.weight.shape) * std
    return model


def count_params(model: Model):
    from mlx.utils import tree_flatten
    return sum(v.size for _, v in tree_flatten(model.parameters()))
