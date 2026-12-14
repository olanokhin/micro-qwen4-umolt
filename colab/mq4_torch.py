"""micro-qwen4-UMoLT in PyTorch, for the Colab notebook: the final architecture of micro_qwen4/model.py (MLX) only.

Hybrid of Gated DeltaNet and gated full attention, MoE with a shared expert, U-MoLT loops (MoLT-KV memory read by the
encoder's attention layers, the last layers a decoder whose attention layers read the normed encoder output).
Parameter names are the MLX ones, so the published model.safetensors loads as it is and the trained weights go back
to the MLX tools and the C export unchanged. Training path only (whole windows); generation is the C engine's job.

Inputs: tokens (B, T) and pos (B, T), the position of each token inside its own story (0 at its <|endoftext|>).
"""
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 4128
    hidden_size: int = 192
    num_layers: int = 5
    full_attention_layers: tuple = (1, 4)
    gdn_key_heads: int = 1
    gdn_value_heads: int = 3
    gdn_key_dim: int = 32
    gdn_value_dim: int = 32
    conv_kernel: int = 4
    chunk_size: int = 64
    attn_heads: int = 4
    attn_kv_heads: int = 1
    head_dim: int = 64
    rotary_dim: int = 0                 # NoPE in the final model
    rope_theta: float = 10000.0
    num_experts: int = 24
    experts_per_token: int = 2
    expert_size: int = 192
    shared_expert_size: int = 192
    intermediate_size: int = 576        # the dense MLP width of the MLX config; unused with experts, kept for the header
    norm_topk_prob: bool = True
    router_aux_coef: float = 0.001
    loops: int = 2
    loop_decoder: int = 2
    rms_eps: float = 1e-6
    init_std: float = 0.02

    def layer_types(self):
        types = ["full" if l in self.full_attention_layers else "gdn" for l in range(self.num_layers)]
        for l in range(self.num_layers - self.loop_decoder, self.num_layers):
            if types[l] == "full":
                types[l] = "cross"
        return types

    def to_dict(self):
        d = asdict(self)
        d["full_attention_layers"] = list(self.full_attention_layers)
        return d


try:            # flash-linear-attention: the same chunked delta rule as fused Triton kernels (pip install flash-linear-attention)
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_gdr
except Exception:
    _fla_gdr = None
USE_FLA = True

RESET_G = -60.0        # log-decay at the first token of a story: exp(-60) wipes the state from the previous story

# Quantization-aware training (ADR-037): with QAT on, every matrix enters the forward as the board stores it, and the
# gradient passes the rounding unchanged (straight-through). kind 4: W4R rows (max|row| / 7, round to nearest even,
# clamp to [-8, 7]); kind 8: int8 rows (the MoE router); kind 0: as it is (the GDN conv, the shared expert's gate).
_QAT = False


def set_qat(on):
    """Quantization-aware training on or off (the board rounding in every forward)."""
    global _QAT
    _QAT = bool(on)


def board_round(w, kind):
    levels, lo, hi = (127.0, -127.0, 127.0) if kind == 8 else (7.0, -8.0, 7.0)
    s = w.abs().amax(-1, keepdim=True) / levels + 1e-12
    return (w / s).round().clamp(lo, hi) * s


def qw(w, kind):
    if not _QAT or not kind:
        return w
    return w + (board_round(w, kind) - w).detach()


class Lin(nn.Linear):
    """nn.Linear without bias whose weight goes through the board rounding under QAT."""

    def __init__(self, n_in, n_out, kind=None):
        super().__init__(n_in, n_out, bias=False)
        self.kind = (4 if n_in % 32 == 0 else 0) if kind is None else kind

    def forward(self, x):
        return F.linear(x, qw(self.weight, self.kind))


class Emb(nn.Embedding):
    """The tied embedding (also the output layer), W4R on the board."""

    def qweight(self):
        return qw(self.weight, 4)

    def forward(self, ids):
        return F.embedding(ids, self.qweight())


def rms(x, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps))


class RMSNorm(nn.Module):
    """Zero-centered RMSNorm (Qwen3-Next / Qwen4): y = x / rms(x) * (1 + w), w starts at 0."""

    def __init__(self, dims, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dims))
        self.eps = eps

    def forward(self, x):
        return (rms(x, self.eps) * (1.0 + self.weight.float())).to(x.dtype)


class GatedRMSNorm(nn.Module):
    """GDN output norm: RMSNorm with a plain weight (starts at 1) times a sigmoid gate."""

    def __init__(self, dims, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dims))
        self.eps = eps

    def forward(self, x, gate):
        return (rms(x, self.eps) * self.weight.float() * torch.sigmoid(gate.float())).to(x.dtype)


def l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def gdn_chunk(q, k, v, g, beta, chunk=64):
    """The gated delta rule in chunks (Qwen4 torch_chunk_gated_delta_rule), fp32 even under autocast. q, k: (B, T, H,
    Dk), L2-normed and repeated to the value heads; v: (B, T, H, Dv); g, beta: (B, T, H). Returns (B, T, H, Dv)."""
    with torch.autocast(q.device.type, enabled=False):
        if q.is_cuda and USE_FLA and _fla_gdr is not None:
            return _fla_gdr(q.float(), k.float(), v.float(), g.float(), beta.float(), scale=k.shape[-1] ** -0.5,
                            output_final_state=False)[0]
        return _gdn_chunk(q, k, v, g, beta, chunk)


def _gdn_chunk(q, k, v, g, beta, chunk):
    B, T, H, Dk = k.shape
    Dv = v.shape[-1]
    q = q.float() * Dk ** -0.5
    k, v, g, beta = k.float(), v.float(), g.float(), beta.float()
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))                    # (B, H, T, D)
    g, beta = g.transpose(1, 2), beta.transpose(1, 2)                   # (B, H, T)
    pad = (-T) % chunk
    if pad:
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        g, beta = (F.pad(x, (0, pad)) for x in (g, beta))
    N = (T + pad) // chunk
    kb, vb = k * beta[..., None], v * beta[..., None]
    q, k, kb, vb = (x.reshape(B, H, N, chunk, -1) for x in (q, k, kb, vb))
    cum = g.reshape(B, H, N, chunk).cumsum(-1)
    i = torch.arange(chunk, device=q.device)
    low, strict = (i[:, None] >= i[None, :]), (i[:, None] > i[None, :])
    diff = cum[..., :, None] - cum[..., None, :]
    decay = torch.where(low, torch.exp(torch.where(low, diff, torch.zeros_like(diff))), torch.zeros_like(diff))
    L = torch.where(strict, (kb @ k.transpose(-1, -2)) * decay, torch.zeros_like(decay))
    eye = torch.eye(chunk, device=q.device)
    Tm, P = eye - L, L
    for _ in range(int(math.log2(chunk)) - 1):                          # (I + L)^-1 = (I - L)(I + L^2)(I + L^4)...
        P = P @ P
        Tm = Tm @ (eye + P)
    new_v = Tm @ vb
    k_cum = Tm @ (kb * cum.exp()[..., None])
    attn = (q @ k.transpose(-1, -2)) * decay
    qd = q * cum.exp()[..., None]
    kd = k * (cum[..., -1:] - cum).exp()[..., None]
    chunk_decay = cum[..., -1].exp()[..., None, None]
    S = q.new_zeros(B, H, Dk, Dv)
    outs = []
    for n in range(N):
        vn = new_v[:, :, n] - k_cum[:, :, n] @ S
        outs.append(qd[:, :, n] @ S + attn[:, :, n] @ vn)
        S = S * chunk_decay[:, :, n] + kd[:, :, n].transpose(-1, -2) @ vn
    out = torch.stack(outs, 2).reshape(B, H, N * chunk, Dv)[:, :, :T]
    return out.transpose(1, 2)


class GatedDeltaNet(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.kd, self.vd = c.gdn_key_heads * c.gdn_key_dim, c.gdn_value_heads * c.gdn_value_dim
        self.conv_dim = 2 * self.kd + self.vd
        self.in_proj_qkv = Lin(c.hidden_size, self.conv_dim)
        self.in_proj_z = Lin(c.hidden_size, self.vd)
        self.in_proj_b = Lin(c.hidden_size, c.gdn_value_heads)
        self.in_proj_a = Lin(c.hidden_size, c.gdn_value_heads)
        bound = 1 / math.sqrt(c.conv_kernel)
        self.conv_weight = nn.Parameter(torch.empty(self.conv_dim, c.conv_kernel).uniform_(-bound, bound))
        self.dt_bias = nn.Parameter(torch.ones(c.gdn_value_heads))
        self.A_log = nn.Parameter(torch.empty(c.gdn_value_heads).uniform_(0.01, 16.0).log())
        self.norm = GatedRMSNorm(c.gdn_value_dim, c.rms_eps)
        self.out_proj = Lin(self.vd, c.hidden_size)

    def _conv(self, x, pos):
        """Causal depthwise conv, not crossing into the previous story. conv_weight[:, K-1] multiplies the current
        token, [:, K-1-j] the token j back."""
        K = self.c.conv_kernel
        w = self.conv_weight.to(x.dtype)
        out = x * w[:, K - 1]
        for j in range(1, K):
            xs = F.pad(x, (0, 0, j, 0))[:, :-j]
            out = out + xs.masked_fill(~(pos >= j)[..., None], 0) * w[:, K - 1 - j]
        return F.silu(out)

    def forward(self, x, pos):
        c = self.c
        B, T, _ = x.shape
        qkv = self._conv(self.in_proj_qkv(x), pos)
        q, k, v = qkv.split([self.kd, self.kd, self.vd], -1)
        q = l2norm(q.reshape(B, T, c.gdn_key_heads, c.gdn_key_dim).float())
        k = l2norm(k.reshape(B, T, c.gdn_key_heads, c.gdn_key_dim).float())
        v = v.reshape(B, T, c.gdn_value_heads, c.gdn_value_dim)
        rep = c.gdn_value_heads // c.gdn_key_heads
        if rep > 1:
            q, k = q.repeat_interleave(rep, 2), k.repeat_interleave(rep, 2)
        beta = torch.sigmoid(self.in_proj_b(x).float())
        g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(x).float() + self.dt_bias.float())
        g = g.masked_fill((pos == 0)[..., None], RESET_G)
        y = gdn_chunk(q, k, v, g, beta, c.chunk_size)
        z = self.in_proj_z(x).reshape(B, T, c.gdn_value_heads, c.gdn_value_dim)
        y = self.norm(y.to(x.dtype), z)
        return self.out_proj(y.reshape(B, T, self.vd))


def sdpa(q, k, v, mask, scale):
    """Attention with a boolean mask (True: attend); one KV head is broadcast to all query heads."""
    if k.shape[1] != q.shape[1]:
        k = k.expand(-1, q.shape[1], -1, -1)
        v = v.expand(-1, q.shape[1], -1, -1)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)


class Attention(nn.Module):
    def __init__(self, c: Config, reader=False):
        super().__init__()
        self.c = c
        self.q_proj = Lin(c.hidden_size, c.attn_heads * c.head_dim * 2)   # query and gate per head
        self.k_proj = Lin(c.hidden_size, c.attn_kv_heads * c.head_dim)
        self.v_proj = Lin(c.hidden_size, c.attn_kv_heads * c.head_dim)
        self.o_proj = Lin(c.attn_heads * c.head_dim, c.hidden_size)
        self.q_norm = RMSNorm(c.head_dim, c.rms_eps)
        self.k_norm = RMSNorm(c.head_dim, c.rms_eps)
        if reader:                                    # MoLT-KV memory: keys and values from the previous loop
            self.mem_k_proj = Lin(c.hidden_size, c.attn_kv_heads * c.head_dim)
            self.mem_v_proj = Lin(c.hidden_size, c.attn_kv_heads * c.head_dim)
            self.mem_k_norm = RMSNorm(c.head_dim, c.rms_eps)

    def _rope(self, x, pos):
        c = self.c
        if c.rotary_dim == 0:
            return x
        half = c.rotary_dim // 2
        inv = 1.0 / (c.rope_theta ** (torch.arange(half, device=x.device, dtype=torch.float32) / half))
        ang = pos.float()[:, None, :, None] * inv
        cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
        x1, x2, rest = x[..., :half], x[..., half:c.rotary_dim], x[..., c.rotary_dim:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], -1)

    def _q(self, x, pos):
        c = self.c
        B, T, _ = x.shape
        qg = self.q_proj(x).reshape(B, T, c.attn_heads, 2 * c.head_dim)
        q = self._rope(self.q_norm(qg[..., :c.head_dim]).transpose(1, 2), pos)
        return q, qg[..., c.head_dim:].reshape(B, T, -1)

    def _kv(self, z, pos, kp, vp, kn):
        c = self.c
        B, T, _ = z.shape
        k = self._rope(kn(kp(z).reshape(B, T, c.attn_kv_heads, c.head_dim)).transpose(1, 2), pos)
        return k, vp(z).reshape(B, T, c.attn_kv_heads, c.head_dim).transpose(1, 2)

    def _out(self, o, gate):
        B, H, T, D = o.shape
        return self.o_proj(o.transpose(1, 2).reshape(B, T, H * D) * torch.sigmoid(gate))

    def forward(self, x, pos, mask, mem=None):
        q, gate = self._q(x, pos)
        k, v = self._kv(x, pos, self.k_proj, self.v_proj, self.k_norm)
        scale = self.c.head_dim ** -0.5
        if mem is None:
            return self._out(sdpa(q, k, v, mask, scale), gate)
        mk, mv, smask = mem                           # one softmax over the memory at j < t and the own key at t
        T = q.shape[2]
        eye = torch.eye(T, dtype=torch.bool, device=q.device).expand_as(smask)
        keys, vals = torch.cat([mk.to(q.dtype), k], 2), torch.cat([mv.to(q.dtype), v], 2)
        return self._out(sdpa(q, keys, vals, torch.cat([smask, eye], -1), scale), gate)

    def memory(self, z, pos, smask):
        return self._kv(z, pos, self.mem_k_proj, self.mem_v_proj, self.mem_k_norm) + (smask,)

    def cross(self, x, z, pos, mask):
        """U-MoLT decoder layer: queries from x, keys and values from the normed encoder output z at j <= t."""
        q, gate = self._q(x, pos)
        k, v = self._kv(z, pos, self.k_proj, self.v_proj, self.k_norm)
        return self._out(sdpa(q, k, v, mask, self.c.head_dim ** -0.5), gate)


class MLP(nn.Module):
    def __init__(self, dims, hidden):
        super().__init__()
        self.gate_proj = Lin(dims, hidden)
        self.up_proj = Lin(dims, hidden)
        self.down_proj = Lin(hidden, dims)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _W(nn.Module):
    def __init__(self, *shape):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(*shape))


class SwitchGLU(nn.Module):
    """The experts as stacked matrices, MLX names: gate_proj, up_proj [E, I, D], down_proj [E, D, I]."""

    def __init__(self, dims, hidden, n):
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj = _W(n, hidden, dims), _W(n, hidden, dims), _W(n, dims, hidden)

    def forward(self, x, inds, w):
        """x (N, D), inds and w (N, k): sum_j w_j * expert_{inds_j}(x). The (token, expert) pairs are sorted by expert
        and laid out as [E, C, D] (C: the busiest expert's count, the rest zero-padded), so each projection is one
        batched matmul over all experts."""
        N, D = x.shape
        k, E = inds.shape[1], self.gate_proj.weight.shape[0]
        flat = inds.reshape(-1)
        order = flat.argsort(stable=True)
        se, tok = flat[order], order // k
        counts = torch.bincount(flat, minlength=E)
        slot = torch.arange(flat.numel(), device=x.device) - (counts.cumsum(0) - counts)[se]
        X = x.new_zeros(E, int(counts.max()), D)
        X[se, slot] = x[tok]
        wg, wu, wd = (qw(m.weight, 4).to(x.dtype).transpose(1, 2) for m in (self.gate_proj, self.up_proj, self.down_proj))
        Y = torch.bmm(F.silu(torch.bmm(X, wg)) * torch.bmm(X, wu), wd)[se, slot]
        return x.new_zeros(N, D).index_add_(0, tok, Y * w.reshape(-1)[order, None].to(x.dtype))


class MoE(nn.Module):
    """Softmax router, top-k experts with renormalized weights, a shared expert with a sigmoid gate; self.aux holds the
    load-balancing term of the last call (E · Σ f_i · P_i)."""

    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.gate = Lin(c.hidden_size, c.num_experts, kind=8)          # router: int8 rows on the board
        self.switch_mlp = SwitchGLU(c.hidden_size, c.expert_size, c.num_experts)
        self.shared_expert = MLP(c.hidden_size, c.shared_expert_size)
        self.shared_expert_gate = Lin(c.hidden_size, 1, kind=0)       # stays f32 on the board
        self.aux = None

    def forward(self, x):
        c = self.c
        B, T, D = x.shape
        probs = torch.softmax(self.gate(x).float(), -1)
        w, inds = probs.topk(c.experts_per_token, -1)
        if c.norm_topk_prob:
            w = w / w.sum(-1, keepdim=True)
        y = self.switch_mlp(x.reshape(-1, D), inds.reshape(-1, c.experts_per_token),
                            w.reshape(-1, c.experts_per_token)).reshape(B, T, D)
        y = y + torch.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        frac = F.one_hot(inds, c.num_experts).float().sum(-2).mean((0, 1)) / c.experts_per_token
        self.aux = c.num_experts * (frac.detach() * probs.mean((0, 1))).sum()
        return y


class Block(nn.Module):
    def __init__(self, c: Config, kind: str, reader=False):
        super().__init__()
        self.kind = kind
        self.input_layernorm = RMSNorm(c.hidden_size, c.rms_eps)
        self.post_attention_layernorm = RMSNorm(c.hidden_size, c.rms_eps)
        self.mixer = GatedDeltaNet(c) if kind == "gdn" else Attention(c, reader)
        self.mlp = MoE(c)

    def forward(self, x, pos, mask, mem=None, z=None):
        h = self.input_layernorm(x)
        if self.kind == "cross":
            a = self.mixer.cross(h, z, pos, mask)
        elif self.kind == "gdn":
            a = self.mixer(h, pos)
        else:
            a = self.mixer(h, pos, mask, mem)
        x = x + a
        return x + self.mlp(self.post_attention_layernorm(x))


def doc_mask(pos, k=0):
    """(B, 1, T, T) boolean: causal (k=0: j <= t, k=1: j < t) and inside the same story."""
    doc = (pos == 0).int().cumsum(1)
    T = pos.shape[1]
    i = torch.arange(T, device=pos.device)
    causal = (i[:, None] - i[None, :]) >= k
    return (causal[None] & (doc[:, :, None] == doc[:, None, :]))[:, None]


class Model(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        types = self.types = c.layer_types()
        self.exit = c.num_layers - c.loop_decoder                       # encoder layers; the memory source is after them
        self.readers = [i for i in range(self.exit) if types[i] == "full"] if c.loops > 1 else []
        self.embed_tokens = Emb(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList([Block(c, t, i in self.readers) for i, t in enumerate(types)])
        self.norm = RMSNorm(c.hidden_size, c.rms_eps)
        self.mem_norm = RMSNorm(c.hidden_size, c.rms_eps)

    def init_weights(self, seed=0):
        """Normal(0, init_std) for every linear, the experts and the embedding; norms, conv and the GDN decay keep the
        values of their constructors."""
        g = torch.Generator().manual_seed(seed)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding, _W)):
                m.weight.data.copy_(torch.randn(m.weight.shape, generator=g) * self.c.init_std)
        return self

    def forward_loops(self, tokens, pos, targets=None, weights=None, loops=None):
        """Logits of every loop and the mean MoE balance term over the loops (training: every loop predicts). With
        targets: the cross-entropy averaged over the loops instead of the logits (chunked, no logits kept), weighted
        per token by `weights` (1: in the loss, 0: padding or the order of an instruction pair). loops: how many loops
        to unroll (default: the training count). Generation runs the memory in token order, which the unroll reaches
        when loops exceeds the number of tokens: that is how the reference logits for the C engine are made."""
        c = self.c
        loops = loops or c.loops
        e = self.embed_tokens(tokens)
        mask, smask = doc_mask(pos), doc_mask(pos, 1)
        logits, aux, mem = [], [], None
        for r in range(loops):
            h, src = e, None
            for i, layer in enumerate(self.layers):
                h = layer(h, pos, mask, mem.get(i) if mem else None, src)
                if i + 1 == self.exit:
                    src = self.mem_norm(h)
            z = self.norm(h)
            if targets is None:
                logits.append(z @ self.embed_tokens.qweight().to(z.dtype).t())
            else:
                logits.append(linear_ce(z, self.embed_tokens.qweight(), targets, weights))
            aux.append(c.router_aux_coef * sum(l.mlp.aux for l in self.layers) / len(self.layers))
            if r < loops - 1:
                mem = {i: self.layers[i].mixer.memory(src, pos, smask) for i in self.readers}
        if targets is not None:
            return sum(logits) / len(logits), sum(aux) / len(aux)
        return logits, sum(aux) / len(aux)

    def forward(self, tokens, pos, loops=None):
        """Logits of the last loop."""
        return self.forward_loops(tokens, pos, loops=loops)[0][-1]

    def compile(self, whole=True):
        """torch.compile. whole=True: the whole forward of both loops (the experts' padded size changes from batch to
        batch, so that dimension is compiled as dynamic); whole=False: only the Gated DeltaNet layers, the chunked
        delta rule being the most kernels. Each takes 1-2 minutes on the first step."""
        if whole:
            self.forward_loops = torch.compile(self.forward_loops)
        else:
            for layer in self.layers:
                if layer.kind == "gdn":
                    layer.mixer = torch.compile(layer.mixer, dynamic=False)
        return self


# ---------------------------------------------------------------- training helpers

def fake_quant(name, w):
    """The weight as the board sees it (micro_qwen4/quant.py): W4R rows (max|row| / 7, round, clamp to [-8, 7]) for
    matrices whose rows are a multiple of 32, int8 rows for the router; the conv, the shared expert's gate and the
    vectors stay as they are."""
    if w.ndim < 2 or w.shape[-1] % 32 or "conv_weight" in name or name.endswith("shared_expert_gate.weight"):
        return w
    levels, lo, hi = (127.0, -127.0, 127.0) if name.endswith("mlp.gate.weight") else (7.0, -8.0, 7.0)
    s = w.abs().amax(-1, keepdim=True) / levels + 1e-12
    return (w / s).round().clamp(lo, hi) * s


def newton_schulz(G, steps=5, eps=1e-7):
    """Approximate U V^T of G for every matrix in the last two dimensions (Keller Jordan's quintic, bf16 iterations)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    G = G.float()
    tall = G.shape[-2] > G.shape[-1]
    if tall:
        G = G.transpose(-1, -2)
    # bf16 where the GPU has it (Ampere and later); a T4 only emulates bf16 (4x slower here), so fp16 there: X is
    # normalized to a spectral norm <= 1, well inside the fp16 range.
    lowp = torch.float16 if G.is_cuda and torch.cuda.get_device_capability(G.device)[0] < 8 else torch.bfloat16
    X = (G / (G.pow(2).sum((-2, -1), keepdim=True).sqrt() + eps)).to(lowp)
    for _ in range(steps):
        A = X @ X.transpose(-1, -2)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if tall:
        X = X.transpose(-1, -2)
    return X


class Muon(torch.optim.Optimizer):
    """Muon, Moonlight style (micro_qwen4/muon.py): Nesterov momentum, Newton-Schulz, scale 0.2·sqrt(max(rows, cols)),
    decoupled weight decay. Stacked experts [E, out, in] are orthogonalized one by one; all matrices of one shape go
    through Newton-Schulz as one batch."""

    def __init__(self, params, lr, momentum=0.95, weight_decay=0.1, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mom, wd = group["lr"], group["momentum"], group["weight_decay"]
            shapes = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "v" not in st:
                    st["v"] = torch.zeros_like(p)
                v = st["v"].mul_(mom).add_(p.grad)
                u = p.grad + mom * v
                r, c = u.shape[-2], u.shape[-1]
                shapes.setdefault((r, c), []).append((p, u.reshape(-1, r, c)))
            for (r, c), items in shapes.items():
                O = newton_schulz(torch.cat([u for _, u in items]), group["ns_steps"])
                scale, off = 0.2 * max(r, c) ** 0.5, 0
                for p, u in items:
                    n = u.shape[0]
                    p.mul_(1 - lr * wd).add_(O[off:off + n].reshape(p.shape).to(p.dtype), alpha=-lr * scale)
                    off += n


def param_groups(model):
    """Muon for the hidden matrices of the mixers and the MoE (not the conv, the router, the shared expert's gate);
    AdamW with weight decay for the other matrices (the embedding), without it for the vectors."""
    muon, decay, plain = [], [], []
    for name, p in model.named_parameters():
        if p.ndim >= 2 and (".mixer." in name or ".mlp." in name) and "conv_weight" not in name \
                and not name.endswith("mlp.gate.weight") and not name.endswith("shared_expert_gate.weight"):
            muon.append(p)
        elif p.ndim >= 2 and "conv_weight" not in name:
            decay.append(p)
        else:
            plain.append(p)
    return muon, decay, plain


class _LinearCE(torch.autograd.Function):
    """Cross-entropy of z @ W^T against y without keeping the logits: rows go through in chunks, the forward keeps only
    each row's log-sum-exp, the backward recomputes a chunk's logits and turns them into the gradients at once. The
    logits of both loops (2 x 16384 x 4128 per batch) are never stored, nor copied to fp32.
    Loss: sum_i m_i * ce_i / max(sum_i m_i, 1)."""

    @staticmethod
    def forward(ctx, z, W, y, m, chunk):
        lse = z.new_empty(z.shape[0], dtype=torch.float32)
        tgt = z.new_empty(z.shape[0], dtype=torch.float32)
        for i in range(0, z.shape[0], chunk):
            l = (z[i:i + chunk] @ W.t()).float()
            lse[i:i + chunk] = torch.logsumexp(l, -1)
            tgt[i:i + chunk] = l.gather(1, y[i:i + chunk, None])[:, 0]
        n = m.sum().clamp(min=1.0)
        ctx.save_for_backward(z, W, y, m, lse, n)
        ctx.chunk = chunk
        return ((lse - tgt) * m).sum() / n

    @staticmethod
    def backward(ctx, g):
        z, W, y, m, lse, n = ctx.saved_tensors
        chunk = ctx.chunk
        dz, dW = torch.empty_like(z), torch.zeros(W.shape, dtype=torch.float32, device=W.device)
        for i in range(0, z.shape[0], chunk):
            zc = z[i:i + chunk]
            p = torch.exp((zc @ W.t()).float() - lse[i:i + chunk, None])
            p[torch.arange(p.shape[0], device=p.device), y[i:i + chunk]] -= 1
            p = (p * (g * m[i:i + chunk, None] / n)).to(z.dtype)
            dz[i:i + chunk] = p @ W
            dW += (p.t() @ zc).float()
        return dz, dW.to(W.dtype), None, None, None


def linear_ce(z, W, y, weights=None, chunk=4096):
    """Weighted mean cross-entropy of the logits z @ W^T (z: (..., D), W: (V, D)) against y (see _LinearCE)."""
    W = W.to(z.dtype)
    y = y.reshape(-1)
    m = torch.ones(y.shape, device=y.device) if weights is None else weights.reshape(-1).float()
    return _LinearCE.apply(z.reshape(-1, z.shape[-1]), W, y, m, chunk)


# ---------------------------------------------------------------- export to the C engine

def export_f32(model, path, ref_tokens, board=False):
    """The f32 file the C engine reads (esp/mq4.c, format "MQ4F" v5 of scripts/export_mq4.py), for this architecture
    (no n-gram layer, MoLT-KV readers, a U-MoLT decoder), with reference logits for `ref_tokens` (the start of a story):
    esp/host_check compares the engine with them. Generation runs the loop memory in token order; the unrolled forward
    reaches it when there are more loops than tokens, so the reference is the forward with len(ref_tokens) + 1 loops.
    Norm weights are written as the effective ones (1 + w for the zero-centered RMSNorms). board=True: the reference
    is computed with the board rounding (as QAT trains), so the engine's 4-bit run is compared with what it should
    give, not with the float model."""
    import struct
    import numpy as np
    c, m = model.c, model
    f32 = lambda t: t.detach().float().cpu().numpy()
    with torch.no_grad():
        was = _QAT
        set_qat(board)
        t = torch.tensor([ref_tokens], device=m.embed_tokens.weight.device)
        ref = f32(m(t, torch.arange(len(ref_tokens), device=t.device)[None], loops=len(ref_tokens) + 1)[0])
        set_qat(was)
    types = c.layer_types()
    with open(path, "wb") as f:
        put = lambda a: f.write(np.ascontiguousarray(f32(a) if torch.is_tensor(a) else a, np.float32).tobytes())
        cat = lambda *ts: torch.cat(ts, 0)
        f.write(b"MQ4F"); f.write(struct.pack("<i", 5))
        f.write(struct.pack("<14i", c.vocab_size, c.hidden_size, c.num_layers, c.intermediate_size, c.gdn_key_heads, c.gdn_value_heads,
                            c.gdn_key_dim, c.gdn_value_dim, c.conv_kernel, c.attn_heads, c.attn_kv_heads, c.head_dim,
                            c.rotary_dim, 512))
        f.write(struct.pack("<2f", c.rope_theta, c.rms_eps))
        f.write(struct.pack(f"<{c.num_layers}i", *[{"gdn": 0, "full": 1, "cross": 2}[t] for t in types]))
        f.write(struct.pack("<5i", c.num_experts, c.experts_per_token, c.expert_size, c.shared_expert_size,
                            int(c.norm_topk_prob)))
        f.write(struct.pack("<15i", *[0] * 15))                                  # no n-gram layer
        f.write(struct.pack("<3i", c.loops, 0, m.exit))                          # kv loops, memory source after `exit`
        f.write(struct.pack(f"<{c.num_layers}i", *[int(i in m.readers) for i in range(c.num_layers)]))
        put(m.embed_tokens.weight); put(1 + m.norm.weight)
        for blk in m.layers:
            put(1 + blk.input_layernorm.weight); put(1 + blk.post_attention_layernorm.weight)
            a = blk.mixer
            if blk.kind == "gdn":
                put(cat(a.in_proj_qkv.weight, a.in_proj_z.weight, a.in_proj_b.weight, a.in_proj_a.weight))
                put(a.conv_weight); put(a.A_log); put(a.dt_bias); put(a.norm.weight); put(a.out_proj.weight)
            elif blk.kind == "cross":
                put(a.q_proj.weight); put(1 + a.q_norm.weight); put(1 + a.k_norm.weight); put(a.o_proj.weight)
                put(cat(a.k_proj.weight, a.v_proj.weight))
            else:
                put(cat(a.q_proj.weight, a.k_proj.weight, a.v_proj.weight))
                put(1 + a.q_norm.weight); put(1 + a.k_norm.weight); put(a.o_proj.weight)
            sw, se = blk.mlp.switch_mlp, blk.mlp.shared_expert
            put(blk.mlp.gate.weight)
            for e in range(c.num_experts):
                put(cat(sw.gate_proj.weight[e], sw.up_proj.weight[e])); put(sw.down_proj.weight[e])
            put(cat(se.gate_proj.weight, se.up_proj.weight)); put(se.down_proj.weight)
            put(blk.mlp.shared_expert_gate.weight)
        for i in m.readers:
            a = m.layers[i].mixer
            put(cat(a.mem_k_proj.weight, a.mem_v_proj.weight)); put(1 + a.mem_k_norm.weight)
        put(1 + m.mem_norm.weight)
        f.write(struct.pack("<i", len(ref_tokens))); f.write(np.asarray(ref_tokens, np.int32).tobytes())
        f.write(ref.astype(np.float32).tobytes())
