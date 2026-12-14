"""Training speed of the PyTorch micro-qwen4 (colab/mq4_torch.py): the real train step of the recipe (both loops
predict, MoE balance term, Muon + AdamW, gradient clipping) on random stories packed into windows of 512.

    python colab/bench_speed.py [steps] [batch] [--compile=whole|gdn|none]

Prints tokens per second for fp32 and for fp16 autocast (T4 has no bf16), and the loss of the first and last step
(it must fall: the model learns the random stream's token frequencies). The Mac recipe ran at ~38,000 tok/s (base,
514M tokens in 225 min on an M3 Pro with the Metal kernels).
"""
import contextlib, sys, time

import torch
import torch.nn.functional as F

sys.path.insert(0, __file__.rsplit("/", 1)[0] if "/" in __file__ else ".")
from mq4_torch import Config, Model, Muon, param_groups

if "--capture-scalars" in sys.argv:
    import torch._dynamo
    torch._dynamo.config.capture_scalar_outputs = True
sys.argv = [a for a in sys.argv if a != "--capture-scalars"]
COMPILE = next((a.split("=")[1] for a in sys.argv if a.startswith("--compile=")), "whole")   # whole, gdn, none
sys.argv = [a for a in sys.argv if not a.startswith("--compile=")]
import mq4_torch
FUSED_CE = "--plain-ce" not in sys.argv
mq4_torch.USE_FLA = "--no-fla" not in sys.argv
MODES = ["fp16"] if "--fp16-only" in sys.argv else None
sys.argv = [a for a in sys.argv if a not in ("--plain-ce", "--no-fla", "--fp16-only")]
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 20
batch = int(sys.argv[2]) if len(sys.argv) > 2 else 32
dev = "cuda" if torch.cuda.is_available() else "cpu"
WIN = 512
print("device", dev, torch.cuda.get_device_name() if dev == "cuda" else "", "torch", torch.__version__)


def batch_of(g):
    x = torch.randint(1, 4096, (batch, WIN + 1), generator=g)
    for b in range(batch):                                     # stories of 150-400 tokens
        t = 0
        while t < WIN:
            x[b, t] = 0
            t += int(torch.randint(150, 400, (1,), generator=g))
    ar = torch.arange(WIN)[None]
    xx = x[:, :WIN]
    start = torch.cummax(torch.where(xx == 0, ar, torch.zeros_like(ar)), 1).values
    return xx.to(dev), x[:, 1:].to(dev), (ar - start).to(dev)


def run(mode):
    torch.manual_seed(0)
    m = Model(Config()).init_weights(0).to(dev)
    if dev == "cuda" and COMPILE != "none":
        m.compile(whole=COMPILE == "whole")
    mu, de, pl = param_groups(m)
    opt_m = Muon(mu, lr=2.5e-3)
    opt_a = torch.optim.AdamW([{"params": de, "weight_decay": 0.1}, {"params": pl, "weight_decay": 0.0}],
                              lr=5e-3, betas=(0.9, 0.95), fused=dev == "cuda")
    scaler = torch.amp.GradScaler(dev, enabled=mode == "fp16")
    g = torch.Generator().manual_seed(1)
    data = [batch_of(g) for _ in range(8)]
    losses, t0, tw = [], None, time.time()
    for s in range(steps + 10):
        if s == 10:                                            # warmup steps (the compile, the recompiles) out of the timing
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            print(f"  warmup (compile) {t0 - tw:.0f} s", flush=True)
        x, y, p = data[s % 8]
        with torch.autocast(dev, dtype=torch.float16) if mode == "fp16" else contextlib.nullcontext():
            if FUSED_CE:
                ce, aux = m.forward_loops(x, p, y)
            else:
                logits, aux = m.forward_loops(x, p)
                ce = sum(F.cross_entropy(l.float().reshape(-1, l.shape[-1]), y.reshape(-1)) for l in logits) / len(logits)
            loss = ce + aux
        scaler.scale(loss).backward()
        scaler.unscale_(opt_a)
        for pp in mu:                                          # Muon's gradients unscaled as well
            if pp.grad is not None:
                pp.grad.div_(scaler.get_scale()) if mode == "fp16" else None
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        scaler.step(opt_a)
        if not (mode == "fp16" and any(not torch.isfinite(pp.grad).all() for pp in mu if pp.grad is not None)):
            opt_m.step()
        scaler.update()
        opt_a.zero_grad(set_to_none=True); opt_m.zero_grad(set_to_none=True)
        losses.append(loss.item())
    if dev == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    tps = steps * batch * WIN / dt
    mem = torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else 0
    print(f"{mode}: {tps:,.0f} tok/s ({dt / steps * 1000:.0f} ms per step of {batch}x{WIN}), loss {losses[0]:.3f} -> "
          f"{losses[-1]:.3f}, peak memory {mem:.1f} GB; 514M base tokens would take {514e6 / tps / 3600:.1f} h")


print(f"compile={COMPILE} fused_ce={FUSED_CE} fla={mq4_torch.USE_FLA and mq4_torch._fla_gdr is not None}")
for mode in (MODES or (["fp32", "fp16"] if dev == "cuda" else ["fp32"])):
    run(mode)
