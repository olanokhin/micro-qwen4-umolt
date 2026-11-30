"""Generate a story with MLX (Model.step) and with the C engine (esp/host_check.c), f32 and W4R, from the same prompt.

    PYTHONPATH=. python scripts/gen_host.py runs/long-moe-s192e24-h32-muon build/mq4/long-h32-muon.f32 "Once upon a time"

A first look at what the exported model writes before it goes to the board. Greedy by default (--temp 0).
"""
import argparse, json, subprocess
from pathlib import Path

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from micro_qwen4.model import Config, Model

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("f32"); ap.add_argument("prompt")
ap.add_argument("--tokens", type=int, default=200)
ap.add_argument("--temp", type=float, default=0.0)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--data", default="data-hot/ts2-v4096-w512")
ap.add_argument("--bin", default="build/host_check")
a = ap.parse_args()
tok = Tokenizer.from_file(str(Path(a.data) / "tokenizer.json"))
ids = [0] + tok.encode(a.prompt).ids


def show(name, out):
    out = [t for t in out if t != 0]
    print(f"--- {name} ({len(out)} tokens)\n{a.prompt}{tok.decode(out)}\n", flush=True)


cfg = json.load(open(Path(a.run) / "config.json"))
c = Config(**{k: v for k, v in cfg.items() if k in Config.__dataclass_fields__}); c.gdn_kernel = False
m = Model(c); m.load_weights(str(Path(a.run) / "model.safetensors")); m.set_dtype(mx.float32)
caches = [dict() for _ in m.layers]
for p, t in enumerate(ids):
    lg = m.step(int(t), p, caches)
out, pos, rng = [], len(ids), np.random.default_rng(a.seed)
for _ in range(a.tokens):
    l = np.array(lg, dtype=np.float64)
    if a.temp <= 0: t = int(l.argmax())
    else:
        q = np.exp((l - l.max()) / a.temp); t = int(rng.choice(len(q), p=q / q.sum()))
    out.append(t)
    if t == 0: break
    lg = m.step(t, pos, caches); pos += 1
show("MLX", out)
for fmt in ("f32", "w4r"):
    r = subprocess.run([a.bin, a.f32, "gen", fmt, str(a.tokens), str(a.temp), str(a.seed)] + [str(i) for i in ids],
                       capture_output=True, text=True, check=True)
    show(f"C engine, weights {fmt}, state Q16", [int(v) for v in r.stdout.split()])
