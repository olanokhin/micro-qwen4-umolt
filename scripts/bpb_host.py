"""bpb of an exported model under the board math (the C engine, esp/mq4.c): f32 weights (should match MLX) and W4R
(the 4-bit board weights, int8 activations, int8 KV cache, Q16 state), on the held-out stories of the final eval.

    PYTHONPATH=.:scripts python scripts/bpb_host.py build/mq4/long-h32-muon.f32 --docs 5000 --jobs 10
"""
import argparse, json, math, struct, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import load_valid                                              # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("f32")
ap.add_argument("--docs", type=int, default=5000)
ap.add_argument("--jobs", type=int, default=10)
ap.add_argument("--fmts", default="f32,w4r")
ap.add_argument("--data", default="data-hot/ts2-v4096-w512")
ap.add_argument("--bin", default="build/host_check")
a = ap.parse_args()
docs = load_valid(Path(a.data), a.docs)
dpath = Path(a.f32).with_suffix(".docs.bin")
with open(dpath, "wb") as f:
    f.write(struct.pack("<i", len(docs)))
    for d in docs:
        f.write(struct.pack("<ii", d["bytes"], len(d["ids"]))); f.write(np.asarray(d["ids"], np.int32).tobytes())
res = {}
for fmt in a.fmts.split(","):
    t0 = time.time()
    ps = [subprocess.Popen([a.bin, a.f32, "bpb", fmt, str(dpath), str(k), str(a.jobs)], stdout=subprocess.PIPE, text=True)
          for k in range(a.jobs)]
    nll = nb = nt = 0
    for p in ps:
        v = p.communicate()[0].split(); nll += float(v[0]); nb += int(v[1]); nt += int(v[2])
    res[fmt] = nll / math.log(2) / nb
    print(f"{fmt}: bpb {res[fmt]:.4f} over {len(docs)} stories, {nt:,} tokens ({time.time() - t0:.0f} s)", flush=True)
Path(a.f32).with_suffix(".bpb.json").write_text(json.dumps({"docs": len(docs), **res}))
