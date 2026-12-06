"""The board image of a trained model (esp/mq4_image.h): W4R weights from the export, plus token texts, prompts and the
MLX reference, in one file for the "model" flash partition.

    PYTHONPATH=. python scripts/export_mq4.py runs/long-moe-s192e24-h32-muon build/mq4/long-h32-muon.f32 --tokens 64
    PYTHONPATH=. python scripts/pack_mq4w.py build/mq4/long-h32-muon.f32 build/mq4/long-h32-muon.mq4w
    build/host_check build/mq4/long-h32-muon.mq4w img 150      # what the board should print

--studio: the browser studio's image (TensorLupa): W8 matrices (image version 5) and, after the reference, the BPE
merges for the text encoder: int32 n, then n triples uint16 (left id, right id, merged id) by rank, as micro-qwen3's
model.bin.

Token texts are the raw bytes of every id (byte-level BPE: the GPT-2 byte alphabet mapped back); <|endoftext|> and
the reserved ids have none.
"""
import argparse, json, struct, subprocess
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

PROMPTS = ["Once upon a time", "Tom and his dog went to the park", "One day, a little bird", "The sun was hot and"]


def byte_alphabet():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


ap = argparse.ArgumentParser()
ap.add_argument("f32"); ap.add_argument("out")
ap.add_argument("--data", default="data-hot/ts2-v4096-w512")
ap.add_argument("--bin", default="build/host_check")
ap.add_argument("--studio", action="store_true", help="W8 matrices and the BPE merges (the browser studio)")
a = ap.parse_args()

subprocess.run([a.bin, a.f32, "pack8" if a.studio else "pack", a.out], check=True)
raw = Path(a.f32).read_bytes()
V = struct.unpack_from("<i", raw, 8)[0]
n = next(n for n in range(1, 4096) if len(raw) - 4 - 4 * n * (1 + V) >= 0
         and struct.unpack_from("<i", raw, len(raw) - 4 - 4 * n * (1 + V))[0] == n)
start = len(raw) - 4 * n * (1 + V)
ref = np.frombuffer(raw, np.int32, n, start)
logits = np.frombuffer(raw, np.float32, n * V, start + 4 * n).reshape(n, V)

tok = Tokenizer.from_file(str(Path(a.data) / "tokenizer.json"))
inv = byte_alphabet()
texts = []
for i in range(V):
    s = tok.id_to_token(i)
    texts.append(b"" if s is None or s.startswith("<|") else bytes(inv[ch] for ch in s))
off = np.cumsum([0] + [len(t) for t in texts]).astype(np.int32)

ex = struct.pack("<i", V) + off.tobytes() + b"".join(texts)
ex += b"\0" * (-len(ex) % 4)
ex += struct.pack("<i", len(PROMPTS))
for p in PROMPTS:
    ids = [0] + tok.encode(p).ids
    ex += struct.pack("<i", len(ids)) + np.asarray(ids, np.int32).tobytes()
ex += struct.pack("<i", n) + ref.astype(np.int32).tobytes() + logits.argmax(1).astype(np.int32).tobytes()
if a.studio:
    model = json.loads(tok.to_str())["model"]
    vocab = model["vocab"]
    merges = [m.split(" ") if isinstance(m, str) else m for m in model["merges"]]
    tri = np.asarray([(vocab[x], vocab[y], vocab[x + y]) for x, y in merges], np.uint16)
    ex += struct.pack("<i", len(tri)) + tri.tobytes()
    ex += b"\0" * (-len(ex) % 4)

img = bytearray(Path(a.out).read_bytes())
total = len(img) + len(ex)
struct.pack_into("<i", img, 8, total)
Path(a.out).write_bytes(bytes(img) + ex)
print(f"{a.out}: {total / 1e6:.2f} MB ({total} bytes), {V} token texts, {len(PROMPTS)} prompts, {n} reference tokens"
      + (", BPE merges" if a.studio else ""))
