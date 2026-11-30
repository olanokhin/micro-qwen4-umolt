"""N-grams of the training corpus in our tokenizer (plan, V5: before the n-gram layer grid).

    PYTHONPATH=. ../micro-qwen3/.venv/bin/python experiments/ngram-corpus/measure.py --tokens 256e6

For 2-, 3- and 4-grams of the training windows (inside a story: no <|endoftext|>, no padding):
1. distinct n-grams at several corpus sizes (how fast the count grows);
2. coverage: share of occurrences that the K most frequent n-grams cover;
3. hashed tables: R rows, H hash heads; an occurrence is "clean" when its n-gram is the most frequent one in at least
   one of its H rows (the row then mostly carries its own meaning), share of clean occurrences;
4. held-out stories: share of their n-gram occurrences seen in training at least once / at least 4 times.
Prints tables and writes experiments/ngram-corpus/measure.json.
"""
import argparse, json, time
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data-hot/ts2-v4096-w512")
ap.add_argument("--tokens", type=float, default=256e6, help="training tokens to count (windows from the start)")
a = ap.parse_args()
D = Path(a.data)
SH = 13                                                                    # 4128 ids < 2^13: an n-gram is one uint64
win = np.memmap(D / "train.bin", np.uint16, "r").reshape(-1, 513)
used = np.memmap(D / "train.used.bin", np.uint16, "r")
nw = min(len(win), int(a.tokens / 512))
print(f"{nw:,} windows, {int(used[:nw].astype(np.int64).sum()):,} real tokens")


def ngrams(x, valid, n):
    """Codes of the n-grams ending at every position of x [B, T] whose n tokens are all valid and not EOT."""
    ok = valid & (x != 0)
    code = np.zeros((x.shape[0], x.shape[1] - n + 1), np.uint64)
    good = np.ones_like(code, bool)
    for j in range(n):
        code |= x[:, j: x.shape[1] - n + 1 + j].astype(np.uint64) << np.uint64(SH * j)
        good &= ok[:, j: x.shape[1] - n + 1 + j]
    return code[good]


def train_codes(n, nwin):
    out = []
    for i in range(0, nwin, 65536):
        x = np.asarray(win[i: min(i + 65536, nwin)])
        valid = np.arange(513)[None] < np.asarray(used[i: min(i + 65536, nwin)])[:, None]
        out.append(ngrams(x, valid, n))
    return np.concatenate(out)


def hrow(code, h, R):
    A = np.uint64([0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0xD6E8FEB86659FD93][h])
    return ((code * A) >> np.uint64(40)) % np.uint64(R)


valid_docs = [json.loads(l)["ids"] for l in open(D / "valid.jsonl")][:5000]
res = {"windows": nw}
for n in (2, 3, 4):
    t0 = time.time()
    r = res[n] = {}
    growth = []
    for frac in (1 / 16, 1 / 4, 1):
        u = np.unique(train_codes(n, int(nw * frac)))
        growth.append((int(nw * frac * 512), len(u)))
    codes = train_codes(n, nw)
    u, cnt = np.unique(codes, return_counts=True)
    del codes
    total = int(cnt.sum())
    srt = np.sort(cnt)[::-1]
    cum = np.cumsum(srt) / total
    r["occurrences"] = total
    r["distinct"] = len(u)
    r["distinct_growth"] = growth
    r["coverage_top"] = {K: float(cum[min(K, len(cum)) - 1]) for K in (16384, 65536, 262144, 1048576, 4194304)}
    r["seen_once_share"] = float((cnt == 1).sum() / len(cnt))
    clean = {}
    for R in (65536, 262144, 1048576):
        own_any = np.zeros(len(u), bool)
        for H in (1, 2, 4):
            for hh in ([0] if H == 1 else range(H // 2, H)):              # heads added since the previous H
                rows = hrow(u, hh, R).astype(np.int64)
                rmax = np.zeros(R, np.int64); np.maximum.at(rmax, rows, cnt)
                own_any |= cnt == rmax[rows]
            clean[f"{R // 1024}K x{H}"] = float(cnt[own_any].sum() / total)
    r["clean_share"] = clean
    vx = [ngrams(np.asarray([d], np.int64), np.ones((1, len(d)), bool), n) for d in valid_docs]
    vc = np.concatenate(vx)
    pos = np.searchsorted(u, vc); pos = np.minimum(pos, len(u) - 1)
    hit = u[pos] == vc
    r["valid_seen"] = float(hit.mean())
    r["valid_seen_4plus"] = float((hit & (cnt[pos] >= 4)).mean())
    print(f"\n{n}-grams ({time.time() - t0:.0f} s): {total:,} occurrences, {len(u):,} distinct "
          f"({100 * r['seen_once_share']:.0f}% seen once); distinct by corpus size: "
          + ", ".join(f"{t / 1e6:.0f}M tok {d / 1e6:.2f}M" for t, d in growth))
    print("  coverage by the most frequent K: " + ", ".join(f"{K // 1024}K {100 * v:.1f}%" for K, v in r["coverage_top"].items()))
    print("  clean occurrences in a hashed table: " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in clean.items()))
    print(f"  held-out occurrences seen in training: {100 * r['valid_seen']:.1f}% (4+ times: {100 * r['valid_seen_4plus']:.1f}%)", flush=True)
    del u, cnt, srt, cum
Path("experiments/ngram-corpus/measure.json").write_text(json.dumps({str(k): v for k, v in res.items()}, indent=1))
