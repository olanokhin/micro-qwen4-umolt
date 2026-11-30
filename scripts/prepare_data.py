"""micro-qwen4 base data: TinyStories V2, whole stories packed into windows of 512 (one <|endoftext|> in front of each).

    python scripts/prepare_data.py --vocab 4096 --out data/ts2-v4096-w512

Tokenizer: byte-level BPE with the Qwen pre-split (as micro-qwen3), `vocab` text tokens plus <|endoftext|> (id 0);
the model's vocabulary adds a reserved block on top (4096 + 32 = 4128 in total, ids above the tokenizer unused for now).
Only stories that fit a window whole are kept: [EOT] + story must be <= 512 tokens (the target of the last story token
is the next <|endoftext|>). Windows hold whole stories only; the tail is padded with EOT and not trained on.

Writes: tokenizer.json, train.bin (uint16, windows of 513 tokens: 512 inputs + the last target), train.used.bin (uint16,
how many of the 513 tokens are real), and the held-out set from the official TinyStoriesV2-GPT4-valid.txt:
valid.jsonl (whole stories that fit, with their byte counts and their index `i` in the valid file, so models with
different vocabularies are compared on the same stories: scripts/eval_common.py), meta.json.
--valid-only rewrites valid.jsonl with the tokenizer already in --out (adds `i` to older sets).
"""
import argparse, json, time
from pathlib import Path

import numpy as np
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

RAW = Path.home() / "projects/micro-qwen3/data/raw/tinystories-v2_3000000.jsonl"      # official V2 train, 2.72M stories
VALID = Path.home() / "projects/micro-qwen3/experiments/whole-story/TinyStoriesV2-GPT4-valid.txt"
QWEN_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
              r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
EOT = "<|endoftext|>"
WIN = 512


def train_tokenizer(texts, vocab):
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(QWEN_SPLIT), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab + 1, special_tokens=[EOT], min_frequency=2,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(texts, trainer, length=len(texts))
    assert tok.token_to_id(EOT) == 0 and tok.get_vocab_size() == vocab + 1
    return tok


def pack(lengths, rng, open_max=64):
    """First-fit over a few open windows, on story lengths only (each story = [EOT] + its tokens).
    Returns (window index, offset) for every story and the number of windows."""
    order = np.arange(len(lengths)); rng.shuffle(order)
    win_of = np.zeros(len(lengths), np.int64); off_of = np.zeros(len(lengths), np.int32)
    cap, n_win, open_ = WIN + 1, 0, []          # open_: [free, window index]
    for i in order:
        n = int(lengths[i])
        for w in open_:
            if w[0] >= n:
                win_of[i], off_of[i] = w[1], cap - w[0]; w[0] -= n
                break
        else:
            win_of[i], off_of[i] = n_win, 0
            open_.append([cap - n, n_win]); n_win += 1
        open_.sort(key=lambda w: w[0])
        while open_ and (open_[0][0] < 40 or len(open_) > open_max):   # cannot take even a short story: closed
            open_.pop(0)
    return win_of, off_of, n_win


def read_stories(limit, start=0, count=None):
    with open(RAW) as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            if i < start:
                continue
            if count is not None and i >= start + count:
                break
            d = json.loads(line)
            s = (d if isinstance(d, str) else d.get("text", "")).strip()
            if s:
                yield s


def write_valid(tok, out):
    """The official valid stories that fit a window, with their index in the file."""
    vdocs = [d.strip() for d in VALID.read_text(encoding="utf-8").split(EOT) if d.strip()]
    nv = 0
    with open(out / "valid.jsonl", "w") as f:
        for i, (s, e) in enumerate(zip(vdocs, tok.encode_batch(vdocs))):
            if len(e.ids) + 1 <= WIN:
                f.write(json.dumps({"ids": [0] + e.ids, "bytes": len(s.encode()) + 1, "i": i}) + "\n"); nv += 1
    return nv, len(vdocs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vocab", type=int, default=4096)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tok-docs", type=int, default=200_000, help="stories used to train the tokenizer")
    p.add_argument("--limit", type=int, default=0, help="only the first N train stories (for quick tests)")
    p.add_argument("--valid-only", action="store_true", help="only valid.jsonl, with the tokenizer in --out")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.valid_only:
        nv, total = write_valid(Tokenizer.from_file(str(a.out / "tokenizer.json")), a.out)
        print(f"valid.jsonl: {nv} of {total} stories fit {WIN}")
        return

    # the tokenizer from the first stories; then the whole file is streamed batch by batch into compact arrays
    # (uint16 tokens): keeping 520M tokens as Python lists took ~19 GB of RAM and crashed the Mac (2026-11-28)
    tok = train_tokenizer(list(read_stories(a.limit, 0, a.tok_docs)), a.vocab)
    tok.save(str(a.out / "tokenizer.json"))
    print(f"tokenizer: {a.vocab} text tokens + {EOT} (id 0), {time.time() - t0:.0f} s", flush=True)

    chunks, lengths, n_all, kept_bytes, all_bytes, all_lens = [], [], 0, 0, 0, []
    batch = []

    def flush():
        nonlocal kept_bytes, all_bytes, n_all
        for s, e in zip(batch, tok.encode_batch(batch)):
            nb, n = len(s.encode()) + 1, len(e.ids) + 1
            all_bytes += nb; n_all += 1; all_lens.append(n)
            if n <= WIN:
                chunks.append(np.array([0] + e.ids, dtype=np.uint16)); lengths.append(n); kept_bytes += nb
        batch.clear()
    for s in read_stories(a.limit):
        batch.append(s)
        if len(batch) == 20000:
            flush()
            if len(chunks) > 200_000:                 # merge small arrays: one array per ~200K stories
                chunks[:] = [np.concatenate(chunks)]
    flush()
    flat = np.concatenate(chunks); del chunks
    lengths = np.array(lengths, np.int32); all_lens = np.array(all_lens)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    print(f"tokenized in {time.time() - t0:.0f} s: {len(lengths):,} of {n_all:,} stories fit {WIN} "
          f"({100 * len(lengths) / n_all:.1f}%, {100 * kept_bytes / all_bytes:.1f}% of text); "
          f"tokens per story median {np.median(all_lens):.0f}, p99 {np.percentile(all_lens, 99):.0f}", flush=True)

    win_of, off_of, n_win = pack(lengths, np.random.default_rng(0))
    arr = np.zeros((n_win, WIN + 1), dtype=np.uint16)            # padding = EOT (id 0)
    used = np.zeros(n_win, dtype=np.int64)
    for i in range(len(lengths)):
        w, o, n, st = win_of[i], off_of[i], lengths[i], starts[i]
        arr[w, o: o + n] = flat[st: st + n]
        used[w] = max(used[w], o + n)
    arr.tofile(a.out / "train.bin")
    used.astype(np.uint16).tofile(a.out / "train.used.bin")
    n_tok = int(lengths.sum())
    print(f"packed into {n_win:,} windows, fill {100 * n_tok / (n_win * (WIN + 1)):.1f}%, {time.time() - t0:.0f} s", flush=True)

    nv, n_valid = write_valid(tok, a.out)
    meta = {"dataset": "TinyStories V2 (GPT-4), official train / valid", "vocab_text": a.vocab, "eot_id": 0,
            "model_vocab": a.vocab + 32, "window": WIN, "train_stories": n_all, "train_docs_kept": int(len(lengths)),
            "train_tokens": n_tok, "train_bytes_kept": kept_bytes, "train_bytes_per_token": kept_bytes / n_tok,
            "windows": int(n_win), "valid_docs": nv, "valid_docs_total": n_valid}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), f"\ndone in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
