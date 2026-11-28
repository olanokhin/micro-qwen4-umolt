# micro-qwen4: how much of the data fits a window whole, for windows 256..512 (step 32) and text vocabularies
# 2048..4096 (step 256), plus what each choice costs on the board.
#   base : TinyStories V2 stories, one <|endoftext|> each.
#   pairs: TinyStoriesInstruct pairs in the compact order form (one token per role / field / feature, as in
#          micro-qwen3/experiments/colab/w128/train_w128_tok.py), rebuilt from the long chat form of our raw file.
# Tokenizers are trained the way micro-qwen3/scripts/prepare_data.py does (qwen pre-split) on 100K V2 stories.
import json, re, sys, importlib.util
import numpy as np
from pathlib import Path
ARGS = sys.argv[1:]                                     # read before prepare_data resets sys.argv
LAB = Path.home() / "projects/micro-qwen3"
spec = importlib.util.spec_from_file_location("prep", LAB / "scripts/prepare_data.py"); prep = importlib.util.module_from_spec(spec)
sys.argv = ["x"]; spec.loader.exec_module(prep)
N_TRAIN, N_BASE, N_PAIRS = 100_000, 300_000, 150_000
WINDOWS = list(range(256, 513, 32))
VOCABS = [int(v) for v in ARGS] or list(range(2048, 4097, 256))

def read(path, n, skip=0):
    out = []
    with open(path) as f:
        for i, l in enumerate(f):
            if i < skip: continue
            if len(out) >= n: break
            d = json.loads(l); out.append(d if isinstance(d, str) else d.get("text", ""))
    return out
v2 = read(LAB / "data/raw/tinystories-v2_3000000.jsonl", N_TRAIN + N_BASE)
train, base = v2[:N_TRAIN], v2[N_TRAIN:]
raw_pairs = read(LAB / "data/raw/tinystories-instruct_3000000.jsonl", N_PAIRS, skip=1_000_000)

FEATS = ("dialogue", "a bad ending", "a moral", "a plot twist", "foreshadowing", "a conflict")
def parse(doc):
    """long chat form -> (list of text pieces of the order, number of single-token parts, answer text)"""
    user, _, rest = doc.partition("<|im_end|>")
    user = user.replace("<|im_start|>user\n", "")
    ans = rest.replace("<|im_start|>assistant\n", "", 1).replace("<|im_end|>", "").strip()
    if user.startswith("Summarize this story in one sentence."):
        story = user[len("Summarize this story in one sentence."):].strip()
        return [story], 3 + 1 + 3, ans          # <im_start> user Story ... Summary <im_end> <im_start> assistant
    pieces, singles = [], 2 + 3                 # <im_start> user ... <im_end> <im_start> assistant
    m = re.search(r"Use the words: (.*?)\.(?:\s|$)", user)
    if m: pieces.append(m.group(1)); singles += 1
    m = re.search(r"The story should have (.*?)\.(?:\s|$)", user)
    if m: singles += 1 + sum(f in m.group(1) for f in FEATS)
    m = re.search(r'Include the sentence: (.*?)(?= Plot:| The story should|$)', user, re.S)
    if m: pieces.append(m.group(1).strip()); singles += 1
    m = re.search(r"Plot: (.*)$", user, re.S)
    if m: pieces.append(m.group(1).strip()); singles += 1
    return pieces, singles, ans
pairs = [parse(d) for d in raw_pairs]

def lengths(tok):
    b = np.array([len(e.ids) + 1 for e in tok.encode_batch(base)])                      # + <|endoftext|>
    flat = [p for ps, _, a in pairs for p in ps + [a]]
    enc = iter(e.ids for e in tok.encode_batch(flat))
    p = np.array([sum(len(next(enc)) for _ in ps) + s + len(next(enc)) + 1 for ps, s, a in pairs])   # + <|im_end|>
    return b, p

base_bytes = np.array([len(t.encode()) + 1 for t in base])
cpt_chars = sum(len(t) for t in base)
MS_PER_MB = 11.8 / 0.68
def board(V, d=192, L=5):            # 5x192, one GDN key head (sizes4.py), text vocab V + 32 order tokens
    body = 1.64e6 - 4128 * (d // 2 + 4)
    mb = (body + (V + 32) * (d // 2 + 4)) / 1e6
    return mb, 1000 / (MS_PER_MB * mb)

print(f"documents: {len(base):,} V2 stories, {len(pairs):,} instruct pairs (compact order)\n", flush=True)
for V in VOCABS:
    tok = prep.train_tokenizer(train, V, "qwen")
    b, p = lengths(tok)
    cpt = cpt_chars / (b.sum() - len(b))
    mb, ts = board(V)
    print(f"=== vocab {V} (+32 order tokens): {cpt:.3f} chars/token; 5x192 reads {mb:.2f} MB/token, ~{ts:.1f} tok/s, ~{ts * cpt:.0f} chars/s")
    print(f"    V2 story tokens: median {np.median(b):.0f}, p90 {np.percentile(b, 90):.0f}, p99 {np.percentile(b, 99):.0f}; "
          f"pair tokens: median {np.median(p):.0f}, p90 {np.percentile(p, 90):.0f}, p99 {np.percentile(p, 99):.0f}")
    print("    window:      " + " ".join(f"{w:>6d}" for w in WINDOWS))
    print("    V2 stories % " + " ".join(f"{100 * (b <= w).mean():6.1f}" for w in WINDOWS))
    print("    V2 text    % " + " ".join(f"{100 * base_bytes[b <= w].sum() / base_bytes.sum():6.1f}" for w in WINDOWS))
    print("    pairs      % " + " ".join(f"{100 * (p <= w).mean():6.1f}" for w in WINDOWS), flush=True)
