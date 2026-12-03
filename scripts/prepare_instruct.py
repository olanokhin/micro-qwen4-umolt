"""micro-qwen4 instruction data (ADR-028, ADR-029): TinyStoriesInstruct as whole pairs "order -> answer", the order made
of reserved service tokens, packed into windows of 512 like the base data, cleaned of the official held-out stories.

    python scripts/prepare_instruct.py --base data-hot/ts2-v4096-w512 \
        --out data/instruct-v4096-w512

A pair is [EOT] [USER] order [ASSISTANT] answer; the next pair's [EOT] (or the padding) is the target of the last answer
token, so the answer ends with <|endoftext|> as the base stories do. Two tasks, as in the dataset: write a story
(order: [WORDS] words [FEATURES] feature tokens [PLOT] summary [SENTENCE] sentence; the fields the record has) and
summarize ([SUMMARIZE] story; the answer is the one-sentence summary). The trainer puts the loss on the answer only:
targets from the [ASSISTANT] token to the closing <|endoftext|> (derived from the tokens, no mask file).

Cleaning (ADR-029): TinyStoriesInstruct and TinyStories V2 share half their stories. Training pairs whose story is in the
official V2 valid file are dropped, so V2 valid stays a clean check of the language after this stage. The official
Instruct valid file is written whole, every pair flagged `clean` when its story is not in V2 train (the base never saw
it); conclusions are drawn on the clean part.

Inputs: micro-qwen3's chat copy of the official Instruct train file (its template is parsed back to the fields exactly),
the official TinyStories-Instruct-valid.txt and TinyStoriesV2-GPT4-valid.txt, and the V2 train copy for the flag.
Writes: train.bin / train.used.bin (as the base), valid.jsonl, tokenizer.json (the base's), meta.json with the token map.

--drop-features (ADR-032): the named features are left out of every order, train and valid; the stories stay. Their
service tokens stay reserved, never seen. valid.jsonl keeps the dataset's labels in `features_all` for the metrics.

--field-dropout P (ADR-034): in the training write pairs the plot and the sentence are each left out with probability
P, independently, from a fixed data seed; words and features always stay, so some orders look like the studio's.
Summarize pairs and the valid file are unchanged.

--drop-fields plot,sentence (ADR-035): the named fields are left out of every write order, train and valid.
--tasks write (ADR-035): only these tasks are kept, train and valid. A write pair left with no field at all stays, with
an empty order (a free story).
"""
import argparse, hashlib, json, re, shutil, sys, time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_data import WIN, pack   # noqa: E402

RAW = Path("../micro-qwen3/data/raw")
WS = Path("../micro-qwen3/experiments/whole-story")
TRAIN = RAW / "tinystories-instruct_3000000.jsonl"
V2_TRAIN = RAW / "tinystories-v2_3000000.jsonl"
VALID = WS / "TinyStories-Instruct-valid.txt"
V2_VALID = WS / "TinyStoriesV2-GPT4-valid.txt"
EOT_S = "<|endoftext|>"

# Service tokens: the reserved block above the text vocabulary (4096 text tokens + <|endoftext|> = ids 0..4096).
SERVICE = ["USER", "ASSISTANT", "SUMMARIZE", "WORDS", "FEATURES", "PLOT", "SENTENCE",
           "DIALOGUE", "BAD_ENDING", "MORAL", "TWIST", "FORESHADOWING", "CONFLICT"]
T = {name: 4097 + i for i, name in enumerate(SERVICE)}
FEATURE_TOK = {"Dialogue": "DIALOGUE", "BadEnding": "BAD_ENDING", "MoralValue": "MORAL", "Twist": "TWIST",
               "Foreshadowing": "FORESHADOWING", "Conflict": "CONFLICT"}
VERBAL_FEAT = {"dialogue": "Dialogue", "a bad ending": "BadEnding", "a moral": "MoralValue", "a plot twist": "Twist",
               "foreshadowing": "Foreshadowing", "a conflict": "Conflict"}
CHAT = re.compile(r"^<\|im_start\|>user\n(.*)<\|im_end\|>\n<\|im_start\|>assistant\n(.*)<\|im_end\|>$", re.S)
WRITE = re.compile(r"^Write a short story\.(?: Use the words: (?P<w>.*?)\.)?(?: The story should have (?P<f>.*?)\.)?"
                   r"(?: Plot: (?P<p>.*?))?(?: Include the sentence: \"(?P<s>.*)\")?$", re.S)
SUM = "Summarize this story in one sentence.\n\n"
FIELD_RE = re.compile(r"^(Features|Words|Summary|Random sentence|Story):[ \t]*", re.M)


def key(s):
    return hashlib.blake2b(" ".join(s.split()).encode(), digest_size=8).digest()


def from_chat(rec):
    """micro-qwen3 chat record -> a pair dict, or None."""
    m = CHAT.match(rec)
    if not m:
        return None
    user, ans = m.group(1), m.group(2)
    if user.startswith(SUM):
        return {"task": "summarize", "story": user[len(SUM):], "answer": ans}
    w = WRITE.match(user)
    if not w:
        return None
    f = w.groupdict()
    feats = [VERBAL_FEAT.get(x.strip()) for x in f["f"].split(", ")] if f["f"] else []
    if None in feats:
        return None
    return {"task": "write", "story": ans, "answer": ans, "words": f["w"], "features": feats, "plot": f["p"], "sentence": f["s"]}


def from_fields(doc):
    """An official Instruct record (Features / Words / Summary / Random sentence / Story) -> a pair dict, or None.
    The same rule as micro-qwen3's to_chat: Summary after the story means "summarize", otherwise "write"."""
    parts = FIELD_RE.split(doc)
    head, fields, order = parts[0].strip(), {}, []
    for name, val in zip(parts[1::2], parts[2::2]):
        fields[name], order = val.strip(), order + [name]
    story = fields.get("Story") or head
    if not story:
        return None
    story_pos = order.index("Story") if "Story" in order else -1
    if "Summary" in fields and order.index("Summary") > story_pos:
        return {"task": "summarize", "story": story, "answer": fields["Summary"]}
    feats = [x.strip() for x in fields.get("Features", "").split(",") if x.strip()]
    if any(x not in FEATURE_TOK for x in feats):
        return None
    return {"task": "write", "story": story, "answer": story, "words": fields.get("Words"), "features": feats,
            "plot": fields.get("Summary"), "sentence": fields.get("Random sentence")}


DROP = set()
FD = {"p": 0.0, "rng": np.random.default_rng(34)}
FIELDS_OFF = set()
TASKS = {"write", "summarize"}


def kept(feats):
    return [x for x in feats if x not in DROP]


def encode(pairs, tok, dropout=False):
    """-> list of (ids, answer start) for each pair; ids = [EOT, USER, ..., ASSISTANT, answer...]."""
    texts = []
    if FIELDS_OFF:
        pairs = [dict(p, **{f: None for f in FIELDS_OFF}) if p["task"] == "write" else p for p in pairs]
    if dropout and FD["p"] > 0:
        pairs = [dict(p, plot=None if FD["rng"].random() < FD["p"] else p["plot"],
                      sentence=None if FD["rng"].random() < FD["p"] else p["sentence"]) if p["task"] == "write" else p
                 for p in pairs]
    for p in pairs:
        if p["task"] == "write":
            words = " " + " ".join(x.strip() for x in p["words"].split(",") if x.strip()) if p["words"] else ""
            texts += [words, " " + p["plot"] if p["plot"] else "", " " + p["sentence"] if p["sentence"] else "", p["answer"]]
        else:
            texts += [p["story"], "", "", p["answer"]]
    E = [e.ids for e in tok.encode_batch(texts)]
    out = []
    for i, p in enumerate(pairs):
        a, b, c, ans = E[4 * i: 4 * i + 4]
        q = [0, T["USER"]]
        if p["task"] == "write":
            if p["words"]: q += [T["WORDS"]] + a
            if kept(p["features"]): q += [T["FEATURES"]] + [T[FEATURE_TOK[x]] for x in kept(p["features"])]
            if p["plot"]: q += [T["PLOT"]] + b
            if p["sentence"]: q += [T["SENTENCE"]] + c
        else:
            q += [T["SUMMARIZE"]] + a
        q.append(T["ASSISTANT"])
        out.append((q + ans, len(q)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True, help="base data dir (its tokenizer.json)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="first N training records (a quick check)")
    ap.add_argument("--drop-features", default="", help="features left out of the orders, e.g. Foreshadowing,Conflict")
    ap.add_argument("--drop-fields", default="", help="write-order fields left out everywhere: plot, sentence")
    ap.add_argument("--tasks", default="write,summarize", help="tasks kept, train and valid")
    ap.add_argument("--field-dropout", type=float, default=0.0, help="training write pairs: plot and sentence each left out with this probability")
    a = ap.parse_args()
    DROP.update(x for x in a.drop_features.split(",") if x)
    assert DROP <= set(FEATURE_TOK), DROP
    FD["p"] = a.field_dropout
    FIELDS_OFF.update(x for x in a.drop_fields.split(",") if x)
    assert FIELDS_OFF <= {"plot", "sentence"}, FIELDS_OFF
    TASKS.clear(); TASKS.update(a.tasks.split(","))
    assert TASKS and TASKS <= {"write", "summarize"}, TASKS
    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(a.base / "tokenizer.json"))
    assert tok.get_vocab_size() == 4097 and tok.token_to_id(EOT_S) == 0
    shutil.copy(a.base / "tokenizer.json", a.out / "tokenizer.json")

    v2_valid = {key(d) for d in V2_VALID.read_text(encoding="utf-8").split(EOT_S) if d.strip()}
    v2_train = set()
    with open(V2_TRAIN) as f:
        for line in f:
            if line.strip():
                s = json.loads(line); s = s if isinstance(s, str) else s.get("text", "")
                if s.strip(): v2_train.add(key(s))
    print(f"V2 valid {len(v2_valid):,} stories, V2 train {len(v2_train):,} ({time.time() - t0:.0f} s)", flush=True)

    # training pairs
    n_rec = n_bad = n_leak = n_long = 0
    by_task = {"write": 0, "summarize": 0}
    flat, lengths, ans_tok = [], [], 0
    batch = []

    def flush():
        nonlocal n_long, ans_tok
        for ids, qa in encode(batch, tok, dropout=True):
            if len(ids) > WIN:
                n_long += 1; continue
            flat.append(np.asarray(ids, np.uint16)); lengths.append(len(ids)); ans_tok += len(ids) - qa
        batch.clear()

    with open(TRAIN) as f:
        for line in f:
            if not line.strip():
                continue
            if a.limit and n_rec >= a.limit:
                break
            n_rec += 1
            p = from_chat(json.loads(line))
            if p is None:
                n_bad += 1; continue
            if key(p["story"]) in v2_valid:
                n_leak += 1; continue
            if p["task"] not in TASKS:
                continue
            by_task[p["task"]] += 1
            batch.append(p)
            if len(batch) == 20000:
                flush()
    flush()
    n_pairs = len(lengths)
    lengths = np.asarray(lengths, np.int32)
    print(f"train: {n_rec:,} records, {n_leak:,} dropped (story in V2 valid), {n_bad} unparsed, "
          f"{n_long:,} longer than {WIN}; {n_pairs:,} pairs kept ({time.time() - t0:.0f} s)", flush=True)

    win_of, off_of, n_win = pack(lengths, np.random.default_rng(0))
    arr = np.zeros((n_win, WIN + 1), dtype=np.uint16)
    used = np.zeros(n_win, dtype=np.int64)
    for i in range(n_pairs):
        w, o, n = win_of[i], off_of[i], lengths[i]
        arr[w, o: o + n] = flat[i]
        used[w] = max(used[w], o + n)
    arr.tofile(a.out / "train.bin")
    used.astype(np.uint16).tofile(a.out / "train.used.bin")
    n_tok = int(lengths.sum())
    print(f"packed into {n_win:,} windows, fill {100 * n_tok / (n_win * (WIN + 1)):.1f}%", flush=True)

    # official valid, whole file; clean = the story is not in V2 train
    docs = [d for d in VALID.read_text(encoding="utf-8").split(EOT_S) if d.strip()]
    vp = [(i, from_fields(d)) for i, d in enumerate(docs)]
    vp = [(i, p) for i, p in vp if p and p["task"] in TASKS]
    nv = n_clean = 0
    with open(a.out / "valid.jsonl", "w") as f:
        for (i, p), (ids, qa) in zip(vp, encode([p for _, p in vp], tok)):
            if len(ids) > WIN:
                continue
            clean = key(p["story"]) not in v2_train
            rec = {"i": i, "task": p["task"], "ids": ids, "answer_start": qa, "answer_bytes": len(p["answer"].encode()) + 1,
                   "clean": clean}
            if p["task"] == "write":
                rec["features"] = kept(p["features"])
                if DROP: rec["features_all"] = p["features"]
                rec["words"] = [x.strip() for x in p["words"].split(",") if x.strip()] if p["words"] else []
            f.write(json.dumps(rec) + "\n"); nv += 1; n_clean += clean
    print(f"valid: {len(docs):,} records, {nv:,} fit {WIN}, {n_clean:,} clean", flush=True)

    meta = {"dataset": "TinyStoriesInstruct, official train / valid; pairs whose story is in TinyStories V2 valid "
                       "dropped from train (ADR-029)", "vocab_text": 4096, "eot_id": 0, "model_vocab": 4128,
            "service_tokens": T, "dropped_features": sorted(DROP), "field_dropout": FD["p"], "dropped_fields": sorted(FIELDS_OFF), "tasks": sorted(TASKS), "window": WIN, "train_records": n_rec, "train_dropped_v2_valid": n_leak,
            "train_unparsed": n_bad, "train_too_long": n_long, "train_pairs": n_pairs, "train_pairs_by_task_before_length_filter": by_task,
            "train_tokens": n_tok, "train_answer_tokens": int(ans_tok), "windows": int(n_win),
            "valid_records": len(docs), "valid_pairs": nv, "valid_clean": n_clean}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), f"\ndone in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
