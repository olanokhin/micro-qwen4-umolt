"""Do the official held-out stories leak into the training sets? Exact matches of whole stories (whitespace collapsed)
and of the first 200 characters (near copies with another ending) between four sets:
TinyStories V2 train / valid (official GPT-4 files) and TinyStoriesInstruct train / valid.

    python overlap.py V2_TRAIN.jsonl V2_VALID.txt INSTRUCT_TRAIN.jsonl INSTRUCT_VALID.txt out.json

V2 train and Instruct train are micro-qwen3's jsonl copies of the official train files (one story per line; Instruct as
chat records: the story is the answer, or the text to summarize). The valid files are the official .txt files.
"""
import hashlib
import json
import re
import sys

v2_train, v2_valid, in_train, in_valid, out_path = sys.argv[1:6]
FIELD_RE = re.compile(r"^(Features|Words|Summary|Random sentence|Story):[ \t]*", re.M)
CHAT = re.compile(r"^<\|im_start\|>user\n(.*)<\|im_end\|>\n<\|im_start\|>assistant\n(.*)<\|im_end\|>$", re.S)
SUM = "Summarize this story in one sentence.\n\n"


def norm(s):
    return " ".join(s.split())


def keys(s):
    n = norm(s)
    return (hashlib.blake2b(n.encode(), digest_size=8).digest(), hashlib.blake2b(n[:200].encode(), digest_size=8).digest())


def from_jsonl(path, chat):
    for line in open(path):
        if not line.strip():
            continue
        s = json.loads(line)
        if chat:
            m = CHAT.match(s)
            if not m:
                continue
            s = m.group(1)[len(SUM):] if m.group(1).startswith(SUM) else m.group(2)
        if s.strip():
            yield s


def from_txt(path, instruct):
    for doc in open(path).read().split("<|endoftext|>"):
        if not doc.strip():
            continue
        if instruct:
            parts = FIELD_RE.split(doc)
            f = dict(zip(parts[1::2], parts[2::2]))
            doc = f.get("Story") or parts[0]
        if doc.strip():
            yield doc


sets = {}
for name, it in (("v2_train", from_jsonl(v2_train, False)), ("v2_valid", from_txt(v2_valid, False)),
                 ("instruct_train", from_jsonl(in_train, True)), ("instruct_valid", from_txt(in_valid, True))):
    full, pre, n = set(), set(), 0
    for s in it:
        a, b = keys(s); full.add(a); pre.add(b); n += 1
    sets[name] = (full, pre, n)
    print(f"{name}: {n} stories, {len(full)} distinct")

res = {k: {"stories": v[2], "distinct": len(v[0])} for k, v in sets.items()}
pairs = [("v2_valid", "v2_train"), ("v2_valid", "instruct_train"), ("instruct_valid", "instruct_train"),
         ("instruct_valid", "v2_train"), ("instruct_train", "v2_train")]
for a, b in pairs:
    fa, pa, _ = sets[a]; fb, pb, _ = sets[b]
    exact, prefix = len(fa & fb), len(pa & pb)
    res[f"{a} in {b}"] = {"exact": exact, "exact_share": round(exact / len(fa), 4),
                          "first_200_chars": prefix, "first_200_share": round(prefix / len(pa), 4)}
    print(f"{a} in {b}: exact {exact} ({exact / len(fa):.2%}), first 200 chars {prefix} ({prefix / len(pa):.2%})")
json.dump(res, open(out_path, "w"), indent=1)
