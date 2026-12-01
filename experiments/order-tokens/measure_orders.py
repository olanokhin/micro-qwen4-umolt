"""How many tokens an order takes in TinyStoriesInstruct: the verbal form (micro-qwen3: the conditions written out in
English) against the service-token form (micro-qwen4, ADR-028: every role, field and feature is one reserved token
outside the text vocabulary; the requested words, the plot and the sentence stay text). Whole dataset, our tokenizer.

    python measure_orders.py ../micro-qwen3/data/raw/tinystories-instruct_3000000.jsonl \
        ../../data-hot/ts2-v4096-w512/tokenizer.json out.json

Input: micro-qwen3's chat records, made from the dataset fields by a fixed template (micro-qwen3 scripts/prepare_data.py,
to_chat), so the fields are parsed back exactly. Both forms get the same frame: one token for the user turn, one for
the assistant turn, one for the end of the answer (chat markers as special tokens in both). The window is 512.
"""
import json
import re
import sys

import numpy as np
from tokenizers import Tokenizer

src, tok_path, out_path = sys.argv[1:4]
WIN = 512
tok = Tokenizer.from_file(tok_path)
FEAT = {"dialogue": "Dialogue", "a bad ending": "BadEnding", "a moral": "MoralValue", "a plot twist": "Twist",
        "foreshadowing": "Foreshadowing", "a conflict": "Conflict"}
CHAT = re.compile(r"^<\|im_start\|>user\n(.*)<\|im_end\|>\n<\|im_start\|>assistant\n(.*)<\|im_end\|>$", re.S)
WRITE = re.compile(r"^Write a short story\.(?: Use the words: (?P<w>.*?)\.)?(?: The story should have (?P<f>.*?)\.)?"
                   r"(?: Plot: (?P<p>.*?))?(?: Include the sentence: \"(?P<s>.*)\")?$", re.S)
FRAME = 3   # user turn, assistant turn, end of answer


def enc_len(texts):
    return [len(e.ids) for e in tok.encode_batch(texts)] if texts else []


rows = {"write": [], "summarize": [], "studio": []}   # per pair: verbal order, service order, answer, parts
# "studio": the order the studio sends (words and features only, as micro-qwen3's words_features_only), made from the
# same write pairs that have words or features
bad = 0
batch = []


def flush():
    global batch, bad
    users, answers, parsed = [], [], []
    for rec in batch:
        m = CHAT.match(rec)
        if not m:
            bad += 1; continue
        user, ans = m.group(1), m.group(2)
        if user.startswith("Summarize this story in one sentence.\n\n"):
            parsed.append(("summarize", user, ans, {"story": user[len("Summarize this story in one sentence.\n\n"):]}))
            continue
        w = WRITE.match(user)
        if not w:
            bad += 1; continue
        f = w.groupdict()
        feats = [FEAT.get(x.strip()) for x in f["f"].split(", ")] if f["f"] else []
        if None in feats:
            bad += 1; continue
        parsed.append(("write", user, ans, {"words": f["w"], "feats": feats, "plot": f["p"], "sent": f["s"]}))
    # verbal: the whole user text; service: field tokens + the text of words, plot, sentence (or the story to summarize)
    texts = []
    for kind, user, ans, f in parsed:
        texts += [user, ans]
        if kind == "write":
            texts += [" " + " ".join(x.strip() for x in f["words"].split(",")) if f["words"] else "",
                      " " + f["plot"] if f["plot"] else "", " " + f["sent"] if f["sent"] else ""]
            req = ["Write a short story."]
            if f["words"]: req.append(f"Use the words: {f['words']}.")
            if f["feats"]:
                inv = {v: k for k, v in FEAT.items()}
                req.append("The story should have " + ", ".join(inv[x] for x in f["feats"]) + ".")
            texts.append(" ".join(req))
        else:
            texts += [f["story"], "", "", ""]
    L = enc_len(texts)
    for i, (kind, user, ans, f) in enumerate(parsed):
        lu, la, lw, lp, ls, lst = L[6 * i: 6 * i + 6]
        if kind == "write":
            fields = (f["words"] is not None) + bool(f["feats"]) + (f["plot"] is not None) + (f["sent"] is not None)
            service = fields + len(f["feats"]) + (lw if f["words"] else 0) + (lp if f["plot"] else 0) + (ls if f["sent"] else 0)
            rows["write"].append((lu, service, la, lw if f["words"] else 0, lp if f["plot"] else 0, ls if f["sent"] else 0,
                                  len(f["feats"])))
            if f["words"] or f["feats"]:
                st = bool(f["words"]) + bool(f["feats"]) + len(f["feats"]) + (lw if f["words"] else 0)
                rows["studio"].append((lst, st, la, lw if f["words"] else 0, 0, 0, len(f["feats"])))
        else:
            rows["summarize"].append((lu, 1 + lw, la, 0, 0, 0, 0))   # one task token + the story text
    batch = []


with open(src) as fh:
    for line in fh:
        if line.strip():
            batch.append(json.loads(line))
        if len(batch) == 20000:
            flush()
flush()


def stats(a):
    a = np.asarray(a)
    return {"mean": round(float(a.mean()), 1), "median": int(np.median(a)), "p95": int(np.percentile(a, 95)),
            "p99": int(np.percentile(a, 99)), "max": int(a.max())}


res = {"pairs": {k: len(v) for k, v in rows.items()}, "unparsed": bad, "window": WIN, "frame_tokens": FRAME}
for kind, r in rows.items():
    a = np.asarray(r)
    verbal, service, answer = a[:, 0], a[:, 1], a[:, 2]
    res[kind] = {
        "order_verbal": stats(verbal), "order_service": stats(service),
        "saved_per_order": stats(verbal - service),
        "answer": stats(answer),
        "fit_verbal": round(float(((verbal + answer + FRAME) <= WIN).mean()), 4),
        "fit_service": round(float(((service + answer + FRAME) <= WIN).mean()), 4),
        "answer_share_of_pair_verbal": round(float((answer / (verbal + answer + FRAME)).mean()), 4),
        "answer_share_of_pair_service": round(float((answer / (service + answer + FRAME)).mean()), 4),
    }
    if kind in ("write", "studio"):
        res[kind]["text_parts_mean"] = {"words": round(float(a[:, 3].mean()), 1), "plot": round(float(a[:, 4].mean()), 1),
                                        "sentence": round(float(a[:, 5].mean()), 1), "features_per_order": round(float(a[:, 6].mean()), 2)}
        res[kind]["with_plot_share"] = round(float((a[:, 4] > 0).mean()), 4)
json.dump(res, open(out_path, "w"), indent=1)
print(json.dumps(res, indent=1))
