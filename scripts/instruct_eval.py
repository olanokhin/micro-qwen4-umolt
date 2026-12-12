"""Instruction metrics of a micro-qwen4 model (ADR-030), on the official TinyStoriesInstruct valid pairs whose story the
base never saw (`clean`, ADR-029).

    PYTHONPATH=. ../micro-qwen3/.venv/bin/python scripts/instruct_eval.py runs/<run> \
        --data data-hot/instruct-v4096-w512 --n 600 --out runs/<run>/instruct_eval.json

1. Answer bpb (teacher forcing): bits per byte of the answer and its closing <|endoftext|>, given the order; "write" and
   "summarize" pairs apart, clean pairs only (all pairs too, for comparison with other work).
2. Generation from the order, sampling as the studio (temperature 0.6, top-k 40, min-p 0.02), at most --max-new tokens,
   one pass per token (Model.step, as the board). Two kinds of order:
   - full: the order of the dataset pair (words, features, plot, sentence: the fields it has);
   - studio: only the words and the features, as the studio and the board page send it;
   - sentence: the words, the features and the dataset's sentence when the pair has one (ADR-035); the sentence found
     verbatim in the story is measured (all, and five words or fewer).
   --pick-from another valid.jsonl: the pool and the picks are taken from it and matched by record ("i"), so a dataset
   with other fields or tasks is measured on the same stories as its control (ADR-035).
   Measured, no crutches (no word bonus, no automaton, no penalty):
   - words: share of the requested words found in the story (the word or a longer form), all of them at once, and the
     chance level: the words of ANOTHER pair counted in this story;
   - ended: the model closed the story itself (<|endoftext|>) within --max-new tokens;
   - per feature: share of stories where the detector (experiments/instruct-eval/features.py) finds the feature, when
     requested and when not; the same rates of the dataset's own stories are the reference. With features left out
     of the orders (ADR-032, `features_all` in valid.jsonl) the pool and the picks stay those of the full data, and the
     rates are also given by the dataset's label (the original story had the feature or not).
"""
import argparse, json, math, re, time
from pathlib import Path

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from micro_qwen4.model import Config, Model
from micro_qwen4.ce_kernel import cross_entropy_rows
from micro_qwen4.quant import fake_quant
from mlx.utils import tree_map_with_path

ROOT = Path(__file__).resolve().parent.parent
FEATS = ["Dialogue", "BadEnding", "MoralValue", "Twist", "Foreshadowing", "Conflict"]
FEAT_TOK = {"Dialogue": "DIALOGUE", "BadEnding": "BAD_ENDING", "MoralValue": "MORAL", "Twist": "TWIST",
            "Foreshadowing": "FORESHADOWING", "Conflict": "CONFLICT"}
WIN = 512


def load_model(run: Path):
    cfg = json.loads((run / "config.json").read_text())
    c = Config(**{k: v for k, v in cfg.items() if k in Config.__dataclass_fields__})
    c.gdn_kernel = False
    m = Model(c)
    m.load_weights(str(run / "model.safetensors"))
    m.set_dtype(mx.float32)
    return m, c


def answer_bpb(model, pairs, batch=32):
    """Teacher forcing over whole pairs; loss on the answer tokens and the closing <|endoftext|>."""
    tot, nbytes = 0.0, 0
    pairs = sorted(pairs, key=lambda d: len(d["ids"]))
    for i in range(0, len(pairs), batch):
        part = pairs[i: i + batch]
        L = min(WIN, -(-max(len(d["ids"]) for d in part) // 64) * 64)
        x = np.zeros((len(part), L), np.int32); y = np.zeros_like(x); m = np.zeros((len(part), L), np.float32)
        for k, d in enumerate(part):
            ids = d["ids"]; n = len(ids)
            x[k, :n] = ids; y[k, : n - 1] = ids[1:]; y[k, n - 1] = 0
            m[k, d["answer_start"] - 1: n] = 1                       # targets: the answer and the closing EOT
            nbytes += d["answer_bytes"]
        ar = np.arange(L)[None]
        p = (ar - np.maximum.accumulate(np.where(x == 0, ar, 0), axis=1)).astype(np.int32)
        ce = np.array(cross_entropy_rows(model(mx.array(x), mx.array(p)), mx.array(y))) * m
        tot += float(ce.sum())
    return tot / math.log(2) / max(nbytes, 1)


def sample(logits, rng, temp=0.6, topk=40, minp=0.02):
    lg = np.asarray(logits, np.float64)
    idx = np.argpartition(-lg, topk)[:topk]
    v = (lg[idx] - lg[idx].max()) / temp
    p = np.exp(v); p /= p.sum()
    keep = p >= minp * p.max()
    p = np.where(keep, p, 0); p /= p.sum()
    return int(idx[rng.choice(len(idx), p=p)])


class WordBonus:
    """The studio's bonus for the ordered words (tensorlupa engine/microqwen.c, mq_wb_step; studio defaults base 2,
    tau 100, start 0.5; without the FSM of word forms): every word not yet in the text gets a bonus on its next piece,
    growing with the words already used and with the tokens since the last new word."""

    def __init__(self, words, tok, base=2.0, tau=100.0, start=0.5, maxw=3):
        self.words = [w.lower() for w in words][:maxw]
        self.seq = [tok.encode(" " + w).ids for w in self.words]
        self.base, self.tau, self.u0 = base, tau, start * (maxw - len(self.words))
        self.prev, self.since = -1, 0

    def __call__(self, lg, text, gen):
        left = [i for i, w in enumerate(self.words) if not has(w, text)]
        used = len(self.words) - len(left)
        b = self.base * (used + self.u0 + 1)
        if used != self.prev:
            self.prev, self.since = used, len(gen)
        if self.tau > 0:
            b *= 1 + (len(gen) - self.since) / self.tau
        for i in left:
            sq, j = self.seq[i], 0
            for k in range(min(len(sq) - 1, len(gen)), 0, -1):
                if gen[len(gen) - k:] == sq[:k]:
                    j = k; break
            lg[sq[j]] += b
        return lg


def generate(model, order, rng, max_new, bonus=None, tok=None):
    caches = [dict() for _ in model.layers]
    lg = None
    for pos, t in enumerate(order):
        lg = model.step(int(t), pos, caches)
    out, pos = [], len(order)
    while len(out) < max_new and pos < WIN:
        mx.eval(lg)
        lgn = np.array(lg, np.float32)
        if bonus is not None:
            lgn = bonus(lgn, tok.decode(out), out)
        t = sample(lgn, rng)
        if t == 0:
            return out, True
        out.append(t)
        lg = model.step(t, pos, caches); pos += 1
    return out, False


def norm(s):
    return " ".join(re.sub(r"[^a-z' ]+", " ", s.lower()).split())


def sentence_ids(d, T):
    """The sentence field's tokens of the pair's order, or []."""
    ids, qa = d["ids"], d["answer_start"]
    if T["SENTENCE"] not in ids[:qa]:
        return []
    i = ids.index(T["SENTENCE"]) + 1; j = i
    while j < qa and ids[j] < T["USER"]:
        j += 1
    return ids[i:j]


def has(word, text):
    return re.search(r"\b" + re.escape(word.lower()), text.lower()) is not None


class Detectors:
    def __init__(self, path):
        z = np.load(path)
        self.R, self.th = z["ratios"], z["thresholds"]
        import zlib
        self.zlib, self.dim, self.rx = zlib, int(z["dim"]), re.compile(r"[a-z']+|[.!?\"]")

    def __call__(self, text):
        w = self.rx.findall(text.lower()); g = w + [a + " " + b for a, b in zip(w, w[1:])]
        x = np.unique(np.fromiter((self.zlib.crc32(s.encode()) & (self.dim - 1) for s in g), np.int64, len(g)))
        return self.R[:, x].sum(1) > self.th


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--data", type=Path, default=ROOT / "data-hot/instruct-v4096-w512")
    ap.add_argument("--n", type=int, default=600, help="clean write pairs for generation")
    ap.add_argument("--bpb-pairs", type=int, default=4000, help="clean pairs for the answer bpb (per task)")
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--kinds", default="studio,full")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pick-from", type=Path, default=None, help="valid.jsonl that sets the pool and the picks")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--w4r", action="store_true", help="round the weights as the board does (W4R, router int8; ADR-037)")
    a = ap.parse_args()
    t0 = time.time()
    model, c = load_model(a.run)
    if a.w4r:
        model.update(tree_map_with_path(fake_quant, model.parameters()))
    meta = json.loads((a.data / "meta.json").read_text())
    T = meta["service_tokens"]
    tok = Tokenizer.from_file(str(a.data / "tokenizer.json"))
    det = Detectors(ROOT / "experiments/instruct-eval/features.npz")
    ref = json.loads((ROOT / "experiments/instruct-eval/features.json").read_text())
    valid = [json.loads(l) for l in open(a.data / "valid.jsonl")]
    res = {"run": str(a.run), "seed": a.seed, "max_new": a.max_new, "w4r": a.w4r}

    for task in ("write", "summarize"):
        clean = [d for d in valid if d["task"] == task and d["clean"]][: a.bpb_pairs]
        if not clean or not a.bpb_pairs:
            continue
        res[f"answer_bpb_{task}_clean"] = round(answer_bpb(model, clean), 4)
        print(f"answer bpb {task} (clean, {len(clean)} pairs): {res[f'answer_bpb_{task}_clean']}", flush=True)

    src = [json.loads(l) for l in open(a.pick_from)] if a.pick_from else valid
    pool = [d for d in src if d["task"] == "write" and d["clean"] and (d["words"] or d.get("features_all", d["features"]))]
    rng = np.random.default_rng(a.seed)
    pick = [pool[i] for i in rng.permutation(len(pool))[: a.n]]
    if a.pick_from:
        by_i = {d["i"]: d for d in valid}
        pick = [by_i[d["i"]] for d in pick]
    for kind in a.kinds.split(","):
        W = A = C = tot = E = 0
        hits = {f: [0, 0, 0, 0] for f in FEATS}          # detected when asked, asked, detected when not asked, not asked
        lab = {f: [0, 0, 0, 0] for f in FEATS}           # the same by the dataset's label
        lengths = []
        S = [0, 0, 0, 0]                                 # sentence found, asked; the same for five words or fewer
        for j, d in enumerate(pick):
            if kind == "full":
                order = d["ids"][: d["answer_start"]]
            else:
                order = [0, T["USER"]]
                if d["words"]:
                    order += [T["WORDS"]] + tok.encode(" " + " ".join(d["words"])).ids
                if d["features"]:
                    order += [T["FEATURES"]] + [T[FEAT_TOK[f]] for f in d["features"]]
                sent = sentence_ids(d, T) if kind == "sentence" else []
                if sent:
                    order += [T["SENTENCE"]] + sent
                order.append(T["ASSISTANT"])
            bonus = WordBonus(d["words"], tok) if kind == "studio-bonus" and d["words"] else None
            out, ended = generate(model, order, np.random.default_rng(1000 * a.seed + j), a.max_new, bonus, tok)
            text = tok.decode(out)
            lengths.append(len(out)); E += ended
            if kind == "sentence" and sent:
                sn = norm(tok.decode(sent)); ok = sn in norm(text); short = len(sn.split()) <= 5
                S[0] += ok; S[1] += 1; S[2] += ok and short; S[3] += short
            if d["words"]:
                hit = [has(w, text) for w in d["words"]]
                W += sum(hit); A += all(hit); tot += len(hit)
                other = pick[(j + len(pick) // 2) % len(pick)]["words"]
                C += sum(has(w, text) for w in other)
            found = det(text)
            for k, f in enumerate(FEATS):
                asked = f in d["features"]
                hits[f][0 if asked else 2] += bool(found[k]); hits[f][1 if asked else 3] += 1
                had = f in d.get("features_all", d["features"])
                lab[f][0 if had else 2] += bool(found[k]); lab[f][1 if had else 3] += 1
            if j % 100 == 99:
                print(f"  {kind}: {j + 1}/{len(pick)} ({time.time() - t0:.0f} s)", flush=True)
        n_w = sum(1 for d in pick if d["words"])
        r = {"stories": len(pick), "words_found": round(W / max(tot, 1), 4), "all_words": round(A / max(n_w, 1), 4),
             "words_chance": round(C / max(tot, 1), 4), "ended_itself": round(E / len(pick), 4),
             "mean_length": round(float(np.mean(lengths)), 1), "features": {}}
        if kind == "sentence":
            r.update({"sentences": S[1], "sentence_found": round(S[0] / max(S[1], 1), 4),
                      "short_sentences": S[3], "short_sentence_found": round(S[2] / max(S[3], 1), 4)})
        for f in FEATS:
            da, na, dn, nn = hits[f]
            r["features"][f] = {"asked": na, "detected_when_asked": round(da / max(na, 1), 4),
                                "detected_when_not_asked": round(dn / max(nn, 1), 4),
                                "dataset_when_asked": ref[f]["detected_when_requested"],
                                "dataset_when_not_asked": ref[f]["detected_when_not_requested"]}
            if "features_all" in pick[0]:
                da, na, dn, nn = lab[f]
                r["features"][f].update({"labeled": na, "detected_when_labeled": round(da / max(na, 1), 4),
                                         "detected_when_not_labeled": round(dn / max(nn, 1), 4)})
        res[kind] = r
        print(kind, json.dumps(r), flush=True)
    res["seconds"] = round(time.time() - t0)
    out = a.out or a.run / "instruct_eval.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"done in {res['seconds']} s -> {out}")


if __name__ == "__main__":
    main()
