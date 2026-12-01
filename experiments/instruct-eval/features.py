"""Feature detectors for the instruction metrics (ADR-030): does a story have dialogue, a bad ending, a moral, a twist,
foreshadowing, a conflict? One linear detector per feature, trained on the labels of TinyStoriesInstruct itself
(the "Features:" field of a record), judged on the official Instruct valid file before it judges any model.

    python features.py out.npz [n_train]

Model: naive Bayes log-count ratios over hashed word unigrams and bigrams (presence, not counts), as in NBSVM without
the SVM; the threshold of each detector is set on a held-out part of train to the best balanced accuracy.
Labelled pool: "write" records that list at least one feature; positive for X when X is listed, negative otherwise.
The labels are noisy (a record that asks only for Dialogue may still have a conflict), so the report gives the
detector's balanced accuracy and AUC on the official valid, and the rates in the dataset's own stories: the share of
stories with the feature detected when it was requested and when it was not. A model is compared with those rates.
"""
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from prepare_instruct import TRAIN, VALID, from_chat, from_fields   # noqa: E402

FEATS = ["Dialogue", "BadEnding", "MoralValue", "Twist", "Foreshadowing", "Conflict"]
DIM = 1 << 20
WORD = re.compile(r"[a-z']+|[.!?\"]")


def featurize(text):
    w = WORD.findall(text.lower())
    grams = w + [a + " " + b for a, b in zip(w, w[1:])]
    return np.unique(np.fromiter((zlib.crc32(g.encode()) & (DIM - 1) for g in grams), np.int64, len(grams)))


def labelled(pairs):
    X, Y = [], []
    for p in pairs:
        if p and p["task"] == "write" and p["features"]:
            X.append(featurize(p["answer"])); Y.append([f in p["features"] for f in FEATS])
    return X, np.asarray(Y, bool)


def scores(X, r):
    return np.asarray([r[x].sum() for x in X])


def auc(s, y):
    order = np.argsort(s); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    pos = y.sum(); neg = len(y) - pos
    return (ranks[y].sum() - pos * (pos + 1) / 2) / (pos * neg)


def bal_acc(pred, y):
    return 0.5 * (pred[y].mean() + (~pred[~y]).mean())


def main():
    out = Path(sys.argv[1]); n_train = int(sys.argv[2]) if len(sys.argv) > 2 else 400000
    pairs = []
    with open(TRAIN) as f:
        for line in f:
            if line.strip():
                p = from_chat(json.loads(line))
                if p and p["task"] == "write" and p["features"]:
                    pairs.append(p)
                if len(pairs) >= n_train:
                    break
    X, Y = labelled(pairs)
    cut = int(len(X) * 0.9)
    Xt, Yt, Xh, Yh = X[:cut], Y[:cut], X[cut:], Y[cut:]
    vdocs = [d for d in VALID.read_text(encoding="utf-8").split("<|endoftext|>") if d.strip()]
    Xv, Yv = labelled([from_fields(d) for d in vdocs])
    print(f"train {len(Xt):,}, held-out {len(Xh):,}, official valid {len(Xv):,} labelled stories", flush=True)
    R, TH, rep = np.zeros((len(FEATS), DIM), np.float32), np.zeros(len(FEATS)), {}
    for k, name in enumerate(FEATS):
        cp, cn = np.ones(DIM), np.ones(DIM)
        for x, y in zip(Xt, Yt[:, k]):
            (cp if y else cn)[x] += 1
        r = np.log(cp / cp.sum()) - np.log(cn / cn.sum())
        R[k] = r
        sh = scores(Xh, r)
        cands = np.quantile(sh, np.linspace(0.02, 0.98, 97))
        TH[k] = max(cands, key=lambda t: bal_acc(sh > t, Yh[:, k]))
        sv = scores(Xv, r); pv = sv > TH[k]; yv = Yv[:, k]
        rep[name] = {"share_requested_in_valid": round(float(yv.mean()), 4), "auc_valid": round(float(auc(sv, yv)), 4),
                     "balanced_accuracy_valid": round(float(bal_acc(pv, yv)), 4),
                     "detected_when_requested": round(float(pv[yv].mean()), 4),
                     "detected_when_not_requested": round(float(pv[~yv].mean()), 4)}
        print(name, rep[name], flush=True)
    np.savez_compressed(out, ratios=R, thresholds=TH, feats=np.asarray(FEATS), dim=DIM)
    (out.with_suffix(".json")).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
