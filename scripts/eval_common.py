"""bpb of several runs on the same held-out stories, each in its own tokenization (plan, V12: vocabularies).

    PYTHONPATH=.:scripts ../micro-qwen3/.venv/bin/python scripts/eval_common.py runs/a runs/b runs/c --docs 5000

A story enters the common set when it fits the window in every run's tokenization (the `i` field of valid.jsonl,
scripts/prepare_data.py). Bits per byte do not depend on the vocabulary, so the numbers compare directly.
Writes runs/<each>/eval_common.json and prints a table.
"""
import argparse, json, sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import evaluate, make_eval_fn                                  # noqa: E402
from micro_qwen4.model import Config, Model                               # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+", type=Path)
ap.add_argument("--docs", type=int, default=5000, help="common stories (the first by their index in the valid file)")
a = ap.parse_args()

sets = []
for run in a.runs:
    data = Path(json.loads((run / "recipe.json").read_text())["data"])
    docs = {d["i"]: d for d in map(json.loads, open(data / "valid.jsonl"))}
    sets.append((run, data, docs))
common = sorted(set.intersection(*(set(d) for _, _, d in sets)))[: a.docs]
print(f"{len(common)} common stories (of {', '.join(str(len(d)) for _, _, d in sets)} that fit in each run)")

fields = Config.__dataclass_fields__
for run, data, docs in sets:
    cfgd = json.loads((run / "config.json").read_text())
    model = Model(Config(**{k: v for k, v in cfgd.items() if k in fields}))
    model.load_weights(str(run / "model.safetensors")); mx.eval(model.parameters())
    part = sorted((docs[i] for i in common), key=lambda d: len(d["ids"]))
    ev = evaluate(make_eval_fn(model), part)
    ntok = sum(len(d["ids"]) for d in part)
    (run / "eval_common.json").write_text(json.dumps({"docs": len(part), "common_with": [str(r) for r, _, _ in sets],
                                                       "bpb": ev["bpb"], "bytes_per_token": ev["bytes_per_token"]}))
    print(f"{str(run):40s} vocab {cfgd['vocab_size']:5d}  bpb {ev['bpb']:.4f}  bytes/token {ev['bytes_per_token']:.3f}  "
          f"tokens {ntok:,}", flush=True)
    del model; mx.clear_cache()
