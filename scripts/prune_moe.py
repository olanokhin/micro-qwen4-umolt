"""How lazy are the experts of a trained MoE, and what pruning them costs (plan, V7).

    PYTHONPATH=. ../micro-qwen3/.venv/bin/python scripts/prune_moe.py runs/moe-5x192-e16k2 --keep 14,13,12,11,10,8

1. Statistics on held-out stories (whole stories, as the evaluation): for every expert of every layer, the share of
   picks and the REAP score (mean over the tokens routed to it of the renormalized router weight times the norm of
   the expert's output; REAP, Cerebras 2025).
2. For each --keep, the same number of experts is kept in every layer: the best by REAP, and for comparison the most
   often picked. The router rows of the dropped experts go away, so the softmax and the top-k run over the kept ones.
   bpb of every pruned model, no training.
3. With --finetune TOKENS: a short training of each REAP-pruned model from its pruned weights (train.py --init), bpb;
   the unpruned model gets the same training (the control: the extra tokens alone also help).

Writes <run>/prune/: stats.json, prune.json (the table), and the pruned weights (keep<K>.safetensors) for the finetune.
"""
import argparse, json, subprocess, sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import evaluate, load_valid, make_eval_fn                     # noqa: E402
from micro_qwen4.model import Config, Model, MoE                          # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run", type=Path)
ap.add_argument("--data", type=Path, default=Path("data-hot/ts2-v4096-w512"))
ap.add_argument("--keep", default="14,13,12,11,10,8")
ap.add_argument("--stat-docs", type=int, default=2000, help="held-out stories for the statistics")
ap.add_argument("--eval-docs", type=int, default=5000, help="held-out stories for bpb (as train.py's final)")
ap.add_argument("--finetune", type=float, default=0, help="tokens of the short training after pruning (0: none)")
ap.add_argument("--ft-lr", type=float, default=1e-3)
ap.add_argument("--ft-only", action="store_true",
                help="only step 3, from the weights and prune.json an earlier run saved (a fresh process: the pruned "
                     "models of step 2 stay in memory otherwise, and the training next to them ran out of RAM)")
a = ap.parse_args()
out = a.run / "prune"; out.mkdir(exist_ok=True)

cfgd = json.loads((a.run / "config.json").read_text())
fields = Config.__dataclass_fields__


def finetune(table, base_bpb):
    py = sys.executable
    for row in table:                                                    # the first row (no pruning) is the control
        keep = row["keep"]; ft = out / f"ft-keep{keep}"
        c2 = json.loads((out / f"keep{keep}.config.json").read_text())
        sets = [f"{k}={json.dumps(v) if not isinstance(v, str) else v}" for k, v in c2.items()
                if k in fields and v is not None and not isinstance(v, (list, dict))]
        cmd = [py, "scripts/train.py", "--data", str(a.data), "--out", str(ft), "--tokens", str(a.finetune),
               "--lr", str(a.ft_lr), "--warmup", "20", "--decay-frac", "1.0", "--eval-every", "1e12",
               "--init", str(out / f"keep{keep}.safetensors"), "--seed", "100"]
        for s_ in sets: cmd += ["--set", s_]
        lay = c2.get("full_attention_layers")
        if lay is not None: cmd += ["--set", f"full_attention_layers={json.dumps(lay)}"]
        subprocess.run(cmd, check=True, stdout=open(str(ft) + ".log", "w"), stderr=subprocess.STDOUT)
        row["bpb_ft"] = json.loads((ft / "eval.json").read_text())["bpb"]
        print(f"keep {keep:2d}: after {a.finetune / 1e6:.0f}M tokens of training bpb {row['bpb_ft']:.4f} "
              f"({row['bpb_ft'] / base_bpb * 100 - 100:+.2f}%)", flush=True)
        (out / "prune.json").write_text(json.dumps({"base_bpb": base_bpb, "finetune_tokens": a.finetune, "rows": table}, indent=1))


if a.ft_only:
    pj = json.loads((out / "prune.json").read_text())
    finetune(pj["rows"], pj["base_bpb"])
    sys.exit(0)
cfg = Config(**{k: v for k, v in cfgd.items() if k in fields})
E, K = cfg.num_experts, cfg.experts_per_token
model = Model(cfg); model.load_weights(str(a.run / "model.safetensors")); mx.eval(model.parameters())
moes = [l.mlp for l in model.layers]

# ---- 1. statistics: wrap MoE.__call__ to accumulate per expert picks, sum of weights and sum of weight · |output|
acc = None
orig_call = MoE.__call__


def stat_call(self, x):
    c = self.c
    probs = mx.softmax(self.gate(x).astype(mx.float32), axis=-1)
    inds = mx.argpartition(-probs, kth=K - 1, axis=-1)[..., :K]
    w = mx.take_along_axis(probs, inds, axis=-1)
    if c.norm_topk_prob:
        w = w / mx.sum(w, axis=-1, keepdims=True)
    ye = self.switch_mlp(x, inds)                                         # [B, T, K, D]
    y = mx.sum(ye * w[..., None].astype(x.dtype), axis=-2)
    if c.shared_expert_size:
        y = y + mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
    self.stats.aux = mx.array(0.0)
    if acc is not None and acc["mask"] is not None:
        m = acc["mask"][..., None]                                         # [B, T, 1]
        nrm = mx.linalg.norm(ye.astype(mx.float32), axis=-1)               # [B, T, K]
        oh = mx.eye(E)[inds]                                               # [B, T, K, E]
        li = next(i for i, mm in enumerate(moes) if mm is self)
        acc["picks"][li] += np.array(mx.sum(oh * m[..., None], axis=(0, 1, 2)))
        acc["w"][li] += np.array(mx.sum(oh * (w * m)[..., None], axis=(0, 1, 2)))
        acc["reap"][li] += np.array(mx.sum(oh * (w * nrm * m)[..., None], axis=(0, 1, 2)))
        acc["tokens"][li] += float(mx.sum(m))
    return y


MoE.__call__ = stat_call
L = len(moes)
acc = {"picks": np.zeros((L, E)), "w": np.zeros((L, E)), "reap": np.zeros((L, E)), "tokens": np.zeros(L), "mask": None}
docs = load_valid(a.data, a.stat_docs)
from train import positions                                               # noqa: E402
for i in range(0, len(docs), 64):
    part = docs[i: i + 64]
    T = min(512, -(-max(len(d["ids"]) for d in part) // 64) * 64)
    x = np.zeros((len(part), T), np.int32); m = np.zeros((len(part), T), np.float32)
    for k, d in enumerate(part):
        n = min(len(d["ids"]), T); x[k, :n] = d["ids"][:n]; m[k, :n] = 1
    p = np.where(m > 0, positions(x), np.arange(T)[None])
    acc["mask"] = mx.array(m)
    mx.eval(model(mx.array(x), mx.array(p)))
acc["mask"] = None
MoE.__call__ = orig_call

share = acc["picks"] / (acc["tokens"][:, None] * K)                      # share of picks, sums to 1 per layer
reap = acc["reap"] / np.maximum(acc["picks"], 1)                          # mean weight · |output| when picked
reap_total = acc["reap"] / acc["tokens"][:, None]                         # the same, per token (frequency included)
stats = {"experts": E, "top_k": K, "tokens": acc["tokens"].tolist(), "share": share.tolist(),
         "reap_when_picked": reap.tolist(), "reap_per_token": reap_total.tolist()}
(out / "stats.json").write_text(json.dumps(stats, indent=1))
print(f"{a.run}: {E} experts, {K} active, {int(acc['tokens'][0])} tokens of {len(docs)} stories")
print("share of picks per layer (sorted, %), uniform =", f"{100 / E:.1f}")
for li in range(L):
    s = np.sort(share[li])[::-1] * 100
    print(f"  layer {li}: " + " ".join(f"{v:4.1f}" for v in s) + f"   max/min {s[0] / max(s[-1], 1e-9):.1f}")

# ---- 2. pruning: keep the best experts in every layer, by REAP (per token) or by share of picks
params = dict(tree_flatten(model.parameters()))


def pruned(keep_idx):
    """Weights and config with only keep_idx[layer] experts."""
    c2 = Config(**{**{k: v for k, v in cfgd.items() if k in fields}, "num_experts": len(keep_idx[0])})
    w2 = {}
    for name, v in params.items():
        parts = name.split(".")
        if len(parts) > 3 and parts[0] == "layers" and parts[2] == "mlp" and parts[3] in ("gate", "switch_mlp"):
            li = int(parts[1]); idx = mx.array(np.sort(keep_idx[li]))
            w2[name] = v[idx]                                             # gate.weight [E, D]; switch_mlp.*.weight [E, out, in]
        else:
            w2[name] = v
    m2 = Model(c2); m2.load_weights(list(w2.items())); mx.eval(m2.parameters())
    return c2, m2, w2


fdocs = load_valid(a.data, a.eval_docs)
base_bpb = evaluate(make_eval_fn(model), fdocs)["bpb"]
print(f"\nno pruning: {E} experts, bpb {base_bpb:.4f}")
table = [{"keep": E, "pruned_pct": 0.0, "bpb_reap": base_bpb, "bpb_freq": base_bpb}]
mx.save_safetensors(str(out / f"keep{E}.safetensors"), params)              # the control for the finetune: no pruning
(out / f"keep{E}.config.json").write_text(json.dumps(Config(**{k: v for k, v in cfgd.items() if k in fields}).to_dict()))
for keep in [int(v) for v in a.keep.split(",")]:
    row = {"keep": keep, "pruned_pct": 100 * (E - keep) / E}
    for crit, score in (("reap", reap_total), ("freq", share)):
        keep_idx = [np.argsort(-score[li])[:keep] for li in range(L)]
        c2, m2, w2 = pruned(keep_idx)
        row[f"bpb_{crit}"] = evaluate(make_eval_fn(m2), fdocs)["bpb"]
        if crit == "reap":
            mx.save_safetensors(str(out / f"keep{keep}.safetensors"), w2)
            (out / f"keep{keep}.config.json").write_text(json.dumps(c2.to_dict()))
    print(f"keep {keep:2d} of {E} (-{row['pruned_pct']:.0f}%): bpb by REAP {row['bpb_reap']:.4f} "
          f"({row['bpb_reap'] / base_bpb * 100 - 100:+.2f}%), by share {row['bpb_freq']:.4f} ({row['bpb_freq'] / base_bpb * 100 - 100:+.2f}%)", flush=True)
    table.append(row)
(out / "prune.json").write_text(json.dumps({"base_bpb": base_bpb, "rows": table}, indent=1))

# ---- 3. short finetune of the REAP-pruned models (in this process only when there is memory to spare: --ft-only)
if a.finetune:
    del model, moes, params
    mx.clear_cache()
    finetune(table, base_bpb)
