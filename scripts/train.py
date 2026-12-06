"""micro-qwen4 base training on MLX (Mac). Writes the files the dashboard reads (runs/<name>/).

    PYTHONPATH=. ../micro-qwen3/.venv/bin/python scripts/train.py --data data-hot/ts2-v4096-w512 --out runs/x \\
        --set hidden_size=192 --set num_layers=5 --tokens 200e6 --branches 25e6,50e6,100e6 --lr 3e-3

Schedule: WSD (warmup, then a constant peak, then a decay to zero over the last --decay-frac of the run,
1 - sqrt by default: the decay test, docs/plan.md section G).
--branches: at these token counts in the constant part, a short decay branch (--decay-frac of the count) runs on a
copy of the weights and optimizer, is evaluated and thrown away; the main run then continues. So one run gives the
result for several budgets: a branch at 50M reports at 70M tokens seen (50M + 40% decay), the main run at --tokens.
Data: whole stories packed into windows of 512 (scripts/prepare_data.py); the loss skips the padding.
Evaluation: whole held-out stories of the official V2 validation file, each from its <|endoftext|>: bits per byte of
the story text and the loss by position in the story.

Instruction stage (ADR-031): --base-run takes the model config and weights of a trained base; --data points at the
pairs of scripts/prepare_instruct.py; --answer-only puts the loss on the answers (targets from [ASSISTANT] to the
closing <|endoftext|>); --init-service starts the service-token embeddings from the mean of their names' text tokens.
The evaluation then reads the clean "write" pairs of the Instruct valid file (answer bpb), and --v2-valid adds the
TinyStories V2 bpb at the end (the language after this stage).

Files: config.json (model), recipe.json (all arguments), status.json, train.jsonl, log.jsonl, eval.json, model.safetensors.
"""
import argparse, json, math, time
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_map_with_path

from micro_qwen4.model import Config, Model, count_params, init_weights
from micro_qwen4.ce_kernel import cross_entropy_rows

WIN = 512


ASSISTANT = 4098       # service token of the answer turn (scripts/prepare_instruct.py)


def answer_mask(x):
    """1 where the target is an answer token or the closing <|endoftext|>: positions from [ASSISTANT] up to the last
    answer token of the same pair (a pair starts at its <|endoftext|>)."""
    ar = np.arange(x.shape[1])[None]
    last_eot = np.maximum.accumulate(np.where(x == 0, ar, -1), axis=1)
    last_asst = np.maximum.accumulate(np.where(x == ASSISTANT, ar, -1), axis=1)
    return (last_asst > last_eot).astype(np.float32)


class Windows:
    def __init__(self, data: Path, batch: int, seed: int, answer_only: bool = False):
        self.w = np.memmap(data / "train.bin", dtype=np.uint16, mode="r").reshape(-1, WIN + 1)
        self.used = np.fromfile(data / "train.used.bin", dtype=np.uint16)
        self.answer_only = answer_only
        self.batch, self.rng = batch, np.random.default_rng(seed)
        self.order, self.i = self.rng.permutation(len(self.w)), 0

    def next(self):
        if self.i + self.batch > len(self.order):
            self.order, self.i = self.rng.permutation(len(self.w)), 0
        idx = np.sort(self.order[self.i: self.i + self.batch]); self.i += self.batch
        w = np.asarray(self.w[idx]).astype(np.int32)
        x, y = w[:, :WIN], w[:, 1:]
        mask = (np.arange(WIN)[None] < (self.used[idx][:, None].astype(np.int64) - 1)).astype(np.float32)
        if self.answer_only:
            mask *= answer_mask(x)
        return x, y, positions(x), mask


class Replay:
    """Instruction batches with replay (ADR-036): k of the batch's windows come from the base pretraining data (full
    loss on the whole window), the rest from --data as before; both streams are seeded, so the seeds stay paired."""

    def __init__(self, main, replay):
        self.main, self.replay = main, replay

    def next(self):
        a, b = self.main.next(), self.replay.next()
        return tuple(np.concatenate([u, v]) for u, v in zip(a, b))


def fake_quant(path, w):
    """The weight as the board sees it (esp/host_check.c, esp/mq4_build.c mq4_quant_w4r): matrices whose rows are a
    multiple of 32 go to W4R (one scale per row, max|row| / 7, round to nearest even, clamp to [-8, 7]); the MoE router
    to int8 rows (max|row| / 127); the GDN conv, the shared expert's gate, norms and vectors stay f32."""
    if w.ndim < 2 or w.shape[-1] % 32 or "conv_weight" in path or path.endswith("shared_expert_gate.weight"):
        return w
    levels, lo, hi = (127.0, -127.0, 127.0) if path.endswith("mlp.gate.weight") else (7.0, -8.0, 7.0)
    s = mx.max(mx.abs(w), axis=-1, keepdims=True) / levels + 1e-12
    return mx.clip(mx.round(w / s), lo, hi) * s


def positions(x):
    """Position of every token inside its story: 0 at each <|endoftext|> (id 0)."""
    ar = np.arange(x.shape[1])[None]
    start = np.maximum.accumulate(np.where(x == 0, ar, 0), axis=1)
    return (ar - start).astype(np.int32)


def load_valid(data: Path, n: int):
    """Base data: the V2 held-out stories. Instruction data: the clean "write" pairs of the Instruct valid file."""
    docs = [json.loads(l) for l in open(data / "valid.jsonl")]
    if docs and "answer_start" in docs[0]:
        docs = [d for d in docs if d["task"] == "write" and d["clean"]]
    return sorted(docs[:n], key=lambda d: len(d["ids"]))


class Prefetch:
    """Batches made by a background thread while the GPU works on the current step (same order as Windows.next)."""

    def __init__(self, data, depth=3):
        import queue, threading
        self.q = queue.Queue(maxsize=depth)
        threading.Thread(target=lambda: [self.q.put(data.next()) for _ in iter(int, 1)], daemon=True).start()

    def next(self):
        return self.q.get()


def make_eval_fn(model, loops=None):
    """Compiled per-token loss of a padded batch; the model's weights are inputs, so it follows the training.
    loops: how many loops to unroll (looped models; None: the training count)."""
    @partial(mx.compile, inputs=[model.state])
    def f(x, p, y):
        return cross_entropy_rows(model(x, p, loops=loops), y)
    return f


def evaluate(fn, docs, batch=64):
    """Whole held-out stories: bits per byte of the story (all its tokens and the closing <|endoftext|>), and the mean
    loss at each position inside a story (nats). Batches are padded to a multiple of 64 tokens, so the compiled
    function sees only a few shapes; the padding is after the story (causal) and out of the loss."""
    tot, nbytes = 0.0, 0
    pos_sum, pos_cnt = np.zeros(WIN), np.zeros(WIN)
    for i in range(0, len(docs), batch):
        part = docs[i: i + batch]
        L = min(WIN, -(-max(len(d["ids"]) for d in part) // 64) * 64)   # ids = [EOT] + story; target adds a closing EOT
        x = np.zeros((len(part), L), np.int32); y = np.zeros((len(part), L), np.int32); m = np.zeros((len(part), L), np.float32)
        for k, d in enumerate(part):
            ids = d["ids"]; n = len(ids)
            x[k, :n] = ids; y[k, : n - 1] = ids[1:]; y[k, n - 1] = 0
            m[k, max(d.get("answer_start", 1) - 1, 0): n] = 1          # instruction pairs: the answer only
            nbytes += d["answer_bytes"] if "answer_bytes" in d else d["bytes"]
        p = positions(x)
        p = np.where(m > 0, p, np.arange(L)[None])               # padding: any positions, it is masked out
        ce = np.array(fn(mx.array(x), mx.array(p), mx.array(y))) * m
        tot += ce.sum()
        pos_sum[:L] += ce.sum(0); pos_cnt[:L] += m.sum(0)
    pos_loss = (pos_sum / np.maximum(pos_cnt, 1))[pos_cnt > 0]
    return {"bpb": float(tot / math.log(2) / nbytes), "loss_per_token": float(tot / pos_cnt.sum()),
            "bytes_per_token": float(nbytes / pos_cnt.sum()), "pos_loss": [float(v) for v in pos_loss], "docs": len(docs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="model Config field")
    ap.add_argument("--tokens", type=float, default=100e6, help="tokens of the main run (window tokens, padding included)")
    ap.add_argument("--batch", type=int, default=32, help="windows of 512 per step")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup", type=int, default=300, help="steps")
    ap.add_argument("--decay-frac", type=float, default=0.4)
    ap.add_argument("--branches", default="", help="comma-separated token counts for decay branches")
    ap.add_argument("--branch-end", type=float, default=0,
                    help="tokens where every branch ends (equal budgets, different decay lengths); 0: decay-frac of the branch point")
    ap.add_argument("--branch-shapes", default="sqrt", help="decay shapes tried at every branch point: linear, sqrt (1 - sqrt)")
    ap.add_argument("--decay-shape", default="sqrt", choices=["linear", "sqrt"], help="decay shape of the main run")
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--cache-gb", type=float, default=1.0,
                    help="MLX buffer cache limit: without it the cache kept ~7 GB on top of 2.4 GB in use (18 GB laptop)")
    ap.add_argument("--opt", choices=["adamw", "muon"], default="adamw",
                    help="muon: Muon (micro_qwen4/muon.py) for the hidden matrices of the mixers and MLPs / experts; "
                         "embeddings, norms, the conv, the MoE router and gates stay on AdamW")
    ap.add_argument("--muon-lr", type=float, default=0, help="peak learning rate of the Muon part (0: --lr)")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=float, default=10e6, help="tokens")
    ap.add_argument("--eval-docs", type=int, default=1000, help="held-out stories during training")
    ap.add_argument("--final-docs", type=int, default=5000, help="held-out stories at the end")
    ap.add_argument("--final-loops", default="4,8",
                    help="looped kv models: also evaluate at the end with these loop counts; generation runs the "
                         "recurrence in token order, which the unroll approaches as loops grow (the last one is the "
                         "headline bpb)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", type=Path, default=None, help="start from these weights (safetensors of the same config)")
    ap.add_argument("--base-run", type=Path, default=None, help="take config.json and model.safetensors of this run")
    ap.add_argument("--answer-only", action="store_true", help="loss on the answers of instruction pairs only")
    ap.add_argument("--init-service", action="store_true",
                    help="service-token embeddings start from the mean of their names' text tokens (meta.json of --data)")
    ap.add_argument("--v2-valid", type=Path, default=None, help="a base data dir: its V2 held-out bpb at the end")
    ap.add_argument("--replay", type=Path, default=None, help="base data dir (train.bin) mixed into every batch")
    ap.add_argument("--replay-windows", type=int, default=0, help="windows of every batch taken from --replay")
    ap.add_argument("--qat", choices=["none", "w4r"], default="none",
                    help="w4r: quantization-aware training for the board (ADR-037): the forward sees the weights as the C "
                         "engine packs them (W4R rows, int8 router), the gradient passes the rounding (straight-through)")
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16",
                    help="forward/backward precision; master weights and AdamW are always fp32")
    a = ap.parse_args()
    mx.set_cache_limit(int(a.cache_gb * 2**30))
    a.out.mkdir(parents=True, exist_ok=True)

    cfg = Config()
    if a.base_run:
        base_cfg = json.loads((a.base_run / "config.json").read_text())
        cfg = Config(**{k: v for k, v in base_cfg.items() if k in Config.__dataclass_fields__})
        a.init = a.init or a.base_run / "model.safetensors"
    for kv in a.set:
        k, v = kv.split("=", 1)
        cur = getattr(cfg, k)
        setattr(cfg, k, json.loads(v) if not isinstance(cur, str) else v)
    model = init_weights(Model(cfg), seed=a.seed)
    if a.init:
        model.load_weights(str(a.init))
    if a.init_service:                                 # service tokens: the mean embedding of their names' text tokens
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(a.data / "tokenizer.json"))
        names = {"USER": "user", "ASSISTANT": "assistant", "SUMMARIZE": "Summarize", "WORDS": "Words",
                 "FEATURES": "Features", "PLOT": "Plot", "SENTENCE": "Sentence", "DIALOGUE": "Dialogue",
                 "BAD_ENDING": "bad ending", "MORAL": "moral", "TWIST": "twist", "FORESHADOWING": "foreshadowing",
                 "CONFLICT": "conflict"}
        E = np.array(model.embed_tokens.weight)
        for name, i in json.loads((a.data / "meta.json").read_text())["service_tokens"].items():
            E[i] = E[tok.encode(" " + names[name]).ids].mean(0)
        model.embed_tokens.weight = mx.array(E)
    nparams = count_params(model)
    (a.out / "config.json").write_text(json.dumps({**cfg.to_dict(), "num_params": nparams, "layer_types": cfg.layer_types(),
                                                     "vocab_size": cfg.vocab_size, "num_layers": cfg.num_layers}, indent=1))
    (a.out / "recipe.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, indent=1))

    tok_per_step = a.batch * WIN
    total = int(a.tokens // tok_per_step)
    decay_steps = int(total * a.decay_frac)
    branches = sorted(int(float(b) // tok_per_step) for b in a.branches.split(",") if b)

    def decay_factor(frac, shape):            # frac: share of the decay done, 0..1
        return 1.0 - (math.sqrt(frac) if shape == "sqrt" else frac)

    def lr_at(step, end=total, dsteps=decay_steps):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        return a.lr * decay_factor(1.0 - min(1.0, (end - step) / max(dsteps, 1)), a.decay_shape)

    # the n-gram table on Adam without weight decay (as the original): a row gets a gradient only when its n-gram is
    # in the batch, and decay at every step would wipe the rare ones
    decay = lambda path, w: w.ndim >= 2 and "conv_weight" not in path and not path.startswith("ngram.table")
    flat = dict(tree_flatten(model.parameters()))
    adam_d = optim.AdamW(a.lr, betas=[0.9, 0.95], weight_decay=a.weight_decay)
    adam_n = optim.AdamW(a.lr, betas=[0.9, 0.95], weight_decay=0.0)
    if a.opt == "muon":
        from micro_qwen4.muon import Muon
        def muon_part(path, w):                     # hidden matrices: mixers, dense MLPs, experts, shared experts
            if cfg.ngram_muon and path in ("ngram.key.weight", "ngram.value.weight"):
                return True
            return (w.ndim >= 2 and (".mixer." in path or ".mlp." in path) and "conv_weight" not in path
                    and not path.endswith("mlp.gate.weight") and not path.endswith("shared_expert_gate.weight"))
        muon_lr = a.muon_lr or a.lr
        opt = optim.MultiOptimizer([Muon(muon_lr, weight_decay=a.weight_decay), adam_d, adam_n],
                                   [muon_part, lambda path, w: decay(path, w)])
        lr_ratio = [muon_lr / a.lr, 1.0, 1.0]
        n_muon = sum(v.size for k, v in flat.items() if muon_part(k, v))
        print(f"Muon on {n_muon:,} of {sum(v.size for v in flat.values()):,} parameters, peak lr {muon_lr}", flush=True)
    else:
        opt = optim.MultiOptimizer([adam_d, adam_n], [lambda path, w: decay(path, w)])
        lr_ratio = [1.0, 1.0]

    # Mixed precision: master weights and AdamW stay in fp32 (`model`); forward and backward run through `compute`,
    # a copy whose matrices are cast to --dtype. Vectors (norms, the GDN decay A_log / dt_bias) stay fp32, and the GDN
    # recurrence itself is computed in fp32 inside the model. The gradient comes back through astype in fp32.
    cdt = getattr(mx, a.dtype)
    compute = Model(cfg)
    cast = lambda v: v.astype(cdt) if v.ndim >= 2 else v

    def loss_fn(params, x, y, p, m):
        if a.qat == "w4r":
            params = tree_map_with_path(lambda path, w: w + mx.stop_gradient(fake_quant(path, w) - w), params)
        compute.update(tree_map(cast, params))
        n = mx.maximum(mx.sum(m), 1.0)
        if cfg.loops > 1:                           # loop forcing (MoLT): every loop predicts the next token
            logits, aux = compute.forward_loops(x, p)
            w = cfg.loop_weights or [1.0] * cfg.loops
            ce = sum(wi * mx.sum(cross_entropy_rows(l, y) * m) for wi, l in zip(w, logits)) / sum(w)
            return ce / n + aux
        logits = compute(x, p)
        ce = cross_entropy_rows(logits, y)          # fp32 math on bf16 logits, no fp32 copy (micro_qwen4/ce_kernel.py)
        return mx.sum(ce * m) / n + compute.aux_loss()

    opt.init(model.trainable_parameters())
    vg = mx.value_and_grad(loss_fn)
    lg = lambda model, x, y, p, m: vg(model.trainable_parameters(), x, y, p, m)
    state = [model.state, opt.state, compute.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def train_step(x, y, p, m):
        loss, grads = lg(model, x, y, p, m)
        grads, gnorm = optim.clip_grad_norm(grads, a.grad_clip)
        opt.update(model, grads)
        return loss, gnorm

    def set_lr(v):
        for o, r in zip(opt.optimizers, lr_ratio):
            o.learning_rate = v * r

    if a.replay and a.replay_windows:
        data = Prefetch(Replay(Windows(a.data, a.batch - a.replay_windows, a.seed, a.answer_only),
                               Windows(a.replay, a.replay_windows, 1000 + a.seed)))
    else:
        data = Prefetch(Windows(a.data, a.batch, a.seed, a.answer_only))
    eval_fn = make_eval_fn(model)
    vdocs, fdocs = load_valid(a.data, a.eval_docs), load_valid(a.data, a.final_docs)
    meta = json.loads((a.data / "meta.json").read_text())
    status = {"data": str(a.data), "num_params": nparams, "hidden_size": cfg.hidden_size, "num_layers": cfg.num_layers,
              "batch_size": a.batch, "seq_len": WIN, "peak_lr": a.lr, "dtype": a.dtype, "total_steps": total, "total_tokens": total * tok_per_step,
              "started_at": time.time(), "state": "running"}
    ftrain, flog = open(a.out / "train.jsonl", "a"), open(a.out / "log.jsonl", "a")
    best = None

    def write_status(**kw):
        status.update(kw, updated_at=time.time())
        (a.out / "status.json").write_text(json.dumps(status))

    def log_eval(step, tokens, label, ev, extra=None):
        nonlocal best
        rec = {"step": step, "tokens": tokens, "val_bpb": ev["bpb"], "val_loss": ev["loss_per_token"], "kind": label, **(extra or {})}
        flog.write(json.dumps(rec) + "\n"); flog.flush()
        if label != "branch":
            best = ev["bpb"] if best is None else min(best, ev["bpb"])
        print(f"[eval {label}] step {step} tokens {tokens / 1e6:.1f}M bpb {ev['bpb']:.4f}", flush=True)

    t0, seen, acc, acc_n = time.time(), 0, 0.0, 0
    eval_every = int(a.eval_every // tok_per_step)
    for step in range(total):
        if step in branches:                       # decay branches on a copy, then continue the main run
            # arrays are immutable: keeping references is a copy; the dicts are restored in place for mx.compile
            keep_m = tree_map(lambda v: v, model.parameters())
            keep_o = [tree_map(lambda v: v, o.state) for o in opt.optimizers]
            dsteps = int(a.branch_end // tok_per_step) - step if a.branch_end else int(step * a.decay_frac)
            for shape in a.branch_shapes.split(","):
                # every branch at this point reads the same batches (its own stream, seeded by the point), so the
                # shapes differ only in the schedule; the main run's stream is not touched
                bdata = Windows(a.data, a.batch, 10_000 + step, a.answer_only)
                for s in range(dsteps):
                    set_lr(a.lr * decay_factor(s / dsteps, shape))
                    x, y, p, m = bdata.next()
                    train_step(mx.array(x), mx.array(y), mx.array(p), mx.array(m))
                    mx.eval(state)
                ev = evaluate(eval_fn, fdocs)
                end_tok = (step + dsteps) * tok_per_step
                log_eval(step + dsteps, end_tok, "branch", ev, extra={"branch_at": step * tok_per_step, "shape": shape})
                json.dump({"tokens": end_tok, "branch_at": step * tok_per_step, "shape": shape, **ev},
                          open(a.out / f"eval_branch_{round(step * tok_per_step / 1e6)}M_{shape}_{round(end_tok / 1e6)}M.json", "w"))
                model.update(keep_m)
                for o, k in zip(opt.optimizers, keep_o):
                    o.state.clear(); o.state.update(tree_map(lambda v: v, k))
        set_lr(lr_at(step))
        x, y, p, m = data.next()
        loss, gnorm = train_step(mx.array(x), mx.array(y), mx.array(p), mx.array(m))
        mx.eval(state, loss, gnorm)
        seen += tok_per_step; acc += loss.item(); acc_n += 1
        if (step + 1) % 50 == 0:
            el = time.time() - t0; tps = seen / el
            rec = {"step": step + 1, "tokens": (step + 1) * tok_per_step, "loss": acc / acc_n, "gnorm": gnorm.item(),
                   "lr": lr_at(step), "tok_s": tps}
            ftrain.write(json.dumps(rec) + "\n"); ftrain.flush()
            write_status(step=step + 1, tokens=(step + 1) * tok_per_step, elapsed_s=el, tok_s=tps, loss=acc / acc_n,
                         lr=lr_at(step), eta_s=(total - step - 1) * tok_per_step / tps, best_val_bpb=best,
                         gnorm=gnorm.item(), peak_mem_mb=mx.get_peak_memory() / 2**20)
            acc = acc_n = 0
        if (step + 1) % eval_every == 0 and step + 1 < total:
            log_eval(step + 1, (step + 1) * tok_per_step, "main", evaluate(eval_fn, vdocs))
    ev = evaluate(eval_fn, fdocs)
    if cfg.loops > 1 and cfg.loop_mode == "kv" and a.final_loops:
        by_loops = {cfg.loops: ev["bpb"]}
        for L in (int(v) for v in a.final_loops.split(",")):
            ev = evaluate(make_eval_fn(model, L), fdocs)
            by_loops[L] = ev["bpb"]
            print(f"[eval loops {L}] bpb {ev['bpb']:.4f}", flush=True)
        ev["bpb_by_loops"] = by_loops
    if a.v2_valid:                                  # the language after the instruction stage
        ev["v2_bpb"] = evaluate(make_eval_fn(model), load_valid(a.v2_valid, a.final_docs))["bpb"]
        print(f"[eval V2 valid] bpb {ev['v2_bpb']:.4f}", flush=True)
    log_eval(total, total * tok_per_step, "final", ev)
    (a.out / "eval.json").write_text(json.dumps({"tokens": total * tok_per_step, **ev}))
    model.save_weights(str(a.out / "model.safetensors"))
    write_status(state="done", step=total, tokens=total * tok_per_step, eta_s=0.0, best_val_bpb=best,
                 elapsed_s=time.time() - t0)
    print(f"done in {(time.time() - t0) / 60:.1f} min, final bpb {ev['bpb']:.4f}")


if __name__ == "__main__":
    main()
