# %% [markdown]
# # Train micro-qwen4-UMoLT from scratch
#
# This notebook repeats the whole recipe of [micro-qwen4-UMoLT](https://huggingface.co/olanokhin/micro-qwen4-umolt) on a
# Colab T4 GPU: a hybrid language model of 15.2M parameters (Gated DeltaNet and gated attention, 24 experts with a
# shared one, U-MoLT loops) that writes short stories to order. It runs in the [TensorLupa](https://tensorlupa.com) studio
# and on an ESP32-S3 microcontroller.
#
# The steps are separate, and every step saves its result to your Google Drive. If Colab disconnects, run the
# notebook again: finished steps are skipped and a training step continues from its last checkpoint.
#
# The full run was made in one session on a T4 paid with Colab compute units. On the free tier it can take several
# sessions, and whether it fits is up to Colab: free notebooks run for at most 12 hours, often less, idle runtimes are
# stopped, and the limits are not published ([Colab FAQ](https://research.google.com/colaboratory/faq.html)). Keep the
# Drive connected and go step by step; start the base model, the longest step, at the beginning of a fresh session and
# keep the tab open. After a disconnect, or the next day, run the notebook again: finished steps are skipped and a
# training step goes on from its last checkpoint (one every 10 minutes). There is no guarantee that the free tier gives
# a GPU for long enough at a given time.
#
# | Step | What it does | Time on a T4 |
# |---|---|---|
# | 1. Data and tokenizer | TinyStories V2, a byte-level BPE tokenizer of 4096 tokens, whole stories packed into windows of 512 | ~25 min |
# | 2. Base model | 514M tokens of stories: the model learns to continue a story | ~2.7 h |
# | 3. Instruction data | TinyStoriesInstruct as pairs "order, story": three words and the switches dialogue, bad ending, moral, twist | ~30 min |
# | 4. Instruction tuning | 120M tokens, the loss on the answers only. Gives the **8-bit file for the studio** | ~40 min |
# | 5. QAT (optional) | 30M more tokens with the weights rounded to 4 bits as the board stores them. Gives the **4-bit file for the board** | ~10 min |
# | 6. Check and download | The board's C engine runs your files here and writes stories; everything goes into one zip | ~2 min |
#
# **How to run:** Runtime > Change runtime type > T4 GPU, then Runtime > Run all. Colab asks once for access to your
# Google Drive.
#
# Code, the decision records and the published weights: [github.com/olanokhin/micro-qwen4-umolt](https://github.com/olanokhin/micro-qwen4-umolt).

# %% [markdown]
# ## Settings
#
# `QUICK = True` runs every step on a small slice of the data in about 20 minutes (most of it the first compile). The stories will be poor, but the
# whole chain runs, which is a good first check.
#
# `QAT = False` skips step 5. You then get the 8-bit file for the studio and no file for the board.
#
# `DRIVE = False` keeps everything on the Colab machine only: a disconnect then loses the work.

# %%
import os

QUICK = os.environ.get("MQ_QUICK") == "1"
QAT = os.environ.get("MQ_QAT", "1") == "1"             # step 5: the 4-bit file for the board
DRIVE = os.environ.get("MQ_DRIVE", "1") == "1"         # keep the work on Google Drive

BASE_TOKENS = 5e6 if QUICK else 514e6         # step 2 (the published recipe: 514M)
SFT_TOKENS = 2e6 if QUICK else 120e6          # step 4 (120M)
QAT_TOKENS = 1e6 if QUICK else 30e6           # step 5 (30M)
STORY_LIMIT = 30_000 if QUICK else 0          # stories read for step 1 (0: all 2.7M)
PAIR_LIMIT = 20_000 if QUICK else 0           # instruction records read for step 3 (0: all 2.5M)
EVAL_DOCS = 200 if QUICK else 2000            # held-out stories for the final numbers
BATCH = 32                                    # windows of 512 tokens per step
CHECKPOINT_MIN = float(os.environ.get("MQ_CKPT_MIN", 10))   # minutes between checkpoints

# %%
import json, math, re, shutil, struct, subprocess, sys, time, urllib.request, codecs, hashlib
from itertools import islice
from pathlib import Path

if "google.colab" in sys.modules:             # the fused Gated DeltaNet kernels (Triton), about 10% faster training
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "flash-linear-attention"], check=False)

if DRIVE and "google.colab" in sys.modules:
    from google.colab import drive
    drive.mount("/content/drive")
    WORK = Path("/content/drive/MyDrive/micro-qwen4-umolt" + ("-quick" if QUICK else ""))
else:
    WORK = Path(os.environ.get("MQ_WORK", "micro-qwen4-umolt" + ("-quick" if QUICK else "")))
WORK.mkdir(parents=True, exist_ok=True)
# The compiled kernels are kept with the work: the first compile takes about 8 minutes on a T4, a resumed session
# after a disconnect reads them back in seconds.
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(WORK / "compile-cache" / "inductor"))
os.environ.setdefault("TRITON_CACHE_DIR", str(WORK / "compile-cache" / "triton"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Mixed precision, as the published recipe: the weights and the optimizer stay float32, the matrix math runs in 16 bits.
# bf16 where the GPU has it (L4, A100); a T4 has only fp16, with a loss scale against underflow.
AMP = torch.bfloat16 if DEVICE == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
LOCAL = Path(os.environ.get("MQ_LOCAL", "/content/local" if Path("/content").exists() else "local"))
LOCAL.mkdir(parents=True, exist_ok=True)      # the machine's own disk: downloads and the training data while it runs
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "", "| work:", WORK)
if DEVICE != "cuda":
    print("No GPU: training will be very slow. Set the runtime type to T4 GPU.")

# %% [markdown]
# ## The model
#
# The final architecture of micro-qwen4-UMoLT in PyTorch. The parameter names are those of the published weights, so
# `model.safetensors` from Hugging Face loads into it as it is, and your weights load into the MLX code of the repository.
# The forward and the export were checked against the MLX model on the published weights: the same next token at every
# position, the logits within 4e-5.

# %% [include] mq4_torch.py
from mq4_torch import *                       # in the notebook this cell holds the code of colab/mq4_torch.py

# %% [markdown]
# ## 1. Data and tokenizer
#
# The real Qwen vocabulary has about 150K tokens; one embedding matrix of that size would be ten times this whole model.
# So we train our own tokenizer of the same kind: byte-level BPE with the Qwen pre-split rule, 4096 text tokens and
# `<|endoftext|>` (id 0). The model's vocabulary adds 31 reserved ids on top (4128 in all): the instruction step uses
# them as service tokens for the order.
#
# Only stories that fit a window whole are kept (98% of them). Windows of 512 tokens hold whole stories, each starting
# with its `<|endoftext|>`; the model sees where a story starts, and attention and memory never cross into the
# previous story.

# %%
EOT = "<|endoftext|>"
WIN = 512
QWEN_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
              r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
HF = "https://huggingface.co/datasets/{}/resolve/main/{}"


def docs_from(repo, filename, limit=0):
    """The documents of a large .txt on Hugging Face (separated by <|endoftext|>). With a limit only that part is
    streamed; without one the file is downloaded once to the machine's disk and read from there."""
    if limit:
        src = urllib.request.urlopen(HF.format(repo, filename))
    else:
        path = LOCAL / "raw" / filename
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            print(f"downloading {filename} ...", flush=True)
            urllib.request.urlretrieve(HF.format(repo, filename), str(path) + ".part")
            os.rename(str(path) + ".part", path)
        src = open(path, "rb")
    buf, dec, n = "", codecs.getincrementaldecoder("utf-8")(), 0
    with src:
        while chunk := src.read(1 << 20):
            buf += dec.decode(chunk)
            *docs, buf = buf.split(EOT)
            for d in docs:
                if d.strip():
                    yield d.strip(); n += 1
                    if limit and n >= limit:
                        return
    if buf.strip():
        yield buf.strip()


def in_child(step, *args):
    """Runs a data step in a forked process. The step holds millions of small arrays and the tokenizer's threads; freed,
    that memory stays with the process that used it, and in one kernel the training then starts 4.5 GB heavier (on a
    T4 machine of 12.9 GB that was killed once). A child gives it all back when it ends."""
    if not (Path(args[0]) / "meta.json").exists() and hasattr(os, "fork"):
        import multiprocessing as mp, warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)    # Python 3.12+: fork of a process with threads
            p = mp.get_context("fork").Process(target=step, args=args)
            p.start(); p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"{step.__name__} failed (exit code {p.exitcode}), see the lines above")
    return step(*args)                        # the result from meta.json (or the step itself where fork is missing)


def story_key(s):
    """A short hash of a story, to find the same story in two files (step 3)."""
    return int.from_bytes(hashlib.blake2b(" ".join(s.split()).encode(), digest_size=8).digest(), "little")


def train_tokenizer(texts, vocab=4096):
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
    """First-fit of whole documents into windows of 513 tokens (512 inputs and the last target), over a few open
    windows. Returns the window and the offset of every document and the number of windows."""
    order = np.arange(len(lengths)); rng.shuffle(order)
    win_of = np.zeros(len(lengths), np.int64); off_of = np.zeros(len(lengths), np.int32)
    cap, n_win, open_ = WIN + 1, 0, []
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
        while open_ and (open_[0][0] < 40 or len(open_) > open_max):
            open_.pop(0)
    return win_of, off_of, n_win


def write_windows(out, docs):
    """docs: list of uint16 arrays, each [EOT] + its tokens -> train.bin (windows of 513, padding = EOT) and
    train.used.bin (how many tokens of each window are real)."""
    lengths = np.array([len(d) for d in docs], np.int32)
    win_of, off_of, n_win = pack(lengths, np.random.default_rng(0))
    arr = np.zeros((n_win, WIN + 1), np.uint16)
    used = np.zeros(n_win, np.int64)
    for d, w, o in zip(docs, win_of, off_of):
        arr[w, o: o + len(d)] = d
        used[w] = max(used[w], o + len(d))
    arr.tofile(out / "train.bin")
    used.astype(np.uint16).tofile(out / "train.used.bin")
    return int(n_win), int(lengths.sum())


def prepare_stories(out):
    out = Path(out)
    if (out / "meta.json").exists():
        return json.loads((out / "meta.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    stories = docs_from("roneneldan/TinyStories", "TinyStoriesV2-GPT4-train.txt", STORY_LIMIT)
    first = list(islice(stories, 200_000))
    tok = train_tokenizer(first)
    tok.save(str(out / "tokenizer.json"))
    print(f"tokenizer: 4096 text tokens + {EOT}, {time.time() - t0:.0f} s", flush=True)
    docs, keys, n_all, nbytes = [], [], 0, 0
    batch = first
    while batch:                              # the first 200K stories, then the rest 100K at a time
        for s, e in zip(batch, tok.encode_batch(batch)):
            keys.append(story_key(s)); n_all += 1
            if len(e.ids) + 1 <= WIN:
                docs.append(np.array([0] + e.ids, np.uint16)); nbytes += len(s.encode()) + 1
        print(f"  {n_all:,} stories, {time.time() - t0:.0f} s", flush=True)
        batch = list(islice(stories, 100_000))
    np.array(sorted(set(keys)), np.uint64).tofile(out / "story_keys.bin")   # for step 3: which stories the base saw
    n_win, n_tok = write_windows(out, docs)
    del docs
    with open(out / "valid.jsonl", "w") as f:                 # the official held-out file
        vdocs = list(docs_from("roneneldan/TinyStories", "TinyStoriesV2-GPT4-valid.txt", 0))
        for i, (s, e) in enumerate(zip(vdocs, tok.encode_batch(vdocs))):
            if len(e.ids) + 1 <= WIN:
                f.write(json.dumps({"ids": [0] + e.ids, "bytes": len(s.encode()) + 1, "i": i}) + "\n")
    meta = {"stories": n_all, "windows": n_win, "tokens": n_tok, "bytes_per_token": nbytes / n_tok,
            "minutes": round((time.time() - t0) / 60, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


STORIES = WORK / "data-stories"
print(json.dumps(in_child(prepare_stories, STORIES), indent=1))

# %% [markdown]
# ## Training
#
# One function trains every stage. The recipe of the published weights:
#
# - **Loss:** both loops of the U-MoLT model predict the next token (loop forcing), plus the experts' load-balancing term.
# - **Optimizer:** Muon for the hidden matrices of the mixers and the experts, AdamW (betas 0.9, 0.95) for the
#   embedding, the router and the vectors; weight decay 0.1, gradient clipping 1.0.
# - **Schedule:** warmup, a constant peak, then the last 40% decays to zero along 1 - sqrt.
# - **QAT:** every matrix enters the forward rounded as the board stores it (4-bit rows, the router 8-bit), and the
#   gradient passes the rounding unchanged.
#
# Every `CHECKPOINT_MIN` minutes the model, the optimizer and the step go to `ckpt.pt` in the run folder. The windows
# come in a fixed order from the seed, so a resumed run reads exactly the batches it would have read.

# %%
ASSISTANT = 4098           # the service token that opens the answer (step 3)


def local_copy(data):
    """The training windows on the machine's own disk (reading random windows from Drive is slow)."""
    if not str(data).startswith("/content/drive"):
        return data
    dst = LOCAL / data.name
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("train.bin", "train.used.bin"):
        if not (dst / f).exists() or (dst / f).stat().st_size != (data / f).stat().st_size:
            shutil.copy(data / f, dst / f)
    return dst


class Windows:
    """Batches of windows in an order fixed by the seed: a new permutation every epoch, batch `step` taken from it."""

    def __init__(self, data, batch, seed):
        data = local_copy(data)
        self.w = np.memmap(data / "train.bin", dtype=np.uint16, mode="r").reshape(-1, WIN + 1)
        self.used = np.fromfile(data / "train.used.bin", dtype=np.uint16).astype(np.int64)
        self.batch, self.seed, self.perm = batch, seed, {}

    def at(self, step):
        per = len(self.w) // self.batch
        ep, k = divmod(step, per)
        if ep not in self.perm:
            self.perm = {ep: np.random.default_rng(self.seed * 1000 + ep).permutation(len(self.w))}
        idx = np.sort(self.perm[ep][k * self.batch: (k + 1) * self.batch])
        return torch.from_numpy(self.w[idx].astype(np.int64)), torch.from_numpy(self.used[idx])


def positions(x):
    """Position of every token inside its story: 0 at each <|endoftext|>."""
    ar = torch.arange(x.shape[1], device=x.device)[None]
    return ar - torch.cummax(torch.where(x == 0, ar, torch.zeros_like(ar)), 1).values


def answer_mask(x):
    """1 where the target is an answer token or the closing <|endoftext|> of an instruction pair."""
    ar = torch.arange(x.shape[1], device=x.device)[None]
    last_eot = torch.cummax(torch.where(x == 0, ar, -1), 1).values
    last_asst = torch.cummax(torch.where(x == ASSISTANT, ar, -1), 1).values
    return (last_asst > last_eot).float()


def make_batch(w, used, answer_only):
    w, used = w.to(DEVICE, non_blocking=True), used.to(DEVICE)
    x, y = w[:, :WIN], w[:, 1:]
    m = (torch.arange(WIN, device=DEVICE)[None] < used[:, None] - 1).float()     # padding out of the loss
    if answer_only:
        m = m * answer_mask(x)
    return x, y, positions(x), m


@torch.no_grad()
def evaluate(model, docs, batch=32):
    """Bits per byte over whole held-out documents: the story (base) or the answer (instruction pairs), each with its
    closing <|endoftext|>. Bits per byte do not depend on the tokenizer."""
    model.eval()
    tot, nbytes = 0.0, 0
    for i in range(0, len(docs), batch):
        part = docs[i: i + batch]
        L = min(WIN, -(-max(len(d["ids"]) for d in part) // 64) * 64)
        x = torch.zeros(len(part), L, dtype=torch.long); y = torch.zeros_like(x); m = torch.zeros(len(part), L)
        for k, d in enumerate(part):
            ids = d["ids"]; n = len(ids)
            x[k, :n] = torch.tensor(ids); y[k, :n - 1] = torch.tensor(ids[1:])
            m[k, max(d.get("answer_start", 1) - 1, 0): n] = 1
            nbytes += d.get("answer_bytes", d.get("bytes"))
        x, y, m = x.to(DEVICE), y.to(DEVICE), m.to(DEVICE)
        with torch.autocast(DEVICE, dtype=AMP, enabled=DEVICE == "cuda"):
            logits = model(x, positions(x))
        ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none")
        tot += (ce * m.reshape(-1)).sum().item()
    model.train()
    return tot / math.log(2) / nbytes


def load_valid(data, n):
    docs = [json.loads(l) for l in open(Path(data) / "valid.jsonl")]
    if docs and "answer_start" in docs[0]:          # instruction pairs: the "write" orders whose story the base never saw
        docs = [d for d in docs if d["task"] == "write" and d["clean"]]
    return sorted(docs[:n], key=lambda d: len(d["ids"]))


SERVICE_NAMES = {"USER": "user", "ASSISTANT": "assistant", "SUMMARIZE": "Summarize", "WORDS": "Words",
                 "FEATURES": "Features", "PLOT": "Plot", "SENTENCE": "Sentence", "DIALOGUE": "Dialogue",
                 "BAD_ENDING": "bad ending", "MORAL": "moral", "TWIST": "twist", "FORESHADOWING": "foreshadowing",
                 "CONFLICT": "conflict"}


def train(run, data, tokens, lr, muon_lr, warmup, seed=0, init=None, answer_only=False, replay=None,
          replay_windows=0, qat=False, init_service=False, valid=None, v2_valid=None):
    run = Path(run)
    if (run / "eval.json").exists():
        print(f"{run.name}: done earlier,", json.loads((run / "eval.json").read_text()))
        return
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = Model(Config()).init_weights(seed)
    if init:
        model.load_state_dict(load_file(str(init)))
    if init_service:                         # service tokens start from the mean embedding of their names' text tokens
        tok = Tokenizer.from_file(str(Path(data) / "tokenizer.json"))
        with torch.no_grad():
            for name, i in json.loads((Path(data) / "meta.json").read_text())["service_tokens"].items():
                model.embed_tokens.weight[i] = model.embed_tokens.weight[tok.encode(" " + SERVICE_NAMES[name]).ids].mean(0)
    model.to(DEVICE)
    set_qat(qat)
    muon, decay, plain = param_groups(model)
    opt_m = Muon(muon, lr=muon_lr, weight_decay=0.1)
    opt_a = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": plain, "weight_decay": 0.0}],
                              lr=lr, betas=(0.9, 0.95), fused=DEVICE == "cuda")
    tok_per_step = BATCH * WIN
    total = int(tokens // tok_per_step)
    decay_steps = int(total * 0.4)
    step, scale = 0, 2.0 ** 15
    ckpt = run / "ckpt.pt"
    if ckpt.exists():
        st = torch.load(ckpt, map_location=DEVICE)
        model.load_state_dict(st["model"]); opt_m.load_state_dict(st["muon"]); opt_a.load_state_dict(st["adamw"])
        step, scale = st["step"], st["scale"]
        print(f"{run.name}: resumed at step {step} of {total}", flush=True)
    main = Windows(data, BATCH - replay_windows, seed)
    rep = Windows(replay, replay_windows, 1000 + seed) if replay and replay_windows else None
    fwd = torch.compile(model.forward_loops) if DEVICE == "cuda" else model.forward_loops

    def lr_factor(s):
        if s < warmup:
            return (s + 1) / warmup
        return 1.0 - math.sqrt(1.0 - min(1.0, (total - s) / max(decay_steps, 1)))

    print(f"{run.name}: {total} steps of {BATCH}x{WIN} tokens ({tokens / 1e6:.0f}M), peak lr {lr}, Muon {muon_lr}"
          + (", QAT" if qat else "") + ". The first step compiles the model: about 8 minutes the first time, seconds later.",
          flush=True)
    t0 = t_ckpt = t_log = time.time(); s_log = step; losses = []
    use_scale = AMP == torch.float16
    while step < total:
        f = lr_factor(step)
        for g in opt_m.param_groups: g["lr"] = muon_lr * f
        for g in opt_a.param_groups: g["lr"] = lr * f
        w, used = main.at(step)
        x, y, p, m = make_batch(w, used, answer_only)
        if rep:
            xr, yr, pr, mr = make_batch(*rep.at(step), False)          # replay windows: the full loss
            x, y, p, m = torch.cat([x, xr]), torch.cat([y, yr]), torch.cat([p, pr]), torch.cat([m, mr])
        with torch.autocast(DEVICE, dtype=AMP, enabled=DEVICE == "cuda"):
            ce, aux = fwd(x, p, y, m)
            loss = ce + aux
        (loss * scale if use_scale else loss).backward()
        params = [q for q in model.parameters() if q.grad is not None]
        if use_scale:
            torch._foreach_mul_([q.grad for q in params], 1.0 / scale)
        gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if torch.isfinite(gnorm):
            opt_m.step(); opt_a.step(); step += 1; losses.append(loss.item())
            if use_scale and step % 1000 == 0:
                scale = min(scale * 2, 2.0 ** 24)
        else:                                  # fp16 overflow: skip the batch, halve the loss scale
            scale /= 2
        opt_m.zero_grad(set_to_none=True); opt_a.zero_grad(set_to_none=True)
        now = time.time()
        if now - t_log > 60 or step == total:
            tps = (step - s_log) * tok_per_step / (now - t_log)   # since the last line: the compile does not count
            print(f"  step {step}/{total}  loss {np.mean(losses[-50:]):.3f}  {tps:,.0f} tok/s  "
                  f"left {(total - step) * tok_per_step / max(tps, 1) / 60:.0f} min", flush=True)
            t_log = now; s_log = step
        if now - t_ckpt > CHECKPOINT_MIN * 60 and step < total:
            torch.save({"model": model.state_dict(), "muon": opt_m.state_dict(), "adamw": opt_a.state_dict(),
                        "step": step, "scale": scale}, str(ckpt) + ".tmp")
            os.replace(str(ckpt) + ".tmp", ckpt)
            t_ckpt = now
    save_file({k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items()}, str(run / "model.safetensors"))
    (run / "config.json").write_text(json.dumps(Config().to_dict(), indent=1))
    ev = {"tokens": total * tok_per_step, "minutes": round((time.time() - t0) / 60, 1)}
    if valid:
        ev["bpb"] = evaluate(model, load_valid(valid, EVAL_DOCS))
    if v2_valid:
        ev["v2_bpb"] = evaluate(model, load_valid(v2_valid, EVAL_DOCS))
    set_qat(False)
    (run / "eval.json").write_text(json.dumps(ev))
    ckpt.unlink(missing_ok=True)
    print(f"{run.name}: done,", ev, flush=True)
    del model, opt_m, opt_a, fwd                # free the GPU for the next step (the compiled graphs hold the model)
    torch._dynamo.reset()
    import gc; gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


# %% [markdown]
# ## 2. Base model
#
# 514M tokens of stories (one pass over the data), batch 32 x 512, peak learning rate 5e-3 (Muon 2.5e-3), warmup 300
# steps. The published base reached **0.4201 bits per byte** on held-out stories.

# %%
BASE = WORK / "run-base"
train(BASE, STORIES, BASE_TOKENS, lr=5e-3, muon_lr=2.5e-3, warmup=300, seed=0, valid=STORIES)

# %% [markdown]
# ## 3. Instruction data
#
# [TinyStoriesInstruct](https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct) holds stories with the
# conditions they were written to. Each record becomes one pair
#
# ```
# <|endoftext|> USER WORDS dragon cookie school FEATURES DIALOGUE ASSISTANT Once upon a time ... <|endoftext|>
# ```
#
# where the capitals are service tokens (the reserved ids). Two tasks, as in the dataset: write a story to order
# (words, features, plot, a sentence to include; the fields the record has) and summarize a story. The features
# Foreshadowing and Conflict are left out of the orders (ADR-032): the model did not follow them. Pairs whose story is in
# the official held-out file of TinyStories V2 are dropped, so that file stays a clean check of the language.

# %%
SERVICE = ["USER", "ASSISTANT", "SUMMARIZE", "WORDS", "FEATURES", "PLOT", "SENTENCE",
           "DIALOGUE", "BAD_ENDING", "MORAL", "TWIST", "FORESHADOWING", "CONFLICT"]
T = {name: 4097 + i for i, name in enumerate(SERVICE)}
FEATURE_TOK = {"Dialogue": "DIALOGUE", "BadEnding": "BAD_ENDING", "MoralValue": "MORAL", "Twist": "TWIST",
               "Foreshadowing": "FORESHADOWING", "Conflict": "CONFLICT"}
DROPPED_FEATURES = {"Foreshadowing", "Conflict"}
FIELD_RE = re.compile(r"^(Features|Words|Summary|Random sentence|Story):[ \t]*", re.M)


def parse_record(doc):
    """A TinyStoriesInstruct record -> a pair. A summary after the story means "summarize", otherwise "write"."""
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
    return {"task": "write", "story": story, "answer": story, "words": fields.get("Words"),
            "features": [x for x in feats if x not in DROPPED_FEATURES],
            "plot": fields.get("Summary"), "sentence": fields.get("Random sentence")}


def encode_pairs(pairs, tok):
    """-> (ids, answer start) per pair; ids = [EOT, USER, order..., ASSISTANT, answer...]."""
    texts = []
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
            if p["features"]: q += [T["FEATURES"]] + [T[FEATURE_TOK[x]] for x in p["features"]]
            if p["plot"]: q += [T["PLOT"]] + b
            if p["sentence"]: q += [T["SENTENCE"]] + c
        else:
            q += [T["SUMMARIZE"]] + a
        q.append(T["ASSISTANT"])
        out.append((q + ans, len(q)))
    return out


def prepare_pairs(out, base):
    out, base = Path(out), Path(base)
    if (out / "meta.json").exists():
        return json.loads((out / "meta.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tok = Tokenizer.from_file(str(base / "tokenizer.json"))
    shutil.copy(base / "tokenizer.json", out / "tokenizer.json")
    v2_valid = {story_key(d) for d in docs_from("roneneldan/TinyStories", "TinyStoriesV2-GPT4-valid.txt", 0)}
    docs, n_rec, n_leak, batch = [], 0, 0, []

    def flush():
        for ids, _ in encode_pairs(batch, tok):
            if len(ids) <= WIN:
                docs.append(np.asarray(ids, np.uint16))
        batch.clear()
    for d in docs_from("roneneldan/TinyStoriesInstruct", "TinyStories-Instruct-train.txt", PAIR_LIMIT):
        n_rec += 1
        p = parse_record(d)
        if p is None:
            continue
        if story_key(p["story"]) in v2_valid:
            n_leak += 1; continue
        batch.append(p)
        if len(batch) == 20_000:
            flush()
            print(f"  {n_rec:,} records, {time.time() - t0:.0f} s", flush=True)
    flush()
    n_win, n_tok = write_windows(out, docs)
    n_pairs = len(docs); del docs
    seen = np.fromfile(base / "story_keys.bin", np.uint64)          # stories of the base data
    vp = [p for p in map(parse_record, docs_from("roneneldan/TinyStoriesInstruct", "TinyStories-Instruct-valid.txt", 0)) if p]
    with open(out / "valid.jsonl", "w") as f:
        for p, (ids, qa) in zip(vp, encode_pairs(vp, tok)):
            if len(ids) <= WIN:
                k = np.uint64(story_key(p["story"]))
                clean = not (np.searchsorted(seen, k) < len(seen) and seen[np.searchsorted(seen, k)] == k)
                f.write(json.dumps({"task": p["task"], "ids": ids, "answer_start": qa, "clean": bool(clean),
                                    "answer_bytes": len(p["answer"].encode()) + 1}) + "\n")
    meta = {"records": n_rec, "dropped_in_v2_valid": n_leak, "pairs": n_pairs, "windows": n_win, "tokens": n_tok,
            "service_tokens": T, "dropped_features": sorted(DROPPED_FEATURES), "minutes": round((time.time() - t0) / 60, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


PAIRS = WORK / "data-pairs"
print(json.dumps({k: v for k, v in in_child(prepare_pairs, PAIRS, STORIES).items() if k != "service_tokens"}, indent=1))

# %% [markdown]
# ## 4. Instruction tuning
#
# From the base model, 120M tokens, peak learning rate 1e-3 (Muon 5e-4), the loss on the answers only. The service
# tokens start from the mean embedding of their names ("Words", "moral", ...). Three windows of every batch of 32 are
# stories of the base data with the full loss (replay), so the model keeps its language. The published model reached
# **0.3829 bits per byte** on the answers of held-out orders.

# %%
SFT = WORK / "run-instruct"
train(SFT, PAIRS, SFT_TOKENS, lr=1e-3, muon_lr=5e-4, warmup=100, seed=0, init=BASE / "model.safetensors",
      answer_only=True, replay=STORIES, replay_windows=3, init_service=True, valid=PAIRS, v2_valid=STORIES)

# %% [markdown]
# ## 5. Quantization-aware training (for the board)
#
# The board stores the matrices in 4 bits (W4R: one scale per row) and the router in 8 bits. Here the instruction model
# trains 30M tokens more with exactly that rounding in the forward pass, at a tenth of the learning rate, so it learns to
# work with the weights it will have on the chip. The studio file comes from step 4; this step only makes the board file.

# %%
QATRUN = WORK / "run-qat"
if QAT:
    train(QATRUN, PAIRS, QAT_TOKENS, lr=1e-4, muon_lr=5e-5, warmup=10, seed=100, init=SFT / "model.safetensors",
          answer_only=True, replay=STORIES, replay_windows=3, qat=True, valid=PAIRS)

# %% [markdown]
# ## 6. Files for the studio and the board
#
# The C engine of the board is built here from the repository. It packs the weights:
#
# | File | From | Weights | Where it runs |
# |---|---|---|---|
# | `micro-qwen4-umolt-8bit.mq4w` | step 4 | 8-bit rows | the TensorLupa studio |
# | `micro-qwen4-umolt-4bit.mq4w` | step 5 | 4-bit rows (W4R) | the ESP32-S3 board, its "model" flash partition |
# | `instruct/`, `instruct-qat/`, `base/` | steps 2, 4, 5 | float32, `model.safetensors` + `config.json` | PyTorch, the MLX code of the repository |
#
# Then the engine runs the board file as the firmware does and writes a story for each of four orders.

# %%
REPO = LOCAL / "micro-qwen4-umolt"
if not REPO.exists():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/olanokhin/micro-qwen4-umolt", str(REPO)], check=True)
HOST = REPO / "build" / "host_check"
HOST.parent.mkdir(exist_ok=True)
subprocess.run(["cc", "-O2", "-o", str(HOST)] + [str(REPO / "esp" / f) for f in
               ("host_check.c", "mq4.c", "mq4_build.c", "mq4_image.c")] + ["-lm", "-lpthread"], check=True)

OUT = WORK / "export"
OUT.mkdir(exist_ok=True)


def image(run, name, studio):
    """run -> the f32 export (with reference logits) -> the engine's image (8-bit studio or 4-bit board)."""
    model = Model(Config())
    model.load_state_dict(load_file(str(run / "model.safetensors")))
    ref = json.loads(open(STORIES / "valid.jsonl").readline())["ids"][:48]
    f32 = LOCAL / f"{run.name}.f32"
    export_f32(model, f32, ref, board=not studio)
    print(subprocess.run([str(HOST), str(f32), "w8" if studio else "w4r"], capture_output=True, text=True).stdout[-400:])
    cmd = [sys.executable, str(REPO / "scripts" / "pack_mq4w.py"), str(f32), str(OUT / name), "--bin", str(HOST),
           "--data", str(PAIRS), "--orders", str(PAIRS)] + (["--studio"] if studio else [])
    print(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    return OUT / name


for run, sub in ((BASE, "base"), (SFT, "instruct"), (QATRUN, "instruct-qat")):
    if (run / "model.safetensors").exists():
        (OUT / sub).mkdir(exist_ok=True)
        for f in ("model.safetensors", "config.json", "eval.json"):
            shutil.copy(run / f, OUT / sub / f)
shutil.copy(STORIES / "tokenizer.json", OUT / "tokenizer.json")
studio_file = image(SFT, "micro-qwen4-umolt-8bit.mq4w", studio=True)
board_file = image(QATRUN, "micro-qwen4-umolt-4bit.mq4w", studio=False) if QAT else None

# %%
print(subprocess.run([str(HOST), str(board_file or studio_file), "img", "150"], capture_output=True, text=True).stdout)

# %% [markdown]
# ## Take the model with you
#
# Everything is in `micro-qwen4-umolt/export` on your Google Drive. The cell below also packs it into one zip and
# downloads it. The repository README shows how to flash the 4-bit file to a board.

# %%
ZIP = Path(shutil.make_archive(str(LOCAL / "micro-qwen4-umolt-export"), "zip", OUT))
print(f"{ZIP}: {ZIP.stat().st_size / 1e6:.1f} MB")
try:
    from google.colab import files
    files.download(str(ZIP))
except Exception:                             # not in a notebook (the script run)
    print("the files are in", OUT.resolve())
