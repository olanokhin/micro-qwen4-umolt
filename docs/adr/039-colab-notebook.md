# ADR-039. A Colab notebook repeats the whole recipe in PyTorch: fp16 compute with fp32 master weights on a T4

- **Status:** accepted
- **Date:** 2026-12-14
- **Decided by:** the author (a notebook like micro-qwen3's, separate steps on Google Drive, mixed precision as on the Mac); the kernels and the compile on Claude's proposal
- **Links:** builds on ADR-004, ADR-037
- **Branches:** pure fp32; pure fp16; **fp16 compute with fp32 master weights and optimizer, bf16 on Ampere and later (chosen)**
- **Plan section:** none

## Context

ADR-004 moved the training to MLX on the Mac. micro-qwen3 has a Colab notebook that repeats its recipe on a free GPU,
and the author wanted the same for micro-qwen4: anyone without a Mac trains the model from scratch and takes back the
two files the project publishes, the 8-bit one for the studio and the 4-bit one for the board. The steps must be
separate and saved to Google Drive, because a free Colab session disconnects: data and tokenizer, the base model,
instruction tuning, and the optional QAT.

The model code is MLX. The notebook needs a PyTorch port that gives the same model: the same parameter names (the
published `model.safetensors` must load into it), the same forward, the same export to the C engine.

## Hypothesis

A T4 trains the model about as fast as the Mac (about 38 thousand tok/s on MLX) if the PyTorch port keeps the MLX
recipe's numerics, fp32 weights with 16-bit matrix math, and fuses the parts that eager PyTorch runs as many small
kernels: the 24 experts, the Gated DeltaNet recurrence and the loss over 4128 tokens.

## Options

| Option | What changes |
|---|---|
| pure fp32 | weights, optimizer and math in fp32; no loss scale |
| pure fp16 | weights and optimizer in fp16 too; half the memory |
| fp16 compute, fp32 master (chosen) | autocast fp16 with a dynamic loss scale on a T4 (it has no fast bf16), bf16 without a scale on sm80+; weights, AdamW and Muon state in fp32, as MLX keeps them |

## How we tested

Correctness on the Mac (PyTorch 2.1, CPU) against MLX on the published weights; speed on a Colab T4 (PyTorch 2.14,
Triton 3.8) with `colab/bench_speed.py`: batch 32 x 512, 8 different random batches, 10 warmup steps out of the timing.
The notebook ran end to end on a T4 in its quick mode (5M base tokens, 2M instruction, 1M QAT) through the Colab CLI,
and once more with a training step interrupted after its first checkpoint. The full recipe ran once on a T4 on
2026-12-14, paid with Colab compute units, also through the Colab CLI, with the work on the machine's disk (Drive did
not mount from the CLI) and copied to the author's Mac every 10 minutes.

## Results

Correctness of the port:

| Check | Result |
|---|---|
| Logits vs MLX, published base, 2 x 200 tokens | mean difference 2e-5, the same argmax at every position, the same load-balancing term |
| Generation (loops in token order) vs MLX `Model.step`, published instruction model, 48 tokens | max 3.8e-5, argmax 48/48 |
| Export to the engine's f32 file vs `scripts/export_mq4.py` | same size, every weight float identical, header identical |
| Batched experts vs a loop over experts | 2.8e-8 |
| Chunked fused loss vs plain cross-entropy | same loss, gradient difference 3e-7 |
| QAT forward vs a copy of the weights rounded as the board stores them | 0.0 |
| 4-bit engine vs the board-rounded reference, published QAT model | argmax 45/48 (vs the float reference: 38/48) |

Speed on a T4, batch 32 x 512:

| Step | tok/s | Peak memory |
|---|---|---|
| eager, fp16 compute | 23.5k (fp32: 20.5k) | |
| + batched experts (one bmm), compiled GDN | 42.3k (fp32: 27.8k) | |
| + whole-model `torch.compile` | 51.0k (fp32: 30.0k) | |
| + Muon's Newton-Schulz in fp16 (a T4 emulates bf16 matmuls) | 54.8k | 5.5 GB |
| + chunked fused linear and loss | 55.9k | 4.5 GB |
| + flash-linear-attention's chunked gated delta rule | 60.7k | 4.8 GB |
| both last two | 61.4k | 3.9 GB |

Pure fp32 is 1.7 times slower than fp16 compute at the same steps. Pure fp16 was not run: with weights in fp16 the
small updates of the decay phase round away and AdamW's second moments underflow, and the MLX recipe never trained
that way, so its numbers would no longer hold.

Rejected: FlexAttention for the document mask (23.4 ms vs 4.0 ms for SDPA with an explicit mask on a T4, plus 6.9 ms to
build the block mask), CUDA graphs (the experts get a different number of tokens every batch, so the shapes change).
`capture_scalar_outputs` removes a graph break at the experts' padding but does not change the compile time (470 s vs
468 s) or the speed.

The full run on a T4, one seed, against the published MLX run:

| Step | Time | bpb | Published |
|---|---|---|---|
| 1. Data and tokenizer | 24 min | | |
| 2. Base, 514M tokens | 2.6 h at 55.3k tok/s, plus about 8 min for the first compile | 0.4180 | 0.4201 |
| 3. Instruction data | 29 min | | |
| 4. Instruction tuning, 120M tokens | 39 min | 0.3855 | 0.3829 |
| 5. QAT, 30M tokens | 10 min | 0.3946 | 0.3940 |
| 6. Check and zip | a few minutes | | |

The whole recipe takes about 4.5 hours. The notebook's own table had said 2.3 h for the base; the measured 55.3k tok/s
gives 2.6 h. The three numbers are within 0.7% of the published ones, from one seed each.

The first process of the full run was killed by the out-of-memory killer at base step 1319: it had prepared the data
before training and held 7.4 GB of the machine's 12.9 GB. It went on from the checkpoint in a new process, which held
2.9 GB from start to end. The night before, a first attempt with the work on the machine's disk was lost with the
machine, most likely the same way. The data steps now run in a forked child process, which returns its memory to the
system when it ends: on the same T4 with the full data, the notebook's process held 0.72 GB after both data steps
(peak 0.86 GB), and the data came out identical, token for token.

## Decision

`colab/train_micro_qwen4.ipynb`, built from `colab/train_micro_qwen4.py` by `colab/build_notebook.py`, with the model
cell holding `colab/mq4_torch.py`. Six steps; each one saves its result to `MyDrive/micro-qwen4-umolt` and is skipped
when that result exists. A training step saves the model, both optimizers, the loss scale and the step every 10
minutes and continues from there; the batches come in an order fixed by the seed, so a resumed run reads the batches
it would have read. The compiled kernels are cached on Drive as well: the first compile takes about 8 minutes on a T4,
a resumed session reads them in seconds.

The data steps rebuild the tokenizer and the windows from the Hugging Face files, as `scripts/prepare_data.py` and
`scripts/prepare_instruct.py` do. The last step clones this repository, builds the C engine, packs the 8-bit studio
file from step 4 and the 4-bit board file from step 5 with `scripts/pack_mq4w.py`, runs the board file as the firmware
does, and zips everything.

## Consequences

- The model has two implementations. `mq4_torch.py` is checked against MLX by the numbers above; a change to the
  architecture or the recipe has to go into both.
- The full run was made in one session on a paid T4. On the free tier it can take several sessions and is up to Colab,
  whose FAQ gives at most 12 hours per notebook and publishes no other limits. The README tells the user to go step by
  step with the Drive connected and to start the base model (2.7 h, the longest step) in a fresh session; a disconnect
  then costs at most 10 minutes of training and the compile. A full run on the free tier was not tried.
- A full run on a T4 gives the published bits per byte within 0.7% (0.4180, 0.3855, 0.3946 against 0.4201, 0.3829,
  0.3940), one seed.
- The data steps run in a child process, so the training no longer starts about 4.5 GB heavier, and a
  notebook that runs all cells in one kernel is no longer the case that was killed.
- The board file's engine check now uses a reference computed with the board rounding, so its agreement says how well
  the engine follows the QAT model, not how far 4 bits are from the float model.

## Data

- Scripts: `colab/mq4_torch.py`, `colab/train_micro_qwen4.py`, `colab/build_notebook.py`, `colab/bench_speed.py`
- Runs: Colab T4 sessions, quick mode, outputs not kept; the full run of 2026-12-14, its log, eval files and weights
  kept on the author's Mac, not in this repository
