# ADR-037. Quantization-aware training of the instruction model for the board (W4R)

- **Status:** accepted
- **Date:** 2026-12-06
- **Decided by:** the author ("Yes, launch it", translated from Russian), on Claude's plan
- **Links:** builds on ADR-024, ADR-026, ADR-036
- **Branches:** no QAT (control: W4R of replay 3, seed 0, as trained); **QAT W4R, 30M tokens (chosen)**
- **Plan section:** `docs/plan.md`, starting rules 4

## Context

The board runs 4-bit W4R weights (one scale per row, int8 activations, int8 KV cache, Q16 GDN state). Without QAT the
long base lost 6.6% bpb to W4R (`docs/plan.md`, "The first trained model on the board"). The plan keeps QAT for the final
model only. The instruction stage closes with replay 3 of 32 (ADR-036, candidate); the board gets that model, so it is
the one quantized. The studio branch stays 8-bit without QAT (starting rule 4).

Measured before QAT, board math on the C engine (`scripts/bpb_host.py`, 2,000 V2 held-out stories,
`runs/sft-umolt32-rp3-120M-s0`): f32 0.4360, W4R 0.4670, **+7.1%**.

## Hypothesis

Training with the weights rounded as the board rounds them closes most of the W4R gap, as in micro-qwen3
(`../micro-qwen3/scripts/qat_w4r.sh`), at a small cost in the f32 model, which the board never runs.

## Options

| Option | What changes |
|---|---|
| no QAT (control) | replay 3, seed 0, exported to W4R as trained |
| QAT W4R (chosen) | 30M more tokens from it with the forward on fake-quantized weights |

## How we test

- `scripts/train.py --qat w4r`: in the loss, every matrix the C engine packs to W4R (rows a multiple of 32: embedding,
  mixers, experts, shared experts, memory projections) is replaced by its W4R value, the MoE router by its int8 value;
  the gradient passes the rounding (straight-through), the master weights stay fp32. The MLX rounding matches a numpy
  copy of `mq4_quant_w4r` and the router code of `esp/host_check.c` exactly on all 61 quantized tensors of the model
  (round half to even, as `lrintf`). Activations, the KV cache and the GDN state are not simulated.
- Run: `runs/sft-umolt32-rp3-qat-30M`, from `runs/sft-umolt32-rp3-120M-s0` (its config and weights, no
  `--init-service`), the same data and replay (instruction pairs with the answer loss, 3 of 32 windows of the base
  text), data seed 100 (not the 0 of the instruction run, so the batches are new), 30M tokens, AdamW 1e-4 and Muon
  5e-5 (a tenth of the instruction stage), warmup 10, decay 40% "1 − sqrt". Script `scripts/qat.sh`.
- Measure: board math f32 and W4R on the same 2,000 V2 stories before and after; MLX V2 and answer bpb of the f32
  weights. A deployment step, not a comparison of variants: one run, no seeds grid (the author's rule of keeping the
  main course).

## Results

Board math on the C engine (`scripts/bpb_host.py`, 2,000 V2 held-out stories: W4R weights, int8 activations, int8 KV,
Q16 state) and the answer bpb in MLX with the weights rounded as W4R (activations in float; 4,000 clean pairs each):

| bpb | replay 3, f32 | replay 3, W4R | after QAT, f32 | after QAT, W4R |
|---|---|---|---|---|
| V2, board math | 0.4360 | 0.4670 (+7.1%) | 0.4476 | **0.4467 (+2.5%)** |
| answers, write | 0.3829 | 0.4115 (+7.5%) | 0.3940 | **0.3922 (+2.4%)** |
| answers, summarize | 0.3695 | 0.4054 (+9.7%) | 0.3812 | **0.3808 (+3.1%)** |

(percentages against replay 3 in f32, the model before any quantization)

- QAT closes about two thirds of the 4-bit loss: on the board the model loses 2.4 to 3.1% instead of 7.1 to 9.7%.
- After QAT the W4R model is as good as its own f32 weights (0.4467 against 0.4476): the rest of the gap is what the
  30M tokens moved the f32 model, not rounding.
- The MLX evals during the run read the f32 weights (answers 0.3941, 0.3951, 0.3949 at 10M, 20M, 30M): flat, so a
  longer run would not move the f32 side; the W4R side was measured only at the end.
- Training took 12.2 minutes (30M tokens).

### Orders, 3 seeds (added 2026-12-12)

The order metrics of the studio evals (`scripts/instruct_eval.py`, 2,000 V2 held-out orders with words, sampled answers
of up to 320 tokens) on the QAT model with the weights rounded as W4R (`--w4r`, the same `fake_quant` as training;
activations in float), against replay 3 in f32, seeds 0, 1, 2. Mean ± half the range over the seeds:

| % | replay 3, f32 | after QAT, W4R |
|---|---|---|
| without the word hint: words found | 78.86 ± 0.44 | 78.35 ± 0.61 |
| without the word hint: all words | 46.32 ± 1.36 | 45.63 ± 1.09 |
| without the word hint: ended by itself | 99.92 ± 0.07 | 99.83 ± 0.07 |
| with the word hint: words found | 99.78 ± 0.08 | 99.88 ± 0.05 |
| with the word hint: all words | 99.46 ± 0.15 | 99.67 ± 0.17 |
| with the word hint: ended by itself | 99.87 ± 0.10 | 99.63 ± 0.15 |
| dialogue, when asked | 92.86 ± 0.02 | 93.84 ± 0.30 |
| bad ending, when asked | 60.55 ± 4.23 | 60.19 ± 3.12 |
| moral, when asked | 60.47 ± 3.75 | 59.57 ± 6.45 |
| twist, when asked | 95.11 ± 2.69 | 98.23 ± 0.69 |

The feature rows are without the word hint. With it: dialogue 92.50 ± 0.52 and 93.28 ± 0.64, bad ending 67.64 ± 3.81
and 64.23 ± 2.13, moral 64.85 ± 1.67 and 59.54 ± 3.25, twist 95.51 ± 1.61 and 97.31 ± 1.35.

- The 4-bit board model keeps the words and the endings of the studio model: every difference is within the spread
  of the seeds or about as large.
- Features: the twist comes a little more often after QAT (98.2 against 95.1 without the hint). The moral with the
  word hint comes less often (59.5 against 64.9), a drop larger than the spread of the seeds; without the hint the
  moral is the same (59.6 against 60.5). Bad ending and dialogue stay within the spread.
- The answer bpb in the same files repeats the table above (0.3922 and 0.3808 after QAT, W4R).

### The board (added 2026-12-12)

The QAT model in W4R on the ESP32-S3 microcontroller, the firmwares of ADR-026 (`experiments/board-bench/generate`:
one core, no Wi-Fi; `generate-wifi`: Wi-Fi in station mode, mDNS and the HTTP server on core 0, the model on core 1).
The image `build/mq4/rp3-qat-orders.mq4w` is `scripts/pack_mq4w.py --orders`: its four prompts are studio orders
(dragon cookie school; dog ball with dialogue; rain sad with a bad ending; share toy with a moral) instead of the
story starts. Logs: `experiments/board-bench/generate-qat.log`, `generate-wifi-qat.log`.

| | U-MoLT 3+2 base, W4R without QAT (ADR-026) | instruction model after QAT, W4R |
|---|---|---|
| tok/s, 256 greedy tokens, no Wi-Fi | 35.7 | 35.6 |
| tok/s, the greedy answers to the four orders | | 35.5 to 35.7 |
| tok/s, sampled (temperature 0.8) | 34.3 | 33.6 |
| tok/s, Wi-Fi joined and idle | 35.1 | 34.8 |
| tok/s, the Mac reads the token stream in 50 ms batches | 33.7 | 33.6 |
| free SRAM after everything, with Wi-Fi | 44 KB | 41 KB |

- The same architecture runs at the same speed: QAT changes only the weights.
- Against the C engine on the Mac (`build/host_check image img 200`): the reference argmax agrees with MLX 39/48 on
  both, the first 24 greedy ids of the speed run are equal. The greedy answers agree for the first 82 to 359
  characters (one answer whole) and then part at a near tie. Builds of the Mac engine part among themselves the same
  way (with `-ffp-contract` off, on or fast the first differing character of the first order moves from 206 to 359):
  float rounding at the int8 edges, not a fault of the board.
- All four board answers keep their order: the words, the dialogue in "dog ball", a sad ending in "rain sad", the
  moral in "share toy". Greedy "rain sad" ends repeating one sentence; the studio and the board demo sample.

## Decision

Accepted: the board gets `runs/sft-umolt32-rp3-qat-30M` in W4R. The studio keeps the model without QAT in 8 bits
(starting rule 4).

## Consequences

- Board image: export and pack `runs/sft-umolt32-rp3-qat-30M` (`scripts/export_mq4.py`, `scripts/pack_mq4w.py`) when
  the board release is built.
- Not simulated in training: int8 activations, the int8 KV cache and the Q16 GDN state; the board-math V2 says their
  share is small (W4R board math 0.4467 against 0.4476 for f32).
- The order metrics and the board speed were measured on the QAT model in W4R (above).

## Data

- Scripts: `scripts/train.py` (`--qat w4r`), `micro_qwen4/quant.py` (`fake_quant`), `scripts/qat.sh`, `scripts/export_mq4.py`,
  `scripts/bpb_host.py`, `scripts/instruct_eval.py` (`--w4r`), `scripts/qat_eval.sh`
- Runs: `runs/sft-umolt32-rp3-qat-30M`; exports `build/mq4/rp3-s0.f32`, `build/mq4/rp3-qat.f32`
- Order evals: `runs/sft-umolt32-rp3-qat-30M/instruct_eval_w4r_n2000_s{0,1,2}.json`;
  `runs/sft-umolt32-rp3-120M-s0/instruct_eval_n2000.json` (seed 0) and `instruct_eval_n2000_s{1,2}.json`
- Board: image `build/mq4/rp3-qat-orders.mq4w` (`scripts/pack_mq4w.py --orders`); logs
  `experiments/board-bench/generate-qat.log`, `experiments/board-bench/generate-wifi-qat.log`;
  `experiments/board-bench/generate/read_console.py`
