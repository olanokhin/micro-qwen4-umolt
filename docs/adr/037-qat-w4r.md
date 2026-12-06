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

## Decision

Accepted: the board gets `runs/sft-umolt32-rp3-qat-30M` in W4R. The studio keeps the model without QAT in 8 bits
(starting rule 4).

## Consequences

- Board image: export and pack `runs/sft-umolt32-rp3-qat-30M` (`scripts/export_mq4.py`, `scripts/pack_mq4w.py`) when
  the board release is built.
- Not simulated in training: int8 activations, the int8 KV cache and the Q16 GDN state; the board-math V2 says their
  share is small (W4R board math 0.4467 against 0.4476 for f32).
- The feature and word metrics were not rerun on the QAT model; the board release reads a sample of its stories.

## Data and commits

- Scripts: `scripts/train.py` (`--qat w4r`, `fake_quant`), `scripts/qat.sh`, `scripts/export_mq4.py`, `scripts/bpb_host.py`
- Runs: `runs/sft-umolt32-rp3-qat-30M`; exports `build/mq4/rp3-s0.f32`, `build/mq4/rp3-qat.f32`
- Commits: 6470b01 (opened, `--qat w4r`)
