# ADR-037. Quantization-aware training of the instruction model for the board (W4R)

- **Status:** proposed (one run, waiting for the measurement)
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

Pending.

## Decision

Pending.

## Consequences

Pending.

## Data and commits

- Scripts: `scripts/train.py` (`--qat w4r`, `fake_quant`), `scripts/qat.sh`, `scripts/export_mq4.py`, `scripts/bpb_host.py`
- Runs: `runs/sft-umolt32-rp3-qat-30M`; exports `build/mq4/rp3-s0.f32`, `build/mq4/rp3-qat.f32`
