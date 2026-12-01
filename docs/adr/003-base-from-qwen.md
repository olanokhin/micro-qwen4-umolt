# ADR-003. Base: what we take from Qwen3.8-Flash-Next and Qwen4

- **Status:** accepted
- **Date:** 2026-11-28
- **Decided by:** the author, on Claude's proposal
- **Links:** builds on ADR-002
- **Branches:** micro-qwen3 architecture (control); Qwen3.5; **Qwen3.8-Flash-Next from the Qwen4 code in transformers (chosen)**
- **Plan section:** `docs/plan.md`, table A (and B for our own additions)

## Context

micro-qwen3 followed Qwen3: full attention only. Its lesson: context 512 with ordinary attention does not fit into
the board's internal memory in any form, while a Gated DeltaNet hybrid keeps 5×192 in 174 KB. On 27 November the
author chose Qwen3.8-Flash-Next as the base ("like in Flash Next, that is, sort of 4", translated from Russian), not
Qwen3.5, and window 512.

On 28 November Claude downloaded the real Qwen4 code from transformers (`src/transformers/models/qwen4_exp`, commits
up to 26 November) and went through it together with the config and the technical report of Qwen3.8-Flash-Next. The
code has no training, only the architecture; transformers skips the MTP heads on loading.

## Hypothesis

The Qwen components that pay off at billions of parameters will pay off at 3M too, if the sizes are shrunk to the
board: what matters is the bytes of weights per token and SRAM (ADR-002), not the arithmetic.

## Options

| Option | What changes |
|---|---|
| micro-qwen3 architecture (control) | full attention only; the KV cache of window 512 does not fit into SRAM |
| Qwen3.5 | mentioned by the author, rejected by the author in favour of 3.8 |
| Qwen3.8-Flash-Next / Qwen4 | a hybrid of GDN and full attention from the transformers code, our own sizes |

## How we tested

No grid: a review of `modular_qwen4_exp.py` (1180 lines) and the report, a calculation of layouts for the board
(`experiments/board-size/sizes4.py`), coverage of the window and the vocabulary
(`experiments/data-fit/fit_window_vocab.py`). Each component got a status: take, simplify, test, do not take. "Test"
means a grid decides.

## Results

Table A as of 28 November (`84c1791`):

| Status | Components | Why |
|---|---|---|
| take | the GDN cell one to one; zero-centred RMSNorm; the n-gram layer scheme | the cell and the norm have a reference in mlx-lm and transformers; the n-gram table size was not fixed before measuring the corpus |
| simplify | full attention 4 × 64, one KV head, RoPE on 16 dimensions; dense SwiGLU in the base, MoE as its own branch; shared input and output embeddings | 24 × 256 and 512 experts do not fit; on the embeddings the plan says: "the output layer is read whole on every token" |
| test | the pattern 3 GDN : 1 attention and the "one full layer" option; GDN heads; the GDN state format; the Muon optimizer | Qwen has heads of 128 and an fp32 state; fp32 does not fit into our SRAM |
| option | gated residual stream | off in the base, after the main grids |
| do not take | QSA; the MTP head; vision and mRoPE | QSA selects 512 blocks of 4 tokens (a budget of 2048), our window of 512 would be selected whole; instead of MTP, our own idea of a draft from the same weights in int2 (B9) |

The author corrected Claude's draft: try width 128 with more layers; implement MoE ("I still want to implement it"),
although the draft of 27 November (`18b8035`) said "do not take MoE"; do not fix the n-gram size until we understand
how Qwen uses them; the MoLT loops and the int2 draft moved into our own additions (table B).

## Decision

The base: Qwen3.8-Flash-Next in the Qwen4 code, shrunk to the board. The model is ported from `modular_qwen4_exp.py`
straight to MLX (ADR-004). The main reason: the GDN hybrid solves the board's memory, and ready code gives the exact
cell without guessing.

## Consequences

The "test" rows became grids, and some statuses changed later:

- attention pattern: one full layer (ADR-010), without RoPE (ADR-014);
- GDN heads: one key head for three value heads (ADR-021), size 32×32 (ADR-022);
- GDN state on the board: Q16 on PIE (ADR-011);
- MLP: MoE, shared expert 192 + 24 of 192, 2 active (ADR-016);
- optimizer: Muon (ADR-018);
- n-gram layer: first a simplified one was taken (ADR-020), then dropped (ADR-023, row 8 "do not take", `8f822fb`).

## Data and commits

- Sources (local, not in git): `../micro-qwen3/experiments/board-size/qwen38/` (config, `tech_report.pdf`,
  `transformers-qwen4_exp/modular_qwen4_exp.py`)
- Scripts: `experiments/board-size/sizes4.py`, `experiments/data-fit/fit_window_vocab.py`
- Commits: `18b8035` architecture draft (without MoE); `84c1791` tables A and B, checked against the transformers
  code; `44616dc` the model on MLX from the Qwen4 code; `8f822fb` row 8: the n-gram layer is not taken
