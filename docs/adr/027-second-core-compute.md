# ADR-027. Second core: SRAM compute in parallel with the weight stream

- **Status:** proposed (measured when porting to the board)
- **Date:** 2026-12-01
- **Decided by:** the author (raised the question while reviewing ADR-006)
- **Links:** builds on ADR-006, ADR-011, ADR-024
- **Branches:** one core (control); **parts of the token in SRAM on core 0 in parallel with the weight stream on core 1 (chosen, waiting for a measurement)**
- **Plan section:** `docs/plan.md`, V0, P5

## Context

ADR-006 kept the model on one core: splitting the weight rows between the cores gives only +12%, the PSRAM bus is
saturated. But a measurement of the same day also showed something else: core 0 working in SRAM and core 1 reading
PSRAM do not disturb each other (PSRAM stream 79.7 MB/s with and without the neighbor). This option (P5) was never
built. Meanwhile core 0 is almost idle: it runs Wi-Fi and the server, which send tokens in batches every 50 ms
(ADR-005).

Token profile on the board (U-MoLT 4+1, `experiments/board-bench/generate-loops2.log`, µs per token):

| Part | µs | Where the data is | Bound by |
|---|---|---|---|
| matrices (projections, experts) | 16,226 | PSRAM | bus |
| output layer | 5,605 | PSRAM | bus |
| GDN (Q16 state update) | 1,395 | SRAM | compute |
| attention (with the decoder) | 1,884 | SRAM | compute |
| loop memory | 247 | SRAM | compute |
| other (norms, input quantization, sampling) | 2,464 | SRAM | compute |

About 77% of the token is bound by the bus and out of reach of the second core. About 21% (~6 ms) is compute in SRAM.

## Hypothesis

The parts that work only with SRAM and do not wait for the result of the current matrix can be computed on core 0
while core 1 reads the weights. Ceiling: ~6 ms of ~28, that is up to +25% speed, in practice less because of
dependencies inside a layer.

## Options

| Option | What runs on core 0 | Dependency |
|---|---|---|
| A1 one core (control) | nothing | |
| A2 GDN heads split in half | half of the heads of the state update | both halves wait for the q, k, v projections |
| A3 loop memory write after the pass | memory projections and the write to the KV cache, while core 1 reads the output layer | not needed by this token's output layer |
| A4 shared expert in SRAM | the layer's shared expert, while core 1 reads the selected experts from PSRAM | both wait only for the MLP input |
| A5 token sampling | top-k, temperature, min-p | waits for the logits, little parallelism |

## How we tested

Not yet. The plan:

1. Profile of the final base on the board (ADR-026 decides which one): µs per part and how many of them wait for the
   matrices.
2. A3 and A4 first: they do not depend on the parallel matrix. Then A2.
3. Measurement with Wi-Fi and the stream in 50 ms batches: Wi-Fi interrupts on core 0 must not eat the gain.
4. Cross-check: the first greedy tokens of the board match the Mac (as in all engine measurements).

## Results

Not measured.

## Decision

Waiting for a measurement. It is done together with the port of the final base to the board (ADR-024) and needs no
retraining.

## Data and commits

- Basis: `experiments/board-bench/membench.log` (two cores), `experiments/board-bench/generate-loops2.log` (profile)
- Commits: to come
