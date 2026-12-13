# ADR-027. Second core: SRAM compute in parallel with the weight stream

- **Status:** accepted (2026-12-13: +14.7% without Wi-Fi, +12.1% streaming over Wi-Fi, the same tokens)
- **Date:** 2026-12-01
- **Decided by:** the author (raised the question while reviewing ADR-006)
- **Links:** builds on ADR-006, ADR-011, ADR-024
- **Branches:** one core (control); parts of the token in SRAM on core 0 next to the weight stream (dropped: inside a layer there is almost nothing to overlap); **the matrices, the output layer, the GDN and the attention heads split in halves over both cores (chosen)**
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

Reopened on 2026-12-13 by the author, after the QAT board model (ADR-037) was final: measure before closing the
model. The ADR-026 profile above is the old base; the final model has the same shape (`generate-qat.log`: matrices
16,210 µs, output 5,602, GDN 1,384, attention 1,902, other 2,484, loop memory 243 per token, 35.6 tok/s).

Reading the final engine changed the options. Inside a layer every part waits for the previous one, so "SRAM work
next to the weight stream" (A3, A4) has almost nothing to overlap: loop memory is 243 µs, and only one layer keeps
its shared expert in SRAM. What can run on two cores is a split of the same work in halves:

| Option | Core 0 takes | Expected |
|---|---|---|
| P0 one core (control) | nothing | 35.6 tok/s |
| P1 layer matrices | the second half of the rows of every matrix of a layer (projections, experts) | PSRAM bus: +12% bandwidth on 16.2 ms (membench) |
| P2 + output layer | the second half of its rows | the same on 5.6 ms |
| P3 + GDN heads | half of the value heads of the state update | compute in SRAM: up to half of 1.4 ms |
| P4 + attention heads | half of the query heads | up to half of 1.9 ms |

Ceiling about 4 ms of 28, that is about +15% speed, minus the cost of handing work over (dozens of hand-overs per
token). One firmware runs all options in one boot (a mask of what is split), P0 first and last. The rows and heads
are computed exactly as on one core, so the output must be identical token for token: the first 24 greedy ids of
every option are compared with P0, and the reference check against MLX stays 39/48. Core 0 waits for work by
spinning, and sleeps when there is none for a while. Then the best option on the Wi-Fi bench (`generate-wifi`):
there core 0 also runs Wi-Fi and the server, and their interrupts land in the middle of the split work.

Threshold: take it if the best option gives at least +10% tok/s without Wi-Fi, keeps at least +8% while streaming
over Wi-Fi, and the tokens are identical. Otherwise reject and keep one core.

## Results

Board ESP32-S3 N16R8, the QAT board model (ADR-037), prompt 0 and 256 greedy tokens, one boot for all options
(`experiments/board-bench/generate-2core.log`). Profile in µs per token, measured on the model's core:

| Option | tok/s | vs P0 | matrices | output | GDN | attention | other |
|---|---|---|---|---|---|---|---|
| P0 one core | 36.1 | | 16,113 | 5,577 | 1,238 | 1,806 | 2,433 |
| P1 layer matrices | 37.6 | +4.2% | 13,749 | 5,793 | 1,565 | 2,210 | 2,692 |
| P2 + output layer | 39.3 | +8.9% | 13,750 | 4,671 | 1,564 | 2,210 | 2,695 |
| P3 + GDN heads | 39.8 | +10.2% | 13,749 | 4,671 | 1,287 | 2,210 | 2,694 |
| P4 + attention heads | **41.4** | **+14.7%** | 13,749 | 4,671 | 1,286 | 1,190 | 2,696 |
| P0 again | 36.1 | | 16,113 | 5,577 | 1,238 | 1,806 | 2,433 |

- Tokens: the first 24 greedy ids of every option equal P0, the reference check against MLX stays 39/48. On the Mac
  the same split over two threads gives byte-identical output for every option (`host_check` with `MQ_PAR`).
- The matrices gain 15% and the output layer 16%, close to the +12% of membench for two readers of PSRAM.
- Side effect: with core 0 reading weights, the parts that stay on one core get slower (GDN +26%, attention +22%,
  other +11% in P1). Spinning with pauses on core 0 changed nothing (41.4 again), so it is not the waiting loop;
  the likely cause is the data cache both cores share. Splitting the heads wins it back and more.
- Sampled stories with P4: 41.2 to 41.5 tok/s greedy, 37.8 sampled (P0: 35.6 and 33.6 in ADR-037).

With Wi-Fi (`generate-wifi-2core.log`; the worker on core 0 runs below the web server's priority, so Wi-Fi, lwIP
and the server preempt it):

| Run | one core | two cores | gain |
|---|---|---|---|
| Wi-Fi joined, idle | 35.5 | 40.8 | +14.9% |
| a page reads the token stream, batches of 50 ms | 33.8 | 37.9 | +12.1% |

The same ids in all four runs. Memory: the second core costs ~9 KB of SRAM (its scratch ~3 KB, the worker's stack
6 KB); with Wi-Fi joined 32 KB stay free instead of 42. The shared experts did not fit SRAM with Wi-Fi before either
(0 layers), so nothing moved out.

## Decision

Two cores, everything split (P4): +14.7% without Wi-Fi and +12.1% while streaming, above the threshold (+10% and
+8%), with the same tokens. The engine does it through a hook (`mq4_par` and `mq4_par_mask` in `esp/mq4.h`): the
platform runs half of the rows or heads on the other core; without the hook (Mac, studio) everything stays on one
core. The board's worker spins while work keeps coming and sleeps after 2 ms without any.

Not done: a split other than half and half, and moving the router and the norms ("other", 2.4 ms) to the other
core. Both are small next to what was won.

## Data

- Basis: `experiments/board-bench/membench.log` (two cores), `experiments/board-bench/generate-loops2.log` (profile)
- Measurement: `experiments/board-bench/generate-2core.log`, `experiments/board-bench/generate-wifi-2core.log`;
  firmware `experiments/board-bench/generate` and `generate-wifi`, engine `esp/mq4.c` (`mat_rows`, `gdn_heads`,
  `attn_heads`), Mac check `esp/host_check.c` (`MQ_PAR`)
