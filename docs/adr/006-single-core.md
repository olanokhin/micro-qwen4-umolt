# ADR-006. The model on one core of the board

- **Status:** accepted
- **Date:** 2026-11-28
- **Decided by:** the author (the micro-qwen3 decision of 9 November); revisited on 28 November at the author's question and kept by measurement
- **Links:** builds on ADR-005
- **Branches:** **one core for the model, the network on the other (chosen)**; weight rows split in half over two cores; split by memory type over two cores (P5)
- **Plan section:** `docs/plan.md`, V0 (memory measurement, two cores; P5)

## Context

The ESP32-S3 has two cores. In micro-qwen3 the second core on the multiplications gave only +6% (80.7 against
76.0 tok/s), and on 9 November the author decided: "splitting the computation over two cores here will cause
interrupts anyway, so we need to put the model on one core, and the network and any extra load we want on top on the
other" (translated from Russian). On 25 November the author repeated the argument: the cores take turns asking for
memory access, and Wi-Fi interrupts the computation on the second core; for a product where the board serves Wi-Fi
and the order page, "this is the best solution".

On 28 November the author raised the question again: if the story is sent at the end, core 0 is almost idle, and
micro-qwen4 has more layers than micro-qwen3, so there is more computation and it makes sense to load the second core.

## Hypothesis

If reading the weights is bound by the PSRAM bus, splitting the weight rows between the cores will give almost
nothing. A gain is possible only where the cores work with different memory.

## Options

| Option | What changes |
|---|---|
| One core (as in micro-qwen3) | the model on core 1; Wi-Fi, server and console on core 0 |
| Weight rows in half | both cores read their own rows from PSRAM |
| Split by memory (P5) | core 0 computes in SRAM (GDN, attention, shared expert), core 1 reads the weights from PSRAM |

## How we tested

`experiments/board-bench/membench`, the board's W4R kernel with input 576, 64 KB data cache, no Wi-Fi, both cores
start together, each reads its own rows. Log `experiments/board-bench/membench.log`.

## Results

| What the cores do | Core 0 | Core 1 | Together |
|---|---|---|---|
| PSRAM, one core | | 79.7 MB/s | 79.7 |
| PSRAM in half | 44.8 | 44.8 | 89.5 (+12%, the bus is saturated) |
| SRAM, one core | | 237.8 | 237.8 |
| SRAM in half | 166.8 | 167.2 | 311.1 (+31%) |
| core 0 in SRAM, core 1 from PSRAM | 166.5 | 79.7 | the PSRAM stream did not slow down |
| core 0 from PSRAM, core 1 from flash | 23.8 | 23.8 | both drop from 80 to 24 |

Later (29 November, P4, the final engine) the measurement of layouts on one core showed that the weights and the
output layer take 70–80% of the token time and are bound by PSRAM (~93 MB/s on the weights). So exactly this part
would get no more than +12% from the second core.

## Decision

The model runs on one core (core 1), Wi-Fi, server and console on core 0. We will not split the weight rows between
the cores: +12% with a saturated bus, and the stream to the page in batches of 50 ms (ADR-005) keeps Wi-Fi active for
the whole generation. The author's argument holds: the cores share the memory bus, and Wi-Fi interrupts the
computation.

## Consequences

- All micro-qwen4 measurements on the board run on one core without Wi-Fi (`layouts`, `generate`: the task is pinned
  to core 1).
- The split by memory type (P5) stayed in the plan, in the "Left on the board" list: the only option where the
  measurement showed a gain without losses for PSRAM. It was not built into the engine and not measured there.
- Do not read cold experts and tables from flash at the same time as the weight stream from PSRAM: both drop to
  23.8 MB/s.
- From here on we look for speed in bytes per token (layout, GDN heads, vocabulary), not in the second core.

## Data and commits

- Firmware: `experiments/board-bench/membench`, `experiments/board-bench/layouts`, `experiments/board-bench/generate`
- Logs: `experiments/board-bench/membench.log`, `experiments/board-bench/layouts*.log`
- Commits: `26c4c0b` two-core measurement and the conclusions in the plan (the second core only for work in SRAM);
  `efcd3cf` the stream to the page stays; `55e8415` layouts on one core: the weights are already at the PSRAM limit;
  `57ecd43` final engine: the weights and the output layer 70–80% of the time; `388bf45` the generate firmware on
  core 1
