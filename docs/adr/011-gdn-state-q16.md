# ADR-011. GDN state on the board: Q16 on PIE, fast math

- **Status:** accepted
- **Date:** 2026-11-29
- **Decided by:** the author (28 November: int16 as a compromise, no fp16) and Claude from the measurement on the board (29 November: Q16 on PIE, fast math; the author approved: "Yes, the GDN kernel", translated from Russian)
- **Links:** builds on ADR-006
- **Branches:** fp32 (as in Qwen); fp16; int32; first int16; Q16 in C; **Q16 on PIE with fast math (chosen)**; Q16 entirely in PSRAM; int8 (postponed)
- **Plan section:** `docs/plan.md`, A4, B5, V4, V0 (P4: layouts on the board, state format)

## Context

Qwen keeps the GDN state in fp32. For 5×192 with 64×64 heads that is 4 layers × 3 heads × 64×64 numbers: 192 KB in
fp32, 96 KB in int16, with ~300 KB of free SRAM. The ESP32-S3 has no hardware fp16; the FPU is scalar fp32; the PIE
vector instructions work on int8 (16 lanes) and int16 (8 lanes). The state is rewritten on every token
(S ← α·S + β·k·eᵀ), so the rounding error accumulates; this is what sets it apart from a KV cache.

On 28 November the author proposed int8 as the chip's native format. Claude objected: in heads with α close to 1,
small updates round to zero. The author decided: int16 as a compromise, no fp16. Asked about int32, Claude answered:
the same memory as fp32, PIE does not speed it up, no gain.

## Hypothesis

int16 with a scale gives fp32 accuracy at half the memory and computes faster than fp32 on PIE.

## Options

| Option | What changes |
|---|---|
| fp32 | as in Qwen, 4 bytes, scalar FPU |
| fp16, int32 | rejected by estimate: no hardware fp16; int32 takes as much memory as fp32 |
| first int16 | scale per head, conversion to float and `lrintf` on every element |
| Q16 in C | state transposed, integer update `R ← (A·R + E·k̂ + 2^13) >> 14` |
| + fast math | own `fexp`, `frecip`, `fround` instead of `expf`, division, `lrintf` |
| + Q16 on PIE | 8 int16 lanes, QACC accumulators, update and read of `S·q` in one pass |
| int8 | postponed until a quality check (V4) |

## How we tested

The `esp/mq4.c` engine, random W4R weights in PSRAM, the state and buffers in SRAM while it lasts, one core
(ADR-006), no Wi-Fi, 512 tokens in a row. Four runs of the `experiments/board-bench/layouts` firmware, each with
one improvement. Accuracy: `esp/host_check.c` (C against MLX on the Mac) and a check on the board (PIE against C,
256 tokens).

## Results

| Format | 5×192 tok/s | 12×128 tok/s | GDN 5×192, ms/token | 5×192 state | Log |
|---|---|---|---|---|---|
| first int16 | 17.6 | 12.0 | 26.0 | 179 KB SRAM | `layouts.log` |
| f32, first engine | 24.0 | 17.3 | 10.6 | 227 + 48 KB in PSRAM | `layouts.log` |
| Q16 in C | 25.5 | 19.5 | 8.4 | 179 KB | `layouts-q16.log` |
| + fast math | 30.3 | 24.3 | 6.4 | 179 KB | `layouts-fastmath.log` |
| **+ Q16 on PIE** | **33.5** | **28.2** | 3.3 | 179 KB | `layouts-pie.log` |
| f32, final engine | 27.9 | 20.6 | 9.1 | 275 KB, part in PSRAM | `layouts-pie.log` |
| Q16 entirely in PSRAM | 28.7 | 23.3 | 4.6 | 0 KB SRAM | `layouts-pie.log` |
| first int16, final engine | 19.6 | 13.5 | 24.5 | 179 KB | `layouts-pie.log` |

- Accuracy: PIE against C matches to the bit over 256 tokens (error 0, argmax 256 of 256); C against MLX is like f32,
  logit error 2.5–2.9e-3. Along the way there was a 17% mismatch: dropping the low bits in the dot product on PIE;
  after the same dropping in C it became zero.
- Instructions measured on the board (the TRM is silent): `srcmb` rounds down (3 → 1, −3 → −2); QACC lanes are
  40 bits, saturation to ±32767; round to nearest by preloading 2^13 (`ldqa`).
- The cost of math on the board: `expf` ~1050 ns, division ~320, `lrintf` ~350. On 5×192 that is ~6000 exponents
  and ~6000 roundings per token. `fexp` is a degree-6 polynomial (error 4e-6), `frecip` three Newton steps (1e-7).
- The first int16 was slower than f32: more than half of the step time went into int16 ↔ float conversions and
  `lrintf`.

## Decision

**GDN state in Q16 (int16) on PIE, fast math.** The main reason: the fastest option (33.5 against 27.9 tok/s for f32
on 5×192) with 179 KB instead of 275 KB and the accuracy of f32.

## Consequences

- Weights and the output layer now take 70–80% of the time and are bound by PSRAM (~93 MB/s): from here, speed is
  decided by bytes per token. GDN 10–19%, attention 4%. The state in SRAM gives +17–21% against PSRAM.
- 12×128 does 28.2 tok/s, not 5: it stayed the finalist (ADR-012). The kernel works for any head length that is a
  multiple of 8, so the 32×32 heads were later chosen by weight bytes, not by the GDN step (ADR-022).
- int8 (half the memory, ~+5% speed by estimate) is not tested: a run of the trained model with a quantized state is
  postponed until after the long run (plan, 1 December).

## Data and commits

- Code: `esp/mq4.c`, `esp/mq4.h`, `esp/host_check.c`, `experiments/board-bench/layouts/main/main.c`
- Logs: `experiments/board-bench/layouts.log`, `layouts-q16.log`, `layouts-fastmath.log`, `layouts-pie.log`
- Commits: `84c1791` plan: no fp16 and no int32 (V4); `83af686` C engine with f32 and the first int16, check against
  MLX, layouts firmware; `55e8415` first measurement: the GDN step is the bottleneck; `57ecd43` Q16 on PIE, bit-exact
  match with C, fast math, 33.5 and 28.2 tok/s
