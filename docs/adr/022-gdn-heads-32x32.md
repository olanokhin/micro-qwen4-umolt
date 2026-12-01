# ADR-022. GDN heads 32×32

- **Status:** accepted
- **Date:** 2026-12-01
- **Decided by:** the author
- **Links:** builds on ADR-021, ADR-016
- **Branches:** 64×64 (control); 64×32; **32×32 (chosen)**
- **Plan section:** `docs/plan.md`, V4, V0 (SRAM block), "What is open before the long run with the n-gram layer", question 2

## Context

A GDN head (key × value) sets the state size and the weight bytes per token. This is architecture: it cannot
be fixed after training. Before December 1 there were two conflicting facts.

- Quality (November 29, old base: dense, AdamW, RoPE, 120M): 32×32 gave 0.5278 against 0.5217 ± 0.0007 for 64×64,
  worse by 0.0061. Back then we decided to keep 64×64.
- The board (November 29, SRAM block, random W4R weights, `layouts-sram.log`): for 5×192, 32×32 heads give 38.8 tok/s
  against 34.0 (+14%) and +80 KB of free SRAM (222 against 142 KB without Wi-Fi, ~110 against ~30 KB with Wi-Fi).

The long model on the board (32×32 heads) gave ~38 tok/s, the ng23-nowd model with 64×64 heads gave 32.2 tok/s
(`generate.log`, `generate-ngram.log`). Before the long run the question came up again: 64×64 or 32×32.

## Hypothesis

The quality of 64×64 comes either from the key size or from the value width. If it comes from the key, a 64×32 head
will give almost all the quality of 64×64 at weights close to 32×32, and that is a cheap middle option.

## Options

| Option | What changes |
|---|---|
| 64×64 (control) | 3 value heads of 64, key 64; Q16 state 96 KB |
| 64×32 | key 64, value 32: weights almost as in 32×32, state half of 64×64 |
| 32×32 | key 32, value 32; Q16 state 24 KB |

## How we tested

The base of the long run at 120M: 5×192, NoPE, MoE shared 192 + 24 of 192 (2 active), 1 key head for 3 value
heads (ADR-021), Muon 2.5e-3, n-gram layer {2, 3} without weight decay, seed 0. Script `scripts/heads.sh`
(64×32); 64×64 and 32×32 are taken from `ngram2.sh` and `key3.sh` on the same base. Board speed was measured on
the trained 64×64 and 32×32 models; 64×32 was not measured on the board. Selection threshold 0.002 (ADR-013).

## Results

| Head | 40M | 80M | 120M | vs 64×64 | Q16 state | tok/s on the board | Run |
|---|---|---|---|---|---|---|---|
| 64×64 | 0.5650 | 0.5127 | **0.4638** | | 96 KB | 32.2 | `runs/ngram-5x192-muon-ng23-nowd` |
| 64×32 | 0.5700 | 0.5177 | 0.4695 | +0.0057 (+1.2%) | 48 KB | ~37 (estimate) | `runs/heads-5x192-muon-ng23-h64x32` |
| 32×32 | 0.5711 | 0.5195 | 0.4716 | +0.0078 (+1.7%) | 24 KB | ~38 | `runs/key-5x192-muon-ng23-h32-key1` |

- About 3/4 of the gap comes from the value width, about 1/4 (0.0021, at the threshold) from the key size. The value
  width is also what adds bytes per token (the value, gate and output projections), so there is no cheap middle option.
- Why 64×64 is slower (~5 ms per token): ~1.7 ms of extra weight reads from PSRAM, ~2.5 ms of updating a state four
  times larger.

SRAM budget (generate firmware: 336 KB free before the model, Wi-Fi with the server ~115 KB):

| | 64×64 | 32×32 |
|---|---|---|
| required (Q16 state, KV cache of the 512 window, buffers) | ~179 KB | ~99 KB |
| remainder without Wi-Fi / with Wi-Fi | ~157 / ~42 KB | ~237 / ~122 KB |
| layer shared experts (56 KB) in SRAM without Wi-Fi / with Wi-Fi | 2 / 0 | 4 / 2 |

Conclusion of the analysis: 32×32 is faster because of the weight bytes, not because of SRAM. Its SRAM margin buys
only shared experts (+2–2.5% speed) and room for loops on GDN.

## Decision

GDN heads 32×32. Based on the SRAM budget, Claude proposed moving to 64×64 (the SRAM margin buys almost nothing). The
author decided otherwise: "1.5% in quality seems negligible compared to speed" (translated from Russian), and the
loops we are going to try will need speed. By the table, the trade is 1.7% of quality for ~18% of speed on the board
(32.2 against ~38 tok/s).

## Consequences

- The long run with the n-gram layer (`scripts/long2.sh`) and all later grids (ADR-023, ADR-025, ADR-026) use
  32×32 heads.
- The head comparison was done with the n-gram layer. There was no "32×32 without the table" base at 120M; it was
  computed later, 0.4707 (`runs/loops-5x192-h32-base`).
- Quality cannot be won back without retraining. The speed of 64×64 could be partly recovered (the state as one
  block in SRAM ~+3%, int8 ~+5%); this was not tested.
- The old long run with 64×64 (`scripts/long1.sh`) was not done: the decision is about speed, not about a run.

## Data and commits

- Scripts: `scripts/heads.sh`, `scripts/key3.sh`, `scripts/ngram2.sh`, `scripts/long2.sh`
- Runs and logs: `runs/grid-5x192-head32` (old base), `runs/heads-5x192-muon-ng23-h64x32`,
  `runs/key-5x192-muon-ng23-h32-key1`, `runs/ngram-5x192-muon-ng23-nowd`, `runs/heads.log`;
  `experiments/board-bench/layouts-sram.log`, `generate.log`, `generate-ngram.log`
- Commits: `d9ef409` old grid (32×32 without a gain on the dense base); `36f6217` SRAM block on the board (+14%,
  +80 KB); `ebdc1aa` head shape grid (64×32 between 64×64 and 32×32); `0c1458d` SRAM budget 64×64 against 32×32;
  `d6ac009` decision: 32×32 heads, long run with the n-gram layer
- Also: `0797a63` long MoE runs on the whole corpus with 32×32 and 64×64 heads
