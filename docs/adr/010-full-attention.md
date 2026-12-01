# ADR-010. Full attention: one layer

- **Status:** accepted
- **Date:** 2026-11-29
- **Decided by:** the selection threshold; the attention placement test in 12×128 came from a question by the author
- **Links:** builds on ADR-008, ADR-011, ADR-012, ADR-013
- **Branches:** **A1 one layer: 12×128 layer 6, 5×192 layer 3 (control) (chosen)**; A2 12×128 layer 10; A3 12×128 layer 11; A4 12×128 Qwen pattern 3, 7, 11; A5 5×192 layers 1 and 3
- **Plan section:** `docs/plan.md`, V3; G, "Placement of full attention in 12×128"; V0, P4

## Context

In Qwen3.8-Flash-Next every 4th layer is full attention, and so is the last one. Our 5×192 follows the pattern
GGGAG (attention in layer 3), 3×256 is GGA. For 12×128 Claude put one layer in the middle (layer 6) without a
test: the Qwen pattern would give three layers and +128 KB of KV cache, which does not fit in SRAM. On 29 November
the author asked whether this was a problem: attention is usually placed last or second to last. If the placement
is bad, the 12×128 trust threshold (ADR-008) is not honest.

## Hypothesis

The placement of the single attention layer affects quality; more attention layers are better but cost more
memory. The papers on hybrids give no clear rule, so this is a question for measurement.

## Options

| Option | What changes |
|---|---|
| A1 (control) | one layer: 12×128 layer 6, 5×192 layer 3 |
| A2, A3 | 12×128, attention in layer 10 or 11 |
| A4 | 12×128 with the Qwen pattern, layers 3, 7, 11 |
| A5 | 5×192, two attention layers, 1 and 3 |

## How we tested

12×128: 50M tokens, learning rate 5·10⁻³, 20% linear decay, seed 0, `scripts/placement_test.sh`; control
`runs/lr-12x128-5e-3` (0.5681). 5×192: 120M, 40% "1 - sqrt", seed 0, `scripts/grids1.sh`; base 0.5217 ± 0.0007
on 3 seeds, threshold 0.002 (ADR-013). Speed: the `esp/mq4.c` engine on the board, random W4R weights, Q16 on PIE
(ADR-011), window 512, log `experiments/board-bench/layouts-pie.log`.

## Results

| Option | bpb | vs control | tok/s on the board | SRAM | Run |
|---|---|---|---|---|---|
| 12×128, layer 6 | 0.5681 | | 28.2 | 277 KB, all in SRAM | `runs/lr-12x128-5e-3` |
| 12×128, layer 10 | 0.5695 | +0.0014 | not measured | | `runs/place-12x128-L10` |
| 12×128, layer 11 | 0.5711 | +0.0030 (+0.5%) | not measured | | `runs/place-12x128-L11` |
| 12×128, 3, 7, 11 | **0.5596** | −0.0085 (−1.5%) | 25.6 (−9%) | 279 KB + 96 KB in PSRAM | `runs/place-12x128-qwen` |
| 12×128, 5, 11 | not trained | | 26.5 (−6%) | 262 KB + 64 KB in PSRAM | |
| 5×192, layer 3 | 0.5217 (3 seeds) | | 33.5 | 179 KB, 136 free | `runs/decay2-5x192-120M`, `base-*` |
| 5×192, layers 1 and 3 | 0.5231 | +0.0014, noise | 32.7 (−2%) | 219 KB, 96 free | `runs/grid-5x192-attn13` |

- A single attention layer is best in the middle; at the end it is 0.5% worse, on the edge of the noise. The 12×128
  trust threshold is honest.
- Three layers give −1.5%: 12×128 catches up with 5×192 at 50M (0.5588), where attention is also 1 layer out of 5.
  It looks like the share of attention layers decides, not the placement. The price: KV three times larger, the
  second and third layers go to PSRAM.
- On the first engine (slow int16) 5×192 with two layers was even faster (18.8 against 17.6 tok/s): a GDN layer cost
  more than an attention layer. After Q16 on PIE the second layer costs −2% and 40 KB of SRAM.

## Decision

**One full attention layer**: 5×192 GGGAG, in 12×128 the layer in the middle. A second layer in 5×192 adds no
quality (+0.0014, below the threshold) and costs speed and SRAM. The Qwen pattern in 12×128 is 1.5% better, but the
three times larger KV does not fit in the board's SRAM (−9% speed).

## Consequences

- Closed, not rechecked: "two attention layers (noise)" in the plan's list of 30 November. In the SRAM budget of
  1 December the second attention layer is +64 KB, "quality in the noise, not needed".
- The Qwen pattern remains an argument for 12×128 as the finalist (ADR-012); 2 layers ([5, 11]) and int8 KV were
  written into the grids but not trained. The pair "12×128 with the Qwen pattern against 5×192 on 2 seeds" proposed
  on 29 November was not launched.
- Risk: A5 is on one seed; the Qwen pattern was tested only on 12×128, 50M, the old schedule.

## Data and commits

- Scripts: `scripts/placement_test.sh`, `scripts/grids1.sh`
- Runs and logs: `runs/place-12x128-{L10,L11,qwen}`, `runs/lr-12x128-5e-3`, `runs/grid-5x192-attn13`,
  `experiments/board-bench/layouts*.log`
- Commits: `08ecbbb` attention placement test queued; `031e4b6` result: the middle is the best single placement,
  the Qwen pattern −1.5%; `55e8415` layouts with A@ on the board; `57ecd43` final engine and `grids1.sh` with the
  attn13 option; `d9ef409` two attention layers: noise; `6e82724` in the "closed" list; `0c1458d` SRAM budget: the
  second layer is not needed
