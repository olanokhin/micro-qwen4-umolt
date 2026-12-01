# ADR-007. Learning rate 5e-3

- **Status:** accepted
- **Date:** 2026-11-29
- **Decided by:** the author, on Claude's proposal (Claude proposed the grid, the author cut it down to an adaptive triple)
- **Links:** builds on ADR-004
- **Branches:** 3e-3 (control, the micro-qwen3 learning rate); 1e-3; **5e-3 (chosen)**; 8e-3
- **Plan section:** `docs/plan.md`, G, item 2

## Context

Before the layout grids the author asked: "do we just inherit the learning rate from Qwen 3?" (translated from
Russian). Claude answered that it cannot be done blindly: the architecture is different (GDN, gated attention,
zero-centred norm), the width is larger, the window is 512 instead of 256. If the learning rate does not suit some
layout, that layout will lose because of tuning, not because of the architecture. So the learning rate was chosen
before the trust threshold (ADR-008) and before the layout grids.

## Hypothesis

The AdamW optimum for 5×192 lies near the micro-qwen3 learning rate (3e-3) or below, since the width is larger; for
the narrow 12×128 it is higher, for the wide 3×256 lower.

## Options

| Option | What changes |
|---|---|
| 3e-3 (control) | the micro-qwen3 learning rate |
| 1e-3, 5e-3, 8e-3 | points around it; 2e-3 from the first five-point grid was removed |

Claude started a grid of five points (1, 2, 3, 5, 8 × 10⁻³). The author proposed the classic triple: lower, main,
higher, and going further in the direction that is better. The script became adaptive (`6196d10`).

## How we tested

AdamW, 50M tokens, a batch of 32 windows of 512 (3051 steps), warmup 300 steps, LR decay 20% linear, weight decay
0.1, gradient clipping 1.0, seed 0. bpb on 5000 whole held-out stories. 5×192 was computed in fp32 (before the switch
to bf16), 12×128 and 3×256 in bf16 (ADR-004). Script `scripts/sweep_lr.sh`, the layout set through `SHAPE`.

## Results

| Learning rate | 5×192 | 12×128 (A@6) | 3×256 | Run |
|---|---|---|---|---|
| 1e-3 | 0.5801 | | | `runs/lr-5x192-1e-3-fp32` |
| 3e-3 | 0.5643 | 0.5686 | 0.5669 | `runs/lr-<layout>-3e-3` |
| **5e-3** | **0.5588** | **0.5681** | **0.5620** | `runs/lr-<layout>-5e-3` |
| 8e-3 | 0.5632 | 0.5708 | 0.5755 | `runs/lr-<layout>-8e-3` |
| max gradient norm at 5e-3 / 8e-3 | 0.73 / 1.98 | 1.01 / 0.67 | 1.07 / 1.96 | `train.jsonl` |

- A parabola through three points in log learning rate: minimum 5.0·10⁻³ for 5×192, 4.1·10⁻³ for 12×128, 4.4·10⁻³
  for 3×256 (rounded in the plan to "4.2–5.0"). No shift of the optimum with width is visible.
- The micro-qwen3 learning rate is ~1% worse for 5×192 (0.5643 against 0.5588). No loss spikes at any learning rate.
- The bf16 check at the same point: 0.5590 against 0.5588 in fp32 (`runs/lr-5x192-5e-3`).
- For 12×128 the curve is almost flat between 3e-3 and 5e-3 (0.5686 and 0.5681). All points are on one seed; Claude
  considered a learning rate difference of less than ~1.5× unreliable.

## Decision

AdamW learning rate 5e-3 for all three layouts: the parabola minimum for all of them is within 4.1–5.0·10⁻³, and a
common learning rate makes the layouts easier to compare. For 12×128 the author first chose a separate triple of
learning rates rather than going straight to 5e-3: each layout is compared at its own good learning rate.

## Consequences

- At 5e-3 run the trust threshold (ADR-008), the decay test (ADR-009), the base on 3 seeds (ADR-013) and the grids on
  AdamW.
- With Muon (ADR-018) the matrices train at 2.5e-3, while AdamW 5e-3 stays on the embeddings, norms, convolution and
  router.
- The learning rate grid was done on the old schedule (20% linear). After the LR decay changed to 40% "1 - sqrt"
  (ADR-009) the learning rate was not rechecked: in the plan "learning rate and decay shape" are on the closed list.

## Data and commits

- Script: `scripts/sweep_lr.sh`
- Runs and logs: `runs/lr-5x192-*-fp32`, `runs/lr-5x192-5e-3`, `runs/lr-12x128-*`, `runs/lr-3x256-*`,
  `runs/sweep_lr.out`
- Commits: `21bbad9` training budget and the grid script; `6196d10` adaptive triple; `7d0f0cf` 5×192 result: 5e-3;
  `ce718b4` layouts through `SHAPE`; `def2de0` bf16 and 3×256 in the grid; `b59b595` decision: 5e-3 for all layouts
