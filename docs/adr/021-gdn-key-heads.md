# ADR-021. One GDN key head for three value heads

- **Status:** accepted
- **Date:** 2026-12-01
- **Decided by:** the selection threshold (Claude proposed the check before the long run, the author agreed)
- **Links:** builds on ADR-013, ADR-016, ADR-018, ADR-020
- **Branches:** **1 key head for 3 value heads (control) (chosen)**; 3 key heads, key = value
- **Plan section:** `docs/plan.md`, V2; "What is open before the long run", question 1; row 3 of table A

## Context

Qwen3.8-Flash-Next has 16 key heads for 48 value heads: one key head for three value heads. We have 5×192 with
three value heads; question V2: one key head for all three (as in Qwen) or key = value (3 and 3). Three key heads
make q and k three times longer in every GDN layer; the state size stays the same.

First grid on 29 November, old base (dense, AdamW, RoPE, 64×64 heads, 120M, seed 0, base 0.5217 ± 0.0007): 3 and 3
gave 0.5151 (−0.0066, −1.3%) at +6% parameters (3.38M against 3.18M). On the board, trained models (29 November,
output from the session journal: `experiments/board-bench/layouts-grid-from-session.log`): 30.8 tok/s against 33.5
(−8%), 13 KB less free SRAM, GDN step 3.3 → 4.6 ms. Claude proposed not to take it for now: +1.3% for −8% speed.
The author stopped the check at equal bytes (MLP 512) and the second seed (`scripts/grids2.sh`) as unnecessary, and
the question was put off.

## Hypothesis

Separate addressing for each value head helps the GDN memory more than the same parameters given to size. If the
gain of the old base carries over to the new one, it is worth paying speed for, and this must be decided before the
long run: the key head cannot be changed after training.

## Options

| Option | What changes |
|---|---|
| A1 (control) | 1 key head for 3 value heads, as in Qwen3.8 |
| A2 | 3 key heads (`gdn_key_heads=3`): q and k 32 → 96 per GDN layer, ~+100K parameters |

## How we tested

The base of the next long run at 120M: 5×192, NoPE, shared 192 + 24 of 192, 2 active, GDN heads 32×32, Muon
2.5e-3, n-gram layer {2, 3} without weight decay (ADR-016, ADR-018, ADR-020), seed 0, threshold 0.002 (ADR-013).
Grid `scripts/key3.sh`. On 30 November the author asked what the keys could give if they had already been checked;
Claude's argument: an hour of checking now against 2.5 hours of retraining the long model later. The author: "Yes,
start the check" (translated from Russian).

## Results

| Option | 40M | 80M | 120M | vs control | Parameters | Run |
|---|---|---|---|---|---|---|
| **A1** | 0.5711 | 0.5195 | **0.4716** | | 21.41M | `runs/key-5x192-muon-ng23-h32-key1` |
| A2 | 0.5752 | 0.5229 | 0.4746 | +0.0030 | 21.51M | `runs/key-5x192-muon-ng23-h32-key3` |

Three key heads are worse all the way, not only at the end. The gain of the old base (dense, AdamW, RoPE, 64×64)
does not carry over to the new one. The board speed of A2 on the new base was not measured.

Along the way: 32×32 heads with the n-gram layer 0.4716 against 0.4638 for 64×64 with the same layer (+0.0078).
This went into question 2 before the long run (ADR-022).

## Decision

One key head for three value heads: three heads are worse by 0.0030 (above the threshold) and cost speed on the
board. The Qwen3.8 scheme is confirmed.

## Consequences

- Closed, not rechecked. The head shape grid (`scripts/heads.sh`, ADR-022) and the long run go with one key head.
- Lesson: recheck a gain found on an old base on the new one before deciding; the first grid had a single point.

## Data and commits

- Scripts: `scripts/grids1.sh`, `scripts/grids2.sh` (not run), `scripts/key3.sh`
- Runs and logs: `runs/grid-5x192-key3`, `runs/grids1.log`, `runs/key-5x192-muon-ng23-h32-key1`,
  `runs/key-5x192-muon-ng23-h32-key3`, `runs/key3.log`
- Commits: `d9ef409` first grid on 5×192 (key = value −1.3%), queue of checks; `c6db491` check on the long run base:
  three key heads are worse, we keep one
