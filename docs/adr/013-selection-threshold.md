# ADR-013. Selection threshold 0.002 from three seeds

- **Status:** superseded by ADR-033
- **Date:** 2026-11-29
- **Decided by:** the author, on Claude's proposal: the author launched 3 seeds of the base ("Yes, we follow the plan. Run 3 seeds", translated from Russian), Claude derived the threshold from the spread
- **Links:** builds on ADR-008, ADR-009, ADR-012; superseded by ADR-033
- **Branches:** A1 every option on 3 seeds; A2 threshold ~0.0015 from three seeds; **A3 threshold 0.002 from four measurements (chosen)**
- **Plan section:** `docs/plan.md`, G, "Base on 3 seeds"; rule V "3 seeds per point"

## Context

The plan's rule: 3 seeds per point if the conclusion goes public. A 120M run on 5×192 takes 22.5 minutes, so three
seeds for every option would triple all grids. Before 29 November only the data noise was known, and it jumped
around: 0.0002 and 0.0021 in the LR decay test (ADR-009). After the base was chosen (ADR-012) Claude proposed
measuring the seed noise on the base, and the author launched 3 seeds.

## Hypothesis

The seed spread of the base sets the threshold: an option on one seed counts if its gain is clearly larger than
the spread; everything else is checked on 3 seeds.

## Options

| Option | What changes |
|---|---|
| A1 | every option on 3 seeds (the plan's rule) |
| A2 | threshold ~0.0015 on one seed, from three seeds of the base (first record, `d13964b`) |
| A3 | threshold ~0.002, from three seeds and the 40% sqrt branch of the first LR decay test |

## How we tested

`scripts/seeds.sh`: 5×192, 120M, learning rate 5·10⁻³, 40% "1 - sqrt" decay. The seed changes both the initial
weights and the order of batches. Seed 0 is the main `decay2` run (same recipe, the branches do not affect it).

## Results

| Measurement | bpb | Run |
|---|---|---|
| seed 0 | 0.5218 | `runs/decay2-5x192-120M` |
| seed 1 | 0.5223 | `runs/base-5x192-120M-s1` |
| seed 2 | 0.5210 | `runs/base-5x192-120M-s2` |
| mean of three | **0.5217**, ±0.0007, range 0.0013 | |
| 40% sqrt branch, first LR decay test | 0.5197 | `runs/decay-5x192-120M` |
| from four values | ±0.0011 | |

The 0.5197 branch is 0.0013 below all three seeds. Its batch stream gives it no advantage (a fresh permutation,
~13% of the windows already seen by the main run), so it is the same noise, and it was included in the estimate.

## Decision

**Selection threshold: a gain larger than ~0.002 on one seed counts**, a smaller one only on 3 seeds. The threshold
was raised from 0.0015 to 0.002 once the 0.5197 branch was accepted as noise. On the evening of 29 November the
author stopped the second-seed checks ("I need to move on"): decide by the threshold and follow the plan.

## Consequences

- The first grids on 5×192 (`grids1.sh`) were judged by it: key = value −0.0066 and NoPE −0.0029 passed, two
  attention layers +0.0014 and 32×32 heads +0.0061 did not. NoPE was accepted without a second seed (ADR-014).
- The second seeds from `scripts/grids2.sh` were not launched.
- Risk: the noise was measured on the dense base with AdamW and RoPE; on the new bases (Muon, MoE, 32×32 heads) it
  was not measured again. A one-seed gain may not carry over: key = value (−0.0066 on the old base) turned out
  0.0030 worse on the long-run base (plan, 1 December).

## Data and commits

- Scripts: `scripts/seeds.sh`
- Runs and logs: `runs/base-5x192-120M-s1`, `runs/base-5x192-120M-s2`, `runs/decay2-5x192-120M`,
  `runs/decay-5x192-120M`, `runs/threshold.out`
- Commits: `3970811` seed noise script; `3ca8899` fixed the list of seeds in zsh; `d13964b` base on 3 seeds
  0.5217 ± 0.0007; `2336ebc` selection threshold 0.002 from four measurements
