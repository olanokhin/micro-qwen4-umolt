# ADR-009. LR decay: 40%, "1 - sqrt" shape

- **Status:** accepted
- **Date:** 2026-11-29
- **Decided by:** the author, on Claude's proposal: the author asked for the test and approved both parts; Claude picked 40% from the plateau, the author did not object
- **Links:** builds on ADR-007, ADR-008
- **Branches:** 20% linear (control); 30% linear; 40% linear; 20% sqrt; 30% sqrt; **40% sqrt (chosen)**; 50% sqrt; 60% sqrt
- **Plan section:** `docs/plan.md`, G, "Length and shape of the LR decay"

## Context

The WSD schedule: warmup, constant learning rate, decay to zero over the last 20% (the default, linear). On the
5×192 trust threshold run (ADR-008) the last 20% gave a sharp drop in bpb. On 29 November the author asked whether
this meant the step budget was chosen wrong and the model "asks to train longer". Claude separated two things: the
drop is the effect of LR decay, while the length and shape of the decay are tunable, and 20% was just the default.
Claude proposed a cheap test, the author agreed.

## Hypothesis

A longer decay (30–40%) or a smoother shape ("1 - sqrt" instead of a straight line) gives a slightly better final
result at the same volume.

## Options

| Option | What changes |
|---|---|
| 20% linear (control) | decay from 96M to 120M, the default until 29 November |
| 30%, 40% linear | decay from 84M and 72M |
| 20%, 30%, 40% "1 - sqrt" | the same points, shape 1 − √t |
| 50%, 60% "1 - sqrt" | second part: decay from 60M and 48M |

## How we tested

5×192, learning rate 5·10⁻³, all options end at 120M (`--branch-end`). First part (`scripts/decay_test.sh`):
main run 20% linear, branches at 72M, 84M, 96M in two shapes; branches from one point read the same batches from
their own stream. The "20% linear" branch repeats the main run on other batches and shows the data noise. Second
part (`scripts/decay_test2.sh`): main run 40% "1 - sqrt", branches at 60M and 48M. For this the trainer got
`--branch-end`, `--branch-shapes`, `--decay-shape` (`058a4ce`).

## Results

| Decay | linear | 1 - sqrt | Run |
|---|---|---|---|
| 20% | 0.5273 (main) / 0.5271 (branch) | 0.5243 | `runs/decay-5x192-120M` |
| 30% | 0.5239 | 0.5214 | same |
| 40% | 0.5216 | **0.5197** | same |
| 40%, second part | | 0.5218 (main) | `runs/decay2-5x192-120M` |
| 50% | | 0.5215 | same |
| 60% | | 0.5222 | same |

- Data noise: 0.0002 for the "20% linear" pair, but 0.0021 for the "40% sqrt" pair (0.5197 and 0.5218 on different
  batches). The honest estimate is ~0.002; the first conclusion "noise 0.0002" was a coincidence.
- The shapes were compared on the same batches: "1 - sqrt" beats linear at every length (from `eval_branch_*.json`:
  0.0028, 0.0025, 0.0019; rounded to 0.002–0.0025 in the plan).
- 40–60% are on a plateau: a difference of 0.0007, below the noise.
- The gain of 40% sqrt over the old default is 1.0–1.4% (0.5218 and 0.5197 against 0.5273): a third to a half of
  the way from 120M to 200M (0.5106) without extra training.

## Decision

Decay **40%, "1 - sqrt" shape**: `--decay-frac 0.4 --decay-shape sqrt` became the default of `scripts/train.py`
on 29 November. From the 40–60% plateau we took 40%: the peak learning rate holds longer, and WSD branches from
early points are cheaper. The default was switched on only after the attention placement test (ADR-010), so that
its options ran on the same schedule as the finished 0.5681 run.

## Consequences

- Runs before 29 November (learning rate grid, trust threshold, attention placement in 12×128) used 20% linear;
  they are not compared directly with the new ones.
- The base on 3 seeds (ADR-013), the 5×192 grids, MoE, vocabulary, Muon and the long runs on 514M use 40% sqrt
  (checked in `recipe.json`).
- The second part also gave seed 0 of the base (`decay2`, 0.5218) and the first honest estimate of the data noise.

## Data and commits

- Scripts: `scripts/decay_test.sh`, `scripts/decay_test2.sh`, `scripts/train.py`
- Runs and logs: `runs/decay-5x192-120M` (`eval_branch_{72,84,96}M_{linear,sqrt}_120M.json`),
  `runs/decay2-5x192-120M`, `runs/threshold.out`
- Commits: `058a4ce` branches to a common volume with a choice of shape, test queued; `d332ff7` result of the first
  part; `031e4b6` default 40% "1 - sqrt" in `train.py`; `a4b66ff` second part (50% and 60%); `16a9c20` plateau
  40–60%, noise ~0.002; `54a8926` gain 1.0–1.4%
