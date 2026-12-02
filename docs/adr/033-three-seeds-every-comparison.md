# ADR-033. Every comparison on three seeds

- **Status:** accepted
- **Date:** 2026-12-02
- **Decided by:** the author ("always run several seeds and take the mean: a more professional approach", translated from Russian)
- **Links:** builds on ADR-013; supersedes ADR-013
- **Branches:** one seed and a threshold from the seed noise (ADR-013, control); **every variant on 3 seeds, mean ± std (chosen)**
- **Plan section:** `docs/plan.md`, rule V "3 seeds per point"

## Context

ADR-013 measured the seed noise once, on the dense base, and judged later grids on one seed against a threshold of
0.002. It saved time, and it already failed once: key = value (−0.0066 on one seed) turned out 0.0030 worse on the
long-run base. The instruction metrics add a second source of noise: the sampling of the generated stories. ADR-032
was closed on one training seed and one sampling seed, with gains of +0.10 and +0.14 against standard errors that
count the stories but not the training run.

## Hypothesis

The spread between training seeds is of the same order as the effects we decide on, so a one-seed verdict can flip;
the mean over three seeds with its spread is the honest number, and it is what goes into the public write-ups.

## Options

| Option | What changes |
|---|---|
| one seed and a threshold (ADR-013) | one run per variant; a gain beyond the threshold counts |
| three seeds (chosen) | every variant on seeds 0, 1, 2; the same seeds for every variant (the same data order and, for the instruction metrics, the same stories); the table gives mean ± std; the decision is taken on the means |

## How we test

- The training seed sets the data order (`scripts/train.py --seed`); for the instruction metrics the sampling seed is
  the same number (`scripts/instruct_eval.py --seed`), so variant A and B at seed k see the same 2,000 stories.
- A difference counts when the means differ by more than the larger of two standard deviations over seeds and two
  standard errors of the mean over stories.
- Cost: three times the runs. The instruction stage with its metrics is about 75 minutes per seed and variant.

## Results

First application: ADR-032, seeds 1 and 2 of both instruction runs (`scripts/sft_seeds.sh`, 5 hours for four runs).
The one-seed verdict flipped. On seed 0 two studio-order features gained beyond the story threshold (bad ending
+0.10, twist +0.14); on three seeds they are +0.03 and +0.09, and nothing counts. Run 1 happened to have its worst
seed at 0. The spread over training seeds is 0.01 to 0.05 for the frequent features and 0.04 to 0.14 for twist
(70 to 80 requests), often larger than the standard error over stories, which confirms the hypothesis.

## Decision

Accepted: from 2026-12-02 every comparison runs on 3 seeds. ADR-013 is superseded; its threshold stays only as a
reading of old grids. One-seed results already in the ADRs stay as they are, marked preliminary where a later
decision depends on them.

## Consequences

- ADR-032 goes back to "proposed" until its two runs have three seeds.
- The QAT branch is planned with three seeds per variant from the start.
- Grids get three times longer: fewer variants per night.

## Data and commits

- Scripts: `scripts/sft_seeds.sh`
- Runs and logs: `runs/sft-umolt32-ds-120M-s{1,2}`, `runs/sft-umolt32-ds-noFC-120M-s{1,2}`, `runs/sft_seeds.chain.log`
- Commits: 0af9d43 (decision, seeds chain), 1221900 (first application)
