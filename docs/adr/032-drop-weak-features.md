# ADR-032. Drop the weak features from the orders

- **Status:** accepted (three seeds, ADR-033)
- **Date:** 2026-12-02
- **Decided by:** the author, on Claude's proposal (foreshadowing and conflict; twist stays); kept as a product decision: no difference on three seeds
- **Links:** builds on ADR-030, ADR-031, ADR-033
- **Branches:** all six features (control, run 1); **foreshadowing and conflict dropped (chosen)**; twist dropped too
- **Plan section:** `docs/plan.md`, starting rules 4

## Context

Run 1 of ADR-031 (all six features, the fields as in the dataset) hears dialogue, moral and bad ending close to the
dataset (0.83–0.93 of its gap with the plot in the order) and twist without the plot (0.85). Foreshadowing (0.49–0.63)
and conflict (0.42–0.57) stay weak in both kinds of order, on 2,000 stories. A request the model half follows is
worse for the studio than no request: the user asks and does not get it. The question is also one of capacity: a model
of this size may learn the other orders better when two weak ones no longer take a share of it.

## Hypothesis

Without the foreshadowing and conflict tokens in the orders (the stories stay, so the language data is the same) the
model follows the remaining four features and the words at least as well as run 1, possibly better (freed capacity).
If nothing moves, the two features cost nothing and the drop is only a product decision.

## Options

| Option | What changes |
|---|---|
| all six (control, run 1) | `runs/sft-umolt32-ds-120M` |
| foreshadowing and conflict dropped | their tokens left out of every order, train and valid; the `FEATURES` token goes too when nothing is left |
| twist dropped too | twist is weak with the plot (0.41) but strong without it (0.85), and the studio sends no plot: kept |

## How we test

- Data: `scripts/prepare_instruct.py --drop-features Foreshadowing,Conflict`, the same cleaning as ADR-029;
  `instruct-v4096-w512-noFC` (2,385,697 pairs, 573.7M tokens; no token 4108 or 4109 in train or valid). The
  dataset labels stay in `valid.jsonl` as `features_all`.
- Run 2: `runs/sft-umolt32-ds-noFC-120M`, the recipe of run 1 unchanged (`scripts/sft2.sh`): the same base, Muon 5e-4,
  AdamW 1e-3, 120M window tokens, loss on the answers only.
- Metrics of ADR-030 on the same 2,000 clean "write" pairs as run 1 (`instruct_eval_n2000.json`; the pool is taken by
  the dataset labels, so the picks are identical), both kinds of order; V2 valid bpb for the language. For the dropped
  features the detection rate by the dataset label shows whether the model still writes them unasked.
- Threshold: first two standard errors over stories on one seed (about ±0.05 for dialogue, bad ending, moral;
  ±0.12 for twist); since ADR-033 three seeds per run and the ADR-033 rule.

## Results

Three seeds (ADR-033): seeds 0, 1, 2 of both runs; at seed k both runs see the same data order and the same 2,000
stories. Gap ratio (model gap / dataset gap) as mean ± std over seeds; "SE" is the standard error of the mean over
stories. A difference counts when it is larger than both two standard deviations over seeds (the larger of the two
runs) and two standard errors over stories.

| Feature | order | run 1 (all six) | run 2 (no F, C) | difference | threshold | counts |
|---|---|---|---|---|---|---|
| Dialogue | full | 0.87 ± 0.01 | 0.86 ± 0.03 | −0.01 | 0.05 | no |
| BadEnding | full | 0.82 ± 0.02 | 0.82 ± 0.01 | −0.01 | 0.05 | no |
| MoralValue | full | 0.96 ± 0.03 | 0.95 ± 0.01 | −0.01 | 0.06 | no |
| Twist | full | 0.45 ± 0.11 | 0.43 ± 0.14 | −0.02 | 0.27 | no |
| Dialogue | studio | 0.86 ± 0.05 | 0.87 ± 0.01 | +0.01 | 0.11 | no |
| BadEnding | studio | 0.63 ± 0.05 | 0.66 ± 0.05 | +0.03 | 0.10 | no |
| MoralValue | studio | 0.92 ± 0.04 | 0.89 ± 0.04 | −0.03 | 0.09 | no |
| Twist | studio | 0.91 ± 0.08 | 1.00 ± 0.04 | +0.09 | 0.16 | no |

Requests per seed: dialogue 823 / 869 / 841, bad ending 208 / 204 / 206, moral 185 / 199 / 179, twist 80 / 76 / 70.

| Metric | run 1, full | run 2, full | run 1, studio | run 2, studio |
|---|---|---|---|---|
| words found | 75.1 ± 0.4% | 75.2 ± 0.3% | 80.6 ± 0.6% | 81.7 ± 1.1% |
| all words at once | 41.6 ± 0.9% | 41.4 ± 0.6% | 50.8 ± 1.0% | 52.7 ± 2.2% |
| ended itself | 99.3 ± 0.1% | 99.2 ± 0.2% | 99.7 ± 0.1% | 99.4 ± 0.1% |

| bpb | run 1 | run 2 |
|---|---|---|
| answer, write (clean) | 0.3804 ± 0.0001 | 0.3806 ± 0.0002 |
| answer, summarize (clean) | 0.3620 ± 0.0007 | 0.3619 ± 0.0002 |
| V2 valid | 0.4915 ± 0.0028 | 0.4929 ± 0.0052 |

The two features themselves, run 1 (requested) and run 2 (detection rate when the dataset's story had the feature /
when it did not):

| Feature | run 1, full | run 1, studio | run 2, full | run 2, studio |
|---|---|---|---|---|
| Foreshadowing | 0.65 ± 0.04 | 0.51 ± 0.06 | 43/33% | 28/31% |
| Conflict | 0.64 ± 0.07 | 0.33 ± 0.13 | 67/50% | 27/28% |

- Nothing counts. The two seed-0 gains in the studio order shrink on three seeds: bad ending +0.10 → +0.03, twist
  +0.14 → +0.09. Run 1 at seed 0 was its worst seed in both (0.57 and 0.85; seeds 1 and 2 gave 0.67 / 0.64 and
  1.00 / 0.87). This is the failure ADR-033 was written for.
- Twist in the studio order is the closest call: run 2 is ahead at every seed (+0.14, +0.05, +0.09). Taken as paired
  differences (std 0.04) it would sit at the edge of the story threshold (0.09 against 0.09); by the rule as written it
  does not count. Moral in the studio order goes the other way at every seed (−0.02 to −0.04), far inside the story
  threshold.
- The words, the ending, the answer bpb and V2 valid do not move. The V2 +0.0044 of seed 0 is noise: the spread over
  seeds is 0.003 to 0.005.
- Foreshadowing and conflict stay weak in run 1 on three seeds (0.33 to 0.65), conflict in the studio order the
  weakest of all, with the widest spread. In run 2 the model no longer writes them on its own in the studio order.

## Decision

Accepted as a product decision, not as a quality gain: foreshadowing and conflict leave the orders. On three seeds the
drop neither helps nor hurts the other four features, the words or the language; the capacity hypothesis does not
hold. The reason left is the one in the context: a request the model follows half the time (conflict 0.33 in the
studio order) is worse than no request. Run 2, seed 0 (`runs/sft-umolt32-ds-noFC-120M`) stays the reference
instruction model; the studio and the board page offer four features: dialogue, bad ending, moral, twist.

## Consequences

- The QAT branch (ADR-024) starts from run 2 on the same data, three seeds per variant, measured by the same
  2,000-story metrics.
- Tokens 4108 and 4109 stay reserved and untrained; the studio must not send them.
- Field dropout (ADR-031) is still open for the studio order: bad ending is at 0.66 there against 0.82 with the plot,
  on three seeds.
- Twist in the studio order (run 2 ahead at every seed) is not a result; if it matters later, more seeds decide it.

## Data and commits

- Scripts: `scripts/prepare_instruct.py` (`--drop-features`), `scripts/instruct_eval.py` (`features_all`), `scripts/sft2.sh`, `scripts/sft_seeds.sh`
- Runs: `runs/sft-umolt32-ds-120M{,-s1,-s2}`, `runs/sft-umolt32-ds-noFC-120M{,-s1,-s2}`
- Commits: fd91385 (data option, eval, run chain), 7ee0a21 (seed-0 results), 1221900 (three seeds)
