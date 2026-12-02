# ADR-032. Drop the weak features from the orders

- **Status:** proposed (one seed done; seeds 1 and 2 running, ADR-033)
- **Date:** 2026-12-02
- **Decided by:** the author, on Claude's proposal (foreshadowing and conflict; twist stays); kept by the threshold (gains, no losses)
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
- Threshold: a gap ratio change larger than two standard errors (about ±0.05 for dialogue, bad ending, moral; ±0.12
  for twist) counts as a change.

## Results

Seed 0 (preliminary, one seed; ADR-033 requires three). Run 2, `runs/sft-umolt32-ds-noFC-120M`: 120M window tokens, 48 minutes. Metrics on the same 2,000 clean "write" pairs
as run 1; the gap ratio (model gap / dataset gap) with its standard error.

| Feature | requested | run 1, full | run 2, full | run 1, studio | run 2, studio |
|---|---|---|---|---|---|
| Dialogue | 823 | 0.87 ± 0.02 | 0.89 ± 0.02 | 0.84 ± 0.02 | 0.86 ± 0.02 |
| BadEnding | 208 | 0.83 ± 0.03 | 0.80 ± 0.03 | 0.57 ± 0.04 | **0.67** ± 0.04 |
| MoralValue | 185 | 0.93 ± 0.03 | 0.97 ± 0.03 | 0.87 ± 0.04 | 0.85 ± 0.05 |
| Twist | 80 | 0.41 ± 0.07 | 0.33 ± 0.07 | 0.85 ± 0.06 | **0.99** ± 0.05 |

| Metric | run 1, full | run 2, full | run 1, studio | run 2, studio |
|---|---|---|---|---|
| words found | 74.9% | 75.3% | 80.6% | 80.6% |
| all words at once | 40.9% | 41.9% | 50.6% | 50.2% |
| ended itself | 99.4% | 99.0% | 99.8% | 99.4% |

Answer bpb (clean): write 0.3804 → 0.3808, summarize 0.3626 → 0.3618. V2 valid bpb 0.4931 → 0.4975.

The dropped features, detection rate when the dataset's story had the feature / when it did not (run 2):

| Feature | full order | studio order |
|---|---|---|
| Foreshadowing (183 labelled) | 42/33 | 26/31 |
| Conflict (200 labelled) | 66/52 | 28/27 |

- With the plot in the order nothing changes beyond the threshold: every difference is within two standard errors.
- In the studio order two features gain beyond the threshold: bad ending 0.57 → 0.67 (+0.10) and twist 0.85 → 0.99
  (+0.14). Nothing loses. The studio order is the one the product sends, so the drop helps where it matters.
- The words, the ending and the answer bpb do not move: the two tokens took no measurable share of the language.
- Without their tokens the model no longer writes the two features on its own in the studio order (the rates do not
  depend on the label); with the plot it still follows a little of what the plot describes.
- V2 valid +0.0044: small, within what the instruction stage already costs (ADR-031); not explained here.

## Decision

Preliminary, on seed 0 (to be confirmed on three seeds): foreshadowing and conflict leave the orders; run 2 (`runs/sft-umolt32-ds-noFC-120M`) becomes the reference
instruction model. The studio and the board page offer four features: dialogue, bad ending, moral, twist. The capacity
hypothesis holds weakly: the gains are in the studio order only, and modest.

## Consequences

- The QAT branch (ADR-024) starts from run 2 on the same data, measured by the same 2,000-story metrics.
- Tokens 4108 and 4109 stay reserved and untrained; the studio must not send them.
- Field dropout (ADR-031) is still open for the studio order: bad ending is at 0.67 there against 0.80 with the plot.

## Data and commits

- Scripts: `scripts/prepare_instruct.py` (`--drop-features`), `scripts/instruct_eval.py` (`features_all`), `scripts/sft2.sh`
- Commits: fd91385 (data option, eval, run chain), 7ee0a21 (results)
