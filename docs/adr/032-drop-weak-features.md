# ADR-032. Drop the weak features from the orders

- **Status:** proposed (run 2 going)
- **Date:** 2026-12-02
- **Decided by:** the author, on Claude's proposal (foreshadowing and conflict; twist stays)
- **Links:** builds on ADR-030, ADR-031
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

Not yet.

## Decision

Proposed.

## Data and commits

- Scripts: `scripts/prepare_instruct.py` (`--drop-features`), `scripts/instruct_eval.py` (`features_all`), `scripts/sft2.sh`
- Commits: fd91385 (data option, eval, run chain)
