# ADR-034. Field dropout for the studio order

- **Status:** proposed (three seeds running)
- **Date:** 2026-12-02
- **Decided by:** the author ("let's do field dropout", translated from Russian), the option left open in ADR-031
- **Links:** builds on ADR-031, ADR-032, ADR-033
- **Branches:** orders with every field the dataset pair has (control, run 2 of ADR-032); **plot and sentence each left out at random, half of the time (chosen)**
- **Plan section:** `docs/plan.md`, starting rules 4

## Context

The studio and the board page send only the words and the features; the dataset orders almost always carry the plot
too. On three seeds (ADR-032, run 2) the model follows bad ending at 0.82 of the dataset gap with the plot in the order
and at 0.66 without it; with the plot it can copy the ending from the summary, without it it has to act on the token
alone. In training it hardly ever sees an order without the plot, so the studio order is close to out of distribution.
ADR-031 kept field dropout for the case a run shows the need; this is that case.

## Hypothesis

When a quarter of the write orders look like the studio order (words and features only) and another half carry only
one of the two long fields, the model learns to act on the feature tokens without the plot: bad ending in the studio
order rises towards its with-plot value, the other features in the studio order and the words do not fall, and the
full order costs little or nothing.

## Options

| Option | What changes |
|---|---|
| all fields (control) | run 2 of ADR-032, `runs/sft-umolt32-ds-noFC-120M{,-s1,-s2}`, three seeds already done |
| field dropout 0.5 (chosen) | when the pairs are built, the plot and the sentence of each training write pair are each left out with probability 0.5, independently (a fixed data seed, so the three training seeds share one dataset); words and features always stay; summarize pairs and the valid file unchanged |

One rate only: 0.5 is the rate ADR-031 set, and it makes the studio-like order a quarter of the data, frequent enough
to learn without starving the full order. A rate grid would triple the cost (ADR-033) for a choice nobody needs yet.

## How we test

- Data: `scripts/prepare_instruct.py --drop-features Foreshadowing,Conflict --field-dropout 0.5`,
  `instruct-v4096-w512-noFC-fd50`; valid.jsonl identical to the control's (checked with `cmp`).
- Runs: `runs/sft-umolt32-ds-noFC-fd50-120M-s{0,1,2}`, the recipe of run 2 unchanged (120M window tokens, Muon 5e-4,
  AdamW 1e-3, loss on the answers only), `scripts/sft_fd.sh`. Shorter orders put slightly more pairs into the same
  120M tokens; the token budget stays equal, as in every comparison here.
- Metrics of ADR-030 on the same 2,000 stories per seed as the control, both kinds of order; answer bpb; V2 valid.
- Rule of ADR-033: mean ± std over three seeds; a difference counts when it is larger than both two standard
  deviations over seeds and two standard errors over stories.
- Accepted if bad ending in the studio order gains beyond the threshold and nothing in the studio order or the words
  loses beyond it. A loss in the full order is reported, but it does not block: the product sends the studio order.

## Results

Running.

## Decision

Pending.

## Consequences

Pending.

## Data and commits

- Scripts: `scripts/prepare_instruct.py` (`--field-dropout`), `scripts/sft_fd.sh`
- Commits: a128189 (decision, data option, seeds chain)
