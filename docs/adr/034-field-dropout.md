# ADR-034. Field dropout for the studio order

- **Status:** rejected (three seeds: bad ending gains, twist and the words lose)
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

Three seeds each (ADR-033), at seed k both runs on the same data order seed and the same 2,000 stories. Gap ratio as
mean ± std over seeds; threshold as in ADR-033 (the larger of two standard deviations over seeds and two standard
errors over stories).

| Feature | order | control | field dropout | difference | threshold | counts |
|---|---|---|---|---|---|---|
| Dialogue | studio | 0.87 ± 0.01 | 0.83 ± 0.02 | −0.03 | 0.04 | no |
| BadEnding | studio | 0.66 ± 0.05 | **0.79** ± 0.05 | **+0.14** | 0.10 | **gain** |
| MoralValue | studio | 0.89 ± 0.04 | 0.94 ± 0.03 | +0.05 | 0.08 | no |
| Twist | studio | 1.00 ± 0.04 | **0.88** ± 0.02 | **−0.12** | 0.09 | **loss** |
| Dialogue | full | 0.86 ± 0.03 | 0.86 ± 0.02 | −0.00 | 0.05 | no |
| BadEnding | full | 0.82 ± 0.01 | 0.81 ± 0.02 | −0.01 | 0.05 | no |
| MoralValue | full | 0.95 ± 0.01 | 0.93 ± 0.03 | −0.02 | 0.05 | no |
| Twist | full | 0.43 ± 0.14 | 0.45 ± 0.13 | +0.02 | 0.27 | no |

| Metric | control, full | dropout, full | control, studio | dropout, studio |
|---|---|---|---|---|
| words found | 75.2 ± 0.3% | 72.5 ± 0.1% | 81.7 ± 1.1% | **73.4** ± 0.8% |
| all words at once | 41.4 ± 0.6% | 37.2 ± 0.3% | 52.7 ± 2.2% | **37.6** ± 1.9% |
| ended itself | 99.2 ± 0.2% | 99.0 ± 0.2% | 99.4 ± 0.1% | 99.6 ± 0.1% |
| mean length, tokens | 183 | 184 | 164 | 182 |

| bpb | control | field dropout |
|---|---|---|
| answer, write (clean, full orders) | 0.3806 ± 0.0002 | 0.3835 ± 0.0001 |
| answer, summarize (clean) | 0.3619 ± 0.0002 | 0.3636 ± 0.0006 |
| V2 valid | 0.4929 ± 0.0052 | **0.4608** ± 0.0030 |

Data check: the dropout set has half the plot tokens (834,652 against 1,669,086) and half the sentence tokens; the
words, features and summarize pairs are unchanged; 9,787 more pairs fit the window (shorter orders).

- Bad ending in the studio order gains beyond the threshold, as predicted: 0.66 → 0.79, close to its with-plot 0.82.
  Higher at every seed (+0.10 to +0.16).
- Twist in the studio order loses beyond the threshold: 1.00 → 0.88, lower at every seed.
- The words lose most, in both kinds of order and far beyond any threshold: all words at once in the studio order
  52.7% → 37.6%, words found 81.7% → 73.4%. The studio stories get longer (164 → 182 tokens), as long as the
  full-order ones. Not explained here; one reading is that the plot was the field that carried the words into the
  story (a plot usually uses them), and with half the plots gone the model ties the story to the word list less.
- The language gains: V2 valid 0.4929 → 0.4608, the instruction stage's cost over the base (0.4201) falls from +17% to
  +10%. The answer bpb on full orders rises a little (+0.003), as expected: the model saw half as many plots.

## Decision

Rejected by the criterion set before the run: bad ending gains, but twist and the words lose beyond the threshold in
the studio order. The words are the studio's main request; a loss of 15 points in "all words at once" outweighs a
gain of 0.14 on one feature asked in a tenth of the orders. Run 2 of ADR-032 stays the reference instruction model.

## Consequences

- Bad ending in the studio order stays at 0.66 for now.
- The V2 gain is a separate finding: field dropout makes the instruction stage cost less language. It belongs to any
  later variant that keeps the words.
- A milder variant (only the plot left out, at a lower rate) could keep the bad-ending gain with a smaller word loss;
  it is a new fork and needs the author's decision.

## Data and commits

- Scripts: `scripts/prepare_instruct.py` (`--field-dropout`), `scripts/sft_fd.sh`
- Runs: `runs/sft-umolt32-ds-noFC-fd50-120M-s{0,1,2}`, `runs/sft_fd.chain.log`; data `instruct-v4096-w512-noFC-fd50` (HDD master, SSD working copy)
- Commits: a128189 (decision, data option, seeds chain), b744118 (results)
