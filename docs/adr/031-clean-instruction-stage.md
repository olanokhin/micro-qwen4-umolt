# ADR-031. Instruction stage without QAT first

- **Status:** accepted
- **Date:** 2026-12-01
- **Decided by:** the author (no QAT until the model is shown to learn the orders in full precision)
- **Links:** builds on ADR-024, ADR-026, ADR-029, ADR-030
- **Branches:** instruction stage with QAT from the start, as micro-qwen3 (control); **instruction stage in full precision first, QAT later on top of it (chosen)**; **orders with the fields as in the dataset, to find the ceiling (chosen)**; field dropout (only if a run shows the need)
- **Plan section:** `docs/plan.md`, starting rules 4

## Context

micro-qwen3 trained the instruction stage with 4-bit QAT from the start for the board branch. Then a weak result can
come from the data, the order format or the rounding, and nobody can tell which. The author decided to first show that
the model learns the orders at all in full precision; QAT for the board comes after, as a separate fork, on top of the
result. The full-precision model is also the studio branch (8 bits without QAT, ADR-002).

## Hypothesis

The final base (U-MoLT 3+2, ADR-026) learns to follow the service-token orders from the cleaned whole pairs
(ADR-029) in a fraction of the 574M tokens; the gap "requested against not requested" approaches the dataset's.

## Options

The fork to decide before the run: the dataset gives a plot (Summary) with every "write" pair, so trained on the
fields as they are, the model never sees the order the studio sends (words and features only).

| Option | What changes |
|---|---|
| fields as in the dataset | every "write" order has its plot; studio orders are out of the training distribution |
| field dropout | the plot and the sentence are each left out at random (half of the time) when the pairs are built; the model sees studio-like orders too |

The author's choice (2026-12-01): train on the fields as they are, to find the ceiling of what the model can learn.
The full orders show the ceiling; the studio orders (never seen in training) show how far it carries over. Field
dropout comes only for what the model then fails to follow, in a second run.

## How we will test

- Start: `runs/long-moe-s192e24-h32-muon-umolt32` (0.4201), config and weights (`--base-run`).
- `scripts/train.py --answer-only --init-service`: loss on the answers only; the 13 service-token embeddings start
  from the mean embedding of their names' text tokens.
- Recipe: Muon 5e-4 and AdamW 1e-3 (a fifth of the base peaks), 100 warmup steps, 40% "1 - sqrt" decay, batch 32,
  120M window tokens (about a fifth of the set), loop forcing as in the base.
- During the run: the answer bpb of 1,000 clean "write" pairs; at the end the V2 valid bpb (the language) and the
  metrics of ADR-030 on both kinds of order.
- Zero level: the same metrics of the base before the stage.

## Results

Run 1, `runs/sft-umolt32-ds-120M`: 120M window tokens, 49 minutes. Metrics of ADR-030 on 600 clean "write" pairs of
the Instruct valid, against the zero level (the base before the stage).

| Metric | base, full | tuned, full | base, studio | tuned, studio |
|---|---|---|---|---|
| answer bpb, write (clean, 4,000 pairs) | 0.5777 | **0.3804** | | |
| answer bpb, summarize (clean, 3,415 pairs) | 1.052 | **0.3626** | | |
| words found (chance) | 43.7% (1.7%) | 76.8% (2.7%) | 33.5% (1.6%) | **80.6%** (1.9%) |
| all words at once | 7.4% | 43.6% | 5.1% | **51.0%** |
| ended itself | 99.0% | 99.2% | 94.0% | 99.7% |

The feature map: detection rate when requested / when not requested, and in brackets the model's gap divided by the
dataset's gap (1.0 = as the dataset's own stories, 0 = does not hear the feature).

| Feature | requested of 600 | base, full | tuned, full | base, studio | tuned, studio |
|---|---|---|---|---|---|
| Dialogue | 245 | 78/70 (0.10) | 87/17 (**0.90**) | 74/78 (−0.04) | 95/30 (**0.84**) |
| BadEnding | 60 | 37/24 (0.16) | 92/25 (**0.85**) | 30/25 (0.06) | 72/23 (0.63) |
| MoralValue | 57 | 49/31 (0.23) | 91/21 (**0.91**) | 4/8 (−0.06) | 67/4 (**0.82**) |
| Twist | 22 | 0/1 (−0.01) | 36/10 (0.36) | 5/1 (0.05) | 91/16 (**1.01**) |
| Foreshadowing | 51 | 55/45 (0.26) | 53/33 (0.51) | 61/58 (0.07) | 45/28 (0.42) |
| Conflict | 58 | 69/60 (0.19) | 78/51 (0.58) | 52/42 (0.22) | 43/30 (0.28) |

The language after the stage: V2 valid bpb 0.4931 (4,000 stories) against the base's 0.4201 (5,000 stories), +17%.

- The hypothesis holds: in a fifth of the instruction set the model learns the orders in full precision. The
  answer bpb falls by a third (write) and by two thirds (summarize); the words found go from 34–44% to 77–81%, all the
  words at once from 5–7% to 44–51%.
- Dialogue, bad ending and moral are heard close to the dataset (0.82–0.91 of its gap, with the plot in the order).
- Foreshadowing and conflict are heard weakly (0.28–0.58). These are also the two weakest detectors (AUC 0.77 and
  0.80); the normalization by the dataset's gap takes the detector into account, so the weakness is the model's.
- Twist on 600 stories was not settled (22 requests); the 2,000-story check below settles it.

The same run on 2,000 clean "write" pairs (`instruct_eval_n2000.json`), the gap ratio with its standard error:

| Feature | requested of 2,000 | tuned, full | tuned, studio |
|---|---|---|---|
| Dialogue | 823 | 86/19 (0.87 ± 0.02) | 96/30 (0.84 ± 0.02) |
| BadEnding | 208 | 90/26 (0.83 ± 0.03) | 68/24 (0.57 ± 0.04) |
| MoralValue | 185 | 91/20 (0.93 ± 0.03) | 70/3 (0.87 ± 0.04) |
| Twist | 80 | 40/10 (0.41 ± 0.07) | 80/16 (0.85 ± 0.06) |
| Foreshadowing | 183 | 58/33 (0.63 ± 0.10) | 46/27 (0.49 ± 0.10) |
| Conflict | 200 | 77/51 (0.57 ± 0.07) | 48/28 (0.42 ± 0.08) |

Words found 74.9% (full) and 80.6% (studio), all words 40.9% and 50.6%, chance 2.4–2.5%; ended itself 99.4% and
99.8%.

- Strong: dialogue, moral (0.84–0.93 in both orders), bad ending with the plot (0.83).
- Weak in both orders: foreshadowing (0.49–0.63) and conflict (0.42–0.57).
- Twist depends on the order: 0.85 without the plot, 0.41 with it. The plot of a twist story usually does not say
  "twist", and the model follows the plot; the bad ending is the opposite (the plot names the sad end).
- The studio order was never seen in training and still works, for the words better than the full one: without the
  plot the model has nothing to copy and builds the story around the words. The bad ending is heard worse without the
  plot (0.63 against 0.85): with the plot the ending is already in the order.
- The V2 valid loss rose by 17%. Part of it is likely the format: after `<|endoftext|>` the tuned model expects an order, so
  the first tokens of a plain story cost more; how much is format and how much is forgotten language is not measured.
  For the studio this does not matter (it always sends an order); for a plain-story mode it would.

## Decision

Accepted: the instruction stage goes in full precision first; the model learns the orders without QAT. Run 1
(`runs/sft-umolt32-ds-120M`) is the reference for the next steps: the weak features are the candidates to drop
(the next ADR: foreshadowing and conflict), and the QAT branch is measured against this run.

## Data and commits

- Scripts: `scripts/train.py` (instruction options), `scripts/instruct_eval.py`
- Commits: 608f442 (trainer options), c4acea1 (run chain `scripts/sft1.sh`), f55e08a (results)
