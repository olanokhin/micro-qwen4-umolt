# ADR-031. Instruction stage without QAT first

- **Status:** proposed (run 1 going: the fields as in the dataset)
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

Not yet.

## Decision

Proposed. Run 1: `runs/sft-umolt32-ds-120M`, fields as in the dataset.

## Data and commits

- Scripts: `scripts/train.py` (instruction options), `scripts/instruct_eval.py`
- Commits: will be
