# ADR-036. Replay of pretraining text in the instruction stage

- **Status:** proposed (two rates, three seeds each, running)
- **Date:** 2026-12-05
- **Decided by:** the author ("B: 10% and 30% + the bonus", translated from Russian), after a reply by Andrezza Medeiros on her pocketchat model
- **Links:** builds on ADR-031, ADR-033, ADR-034, ADR-035
- **Branches:** dataset orders without replay (control, run 2 of ADR-032); **replay, 3 of 32 windows (chosen)**; **replay, 10 of 32 windows (chosen)**; orders without the plot (ADR-034, ADR-035, rejected: the words lose)
- **Plan section:** `docs/plan.md`, starting rules 4

## Context

The instruction stage costs the language: V2 valid 0.4201 for the base, 0.4929 after run 2 (+17%). Both runs that cut
this cost changed the orders (the plot left out of half of them, ADR-034, +10%; out of all of them, ADR-035, +7%), and
both lost about 16 points of "all words at once". Andrezza Medeiros tried the held-out check of this project on her
pocketchat model and reported that mixing pretraining text into every step cut her cost from about 5% to about 3% (10%
of the loss) and under 2% (30%), with the chat loss unharmed. Replay leaves the orders as they are, so the plot that
carries the words stays.

The studio adds a bonus to the ordered words (tensorlupa `engine/microqwen.c`, `mq_wb_step`), and every word measurement
so far was without it, so the product's word gap between the formats is unknown. This ADR measures it too.

## Hypothesis

Replay cuts the language cost of the instruction stage without touching the words and the features, since the orders
and the answers stay the same; the cost falls further with the higher rate, and the instruction metrics hold at both.

## Options

| Option | What changes |
|---|---|
| no replay (control) | run 2 of ADR-032, `runs/sft-umolt32-ds-noFC-120M{,-s1,-s2}` |
| replay 3 of 32 (chosen) | every batch of 32 windows: 29 from the instruction set, 3 from the base pretraining set |
| replay 10 of 32 (chosen) | the same with 10 base windows |

The rate is a share of the windows of every batch (9.4% and 31% of the compute), inside the control's 120M window
tokens, so the budget is equal. The replay windows carry the loss on the whole story, the instruction windows on the
answers only (56% of their tokens in the smoke test, 92% of the replay windows'), so the replay share of the loss is
higher: about 14% and 43%. The base windows are the TinyStories V2 train set the base learned from
(`ts2-v4096-w512/train.bin`); the V2 valid stories stay held out. Each seed reads its own replay order (data seed 1000 +
the seed).

## How we test

- Data: the control's `instruct-v4096-w512-noFC` unchanged, `--replay data-hot/ts2-v4096-w512 --replay-windows 3|10`.
- Runs: `runs/sft-umolt32-rp3-120M-s{0,1,2}`, `runs/sft-umolt32-rp10-120M-s{0,1,2}`, the recipe of run 2 otherwise
  unchanged; `scripts/sft_replay.sh`.
- Metrics of ADR-030 on the same 2,000 stories per seed as the control, the studio order (words and features), without
  and with the studio's word bonus (`instruct_eval.py --kinds studio-bonus`: base 2, tau 100, start 0.5, the studio
  defaults, without its word-form FSM); V2 valid; answer bpb (the same orders as the control, so comparable).
- The bonus measurement also for the control and the ADR-035 runs (`instruct_eval_bonus_n2000.json`).
- Rule of ADR-033. A rate is accepted if V2 valid gains beyond the threshold and nothing in the studio order (features,
  words found, all words at once, without the bonus) loses beyond it. If both rates pass, the author picks between them.
  The bonus results of ADR-035 are reported here; whether they reopen that format is the author's decision.

## Results

Pending.

## Decision

Pending.

## Consequences

Pending.

## Data and commits

- Scripts: `scripts/train.py` (`--replay`, `--replay-windows`), `scripts/instruct_eval.py` (`studio-bonus`),
  `scripts/sft_replay.sh`
