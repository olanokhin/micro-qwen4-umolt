# ADR-002. Starting rules from the micro-qwen3 lessons

- **Status:** accepted
- **Date:** 2026-11-28
- **Decided by:** the author (the rules were written down at the author's request from the micro-qwen3 lessons)
- **Branches:** micro-qwen3 settings as they are (control); **starting rules from the lessons (chosen)**
- **Plan section:** `docs/plan.md`, "Starting rules", table B, rows 1–4

## Context

micro-qwen3 was trained and released, but the review found mistakes that cost quality from day one
(`../micro-qwen3/journal/micro-qwen3-lessons-learned.md`):

- slicing into random windows from the stream: 99.4% of the windows started in the middle of a story, the model saw
  a whole story in only 36% of the windows;
- the orders were cut the same way: only 28% of the answer tokens were trained with the whole order visible;
- one run on seed 0 gave 43% verb agreement, five other seeds from 2% to 41%: the conclusion had to be withdrawn;
- width 112 was padded with zeros to 128 in every 4-bit row: 14% extra reading;
- three service tokens took places inside the 4096 vocabulary.

On 27 November the author decided not to fix micro-qwen3 but to start a new model: "to start from scratch without
the beginner's mistakes" (translated from Russian). The author's argument: the mistakes came not from not knowing
the answers, but from not knowing these questions existed.

## Hypothesis

If the rules are fixed before the first line of code, the new model will not repeat the mistakes in data, testing
and sizes.

## Options

| Option | What changes |
|---|---|
| micro-qwen3 settings (control) | random windows of 256, service tokens inside the vocabulary, conclusions on one seed |
| Starting rules | 8 rules from the lessons, before choosing the architecture (below) |

## How we tested

Each rule rests on a micro-qwen3 measurement from the lessons file, not on a new grid:

| Rule | What it rests on (micro-qwen3) |
|---|---|
| 1. Vocabulary 4096 + a block of 32 service tokens outside it (4128), the order made of service tokens | the long form of an order is 84 tokens, the service one 60; 66.7% of pairs fit whole instead of 48.9% |
| 2. Window 512, only whole documents and whole pairs, testing on the official files | 3×128 on whole stories 0.567 bpb against 0.597 with the old slicing; with window 256, 20.6% of stories do not fit, with 512 only 2.2% |
| 3. The full TinyStories V2 and TinyStoriesInstruct corpora, filtered by the window | the full corpora give more than widening the model, but only with the right slicing |
| 4. Two branches from one base: QAT for the board (4 bits), no QAT for the studio (8 bits) | without QAT it is better in 8 bits (0.547 against 0.570), with QAT better in 4 bits (0.589 against 0.623) |
| 5. Sizes are multiples of 32 and 16 | width 112 gave 14% extra reading |
| 6. Speed on the board with random weights first, training after | the board speed is set by the bytes of weights per token |
| 7. A conclusion about the model: at least 3 seeds and an honest zero level | agreement 43% on one seed, 2–41% on the others |
| 8. Measure abilities without crutches | the word bonus, the automaton and the penalty treated the symptom, not the cause |

## Results

How the rules were carried out in micro-qwen4 by 1 December:

| Rule | What came out |
|---|---|
| 1 | vocabulary 4128 (`vocab_size` in `runs/*/config.json`); the vocabulary grid confirmed 4096 (ADR-017) |
| 2 | 2.67M of 2.72M V2 stories whole in windows of 512, 514M tokens (`44616dc`); with vocabulary 4096, 98.3% of stories and 96.6% of pairs fit (`experiments/data-fit/fit_window_vocab.log`); the window was confirmed (ADR-015) |
| 3 | the base trains on the full V2; TinyStoriesInstruct and whole pairs not used yet |
| 4 | postponed: QAT only for the final base, after the loops (ADR-024) |
| 5 | widths 128, 192, 256, heads 64 and 32, vocabulary 4128 = 129 × 32 |
| 6 | the learning rate grid (28 November) ran before the layout measurement on the board (29 November, `55e8415`): per the "Order" section, the board goes in parallel with training |
| 7 | the base on 3 seeds: 0.5217 ± 0.0007 (`d13964b`); for selection the rule was softened to a threshold of 0.002 on one seed (ADR-013) |
| 8 | story metrics without crutches have not been measured in micro-qwen4 yet |

## Decision

The eight rules were written into the plan before the architecture and apply to all grids. The main reason: it is
cheaper to ask the questions once before training than to retrain the model later.

## Consequences

- Window 512 and whole documents set the data format of all runs; the KV cache of window 512 is part of the board's
  SRAM budget.
- Rule 7 makes every grid three times as many runs, so a threshold based on seed noise was introduced for selection
  (ADR-013).
- Rules 4 and 8 wait for fine-tuning: QAT and the order checks are still ahead.

## Data and commits

- Sources: `../micro-qwen3/journal/micro-qwen3-lessons-learned.md`, `experiments/data-fit/fit_window_vocab.log`
- Scripts: `scripts/prepare_data.py`, `scripts/seeds.sh`
- Commits: `18b8035` the micro-qwen4 plan with the starting rules (27 November, late evening); `84c1791` table B,
  rows 1–4 (28 November); `44616dc` data as whole stories in windows of 512; `d13964b` the base on 3 seeds.
  In the micro-qwen3 repository: `2d0c367` lessons, `8e96b5c` the list of questions before training and the
  whole-pair measurement.
