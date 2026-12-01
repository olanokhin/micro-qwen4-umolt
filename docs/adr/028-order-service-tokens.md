# ADR-028. Orders made of service tokens

- **Status:** accepted
- **Date:** 2026-12-01
- **Decided by:** the author (an idea from micro-qwen3, ADR-002); measured on the whole TinyStoriesInstruct
- **Links:** builds on ADR-002, ADR-017, ADR-015
- **Branches:** order in words, as in micro-qwen3 (control); **order made of service tokens (chosen)**
- **Plan section:** `docs/plan.md`, B1, starting rule 1

## Context

The order for a story is assembled by the studio interface or the board page, not by a person. In micro-qwen3 it was
written in words from a template: "Write a short story. Use the words: quit, oak, gloomy. The story should have
dialogue, a plot twist." Each condition was split into text subtokens, and the model spent window and board time on
English phrases that nobody types by hand. For micro-qwen4 a block of service tokens outside the text vocabulary is
reserved in advance (4096 text tokens + `<|endoftext|>` + 31 free slots, 4128 in all; ADR-017). They take no part in
tokenizer training and are never split into pieces.

## Hypothesis

Each role, field and feature as one service token makes the order several times shorter, leaves more room in the
window for the answer and cuts the time to the first token on the board (each order token is a model pass, ~28 ms).

## Options

| Option | Order "words quit, oak, gloomy; dialogue; twist" |
|---|---|
| in words (control, micro-qwen3) | `Write a short story. Use the words: quit, oak, gloomy. The story should have dialogue, a plot twist.` |
| service tokens | `[WORDS] quit oak gloomy [FEATURES] [DIALOGUE] [TWIST]` |

Block layout (ids 4097–4127; 13 of 31 taken, 18 in reserve):

| Group | Tokens |
|---|---|
| roles | `[USER]`, `[ASSISTANT]`; end of the answer: `<|endoftext|>` (0), as for the base stories |
| task "retell in one sentence" | `[SUMMARIZE]` |
| fields | `[WORDS]`, `[FEATURES]`, `[PLOT]` (the dataset's Summary), `[SENTENCE]` (Random sentence) |
| features | `[DIALOGUE]`, `[BAD_ENDING]`, `[MORAL]`, `[TWIST]`, `[FORESHADOWING]`, `[CONFLICT]` |

The ordered words, the plot and the required sentence stay as text: this is content, not markup.

## How we tested

The whole TinyStoriesInstruct training set: 2,476,333 pairs (1,733,560 "write a story", 742,773 "retell"), from the
micro-qwen3 records on the HDD (`tinystories-instruct_3000000.jsonl`; the template is unambiguous, the fields were
parsed back without errors). The micro-qwen4 tokenizer (4096). Both options share one frame: 3 tokens (the user's
turn, the assistant's turn, the end of the answer). "Studio": the order the interface sends, only words and features
(1,334,694 pairs have them). Script `experiments/order-tokens/measure_orders.py`, result `orders.json`, 4 minutes.

## Results

Order length in tokens:

| Order | Option | mean | median | 95% | 99% | max |
|---|---|---|---|---|---|---|
| studio (words + features) | in words | 24.6 | 27 | 34 | 37 | 50 |
| | **service** | **5.7** | **6** | **9** | **10** | **15** |
| the dataset's whole order (+ plot, sentence) | in words | 68.0 | 66 | 102 | 119 | 205 |
| | **service** | **45.8** | **44** | **72** | **86** | **181** |
| "retell" (order = the story itself) | in words | 220.8 | 198 | 409 | 603 | 1874 |
| | service | 207.8 | 185 | 396 | 590 | 1861 |

| | studio: words → service | whole order: words → service |
|---|---|---|
| saving per order, mean | −18.9 tokens (−77%) | −22.2 tokens (−33%) |
| answer share of the pair | 87.5% → 95.6% | 73.4% → 80.0% |
| whole pair fits in the 512 window | 97.1% → 97.5% | 96.1% → 96.8% |

- The studio order is 4.3 times shorter. On the board this is ~19 fewer model passes before the first token: ~0.5 s
  at 35 tok/s.
- In the dataset every "write a story" pair has a plot (Summary): 36 text tokens on average, which service tokens do
  not compress. So the whole order shrinks only by a third.
- The 512 window gains almost nothing (+0.4–0.7 points): the answers are long, the window already holds 96–97% of the
  pairs. In micro-qwen3 with a 256 window the same switch gave 48.9% → 66.7% of the pairs.

## Decision

The order is assembled from service tokens by the layout above. The main gain: a short studio and board order (−77%),
less delay to the first token, the markup does not mix with the story text (a feature cannot "coincide" with a word
in the story). The 512 window stays (ADR-015).

## Consequences

- The fine-tuning data (ADR-029) is built from the dataset fields directly into service tokens, without English
  templates.
- The base did not learn the service token embeddings: they start from the mean embedding of their text parts (as in
  micro-qwen3).
- The per-instruction compliance metrics (ADR-031) measure each feature separately.
- 18 slots in reserve: story length, style, dialogue mode.

## Data and commits

- Script and result: `experiments/order-tokens/measure_orders.py`, `orders.json`, `measure.log`
- Data: `../micro-qwen3/data/raw/tinystories-instruct_3000000.jsonl`
- Commits: `5dfde81` measurement and decision
