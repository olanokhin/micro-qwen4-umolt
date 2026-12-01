# ADR-020. N-gram layer: {2, 3}, table without weight decay

- **Status:** superseded by ADR-023
- **Date:** 2026-11-30
- **Decided by:** the selection threshold (the cause of the first grid's failure was searched for at the author's insistence)
- **Links:** builds on ADR-013, ADR-016, ADR-018; superseded by ADR-023
- **Branches:** no layer (control); {2, 3} with weight decay; {2, 3, 4} with weight decay; **{2, 3} without weight decay (chosen)**; {2, 3} full original recipe; {2, 3, 4} without weight decay
- **Plan section:** `docs/plan.md`, V5 (before the long run), B6, row 8 of table A

## Context

Qwen3.8-Flash-Next has an n-gram layer: 2- and 3-grams, 8 hash heads per order, 16 tables of ~20M rows × 160, Adam
without weight decay. For us the table can live only in flash: 16 MB minus the firmware and the 7.9 MB weight image
leaves ~6 MB (~390K rows of 16 dimensions in int8). Addressing is known in advance, a few rows are read per token.

Corpus measurement in our tokenizer (`experiments/ngram-corpus/measure.log`, 500,000 windows, 240M real tokens):

| | distinct | seen once | covered by the 64K / 256K / 1M most frequent | seen in held-out stories |
|---|---|---|---|---|
| 2-grams | 1.2M | 32% | 93.5% / 98.6% / 99.9% | 99.8% |
| 3-grams | 10.8M | 52% | 63.8% / 78.8% / 90.0% | 97.5% |
| 4-grams | 36.6M | 66% | 39.5% / 53.2% / 67.5% | 89.5% |

2-grams fit almost whole, 3-grams by half, 4-grams do not. A second hash head lowers collisions (3-grams, 256K rows:
72.1% clean hits with one head, 79.3% with two).

## Hypothesis

A table of frequent combinations within the flash budget will add "memory" to the model almost for free in speed,
as in the original.

## Options

| Option | Orders, rows per head | Flash | Table |
|---|---|---|---|
| A1 (control) | no layer | | |
| A2 | {2, 3}: 64K + 128K | 6.3 MB | AdamW, weight decay 0.1 |
| A3 | {2, 3, 4}: 32K + 64K + 64K | 5.2 MB | AdamW, weight decay 0.1 |
| A4 | {2, 3}: 64K + 128K | 6.3 MB | Adam without weight decay |
| A5 | A4 + EOT before the start of a story, gate sigmoid(sign·√), a size-4 convolution with dilation 3, key and value on Muon | 6.3 MB | without weight decay |
| A6 | {2, 3, 4}: 64K + 64K + 64K | 6.3 MB | without weight decay |

Everywhere the layer sits before the model's 2nd layer, 2 hash heads, 16 dimensions, hash with a power of two.

## How we tested

Base of ADR-016 and ADR-018: 5×192, NoPE, shared 192 + 24, 64×64 heads, Muon 2.5e-3, 120M, seed 0, without the
layer 0.4662. Threshold 0.002 (ADR-013). Grids `scripts/ngram1.sh` (A2, A3), `ngram2.sh` (A4, A5), `ngram3.sh`
(A6). Board: `generate` firmware, model A4 with 64×64 heads, int8 table in its own flash partition.

## Results

| Option | 40M | 80M | 120M | vs control | Run |
|---|---|---|---|---|---|
| A1 | 0.5712 | 0.5175 | 0.4662 | | `runs/muon-5x192-s192e24k2-2.5e-3` |
| A2 | 0.5687 | 0.5162 | 0.4666 | +0.0004 | `runs/ngram-5x192-muon-ng23` |
| A3 | 0.5732 | 0.5198 | 0.4703 | +0.0041 | `runs/ngram-5x192-muon-ng234` |
| **A4** | 0.5650 | 0.5127 | **0.4638** | **−0.0024** | `runs/ngram-5x192-muon-ng23-nowd` |
| A5 | 0.5685 | 0.5165 | 0.4679 | +0.0017 | `runs/ngram-5x192-muon-ng23-full` |
| A6 | 0.5669 | 0.5155 | 0.4667 | +0.0005 | `runs/ngram-5x192-muon-ng234-nowd` |

- First grid: A2 is ahead on the learning rate plateau, by the end of the decay the lead is gone. Claude wrote "not
  taking it". The author objected: in Qwen3.8 the same combination of MoE + table gives a result. A check against
  the code and the report found the cause: the table was in the common AdamW group with weight decay 0.1. A row gets
  a gradient only when its n-gram is in the batch, but decays at every step: by the end the rare rows are almost
  zeroed.
- Without weight decay (A4) the layer is ahead all the way and passes the threshold. The rest of the original recipe
  (A5) hurts.
- 4-grams without weight decay (A6: the author asked whether {2, 3} had been taken only because of space, Claude
  proposed a recheck, the author agreed) are better than the base on the plateau, but not by the end: the rows given
  to 4-grams are needed more by 3-grams.

Board (`experiments/board-bench/generate-ngram.log`): the C engine matches MLX (argmax 60/60). Layer off: 32.4 tok/s;
table mapped through the flash cache: 32.2 (−0.8%); through `esp_partition_read`: 31.9 (−1.7%). The layer costs
365 µs per token. Flash is 14.4 of 14.6 MB full.

## Decision

Layer {2, 3}, 384K rows, 6.3 MB, table on Adam without weight decay (`scripts/train.py` never decays the table any
more): −0.0024 against the base, −0.8% speed on the board. EOT, the √ gate, the convolution and Muon on the key and
value are not taken.

## Consequences

- The layer went into the base of the long run and of the short grids before it: key heads (ADR-021), GDN head
  shape (ADR-022).
- The long run with the layer (`scripts/long2.sh`, 514M) wiped out the gain: 0.4270 against 0.4264 without the
  layer. The layer is not taken; the decision and the lesson are in ADR-023.
- What stayed different from the original, on purpose: the table is tens of thousands of times smaller, 2 hash heads
  instead of 8, a row of 16 instead of 160, no hyper-connections. The number of hash heads, the place of the layer
  and 32 dimensions per row were not tested.

## Data and commits

- Scripts: `experiments/ngram-corpus/measure.py`, `scripts/ngram1.sh`, `scripts/ngram2.sh`, `scripts/ngram3.sh`
- Runs and logs: `runs/ngram-5x192-muon-*`, `runs/ngram1.log`…`ngram3.log`, `experiments/ngram-corpus/measure.log`,
  `experiments/board-bench/generate-ngram.log`
- Commits: `926b8ed` n-gram layer, corpus measurement, first grid; `97d5949` first grid result ("does not pay off");
  `a2030ce` table without weight decay, options of the original recipe, second grid; `9b346e5` the layer in the C
  engine and the firmware; `c72c798` result: without weight decay −0.0024, the rest of the recipe hurts, cost on the
  board 0.8%; `37f04ca` 4-grams without weight decay lose to {2, 3}; `6e82724` what is open before the long run with
  the layer
