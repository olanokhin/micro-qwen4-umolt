# ADR-029. Instruction data: whole Instruct pairs, clean held-out sets

- **Status:** accepted
- **Date:** 2026-12-01
- **Decided by:** the author (whole pairs, the official held-out files); the cleaning by the overlap measurement
- **Links:** builds on ADR-002, ADR-028
- **Branches:** random windows, as in the published micro-qwen3 (control); whole pairs without cleaning; **whole pairs, held-out stories removed from training, judged on the clean part (chosen)**
- **Plan section:** `docs/plan.md`, starting rules 2–3

## Context

The instruction stage trains on TinyStoriesInstruct on top of the base trained on TinyStories V2 (ADR-026). Lesson of
micro-qwen3: orders cut by random windows trained the answer together with its whole order on only 28% of the answer
tokens; whole pairs taught the model the features and the endings (ADR-002). Evaluation uses the official held-out
files of the dataset author, not our own split. The author asked whether the held-out stories of one dataset leak into
the training part of the other. By the dataset card, V2 is written by GPT-4 only, while Instruct is built on the first
version of TinyStories (GPT-3.5 and GPT-4).

## Hypothesis

V2 and Instruct partly share their stories. Then, after the instruction stage on Instruct, the bpb on V2 valid is too
low, and the base has already seen part of the Instruct held-out stories.

## Finding during the dataset analysis

Whole stories of the four official sets were compared (whitespace collapsed; an exact hash match, and a match of the
first 200 characters for near copies with another ending). Script `experiments/data-overlap/overlap.py`.

| Stories of the first set found in the second | exact | first 200 characters |
|---|---|---|
| V2 valid (27,630) in V2 train | 0 | 50 (0.18%) |
| Instruct valid (25,027) in Instruct train | 0 | 84 (0.34%) |
| **V2 valid in Instruct train** | **12,976 (47.0%)** | 12,977 |
| **Instruct valid in V2 train** | **13,383 (53.5%)** | 13,384 |
| Instruct train (2,476,333) in V2 train | 1,286,406 (52.0%) | 1,284,442 |

- Each official dataset is clean inside itself: its held-out stories never appear in its own training part.
- Across the two datasets half the stories are shared: Instruct holds the same GPT-4 stories as V2.
- **All base numbers in ADR-008 to ADR-026 are clean**: the base trained on V2 train only and was measured on V2 valid.
- Training on the whole Instruct train would show the model 47% of the V2 held-out stories, and V2 valid would stop
  being an honest check of the language after the instruction stage.
- The base has already seen 53.5% of the Instruct held-out stories (as texts, without orders), so the answer bpb on
  those is too low.

## Options

| Option | What changes |
|---|---|
| random windows (control, published micro-qwen3) | orders and answers cut by windows; loss everywhere |
| whole pairs, no cleaning | one whole pair at a time, loss on the answer; V2 valid leaks into training |
| whole pairs, cleaned | the same, without the pairs whose story is in V2 valid; Instruct judged on its clean part |

## How we built it

`scripts/prepare_instruct.py`, 5 minutes; master on the HDD
(`data/instruct-v4096-w512`), a working copy goes to `data-hot/` for
training.

- A pair is `[EOT] [USER] order [ASSISTANT] answer`; the next pair's `<|endoftext|>` (or the padding) is the target of
  the last answer token, so the answer ends as the base stories do. The order is made of service tokens (ADR-028).
- Two tasks, as in the dataset: write a story (`[WORDS] [FEATURES] ... [PLOT] [SENTENCE]`, the fields the record has)
  and summarize (`[SUMMARIZE] story`, the answer is the one-sentence summary).
- Pairs are packed whole into windows of 512 like the base data, each starting with `<|endoftext|>` (the story mask of
  the base resets there). The trainer puts the loss on the answer only: targets from `[ASSISTANT]` to the closing
  `<|endoftext|>`, derived from the tokens, no mask file.
- Train: pairs whose story is in V2 valid are dropped.
- Valid: the whole official `TinyStories-Instruct-valid.txt`, every pair flagged `clean` when its story is not in V2
  train.

## Results

| | pairs | tokens |
|---|---|---|
| Instruct train records | 2,476,333 | |
| dropped: story in V2 valid | 12,976 (0.5%) | |
| dropped: longer than the window 512 | 77,751 (3.1%) | |
| **kept for training** | **2,385,606** | **573,983,658** (answers 350,691,405, 61%) |
| windows of 512 | 1,226,234 | fill 91.2% |
| Instruct valid records | 25,027 | |
| fit the window | 24,212 | |
| **clean (story not in V2 train)** | **11,617** | |

Before the length filter: 1,724,428 "write" pairs and 738,929 "summarize" pairs.

## Decision

Train on the cleaned whole pairs. V2 valid stays the check of the language after the instruction stage. Instruction
following and the answer bpb are measured on the official Instruct valid: the conclusions on the clean part
(11,617 pairs), the whole file only for comparison with other work.

## Consequences

- The instruction stage is about as long as the base (574M tokens against 514M): QAT and the no-QAT branch (ADR-030)
  can use a part of it.
- 52% of the Instruct training stories are already known to the base; this stage mostly teaches the order, not new
  stories.
- Near copies (the first 200 characters) are rare and are not removed.
- The SSD has little free space: the working copy (1.2 GB) replaces the base copy in `data-hot/` while this stage runs.

## Data and commits

- Scripts: `experiments/data-overlap/overlap.py` (overlap.json, overlap.log), `scripts/prepare_instruct.py`
- Data: `data/instruct-v4096-w512` (meta.json, the build log next to it)
- Commits: `4a3ad0c` overlap measurement and the proposal; `ff80419` data build and the English ADRs
