# ADR-030. Instruction metrics: every instruction measured on its own

- **Status:** accepted
- **Date:** 2026-12-01
- **Decided by:** the author (a metric for each instruction, no crutches); the detectors by their accuracy on the official valid
- **Links:** builds on ADR-028, ADR-029
- **Branches:** answer bpb only (control); quotes for dialogue only, as in micro-qwen3; **bpb + words + ending + a detector per feature, requested against not requested (chosen)**
- **Plan section:** `docs/plan.md`, starting rules 7–8

## Context

The instruction stage must be judged by what it is for: does the model hear the order. In micro-qwen3 the answer bpb
barely moved while the model learned to write dialogue on request and to end its stories (the requested words and the
features are a few tokens out of two hundred), so bpb alone does not show it. micro-qwen3 measured only the words, the
ending and dialogue (a quote mark). Four of the six features (bad ending, moral, twist, foreshadowing, conflict) cannot
be found by a rule.

## Hypothesis

A linear detector per feature, trained on the dataset's own labels, separates stories with and without the feature
well enough to compare "requested" with "not requested", if its accuracy is checked on the official valid first.

## Options

| Option | What it sees |
|---|---|
| answer bpb only (control) | how well the answer is predicted; not whether the order is followed |
| micro-qwen3 metrics | words, ending, dialogue by a quote mark |
| chosen | answer bpb per task, words, ending, and every feature by a detector, requested against not requested |

## How we tested

Detectors (`experiments/instruct-eval/features.py`, 1 minute): naive Bayes log-count ratios over hashed word unigrams
and bigrams, one per feature; trained on 360,000 labelled "write" stories of Instruct train (a record that lists at
least one feature; positive when the feature is listed), the threshold set on 40,000 held-out ones for the best
balanced accuracy, then judged on the 9,492 labelled stories of the official Instruct valid.

The metrics (`scripts/instruct_eval.py`), on the clean pairs of the Instruct valid (ADR-029):

1. Answer bpb by teacher forcing: the answer and its closing `<|endoftext|>` given the order, "write" and
   "summarize" apart, 4,000 clean pairs each.
2. Generation from the order, 600 clean "write" pairs with words or features, sampling as the studio (temperature 0.6,
   top-k 40, min-p 0.02), at most 320 new tokens, one pass per token as on the board. Two kinds of order: "full" (the
   fields of the dataset pair: words, features, plot, sentence) and "studio" (words and features only, as the studio
   and the board page send it). Per kind:
   - words: share of requested words found (the word or a longer form), all of them at once, and the chance level
     (the words of another pair counted in this story);
   - ended itself: `<|endoftext|>` within 320 tokens;
   - per feature: share of stories where the detector fires when the feature was requested and when it was not.
     The reference is the same pair of rates on the dataset's own stories.

## Results

Detectors on the official Instruct valid:

| Feature | requested in valid | AUC | balanced accuracy | fires when requested | fires when not |
|---|---|---|---|---|---|
| Dialogue | 71.6% | 0.935 | 0.886 | 88.4% | 11.3% |
| BadEnding | 13.3% | 0.959 | 0.892 | 91.7% | 13.3% |
| MoralValue | 14.2% | 0.946 | 0.883 | 86.2% | 9.6% |
| Twist | 15.2% | 0.951 | 0.873 | 88.1% | 13.6% |
| Foreshadowing | 12.5% | 0.766 | 0.698 | 62.1% | 22.6% |
| Conflict | 12.7% | 0.803 | 0.731 | 76.0% | 29.8% |

- Dialogue, bad ending, moral and twist are detected well (AUC 0.93–0.96). Foreshadowing and conflict are weaker:
  good enough for the gap "requested against not requested", not for absolute shares.
- The dataset's own stories set the ceiling: for dialogue the gap is 88.4% against 11.3%.

The zero level (the base before the instruction stage, `runs/long-moe-s192e24-h32-muon-umolt32/instruct_eval.json`),
600 clean "write" pairs:

| Metric | full order | studio order |
|---|---|---|
| answer bpb, write / summarize (clean) | 0.5777 / 1.052 | |
| words found (chance) | 43.7% (1.7%) | 33.5% (1.6%) |
| all words at once | 7.4% | 5.1% |
| ended itself | 99.0% | 94.0% |
| feature gap / dataset gap, from 6 features | −0.01 to 0.26 | −0.06 to 0.22 |

- The base never saw an order: it writes a story, picks up some of the words from the context and ignores the
  features (the service tokens have untrained embeddings). This is the floor for ADR-031.
- The metrics separate the floor from the tuned model clearly (ADR-031): the method works.

## Decision

Accepted: these metrics for every instruction-stage run and every quantized branch. A model hears a feature when the
detection rate with the request is well above the rate without it; the dataset's gap is the ceiling.

## Consequences

- Every run of ADR-031 and of the later QAT branches gets `instruct_eval.json` next to its weights.
- The detectors are frozen (`features.npz`): the numbers stay comparable between runs.
- Without the plot in the order (studio) the model has less to go on than with it: both kinds are reported.

## Data and commits

- Scripts: `experiments/instruct-eval/features.py` (features.npz, features.json, features.log), `scripts/instruct_eval.py`
- Commits: 608f442 (metrics), f55e08a (results)
