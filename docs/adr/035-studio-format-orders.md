# ADR-035. Orders in the studio's format: words, features, sentence

- **Status:** proposed (three seeds running)
- **Date:** 2026-12-03
- **Decided by:** the author ("drop the plot and the summarization, keep words, features and the sentence", translated
  from Russian)
- **Links:** builds on ADR-031, ADR-032, ADR-033, ADR-034
- **Branches:** dataset orders with the plot and the summarize task (control, run 2 of ADR-032); **orders of the
  studio's fields only: words, the four features, the sentence; no plot, no summarize task (chosen)**; a plot field in
  the studio (rejected by the author: free text, no control over length or words, and it can contradict the features)
- **Plan section:** `docs/plan.md`, starting rules 4

## Context

The studio sends three words and four feature switches. The training orders almost always carry a plot (about 100% of
the write pairs) that the studio never sends, so the studio order is out of distribution: bad ending reaches 0.66 of
the dataset gap without the plot against 0.82 with it (ADR-032, three seeds). A plot field in the studio was
considered and rejected: it is free text, and a plot that says "happy end" contradicts a bad-ending switch. The
summarize task (30% of the pairs) has no use in the studio. The sentence field ("include this sentence") stays: it is
a fixed piece of text the model writes in verbatim, a request the studio can offer and check.

## Hypothesis

When the training orders are exactly the studio's fields, the studio order is in distribution: the features follow
better in the studio order (bad ending towards its with-plot value, as in ADR-034), and the budget of the summarize
pairs goes to stories. The risk is the words: in ADR-034 leaving the plot out of half of the orders cost 15 points of
"all words at once". If the plot carried the words into the story, leaving it out everywhere may cost as much or more.

## Options

| Option | What changes |
|---|---|
| dataset orders (control) | run 2 of ADR-032, `runs/sft-umolt32-ds-noFC-120M{,-s1,-s2}` |
| studio fields only (chosen) | `--drop-fields plot --tasks write`: no plot in any order, no summarize pairs, train and valid; write pairs left with no field at all stay as free stories (an empty order) |
| plot field in the studio | rejected by the author, see the context |

The sentence stays as the dataset has it: 30% of the write orders, median 10 words (p25 7, p75 13), always verbatim in
the story; only 14% have five words or fewer. The studio caps it at 12 words rather than five, so it asks for what the
model was trained on; short sentences are inside that range.

## How we test

- Data: `scripts/prepare_instruct.py --drop-features Foreshadowing,Conflict --drop-fields plot --tasks write`,
  `instruct-v4096-w512-studio`.
- Runs: `runs/sft-umolt32-studio-120M-s{0,1,2}`, the recipe of run 2 unchanged (120M window tokens, Muon 5e-4,
  AdamW 1e-3, loss on the answers only), `scripts/sft_studio.sh`.
- Metrics of ADR-030 on the same 2,000 stories per seed as the control (`instruct_eval.py --pick-from` the control's
  valid file), two kinds of order, both runs:
  - studio: words and features;
  - sentence: words, features and the dataset's sentence when the pair has one; new metric: the sentence found
    verbatim in the story (all, and five words or fewer). The control is measured on this kind too (it was trained
    with the plot always before the sentence).
- V2 valid for the language. The answer bpb is not compared: the orders differ.
- Rule of ADR-033. Accepted if the studio-order features gain or hold and the words do not lose beyond the threshold;
  a word loss beyond the threshold rejects it, as in ADR-034.

## Results

Running.

## Decision

Pending.

## Consequences

Pending.

## Data and commits

- Scripts: `scripts/prepare_instruct.py` (`--drop-fields`, `--tasks`), `scripts/instruct_eval.py` (`--pick-from`, the
  sentence order), `scripts/sft_studio.sh`
- Commits: 8dedc8d (decision, data and eval options, seeds chain)
