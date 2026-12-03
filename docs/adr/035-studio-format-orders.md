# ADR-035. Orders in the studio's format: three words and four switches

- **Status:** rejected (step 1, three seeds: bad ending and the language gain, the words and dialogue lose)
- **Date:** 2026-12-03
- **Decided by:** the author ("keep only the words and the features as switches"; the empty orders and the two steps approved; translated from Russian)
- **Links:** builds on ADR-031, ADR-032, ADR-033, ADR-034
- **Branches:** dataset orders with the plot, the sentence and the summarize task (control, run 2 of ADR-032); **words and features only, no plot, no sentence, no summarize task (chosen)**; words, features and the sentence (first version of this ADR, withdrawn by the author before training); a plot field in the studio (rejected by the author: free text, no control over length or words, it can contradict the features)
- **Plan section:** `docs/plan.md`, starting rules 4

## Context

The studio sends three words and four feature switches. The training orders almost always carry a plot (about 100% of
the write pairs) that the studio never sends, so the studio order is out of distribution: bad ending reaches 0.66 of
the dataset gap without the plot against 0.82 with it (ADR-032, three seeds). A plot field in the studio was
considered and rejected: it is free text, and a plot that says "happy end" contradicts a bad-ending switch. The
summarize task (30% of the pairs) has no use in the studio.

The sentence field ("include this sentence") was kept in the first version of this ADR and withdrawn before any
training. The control writes the sentence in verbatim in only 16 to 17% of the stories when the order has no plot
(2,000 stories per seed, below), it is free text again, and the dataset's sentences are long (median 10 words; only
14% have five words or fewer) while the studio would ask for short ones.

## Hypothesis

When the training order is exactly the studio's (three words and the switches), the studio order is in distribution:
the features follow better (bad ending towards its with-plot value, as in ADR-034), and the budget of the summarize
pairs goes to stories. The risk is the words: in ADR-034 leaving the plot out of half of the orders cost 15 points of
"all words at once". If the plot carried the words into the story, leaving it out everywhere may cost as much or more.

## Options

| Option | What changes |
|---|---|
| dataset orders (control) | run 2 of ADR-032, `runs/sft-umolt32-ds-noFC-120M{,-s1,-s2}` |
| words and features only (chosen) | `--drop-fields plot,sentence --tasks write`: train and valid |
| words, features, sentence | withdrawn, see the context |
| plot field in the studio | rejected, see the context |

What the orders hold after the drop (valid write pairs, the train set has the same shares): words and features 38%,
words only 28%, features only 10%, empty 24%. The words are always three, as in the studio. The empty orders (pairs
whose order had only a plot or a sentence) stay as free stories: the studio never sends one, but they keep plain
storytelling in the stage, which may hold back the loss of language (ADR-031: V2 valid +17%). Approved by the author.

Two steps (approved by the author): step 1 compares the format at the control's budget (120M window tokens, about a
fifth to a third of the set); if it wins, step 2 runs the winner over the whole set, three seeds.

## How we test

- Data: `scripts/prepare_instruct.py --drop-features Foreshadowing,Conflict --drop-fields plot,sentence --tasks write`,
  `instruct-v4096-w512-wf`.
- Runs: `runs/sft-umolt32-wf-120M-s{0,1,2}`, the recipe of run 2 unchanged (120M window tokens, Muon 5e-4, AdamW
  1e-3, loss on the answers only), `scripts/sft_wf.sh`.
- Metrics of ADR-030 on the same 2,000 stories per seed as the control (`instruct_eval.py --pick-from` the control's
  valid file), the studio order (words and features), which is now also the training order. Measured without the
  studio's word bonus, as every run before.
- V2 valid for the language. The answer bpb is not compared: the orders differ.
- Rule of ADR-033. Accepted if the features in the studio order gain or hold and the words do not lose beyond the
  threshold; a word loss beyond the threshold rejects it, as in ADR-034.

## Results

The control on the sentence order (words, features and the dataset's sentence, no plot; measured with
`scripts/sft_studio.sh` before the sentence was withdrawn): the sentence is found verbatim in 16.2%, 17.1% and 16.2% of
the stories that asked for one (616, 568, 576 stories), 23 to 33% for sentences of five words or fewer.

Step 1, three seeds each (ADR-033); at seed k both runs on the same data order seed and the same 2,000 stories,
studio order (words and features). Gap ratio as mean ± std over seeds; threshold as in ADR-033.

| Feature | control | words and features | difference | per seed | threshold | counts |
|---|---|---|---|---|---|---|
| Dialogue | 0.87 ± 0.01 | **0.80** ± 0.01 | **−0.07** | −0.07, −0.06, −0.08 | 0.04 | **loss** |
| BadEnding | 0.66 ± 0.05 | **0.82** ± 0.03 | **+0.16** | +0.14, +0.19, +0.16 | 0.09 | **gain** |
| MoralValue | 0.89 ± 0.04 | 0.93 ± 0.02 | +0.04 | +0.10, +0.00, +0.02 | 0.08 | no |
| Twist | 1.00 ± 0.04 | 0.90 ± 0.05 | −0.10 | −0.04, −0.13, −0.12 | 0.11 | no (lower at every seed) |

| Metric | dataset stories | control | words and features | difference | threshold |
|---|---|---|---|---|---|
| words found | 97.9% | 81.7 ± 1.1% | **72.9** ± 0.8% | **−8.9 points** | 2.1 |
| all words at once | 93.8% | 52.7 ± 2.2% | **36.5** ± 1.3% | **−16.2 points** | 4.4 |
| ended itself | | 99.4 ± 0.1% | 99.8 ± 0.2% | +0.3 points | 0.3 |
| mean length, tokens | 177 | 164 | 181 | +17 | |

| bpb | control | words and features |
|---|---|---|
| V2 valid | 0.4929 ± 0.0052 | **0.4493** ± 0.0008 |

The dataset column is the dataset's own stories for the same picks (the three seeds agree within 0.2 points).

- Bad ending gains beyond the threshold, as predicted: 0.66 → 0.82, its with-plot value, higher at every seed.
- The words lose far beyond the threshold, as much as with field dropout (ADR-034: 73.4% and 37.6%): leaving the plot
  out of half of the orders cost as much as leaving it out of all of them. Training with the plot makes the model use
  the words better even when the plot is absent at generation. Not explained here.
- Dialogue loses beyond the threshold (0.87 → 0.80); twist is lower at every seed, just under the threshold.
- The language gains most of any instruction run so far: V2 valid 0.4929 → 0.4493, the stage's cost over the base
  (0.4201) falls from +17% to +7%.
- Data: the set has 346M train tokens (1.69M pairs, 737K windows) against 574M for the control; 120M window tokens are
  about a third of it.

## Decision

Rejected by the criterion set before the run: the words lose beyond the threshold (all words at once −16 points), and
dialogue loses too. Step 2 (the whole set) is not run. Run 2 of ADR-032 stays the reference instruction model.

## Consequences

- Two runs now say the same: orders without the plot in training cost the words about 16 points of "all words at
  once", whatever the share. The gains (bad ending, language) come with that cost every time.
- All measurements here are without the studio's word bonus. The studio adds it, so the product's word gap between the
  two models is not known; measuring both with the bonus is a possible next fork and needs the author's decision.
- The language gain (+7% over the base against +17%) is the largest so far and is a reason to look again at a format
  without the plot if the word loss can be closed.

## Data and commits

- Scripts: `scripts/prepare_instruct.py` (`--drop-fields`, `--tasks`), `scripts/instruct_eval.py` (`--pick-from`, the
  sentence order), `scripts/sft_studio.sh` (the withdrawn version; only its control measurement ran), `scripts/sft_wf.sh`
- Runs: `runs/sft-umolt32-wf-120M-s{0,1,2}`, `runs/sft_wf.chain.log`; data `instruct-v4096-w512-wf` (HDD master, SSD
  working copy)
- Commits: 8dedc8d (first version, data and eval options), d2896d1 (words and features only), 078ff3a (results)
