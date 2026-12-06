# ADR-036. Replay of pretraining text in the instruction stage

- **Status:** accepted: replay 3 of 32 (the author, 2026-12-06); replay 10 of 32 out (the words lose)
- **Date:** 2026-12-05
- **Decided by:** the author ("B: 10% and 30% + the bonus", translated from Russian), after a reply by Andrezza Medeiros on her pocketchat model
- **Links:** builds on ADR-031, ADR-033, ADR-034, ADR-035
- **Branches:** dataset orders without replay (control, run 2 of ADR-032); **replay, 3 of 32 windows (chosen)**; replay, 10 of 32 windows (rejected: the words lose); orders without the plot (ADR-034, ADR-035, rejected: the words lose)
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

Three seeds each (ADR-033); at seed k all runs share the data order seed and the same 2,000 stories, studio order
(words and features). Gap ratio as mean ± std over seeds; threshold as in ADR-033.

Language and answers:

| bpb | control | replay 3 | replay 10 |
|---|---|---|---|
| V2 valid (base 0.4201) | 0.4929 ± 0.0052 (+17.3%) | **0.4371** ± 0.0001 (+4.0%) | **0.4281** ± 0.0001 (+1.9%) |
| answer, write | 0.3806 | 0.3827 | 0.3881 |
| answer, summarize | 0.3619 | 0.3692 | 0.3866 |

Studio order without the bonus (the rule's metrics):

| Metric | control | replay 3 | difference, threshold | replay 10 | difference, threshold |
|---|---|---|---|---|---|
| Dialogue | 0.87 ± 0.01 | 0.71 ± 0.08 | −0.16, 0.17 | 0.24 ± 0.35 | −0.63, 0.71 |
| BadEnding | 0.66 ± 0.05 | 0.63 ± 0.07 | −0.02, 0.13 | 0.66 ± 0.07 | +0.01, 0.14 |
| MoralValue | 0.89 ± 0.04 | 0.79 ± 0.13 | −0.10, 0.26 | 0.75 ± 0.09 | −0.14, 0.17 |
| Twist | 1.00 ± 0.04 | **0.68** ± 0.11 | **−0.32**, 0.22 | **0.57** ± 0.08 | **−0.43**, 0.16 |
| words found | 81.7 ± 1.0% | 79.8 ± 1.1% | −1.9, 2.1 | **76.4** ± 0.7% | **−5.3**, 2.1 |
| all words at once | 52.7 ± 2.2% | 48.6 ± 2.4% | −4.0, 4.9 | **42.6** ± 1.3% | **−10.1**, 4.4 |
| ended itself | 99.4% | 99.9% | +0.5, 0.2 | 99.9% | +0.5, 0.2 |

With the studio's bonus every run finds 99.8% of the words and all three in 99.4 to 99.6% of the stories; the feature
differences keep their sign (replay 3: twist −0.29, threshold 0.17; replay 10: twist −0.38, moral −0.15, both beyond).

- Twist: when asked, replay detects it as often as the control (0.98 against 0.88 at seed 0); the loss is entirely
  in the stories that did not ask for it (0.52 against 0.14). A check on 120 such stories of seed 0 (no twist, no
  dialogue asked, `runs/twistcheck_s0.json`): the detector flags a twist in 64 of replay 3 against 15 of the control,
  while "unexpected" appears in 5 and "suddenly" in 9 of them (control 0 and 18); the flagged stories read one by one
  have no twist. The detector (naive Bayes over word pairs, trained on the Instruct labels) reacts to
  the plain TinyStories style that replay brings back. The twist loss is the detector's, not the model's.
- Dialogue: quotes appear in 55 of those 120 stories for replay 3, 59 for replay 10, 26 for the control: replay writes
  dialogue unasked twice as often. Replay 10 also stops writing it when asked at two seeds (detected 0.39 and 0.36
  against 0.95). The dialogue switch weakens with replay; at rate 3 the loss stays under the threshold (every seed
  lower).
- Words: replay 3 is lower at every seed but under the thresholds; replay 10 loses beyond them, a metric without a
  detector.
- The language cost of the instruction stage falls from +17% to +4% (replay 3) and +2% (replay 10) over the base; the
  answers pay 0.002 bpb (write) at rate 3 and 0.008 at rate 10.

The bonus results of ADR-035 (studio order with the bonus, three seeds, control against words and features): words
found 99.8% and 99.8%, all words 99.4% and 99.4%; dialogue 0.90 and 0.87 (−0.03, threshold 0.03), bad ending 0.63
and **0.87** (+0.25, threshold 0.08), moral 0.89 and 0.95 (+0.05, 0.06), twist 0.99 and **0.80** (−0.20, 0.09). The
word loss that rejected ADR-035 disappears with the bonus. The bad ending gain and the twist loss both come mostly from
the stories that did not ask for the feature, the detector's weak side (reading of 34 stories with the bonus,
`runs/samples_bonus_s0.md`: the bad ending detector fired on 10 happy endings, the twist detector on 8 stories without a
twist, 6 of them of words and features). The bonus in the eval has no word-form FSM, so it inserts base forms ("ran
to the water and slip"), which the studio would inflect.

A reading after the results (2026-12-06, `runs/samples_replay3_s0.md`, 20 new orders with the bonus, seed 0, replay 3
against the control): asked features, replay 3 against the control, twist 4 of 4 against 1 to 2 of 4 (the control's
twists are weak or missing), bad ending 3 of 4 against 4 of 4, moral 4 of 4 both, dialogue 9 of 9 both. Unasked,
replay 3 adds dialogue in 3 of 4 orders without features (the control 2 of 4) and sometimes a moral or a twist. The
switches work when on; "off" is softer with replay. The language reads about the same, replay 3 a little smoother.

## Decision

Replay 10 of 32 is rejected: the words lose beyond the threshold (−10 points all words at once) and the dialogue
switch fails at two seeds. Replay 3 of 32 fails the pre-set rule on twist alone, and that loss is shown above to be the
detector's. The author accepted replay 3 of 32 on 2026-12-06 ("Yes, to the studio", translated from Russian),
after the reading of 20 orders above: `runs/sft-umolt32-rp3-120M-s0` is the studio model (8 bits, no QAT) and the base
of the board model (ADR-037). ADR-035 stays closed; the feature detectors are not rebuilt for this decision.

## Consequences

- The feature detectors of ADR-030 are not reliable on the models' stories for twist and bad ending, especially when
  the feature was not asked; a gap ratio that moves through its "not asked" half needs a reading of the stories before
  it decides anything.
- Replay at rate 3 is the instruction stage of the final model: the language cost falls to a quarter for 0.002 bpb of
  the answers. The cost: "off" switches are softer (unasked dialogue more often).

## Data and commits

- Scripts: `scripts/train.py` (`--replay`, `--replay-windows`), `scripts/instruct_eval.py` (`studio-bonus`),
  `scripts/sft_replay.sh`
- Runs: `runs/sft-umolt32-rp3-120M-s{0,1,2}`, `runs/sft-umolt32-rp10-120M-s{0,1,2}`; bonus evals
  `instruct_eval_bonus_n2000.json` of the control and the ADR-035 runs; checks `runs/twistcheck_s0.json`,
  `runs/samples_bonus_s0.md`
- Commits: 79fb767 (opened), d3e8d0b (results)
