# ADR-019. Keep the whole expert pool, all 24

- **Status:** accepted
- **Date:** 2026-11-30
- **Decided by:** the author (set the rule in advance), applied from the measurement on the long model
- **Links:** builds on ADR-016, ADR-018
- **Branches:** **all 24 (control) (chosen)**; keep 22 by REAP; keep 20; keep 16; keep 14; keep 12 with finetune
- **Plan section:** `docs/plan.md`, V7 (expert pruning)

## Context

The author noticed a trend: MoE models are trained with a surplus of experts, then the lazy ones are thrown out and
the model gets a short finetune; the size drops, quality stays almost the same. Our question: can this free PSRAM
(the MoE weight image is ~7.6–7.9 MB of 8). The author's rule before the measurements (29 November): "if all 16 split
the duties so nicely, we keep 16. If 2-3 can be cut, we cut 2-3" (translated from Russian). And a second one: prune
only the winner of the MoE grid (ADR-016).

## Hypothesis

Routing is uneven, some experts are almost never selected; they can be thrown out without loss. The REAP criterion
(router weight × output magnitude) finds the useless ones more precisely than selection frequency.

## Options

| Option | What changes |
|---|---|
| A1 (control) | all 24 experts of the pool |
| A2–A6 | keep 22, 20, 16, 14, 12 in every layer, the weak ones chosen by REAP or by selection frequency |
| finetune | after pruning, 5M tokens, lr 1e-3 with linear decay; control: the same procedure without pruning |

The shared expert is not touched; we prune the pool, the same way in all layers.

## How we tested

`scripts/prune_moe.py`: selection shares and REAP on 2000 stories (384,034 tokens), pruning, bpb on 5000 stories.
Three steps: the trial model 8 of 288 (120M); the winner shared 192 + 24 at 120M (AdamW, 64×64 heads, base 0.4913);
the long model `long-moe-s192e24-h32-muon` (514M, 32×32 heads, Muon 2.5e-3, base 0.4264), without finetune.

## Results

8 of 288 (120M, output from the session journal: `experiments/moe-prune/prune-e8k2-from-session.log`): by REAP 7 of
8 for free, 6 of 8 +2.3%, 4 of 8 +20%; by frequency 7 of 8 already +3%.

Shared 192 + 24, 120M (`runs/prune-s192e24k2.log`, `runs/prune-s192e24k2-ft.log`):

| Left of 24 | By REAP | By frequency | After finetune |
|---|---|---|---|
| 24 | 0.4913 | 0.4913 | 0.4918 |
| 20 | 0.4913 | 0.4928 | 0.4918 |
| 16 | 0.4914 | 0.4937 | 0.4918 |
| 14 (−42%) | 0.4914 | 0.4937 | 0.4919 |
| 12 (−50%) | 0.4950 | 0.4939 | 0.4929 |

In layer 0 ten experts get 92.8% of the selections, the other 14 get 0.3–0.8% each. 10 of 24 go for free (weights
~5 MB instead of ~7.6). The finetune of a fully trained model by itself costs +0.10% (a new learning rate warmup
after the decay to zero).

Long model, 514M (`runs/prune-long-h32-muon.log`):

| Left of 24 | By REAP | By frequency |
|---|---|---|
| 22 | 0.4264 (+0.01%) | 0.4398 (+3.2%) |
| 20 | 0.4396 (+3.1%) | 0.4649 (+9.0%) |
| 16 | 0.5364 (+26%) | 0.5656 (+33%) |
| 12 | 0.6873 (+61%) | 0.7523 (+76%) |

On the full corpus there are no lazy experts: selection shares from 0.3% to 11.6%, and the rare experts are needed
too. Only 2 of 24 go for free. REAP again beats frequency.

## Decision

All 24 stay. The laziness at 120M came from undertraining (and the weak balancing loss of 0.001), not from surplus
experts. On the board speed depends only on the active ones, and 24 experts fit into flash and PSRAM. Claude recorded
the decision by the author's rule: the experts split the duties, only 2 can be cut.

## Consequences

- The number of experts is decided on long training, not on 120M.
- Reserve: 2 experts per layer go for free by REAP if PSRAM is needed (443 KB free after loading).
- The path "train 32, keep 16" and the option "rare experts in flash" were not tested.
- The author's idea of 30 November: prune the experts together with the n-gram layer and check whether they become
  lazier. Not measured; the n-gram layer was later not taken (ADR-023).

## Data and commits

- Scripts: `scripts/prune_moe.py`, `scripts/train.py --init`
- Runs and logs: `runs/prune-s192e24k2.log`, `runs/prune-s192e24k2-ft.log`, `runs/prune-long-h32-muon.log`
- Commits: `6e4ecf6` pruning script (shares, REAP, finetune with a control), `--init` in train.py; `1248221` pruning
  curve of 8 of 288 in the plan; `01f502b` pruning of shared 192 + 24 at 120M; `a516546` pruning of the long model and
  the decision "all 24"
