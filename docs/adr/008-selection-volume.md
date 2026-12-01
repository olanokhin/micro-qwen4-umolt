# ADR-008. Selection volume of 120M tokens

- **Status:** accepted
- **Date:** 2026-11-29
- **Decided by:** the trust threshold (plan G, item 3); Claude wrote up the conclusion on the night of 29 November, the author accepted it in the afternoon when choosing the layout
- **Links:** builds on ADR-007
- **Branches:** 30M; 60M; **120M (chosen)**; 200M
- **Plan section:** `docs/plan.md`, G, items 3–4, table "Trust threshold, all three layouts"

## Context

The full TinyStories V2 corpus is 514M tokens. On the Mac in bf16, 5×192 trains at ~75,000 tok/s, so 200M tokens
take 45 minutes. The full corpus for every grid option is too expensive, so plan G sets up stages: a check, the
learning rate grid, the trust threshold, selection on one seed, confirmation on 3 seeds, the full corpus only for
the final model. The learning rate 5·10⁻³ was already chosen for all three widths (ADR-007). What remained was to
find the volume from which the order of the options stops changing.

## Hypothesis

The order of the layouts settles before the full corpus. A WSD branch (LR decay from an intermediate point) gives
an honest bpb for a smaller volume without a separate run: intermediate points of the main curve at the high
learning rate cannot be compared.

## Options

| Option | What changes |
|---|---|
| 30M | branch from 25M, LR decay to 30M |
| 60M | branch from 50M, decay to 60M |
| 120M | branch from 100M, decay to 120M |
| 200M | main run, decay over the last 20% |

## How we tested

Three layouts with similar reads per token: 5×192 (3.18M), 12×128 (3.15M, full attention in layer 6),
3×256 (3.52M). Each for 200M tokens, learning rate 5·10⁻³, warmup 300, 20% linear decay, bf16, seed 0.
Branches at 25M, 50M, 100M report at 30M, 60M, 120M. Script `scripts/threshold.sh`, runs one at a time.
5×192 ran on 29 November from 02:04 to 02:49, 12×128 and 3×256 right after.

## Results

| Tokens | 5×192 | 12×128 | 3×256 | Spread | 12×128 minus 5×192 |
|---|---|---|---|---|---|
| 30M | 0.5967 | 0.6001 | **0.5933** | 0.0068 | +0.0034 |
| 60M | 0.5568 | 0.5582 | **0.5562** | 0.0020 | +0.0014 |
| 120M | 0.5284 | **0.5281** | 0.5291 | 0.0010 | −0.0003 |
| 200M | 0.5106 | **0.5092** | 0.5122 | 0.0030 | −0.0014 |

- The deep model goes from last place to first: it needs more data. From 120M on the order does not change.
- The whole spread at 200M is 0.003 bpb (0.6%), the noise level of one seed: at 50M with full decay
  5×192 0.5588 is better than 3×256 0.5620, while on the 60M branch it is the other way round.
- On the 5×192 curve: an almost flat plateau at the constant learning rate (100M 0.5979, 160M 0.5889), then a drop
  to 0.5102 over the last 20% (check on 1000 stories). This is the effect of LR decay, not "the rest of the budget".
  This question from the author grew into the LR decay test (ADR-009).
- Training speed: 3×256 88,000 tok/s (38 minutes for 200M), 5×192 75,000 (45 minutes), 12×128 48,000 (70 minutes).

## Decision

Selection volume **120M tokens** (WSD branches or a run to 120M). The main reason: from 120M on the order of the
layouts does not change, and 200M takes two thirds longer. The difference between layouts is below the noise, so
the layout is decided by speed on the board and memory (ADR-012).

## Consequences

- All selection grids on 5×192 run at 120M, one seed; a run takes 22.5 minutes. The selection threshold from the
  seed spread at this volume: ADR-013.
- Options that need a lot of data (n-grams, MoE, loops) are looked at on 200M or via WSD branches, per the plan.
- Risk: the trust threshold was measured on the old schedule (20% linear) and on one seed. The tilt in favour of
  depth is not fully visible at 120M. A later example: the gain of the n-gram layer at 120M disappeared on the full
  corpus (ADR-023).

## Data and commits

- Scripts: `scripts/threshold.sh`
- Runs and logs: `runs/thr-5x192-200M`, `runs/thr-12x128-200M`, `runs/thr-3x256-200M` (`eval.json`,
  `eval_branch_*.json`), `runs/threshold.out`; `runs/thr-5x192 12x128 3x256-200M.log` is a failed first launch
  (the list of layouts was not split into words in zsh)
- Commits: `21bbad9` plan G: stages and the trust threshold; `b59b595` script `threshold.sh`; `ea4e89b` fixed
  the list of layouts in zsh; `058a4ce` 5×192 result in the plan; `ef35d9c` result of the three layouts, volume 120M
