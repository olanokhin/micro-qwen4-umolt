# ADR-023. No n-gram layer

- **Status:** accepted
- **Date:** 2026-12-01
- **Decided by:** the author, on Claude's proposal
- **Links:** builds on ADR-022; supersedes ADR-020
- **Branches:** with the layer {2, 3} without weight decay; **without the layer, control (chosen)**
- **Plan section:** `docs/plan.md`, V5 (long run with the layer)

## Context

ADR-020 chose the n-gram layer recipe: orders {2, 3}, 64K + 128K rows per head, 2 hash heads, 16 dimensions,
the table without weight decay. At 120M the layer gave −0.0024 (0.4638 against 0.4662, 64×64 heads) and passed the
threshold. On the board the 6.3 MB table in flash cost −0.8% of speed. The plan was: a long run with the layer, and
if it wins, the layer goes into the base.

Two caveats before the run. The layer was measured only on 64×64 heads, and the base moved to 32×32 (ADR-022). And
already in the first grid it was visible that the lead on the LR plateau is larger than at the end of the decay.

## Hypothesis

The layer will keep its gain on the full corpus: the table gives the model ready statistics of short phrases, which
otherwise have to be learned by the weights.

## Options

| Option | What changes |
|---|---|
| without the layer (control) | `long-moe-s192e24-h32-muon`, already trained: 0.4264 |
| with the layer {2, 3} | ADR-020 recipe before the 2nd layer; +6.3 MB of flash, −0.8% on the board |

## How we tested

Full corpus of 514M tokens, one pass: 5×192, NoPE, MoE shared 192 + 24 of 192 (2 active), GDN heads 32×32
with 1 key head, Muon 2.5e-3, seed 0. Script `scripts/long2.sh`, 112 min (without the layer 102 min). bpb during
training was compared with the same model without the layer. Selection threshold 0.002 (ADR-013).

## Results

| Tokens | 100M | 200M | 300M | 350M | 400M | 450M | 500M | 514M |
|---|---|---|---|---|---|---|---|---|
| without the layer | 0.5381 | 0.5232 | 0.5161 | 0.4832 | 0.4648 | 0.4463 | 0.4292 | **0.4264** |
| with the layer {2, 3} | 0.5345 | 0.5187 | 0.5108 | 0.4803 | 0.4631 | 0.4466 | 0.4304 | 0.4270 (+0.0006) |

- On the LR plateau the layer is ahead by 0.004–0.005. During the LR decay the lead melts and is gone by 450M; at the
  end the layer is worse by 0.0006, which is noise.
- The same picture was seen with 4-grams and in the first grid (ADR-020): the table speeds up early training, and by
  the end of the full corpus the model learns the same on its own. At 120M the decay falls on the moment when the
  table is still ahead, so the grid overrated it.
- Later, at 120M with 32×32 heads: without the table 0.4707, with the table 0.4716 (`runs/loops-5x192-h32-base`,
  `runs/key-5x192-muon-ng23-h32-key1`). With small heads the table did not help even at 120M.

## Decision

The base without the n-gram layer. The difference is within noise, and without the layer the model is simpler, frees
6.3 MB of flash and is 0.8% faster on the board. Claude proposed the base without the table, the author agreed ("we
have already settled on the base", translated from Russian).

## Consequences

- The loop grid (ADR-025, ADR-026) runs on the base without the table; the reference on the full corpus is
  `long-moe-s192e24-h32-muon` (0.4264).
- The C engine and the firmware support the layer (commit `9b346e5`); the code is not removed; the layer is not part
  of the final model images.
- A lesson for all later forks: a 120M gain from improvements that "speed up training" must be checked on the full
  corpus before deciding. It was applied to the loops: the winner of the 120M grid was trained on 514M right away
  (ADR-026).

## Data and commits

- Scripts: `scripts/long2.sh`
- Runs and logs: `runs/long-moe-s192e24-h32-muon` (without the layer), `runs/long-moe-s192e24-h32-muon-ng23` (with
  the layer), their `.log` and `eval.json`
- Commits: `d6ac009` long run script with the layer; `80cffa1` result: the layer loses its lead by the end of the
  corpus (0.4270 against 0.4264), base without the layer; `8f822fb` row 8 of the plan's main table: no layer
