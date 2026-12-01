# ADR-014. NoPE instead of RoPE

- **Status:** accepted
- **Date:** 2026-11-29
- **Decided by:** the selection threshold; the author stopped the second-seed check
- **Links:** builds on ADR-012, ADR-013
- **Branches:** RoPE on 16 dimensions (control); **NoPE (chosen)**
- **Plan section:** `docs/plan.md`, A5, V3

## Context

Qwen3.8-Flash-Next has partial RoPE on 25% of the head in full attention. We took the same in a reduced form: RoPE
on 16 of the 64 head dimensions (`rotary_dim=16`) in the single attention layer. From the start the plan had the
option "NoPE as an option" (A5) and the grid item "RoPE against NoPE" (V3). On the board RoPE means extra compute
or a table.

## Hypothesis

GDN is recurrent and carries the token order by itself, so the single full attention layer may not need positions.
If the quality is no worse, NoPE is also free on the board.

## Options

| Option | What changes |
|---|---|
| RoPE (control) | `rotary_dim=16`, θ = 10000 |
| NoPE | `rotary_dim=0`, attention without positional encoding |

## How we tested

`scripts/grids1.sh`: 5×192, 120M, learning rate 5·10⁻³, 40% "1 - sqrt" decay, seed 0. Base 0.5217 ± 0.0007 on
3 seeds, threshold 0.002 on one seed (ADR-013). A second seed and NoPE together with key = value were put into
`scripts/grids2.sh`.

## Results

| Option | bpb | vs control | tok/s on the board | Run |
|---|---|---|---|---|
| RoPE | 0.5217 (3 seeds) | | 33.5 | `runs/decay2-5x192-120M`, `runs/base-*` |
| NoPE | **0.5188** | −0.0029 (−0.6%) | 33.6 | `runs/grid-5x192-nope` |

- The gain is above the threshold on one seed, with a margin of 0.0009.
- Speed: 33.6 against 33.5 and the same SRAM (measured on the board on 29 November; the result is restored from the
  session journal: `experiments/board-bench/layouts-grid-from-session.log`). The SRAM block was already measured on
  the base without RoPE: 34.0 tok/s (`layouts-sram.log`).
- On the 5000 common stories of the vocabulary grid NoPE gives 0.5180 (`runs/grid-5x192-nope/eval_common.json`).

## Decision

**NoPE.** The gain of −0.0029 is larger than the 0.002 threshold and costs nothing on the board. Commit `d9ef409`
recorded "check with a second seed", but 40 minutes later the author stopped the queue of checks (wanting to move on,
to MoE), and NoPE went into the base right away, by the threshold rule. When the author asked whether a paper had
said RoPE is needed, Claude found no earlier discussion; from Claude's memory (unverified citations) Kimi Linear
also does without RoPE in the full attention of its hybrid.

## Consequences

- NoPE in all runs after 29 November: MoE, vocabulary, Muon, the long runs on 514M, n-grams (checked in
  `config.json`: `rotary_dim=0`). In the plan: "NoPE (−0.0029, accepted on all runs after)", closed.
- The second NoPE seed and the NoPE + key = value pair from `grids2.sh` were not launched.
- Risk: one seed with a small margin. The bpb averaged over tokens may hide positional tasks (repeating a name from
  the order, the order of events); the sources have no separate story metrics for NoPE against RoPE.

## Data and commits

- Scripts: `scripts/grids1.sh`, `scripts/grids2.sh` (not launched)
- Runs and logs: `runs/grid-5x192-nope`, `runs/grids1.log`, `experiments/board-bench/layouts-sram.log`
- Commits: `57ecd43` grid `grids1.sh` with the nope option; `d9ef409` NoPE result −0.0029, checks queued;
  `36f6217` SRAM block on the base without RoPE; `6e82724` NoPE in the list "closed, not rechecked"
