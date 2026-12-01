# ADR-018. Optimizer Muon 2.5e-3

- **Status:** accepted
- **Date:** 2026-11-30
- **Decided by:** the selection threshold (the author required the check before the long run and the search for the optimum to the end)
- **Links:** builds on ADR-007, ADR-013, ADR-016
- **Branches:** AdamW 5e-3 (control); Muon 1e-2; Muon 5e-3; **Muon 2.5e-3 (chosen)**; Muon 1.25e-3
- **Plan section:** `docs/plan.md`, V9, row 10 of table A

## Context

Qwen3.8-Flash-Next trains the matrices with Muon, and the embeddings, output and gates with AdamW (row 10 of table
A). Everything of ours had trained on AdamW 5e-3 (ADR-007). After MoE was chosen (ADR-016) Claude started a long run
on the full corpus. The author stopped it: "first check it, and only then do the long pass" (translated from
Russian). The long run was stopped at 44M tokens and deleted; the Muon grid went instead.

Our own Muon (`micro_qwen4/muon.py`), since the one built into MLX does not suit MoE:

- Moonlight scale 0.2·sqrt(max(r, c)): the update is the size of AdamW's, so the AdamW learning rate carries over
  directly;
- each expert is orthogonalized separately (MLX flattens the expert tensor into one matrix);
- Newton-Schulz, 5 iterations in bf16, matrices of one shape in one batch (bit-exact with the per-matrix update);
- only the hidden matrices of the mixers, MLP and experts are on Muon: 14.54M of 15.37M parameters. Embeddings,
  norms, convolution and router stay on AdamW 5e-3.

## Hypothesis

Muon will give clearly better quality on the same tokens, more than its slowdown on the Mac costs. The bar: +8%
tokens would give AdamW about −0.3% bpb (an estimate from the chat of 30 November, from the earlier grid).

## Options

| Option | What changes |
|---|---|
| A1 (control) | AdamW 5e-3 on everything |
| A2–A5 | Muon on the hidden matrices, peak learning rate 1e-2, 5e-3, 2.5e-3, 1.25e-3 |

## How we tested

MoE shared 192 + 24 of 192, 2 active, 5×192, 64×64 heads, NoPE, 120M tokens, seed 0. First three learning rates
(`scripts/muon1.sh`). The best, 2.5e-3, was at the edge of the grid, and the author asked to search for the optimum
further: `scripts/muon3.sh` halves the learning rate while the gain is above the 0.002 threshold (ADR-013), then
starts the long run with the best learning rate by itself.

## Results

| Option | Muon learning rate | bpb | vs AdamW | tok/s on the Mac | Run |
|---|---|---|---|---|---|
| A1 | | 0.4913 | | 72,200 | `runs/moe-5x192-s192e24k2` |
| A2 | 1e-2 | 0.4770 | −2.9% | 69,500 | `runs/muon-5x192-s192e24k2-1e-2` |
| A3 | 5e-3 | 0.4712 | −4.1% | 69,200 | `runs/muon-5x192-s192e24k2-5e-3` |
| **A4** | **2.5e-3** | **0.4662** | **−5.1%** | 66,200 | `runs/muon-5x192-s192e24k2-2.5e-3` |
| A5 | 1.25e-3 | 0.4690 | −4.5% | 69,800 | `runs/muon-5x192-s192e24k2-1.25e-3` |

Speed on the Mac is from `train.jsonl`. A4 trained before the batched Newton-Schulz (the code `4ef0d58` was picked
up by the later runs), so it is slower than the rest. Iterations in float32 gave ~63,000 tok/s (only words in the
chat, there is no measurement output). Half the learning rate is worse by 0.0028: the search stopped at the very
first point.

## Decision

Muon with learning rate 2.5e-3: −5.1% bpb against AdamW, almost as much as the move to MoE gave, at a 4–8% speed
loss on the Mac and zero cost on the board (there is no optimizer there). Both twice and half the learning rate are
worse.

## Consequences

- `muon3.sh` started the long run `long-moe-s192e24-h32-muon` right away (514M, 32×32 heads): 0.4264. This is the
  base for pruning (ADR-019), the n-gram layer (ADR-020, ADR-023) and the following grids.
- The n-gram table later went to Adam without weight decay too; the key and value of the n-gram layer stayed on
  AdamW (the option with them on Muon lost, ADR-020).
- Closed, not rechecked. Lesson: short checks that change the recipe go before the long run.

## Data and commits

- Scripts: `micro_qwen4/muon.py`, `scripts/train.py` (`--opt muon`, `--muon-lr`), `scripts/muon1.sh`,
  `scripts/muon3.sh`
- Runs and logs: `runs/muon-5x192-s192e24k2-*`, `runs/muon1.log`, `runs/muon2.log`, `runs/muon3.log`
- Commits: `8495095` Muon in train.py, grid muon1; `4ef0d58` Newton-Schulz in bf16, one batch per matrix shape;
  `a516546` grid result (optimum 2.5e-3), muon3.sh and the long run with Muon
