# ADR-024. QAT and the board only for the final base, after the loops

- **Status:** accepted
- **Date:** 2026-12-01
- **Decided by:** the author
- **Links:** builds on ADR-002
- **Branches:** 4-bit QAT right after the long run, loops later; **first the base choice and the loops, QAT and the board only for the winner (chosen)**
- **Plan section:** `docs/plan.md`, "Order after the long run" (in the section "What is open before the long run with the n-gram layer")

## Context

On the night of December 1 the long run with the n-gram layer was going (ADR-023). The first long model already
worked on the board: W4R without QAT gave 0.4545 against 0.4264 in MLX (+6.6% bpb, argmax matching MLX 47 of 60).
By the plan agreed while working on the table, 4-bit QAT came after the long run. The plan still had the loops (V6),
which change the architecture and need training from scratch.

## Hypothesis

This is about the order of work, not architecture: QAT and the port to the board make sense only for the model that
stays. If they are done for an intermediate base and then the loops win, that work goes to waste.

## Options

| Option | What changes |
|---|---|
| QAT now | after the long run, 4-bit QAT of the current base, loops later as a separate branch |
| QAT at the end | 1) base choice: with the n-gram layer or without; 2) loops on the winner; 3) choice between the base and the best loop; 4) only the winner: 4-bit QAT and the board |

## How we tested

There were no runs: this is a decision about order. Claude's argument for "QAT now": QAT is short and does not change
the architecture; the 4-bit loss without QAT (+6.6%) is 4 times the cost of the 32×32 heads and almost 13 times the
gain of the table; the loops are research with an unknown outcome; the QAT scripts will also serve a model with loops.

## Results

| Fact as of December 1 | Value | Source |
|---|---|---|
| long model, MLX bf16 | 0.4264 | `runs/long-moe-s192e24-h32-muon` |
| the same, C engine W4R without QAT | 0.4545 (+6.6%) | `docs/plan.md`, "The first trained model on the board" |
| loops on the board (MoLT-KV, one pass per token) | −0.8% speed | `generate-loops.log`, measured later the same night |

## Decision

QAT at the end, only for the final base. The author rejected Claude's proposal: "QT is not needed now. Right now we
must get the base, precisely without loops" (translated from Russian), then decide which base wins, with n-grams or
without, experiment with loops on the winner and "then choose again". The configuration that wins in the end is the
one we port to the board.

## Consequences

- That night, instead of QAT, the loop code was prepared (ADR-025): MoLT-KV in MLX, the C engine, measuring the
  variants on the board.
- 4-bit QAT, export and the port to the board wait for the choice of the final base (ADR-026, waiting for the speed
  of U-MoLT 3+2 on the board).
- The loops are compared with the base in bf16 MLX, without a correction for 4 bits: the QAT loss of both models is
  not known yet.
- The plan also records "4-bit QAT only for the final base (after the loops)" in the list "Can be done after the
  long run".

## Data and commits

- Runs and logs: `runs/long-moe-s192e24-h32-muon`, `experiments/board-bench/generate.log`
- Commits: `08dfe28` order in the plan: QAT and the board only for the final base, after the loops
- Also: `8511ce7` bpb under the board's math: W4R without QAT 0.4545, +6.6% (the argument for QAT right away)
