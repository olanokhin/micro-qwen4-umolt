# ADR-025. Loops: which variants to train

- **Status:** accepted
- **Date:** 2026-12-01
- **Decided by:** the author, on Claude's proposal
- **Links:** builds on ADR-024, ADR-022, ADR-023
- **Branches:** base without loops (control); attention on layer 1 without loops (control); **MoLT-KV, 2 loops (chosen)**; MoLT-KV, memory after layer 3; MoLT-KV, attention on layer 1; memory in the GDN layers; MoDA; **U-MoLT 4+1 (chosen)**; **U-MoLT 3+2 (chosen)**; loop over the residual stream; 3 loops; loop weight 1:2
- **Plan section:** `docs/plan.md`, V6

## Context

By the order of ADR-024, the loops come after the base choice (without the n-gram layer, ADR-023). The board
generates with one pass per token, so only loops that allow this will do. Constraints: 5 layers, one of them an
attention layer; SRAM in the Wi-Fi demo (~122 KB left with 32×32 heads, ADR-022); one training at a time on the Mac.

Porting MoLT-KV to the hybrid (commit `0a06f0b`): each loop starts from the embeddings; only the attention layer reads
the memory (keys and values from the output of the previous loop at j < t plus its own key and value at t, one
softmax); the GDN layers are ordinary, their state already accumulates past tokens. Generation: one pass per token,
the token's memory is appended after the pass. Test: token-by-token generation matches the unrolled run with the
number of loops = the history length.

## Hypothesis

A loop with memory gives the model a second "depth" almost for free on the board. The MoLT paper (113M, 3B tokens)
sees −0.7% CE for MoLT-KV and −1.2% for U-MoLT; at our scale (15M) the effect is unknown.

## Options

All variants are built in MLX and in the C engine; on the board they ran on the trained 120M base
(`key-5x192-muon-ng23-h32-key1`) with random memory projections: this is the speed cost, not quality.

| Option | tok/s | vs base | SRAM / PSRAM | Log |
|---|---|---|---|---|
| base without loops | 37.4 / 37.2 | | 99 / 0 KB | first / second firmware |
| MoLT-KV, memory from the stack output | 37.1 / 36.9 | −0.8% | 99 / 0 | `generate-loops.log`, `generate-loops2.log` |
| MoLT-KV, memory after layer 3 | 37.0 | −1.1% | 99 / 0 | `generate-loops.log` |
| MoLT-KV, attention and memory on layer 1 | 37.1 | −0.8% | 99 / 0 | `generate-loops.log` |
| loop over the residual stream, 2 passes | 20.9 | −44% | 135 / 64 | `generate-loops.log` |
| all layers read the memory (4 GDN + attention) | 32.7 | −12% | 147 / 0 | `generate-loops2.log` |
| MoDA: attention sees the KV of layers 0–2 of its token | 35.9 | −3.5% | 99 / 0 | `generate-loops2.log` |
| U-MoLT 4+1: layer 4 became the decoder (cross-only) | 35.1 | −5.6% | 127 / 32 | `generate-loops2.log` |

Cross-check: C = MLX for all variants at the base's precision, the first 24 greedy tokens of the board = the Mac.
Memory in the GDN layers with random weights is unstable already in MLX (a 1e-4 shift over 20 tokens grows to
70–140%).

External data (V6): in the MoLT paper (Table 2) the token's own KV is required; sparse memory is better than dense;
U-MoLT is the best of the single-pass variants (3.279 against 3.318 for the base); in the Qwen3.5-0.8B hybrid, decoder
GDN memory from the encoder output is worse by 0.003; the paper has no three loops, all models use 2 loops.
Inkling 2 Mini: 3 passes, but a residual-type loop (on the board ~2.2 times more expensive by estimate, does not fit
in SRAM); the ideas of looping the middle and a memory gate with a zero start are recorded, not implemented.

## How we tested

The variants were selected by their cost on the board and by the paper's grid, with no training at this step.
Training grid: `scripts/loops2.sh`, base 5×192, NoPE, MoE shared 192 + 24 of 192, 32×32 heads, 1 key head,
Muon 2.5e-3, without the n-gram layer, 120M, seed 0, 2 loops 1:1. Comparison by bpb at 8 loops (closest to one pass
on the board). The winner goes to 514M unless it is worse than the base by more than the 0.002 threshold.

Training speed on the Mac (`scripts/loop_speed.sh`, 150 steps, `runs/loop-speed.log`):

| Option | memory read in one kernel | manual fp32 | memory |
|---|---|---|---|
| base | 80.0K tok/s | | 2.0 GB |
| MoLT-KV | 43.7K | 41.9K | 3.1 / 3.5 GB |
| U-MoLT 4+1 | 42.4K | 40.5K | 3.2 / 3.5 GB |
| U-MoLT 3+2 | 42.1K | 40.7K | 3.2 / 3.3 GB |

## Results

The chosen grid: control without loops; control "attention on layer 1" (U-MoLT 3+2 moves attention there);
MoLT-KV; U-MoLT 4+1; U-MoLT 3+2 (encoder GDN, attention, GDN; decoder GDN + one cross-only layer). Training results
are in ADR-026.

## Decision

The author, December 1:
- the U-MoLT 3+2 decoder is GDN plus one read layer, not two cross-only layers: "I want to keep the Wi-Fi demo"
  (translated from Russian; each cross-only layer is its own KV cache, +64 KB of SRAM);
- "U-MoLT is what we need to do", ordinary MoLT-KV runs first as a cheap check;
- the grid overnight, then the winner on the full corpus; the full run even with a small lead, because the loop
  "gives its effect precisely through long training" (the script skips the full run only if the best variant is
  worse than the base by more than 0.002);
- before the launch, find where to speed up loop training: reading the memory in one attention kernel gave +4–5%
  and −0.3 GB.

2 loops: all the paper's models are trained this way. 3 loops and the 1:2 weight were left for the best variant after
the grid. Memory in the GDN layers, MoDA and the residual loop are not trained: expensive on the board or unstable.

## Consequences

- All three candidates generate in one pass per token; the number of loops at evaluation, 2, 4, 8, shows whether the
  model holds the transition from training to the board.
- Loop training is 1.83–1.90 times slower than the base. It gets cheaper only by changing the method (the first loop
  without a gradient, ~1.33×); that is no longer loop forcing, not enabled.
- Two optimizations are recorded for the U-MoLT port to the board: merge the encoder memory keys and the decoder KV
  into one multiplication; allocate the second KV cache before the other buffers so it fits in SRAM entirely.
- 3 loops, the 1:2 weight, MoDA and the Inkling memory gate were not measured.

## Data and commits

- Scripts: `scripts/loops1.sh` (draft), `scripts/loops2.sh`, `scripts/loop_speed.sh`, `scripts/loop_variants.py`
- Runs and logs: `experiments/board-bench/generate-loops.log`, `generate-loops2.log`, `runs/loop-speed.log`,
  `runs/loops2.log`
- Commits: `0a06f0b` MoLT-KV on the hybrid in MLX, loop forcing, tests, draft grid; `3d457af` MoLT-KV and the
  residual loop in the C engine, speed on the board; `f4c7188` memory in GDN, MoDA and the U-MoLT decoder in MLX and C,
  speed of all variants; `d14301f` analysis of Inkling 2 Mini; `32e0a65` the MoLT paper's grid; `39bbaf8` memory read
  in one kernel (+4–5%), overnight grid, speed measurement; `14ba409` plan: base without the table at 120M, loop
  training speed; `2977614` `loops2.sh` stops if less than 1 GB is left on disk
