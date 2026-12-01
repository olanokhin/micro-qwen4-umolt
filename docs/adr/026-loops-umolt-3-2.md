# ADR-026. Loops: U-MoLT 3+2, the final base

- **Status:** accepted
- **Date:** 2026-12-01
- **Decided by:** the selection threshold (grid winner); the author chose it as the final base after the board measurement
- **Links:** builds on ADR-025
- **Branches:** base without loops (control); attention on layer 1 without loops (control); MoLT-KV; U-MoLT 4+1; **U-MoLT 3+2 (chosen)**
- **Plan section:** `docs/plan.md`, V6 (the grid results are not in the plan yet)

## Context

ADR-025 selected three loop variants that generate in one pass per token, and two controls. By the order of ADR-024,
the grid winner is compared with the base on the full corpus, then the final base is chosen, and only it goes to
4-bit QAT and to the board. Reference on the full corpus: `long-moe-s192e24-h32-muon`, 0.4264. This is the first ADR
written at the moment of the fork.

## Hypothesis

U-MoLT, the best single-pass variant of the MoLT paper, will give a gain at our scale (15M) too, and the gain will not
melt on the full corpus as it did for the n-gram layer (ADR-023): the loop adds depth, it does not speed up early
training.

## Options

Common: 5×192, NoPE, MoE shared 192 + 24 of 192 (2 active), GDN heads 32×32, 1 key head for 3 value heads, without
the n-gram layer. G = GDN, A = attention, C = cross-only layer (reads only the encoder output).

| Option | Layers | Loops | Parameters | Cost on the board |
|---|---|---|---|---|
| base (control) | G G G A G | no | 15,092,504 | 37.9 tok/s (trained, without the n-gram layer) |
| attn1 (control for 3+2) | G A G G G | no | 15,092,504 | not measured |
| kv: MoLT-KV | G G G A G, attention reads the memory | 2, 1:1 | 15,117,144 | −0.8% |
| umolt41: U-MoLT 4+1 | encoder G G G A, decoder C | 2, 1:1 | 15,220,082 | −5.6% |
| umolt32: U-MoLT 3+2 | encoder G A G, decoder G C | 2, 1:1 | 15,220,082 | −5.8% (37.9 → 35.7, trained, without the n-gram layer) |

## How we tested

- Grid `scripts/loops2.sh` (the night to December 1): 120M tokens, batch 32, window 512, LR 5e-3, warmup 300 steps,
  40% decay of the "1 − sqrt" shape, Muon 2.5e-3, weight decay 0.1, bf16, seed 0, data `data-hot/ts2-v4096-w512`.
  Final evaluation on 5000 stories; for the loops, bpb at 2, 4 and 8 loops, `eval.json` records bpb at 8 loops
  (closest to one pass on the board).
- Rule: the best of kv, umolt41, umolt32 goes to 514M unless it is worse than the base by more than 0.002 (ADR-013).
- U-MoLT 4+1 and 3+2 crashed the first time from lack of disk space; the restart is in `runs/loops2b.log`, and the
  script got a stop when free space is below 1 GB.
- Full corpus: the same recipe, 514M tokens, one pass, compared with `long-moe-s192e24-h32-muon` along the way.
- Training speed: `scripts/loop_speed.sh`, 150 steps, `runs/loop-speed.log`.
- The board: images `build/mq4/umolt32.mq4w` and `build/mq4/base-h32.mq4w` (both without the n-gram layer, without
  QAT), generate firmware, both models measured anew; log `experiments/board-bench/generate-umolt32.log`.
  Cross-check on the Mac: the C engine on f32 weights matches MLX by argmax 48 of 48; the board image without QAT
  32 of 48 (the base 48 of 60).

## Results

Grid at 120M (`runs/loops-5x192-h32-*`):

| Option | 40M | 80M | 120M | vs base | 2 / 4 / 8 loops | Time |
|---|---|---|---|---|---|---|
| base | 0.5762 | 0.5219 | **0.4707** | | | 25 min |
| attn1 | 0.5953 | 0.5388 | 0.4869 | +0.0162 (+3.4%) | | 25 min |
| kv | 0.5836 | 0.5283 | 0.4773 | +0.0066 (+1.4%) | 0.4760 / 0.4772 / 0.4773 | 48 min |
| umolt41 | 0.5747 | 0.5202 | 0.4690 | −0.0017 (−0.4%) | 0.4690 / 0.4690 / 0.4690 | 49 min |
| **umolt32** | 0.5690 | 0.5147 | **0.4633** | **−0.0074 (−1.6%)** | 0.4632 / 0.4633 / 0.4633 | 62 min |

- MoLT-KV is worse than the base, and worse at 4–8 loops than at 2: the transition to generation hurts it.
- Moving attention to layer 1 hurts by itself (+0.0162); the gain of 3+2 comes from the decoder, not from where the
  attention is.

Full corpus, 514M (`runs/long-moe-s192e24-h32-muon-umolt32`):

| Tokens | 100M | 200M | 300M | 350M | 400M | 450M | 500M | 514M |
|---|---|---|---|---|---|---|---|---|
| base | 0.5381 | 0.5232 | 0.5161 | 0.4832 | 0.4648 | 0.4463 | 0.4292 | 0.4264 |
| umolt32 | 0.5302 | 0.5146 | 0.5087 | 0.4761 | 0.4585 | 0.4403 | 0.4230 | **0.4201** |
| difference | −0.0079 | −0.0086 | −0.0074 | −0.0071 | −0.0063 | −0.0060 | −0.0062 | **−0.0063 (−1.5%)** |

- The lead holds through the LR decay: −0.0074 at 120M, −0.0063 at 514M. For the n-gram layer it melted to zero.
- bpb at 2 / 4 / 8 loops: 0.42016 / 0.42010 / 0.42013. Two loops in training are enough.
- Training cost: 42.1K tok/s against 80.0K (1.90×), 3.2 GB against 2.0; the full run 225 min against 102.

The board (December 1, both models trained on the full corpus, without the n-gram layer, W4R image without QAT, one
core, without Wi-Fi; `experiments/board-bench/generate-umolt32.log`):

| | base | U-MoLT 3+2 | difference |
|---|---|---|---|
| tok/s, 256 greedy tokens | 37.9 | 35.7 | −5.8% |
| tok/s with sampling (0.8) | 36.0 | 34.3 | −4.7% |
| matrices, µs per token | 15,424 | 16,222 | +798 (decoder and memory projections) |
| attention | 865 | 1,865 | +1,000 (cross-only layer) |
| GDN | 1,755 | 1,373 | −382 (one GDN layer fewer) |
| loop memory | 0 | 248 | +248 |
| state SRAM / PSRAM | 99 / 0 KB | 127 / 32 KB | second KV cache partly in PSRAM |
| free SRAM after loading | 129 KB | 100 KB | −29 KB |

- The first 24 greedy tokens of the board match the C engine on the Mac for both models.

With Wi-Fi, as in the demo (December 1, firmware `experiments/board-bench/generate-wifi`: first the model state, then
Wi-Fi in station mode, mDNS and the HTTP server on core 0, shared experts in the remaining SRAM with a 40 KB margin;
the model on core 1; log `experiments/board-bench/generate-wifi-umolt32.log`):

| | base | U-MoLT 3+2 | difference |
|---|---|---|---|
| tok/s, Wi-Fi connected, idle | 37.1 | 35.1 | −5.4% |
| tok/s, the Mac reads the token stream in 50 ms batches | 35.4 | 33.7 | −4.8% |
| state SRAM / PSRAM | 99 / 0 KB | 159 / 0 KB | second KV cache entirely in SRAM (allocated before Wi-Fi) |
| shared experts in SRAM | 1 layer, 56 KB | 0 (no room) | |
| free SRAM after everything | 104 KB (block 31 KB) | 44 KB (block 28 KB) | −60 KB |

- With Wi-Fi the difference is smaller than without it: for U-MoLT the second KV cache is now entirely in SRAM, for
  the base the shared expert stayed in SRAM, for U-MoLT it went to PSRAM.
- The page stream costs −4–5% for both models (Wi-Fi interrupts on the memory bus).
- U-MoLT with Wi-Fi works, the stream reached the Mac in full, but the SRAM margin is 44 KB: for two guests and
  serving the page it has to be checked in the real demo firmware.
- Wi-Fi with the server takes ~115 KB of SRAM (ADR-005): U-MoLT 3+2 has 100 KB free, so in the Wi-Fi demo the shared
  expert (56 KB) will have to stay in PSRAM (−2–3% per V7) or room has to be found another way. The base has 129 KB,
  just enough.
- Reserve without retraining: allocate the second KV cache first so it fits in SRAM entirely; the memory keys and the
  decoder KV in one multiplication; the second core (ADR-027).

## Decision

**U-MoLT 3+2 is the final base** (the author's decision on December 1, after the board measurement). It is the grid
winner by the threshold rule, and the gain is confirmed on the full corpus: −1.5% bpb for −5.8% speed on the board
without Wi-Fi (37.9 → 35.7 tok/s) and −4.8% with Wi-Fi and the page stream (35.4 → 33.7). For comparison, in ADR-022
the trade was 1.7% of quality against 18% of speed, and the author chose speed; here a percent of quality costs almost
three times less speed (3.9% against 10.6%). Next, per ADR-024: 4-bit QAT and the port to the board only for it.

## Consequences

- 4-bit QAT and the port to the board for U-MoLT 3+2 (ADR-024); in the port, merge the encoder memory keys and the
  decoder KV into one multiplication, allocate the second KV cache before the other buffers so it fits in SRAM
  entirely.
- Not measured: 3 loops, loop weight 1:2, a second seed, the attention position in the 3+2 encoder (except the attn1
  control), SRAM of 3+2 on the board with Wi-Fi.

## Data and commits

- Scripts: `scripts/loops2.sh`, `scripts/loop_speed.sh`
- Runs and logs: `runs/loops-5x192-h32-{base,attn1,kv,umolt41,umolt32}/eval.json`, `runs/loops2.log`,
  `runs/loops2b.log`, `runs/long-moe-s192e24-h32-muon-umolt32/eval.json` and `config.json`, `runs/loop-speed.log`;
  images `build/mq4/umolt32.mq4w`, `build/mq4/base-h32.mq4w`; the board: `experiments/board-bench/generate-umolt32.log`
- Commits: `39bbaf8` overnight grid `loops2.sh` and speed measurement; `2977614` grid stop when the disk is short;
  `290b633` grid and full corpus results, board measurement, decision; `1d15fb7` board measurement with Wi-Fi
  (generate-wifi firmware)
