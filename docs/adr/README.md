# Architecture Decision Records

How micro-qwen4 arrived at its architecture: every fork, the hypothesis, the grid of options, the results of the runs
and what was chosen. `docs/plan.md` is the author's working plan with all the numbers, in Russian, and is not published; the ADRs refer
to its sections by name. The ADRs are the short history of the decisions with links to the runs and the scripts.

## How to keep them

1. A fork appears (a question that changes the architecture, the recipe or the order of work): open an ADR with the
   next number from `template.md`, status "proposed", the hypothesis and the grid of options. File `NNN-short-name.md`.
2. The runs go: the ADR says where the runs and the grid script are.
3. The result is in: the results table, the decision, status "accepted" or "rejected".
4. A commit that records a decision or a result carries the line `ADR: NNN` in its message (several separated by
   commas). The ADR lists no commit hashes (ADR-038).
5. A decision is revised: the old ADR is not rewritten, it gets "superseded by ADR-MMM", the new one links to the old.
6. After every new or closed ADR, `python scripts/adr_tree.py` rebuilds the decision tree at the end of this file from
   the "Links" and "Branches" lines of the ADR headers (`--check` only checks the headers).

All commits of one decision: `git log --grep='ADR: .*NNN'`.

ADR-001 to ADR-025 were reconstructed on 2026-12-01 from the plan, git, the run logs and the session journals; from
ADR-026 on they are written when the fork appears.

The ADRs were first written in Russian on 2026-12-01 between 20:38 and 21:54 and translated into English the same
evening. In the public history the English translation stands in place of the Russian text in those commits.

## Index

| No. | Decision | Status | Date |
|---|---|---|---|
| [001](001-record-architecture-decisions.md) | Record an ADR at every fork | accepted | 2026-12-01 |
| [002](002-starting-rules.md) | Starting rules from the micro-qwen3 lessons | accepted | 2026-11-28 |
| [003](003-base-from-qwen.md) | Base: what we take from Qwen3.8-Flash-Next and Qwen4 | accepted | 2026-11-28 |
| [004](004-mlx-training.md) | Training on MLX: bf16 with fp32 master weights, custom Metal kernels | accepted | 2026-11-29 |
| [005](005-firmware-memory-wifi.md) | Firmware: 32 KB data cache, Wi-Fi in 50 ms batches | accepted | 2026-11-28 |
| [006](006-single-core.md) | The model on one core of the board | accepted | 2026-11-28 |
| [007](007-learning-rate.md) | Learning rate 5e-3 | accepted | 2026-11-29 |
| [008](008-selection-volume.md) | Selection volume of 120M tokens | accepted | 2026-11-29 |
| [009](009-lr-decay.md) | LR decay: 40%, "1 - sqrt" shape | accepted | 2026-11-29 |
| [010](010-full-attention.md) | Full attention: one layer | accepted | 2026-11-29 |
| [011](011-gdn-state-q16.md) | GDN state on the board: Q16 on PIE, fast math | accepted | 2026-11-29 |
| [012](012-layout-5x192.md) | Layout 5×192 | accepted | 2026-11-29 |
| [013](013-selection-threshold.md) | Selection threshold 0.002 from three seeds | superseded by ADR-033 | 2026-11-29 |
| [014](014-nope.md) | NoPE instead of RoPE | accepted | 2026-11-29 |
| [015](015-window-512.md) | Context window 512 | accepted | 2026-11-29 |
| [016](016-moe.md) | MoE: shared 192 + 24 experts of 192, 2 active | accepted | 2026-11-30 |
| [017](017-vocab-4096.md) | Vocabulary 4096 | accepted | 2026-11-30 |
| [018](018-muon.md) | Optimizer Muon 2.5e-3 | accepted | 2026-11-30 |
| [019](019-expert-pruning.md) | Keep the whole expert pool, all 24 | accepted | 2026-11-30 |
| [020](020-ngram-layer-recipe.md) | N-gram layer: {2, 3}, table without weight decay | superseded by ADR-023 | 2026-11-30 |
| [021](021-gdn-key-heads.md) | One GDN key head for three value heads | accepted | 2026-12-01 |
| [022](022-gdn-heads-32x32.md) | GDN heads 32×32 | accepted | 2026-12-01 |
| [023](023-no-ngram-layer.md) | No n-gram layer | accepted | 2026-12-01 |
| [024](024-qat-after-loops.md) | QAT and the board only for the final base, after the loops | accepted | 2026-12-01 |
| [025](025-loop-variants.md) | Loops: which variants to train | accepted | 2026-12-01 |
| [026](026-loops-umolt-3-2.md) | Loops: U-MoLT 3+2, the final base | accepted | 2026-12-01 |
| [027](027-second-core-compute.md) | Second core: SRAM compute in parallel with the weight stream | accepted (+14.7%, +12.1% over Wi-Fi) | 2026-12-01 |
| [028](028-order-service-tokens.md) | Orders made of service tokens | accepted | 2026-12-01 |
| [029](029-instruct-data.md) | Instruction data: whole Instruct pairs, clean held-out sets | accepted | 2026-12-01 |
| [030](030-instruction-metrics.md) | Instruction metrics: every instruction measured on its own | accepted | 2026-12-01 |
| [031](031-clean-instruction-stage.md) | Instruction stage without QAT first | accepted | 2026-12-01 |
| [032](032-drop-weak-features.md) | Drop the weak features from the orders | accepted | 2026-12-02 |
| [033](033-three-seeds-every-comparison.md) | Every comparison on three seeds | accepted | 2026-12-02 |
| [034](034-field-dropout.md) | Field dropout for the studio order | rejected | 2026-12-02 |
| [035](035-studio-format-orders.md) | Orders in the studio's format: three words and four switches | rejected | 2026-12-03 |
| [036](036-replay.md) | Replay of pretraining text in the instruction stage | accepted (rate 3; rate 10 out) | 2026-12-05 |
| [037](037-qat-w4r.md) | Quantization-aware training of the instruction model for the board (W4R) | accepted | 2026-12-06 |
| [038](038-commits-point-to-adrs.md) | Commits point to ADRs, ADRs list no commit hashes | accepted | 2026-12-12 |

<!-- tree -->
## Decision tree

Built from the ADR headers by `scripts/adr_tree.py`, do not edit by hand. A solid arrow: the decision
builds on the earlier one. Dashed: supersedes. ✓ the chosen branch, · the others. Grey: superseded or
rejected; dashed frame: proposed, waiting for a measurement.

```mermaid
flowchart TD
  A001["<b>ADR-001</b> Record an ADR at every fork<br/>· decisions only in the chat and the plan<br/>✓ an ADR at every fork"]
  A002["<b>ADR-002</b> Starting rules from the micro-qwen3 lessons<br/>· micro-qwen3 settings as they are (control)<br/>✓ starting rules from the lessons"]
  A003["<b>ADR-003</b> Base: what we take from Qwen3.8-Flash-Next and Qwen4<br/>· micro-qwen3 architecture (control)<br/>· Qwen3.5<br/>✓ Qwen3.8-Flash-Next from the Qwen4 code in transformers"]
  A004["<b>ADR-004</b> Training on MLX: bf16 with fp32 master weights, custom Metal kernels<br/>· PyTorch in Colab (control)<br/>· PyTorch MPS on the Mac<br/>· MLX fp32 on ops<br/>✓ MLX bf16 with fp32 master weights and custom Metal kernels"]
  A005["<b>ADR-005</b> Firmware: 32 KB data cache, Wi-Fi in 50 ms batches<br/>· cache 64 KB (control)<br/>· cache 16 KB<br/>✓ cache 32 KB<br/>· Wi-Fi code in flash<br/>· batches of 250 ms<br/>· batches of 1 s<br/>· the whole story at the end<br/>✓ batches of 50 ms"]
  A006["<b>ADR-006</b> The model on one core of the board<br/>✓ one core for the model, the network on the other<br/>· weight rows split in half over two cores<br/>· split by memory type over two cores (P5)"]
  A007["<b>ADR-007</b> Learning rate 5e-3<br/>· 3e-3 (control, the micro-qwen3 learning rate)<br/>· 1e-3<br/>✓ 5e-3<br/>· 8e-3"]
  A008["<b>ADR-008</b> Selection volume of 120M tokens<br/>· 30M<br/>· 60M<br/>✓ 120M<br/>· 200M"]
  A009["<b>ADR-009</b> LR decay: 40%, '1 - sqrt' shape<br/>· 20% linear (control)<br/>· 30% linear<br/>· 40% linear<br/>· 20% sqrt<br/>· 30% sqrt<br/>✓ 40% sqrt<br/>· 50% sqrt<br/>· 60% sqrt"]
  A010["<b>ADR-010</b> Full attention: one layer<br/>✓ A1 one layer: 12×128 layer 6, 5×192 layer 3 (control)<br/>· A2 12×128 layer 10<br/>· A3 12×128 layer 11<br/>· A4 12×128 Qwen pattern 3, 7, 11<br/>· A5 5×192 layers 1 and 3"]
  A011["<b>ADR-011</b> GDN state on the board: Q16 on PIE, fast math<br/>· fp32 (as in Qwen)<br/>· fp16<br/>· int32<br/>· first int16<br/>· Q16 in C<br/>✓ Q16 on PIE with fast math<br/>· Q16 entirely in PSRAM<br/>· int8 (postponed)"]
  A012["<b>ADR-012</b> Layout 5×192<br/>✓ 5×192 working base<br/>· 12×128 finalist<br/>· 3×256"]
  A013["<b>ADR-013</b> Selection threshold 0.002 from three seeds<br/>· A1 every option on 3 seeds<br/>· A2 threshold ~0.0015 from three seeds<br/>✓ A3 threshold 0.002 from four measurements"]
  class A013 old
  A014["<b>ADR-014</b> NoPE instead of RoPE<br/>· RoPE on 16 dimensions (control)<br/>✓ NoPE"]
  A015["<b>ADR-015</b> Context window 512<br/>✓ 512 (control)<br/>· 448<br/>· 384"]
  A016["<b>ADR-016</b> MoE: shared 192 + 24 experts of 192, 2 active<br/>· dense MLP 576 (control)<br/>· 8 of 288, 2 active<br/>· 16 of 288, 2 active<br/>· 4 of 576, 1 active<br/>· shared 288 + 8 of 288, 1 active<br/>✓ shared 192 + 24 of 192, 2 active<br/>· shared 128 + 32 of 128, 3 active"]
  A017["<b>ADR-017</b> Vocabulary 4096<br/>✓ 4096 (control)<br/>· 3072<br/>· 2048"]
  A018["<b>ADR-018</b> Optimizer Muon 2.5e-3<br/>· AdamW 5e-3 (control)<br/>· Muon 1e-2<br/>· Muon 5e-3<br/>✓ Muon 2.5e-3<br/>· Muon 1.25e-3"]
  A019["<b>ADR-019</b> Keep the whole expert pool, all 24<br/>✓ all 24 (control)<br/>· keep 22 by REAP<br/>· keep 20<br/>· keep 16<br/>· keep 14<br/>· keep 12 with finetune"]
  A020["<b>ADR-020</b> N-gram layer: {2, 3}, table without weight decay<br/>· no layer (control)<br/>· {2, 3} with weight decay<br/>· {2, 3, 4} with weight decay<br/>✓ {2, 3} without weight decay<br/>· {2, 3} full original recipe<br/>· {2, 3, 4} without weight decay"]
  class A020 old
  A021["<b>ADR-021</b> One GDN key head for three value heads<br/>✓ 1 key head for 3 value heads (control)<br/>· 3 key heads, key = value"]
  A022["<b>ADR-022</b> GDN heads 32×32<br/>· 64×64 (control)<br/>· 64×32<br/>✓ 32×32"]
  A023["<b>ADR-023</b> No n-gram layer<br/>· with the layer {2, 3} without weight decay<br/>✓ without the layer, control"]
  A024["<b>ADR-024</b> QAT and the board only for the final base, after the loops<br/>· 4-bit QAT right after the long run, loops later<br/>✓ first the base choice and the loops, QAT and the board only for the winner"]
  A025["<b>ADR-025</b> Loops: which variants to train<br/>· base without loops (control)<br/>· attention on layer 1 without loops (control)<br/>✓ MoLT-KV, 2 loops<br/>· MoLT-KV, memory after layer 3<br/>· MoLT-KV, attention on layer 1<br/>· memory in the GDN layers<br/>· MoDA<br/>✓ U-MoLT 4+1<br/>✓ U-MoLT 3+2<br/>· loop over the residual stream<br/>· 3 loops<br/>· loop weight 1:2"]
  A026["<b>ADR-026</b> Loops: U-MoLT 3+2, the final base<br/>· base without loops (control)<br/>· attention on layer 1 without loops (control)<br/>· MoLT-KV<br/>· U-MoLT 4+1<br/>✓ U-MoLT 3+2"]
  A027["<b>ADR-027</b> Second core: SRAM compute in parallel with the weight stream<br/>· one core (control)<br/>· parts of the token in SRAM on core 0 next to the weight stream (dropped: inside a layer there is almost nothing to overlap)<br/>✓ the matrices, the output layer, the GDN and the attention heads split in halves over both cores"]
  A028["<b>ADR-028</b> Orders made of service tokens<br/>· order in words, as in micro-qwen3 (control)<br/>✓ order made of service tokens"]
  A029["<b>ADR-029</b> Instruction data: whole Instruct pairs, clean held-out sets<br/>· random windows, as in the published micro-qwen3 (control)<br/>· whole pairs without cleaning<br/>✓ whole pairs, held-out stories removed from training, judged on the clean part"]
  A030["<b>ADR-030</b> Instruction metrics: every instruction measured on its own<br/>· answer bpb only (control)<br/>· quotes for dialogue only, as in micro-qwen3<br/>✓ bpb + words + ending + a detector per feature, requested against not requested"]
  A031["<b>ADR-031</b> Instruction stage without QAT first<br/>· instruction stage with QAT from the start, as micro-qwen3 (control)<br/>✓ instruction stage in full precision first, QAT later on top of it<br/>✓ orders with the fields as in the dataset, to find the ceiling<br/>· field dropout (only if a run shows the need)"]
  A032["<b>ADR-032</b> Drop the weak features from the orders<br/>· all six features (control, run 1)<br/>✓ foreshadowing and conflict dropped<br/>· twist dropped too"]
  A033["<b>ADR-033</b> Every comparison on three seeds<br/>· one seed and a threshold from the seed noise (ADR-013, control)<br/>✓ every variant on 3 seeds, mean ± std"]
  A034["<b>ADR-034</b> Field dropout for the studio order<br/>· orders with every field the dataset pair has (control, run 2 of ADR-032)<br/>✓ plot and sentence each left out at random, half of the time"]
  class A034 old
  A035["<b>ADR-035</b> Orders in the studio's format: three words and four switches<br/>· dataset orders with the plot, the sentence and the summarize task (control, run 2 of ADR-032)<br/>✓ words and features only, no plot, no sentence, no summarize task<br/>· words, features and the sentence (first version of this ADR, withdrawn by the author before training)<br/>· a plot field in the studio (rejected by the author: free text, no control over length or words, it can contradict the features)"]
  class A035 old
  A036["<b>ADR-036</b> Replay of pretraining text in the instruction stage<br/>· dataset orders without replay (control, run 2 of ADR-032)<br/>✓ replay, 3 of 32 windows<br/>· replay, 10 of 32 windows (rejected: the words lose)<br/>· orders without the plot (ADR-034, ADR-035, rejected: the words lose)"]
  A037["<b>ADR-037</b> Quantization-aware training of the instruction model for the board (W4R)<br/>· no QAT (control: W4R of replay 3, seed 0, as trained)<br/>✓ QAT W4R, 30M tokens"]
  A038["<b>ADR-038</b> Commits point to ADRs, ADRs list no commit hashes<br/>· links both ways, the ADR lists the hashes (control, ADR-001)<br/>✓ only the commit carries `ADR: NNN`"]
  A039["<b>ADR-039</b> A Colab notebook repeats the whole recipe in PyTorch: fp16 compute with fp32 master weights on a T4<br/>· pure fp32<br/>· pure fp16<br/>✓ fp16 compute with fp32 master weights and optimizer, bf16 on Ampere and later"]
  A040["<b>ADR-040</b> The board firmware: its own Wi-Fi network by default, stories made as in the studio<br/>· home Wi-Fi from the build as the default (the bench firmware)<br/>✓ the board's own network by default, home Wi-Fi from `firmware/.env` as an option<br/>· greedy or plain sampling on the board<br/>✓ the studio's word push, spelling automaton and min-p"]
  A002 --> A003
  A003 --> A004
  A005 --> A006
  A004 --> A007
  A007 --> A008
  A008 --> A009
  A013 --> A010
  A006 --> A011
  A008 --> A012
  A011 --> A012
  A009 --> A013
  A012 --> A013
  A013 --> A014
  A012 --> A015
  A014 --> A016
  A014 --> A017
  A016 --> A018
  A018 --> A019
  A018 --> A020
  A020 --> A021
  A021 --> A022
  A022 --> A023
  A020 -.->|superseded| A023
  A002 --> A024
  A023 --> A025
  A024 --> A025
  A025 --> A026
  A011 --> A027
  A024 --> A027
  A015 --> A028
  A017 --> A028
  A028 --> A029
  A029 --> A030
  A026 --> A031
  A030 --> A031
  A031 --> A032
  A033 --> A032
  A013 --> A033
  A013 -.->|superseded| A033
  A032 --> A034
  A034 --> A035
  A035 --> A036
  A036 --> A037
  A001 --> A038
  A037 --> A039
  A027 --> A040
  A039 --> A040
  classDef old fill:#eee,color:#888,stroke:#bbb
  classDef open stroke-dasharray:4 3,stroke-width:2px
```

### As a list

- [ADR-001](001-record-architecture-decisions.md) Record an ADR at every fork (2026-12-01, accepted): chosen an ADR at every fork; against: decisions only in the chat and the plan
- [ADR-002](002-starting-rules.md) Starting rules from the micro-qwen3 lessons (2026-11-28, accepted): chosen starting rules from the lessons; against: micro-qwen3 settings as they are (control)
- [ADR-003](003-base-from-qwen.md) Base: what we take from Qwen3.8-Flash-Next and Qwen4 (2026-11-28, accepted): chosen Qwen3.8-Flash-Next from the Qwen4 code in transformers; against: micro-qwen3 architecture (control), Qwen3.5; builds on ADR-002
- [ADR-004](004-mlx-training.md) Training on MLX: bf16 with fp32 master weights, custom Metal kernels (2026-11-29, accepted): chosen MLX bf16 with fp32 master weights and custom Metal kernels; against: PyTorch in Colab (control), PyTorch MPS on the Mac, MLX fp32 on ops; builds on ADR-003
- [ADR-005](005-firmware-memory-wifi.md) Firmware: 32 KB data cache, Wi-Fi in 50 ms batches (2026-11-28, accepted): chosen cache 32 KB, batches of 50 ms; against: cache 64 KB (control), cache 16 KB, Wi-Fi code in flash, batches of 250 ms, batches of 1 s, the whole story at the end
- [ADR-006](006-single-core.md) The model on one core of the board (2026-11-28, accepted): chosen one core for the model, the network on the other; against: weight rows split in half over two cores, split by memory type over two cores (P5); builds on ADR-005
- [ADR-007](007-learning-rate.md) Learning rate 5e-3 (2026-11-29, accepted): chosen 5e-3; against: 3e-3 (control, the micro-qwen3 learning rate), 1e-3, 8e-3; builds on ADR-004
- [ADR-008](008-selection-volume.md) Selection volume of 120M tokens (2026-11-29, accepted): chosen 120M; against: 30M, 60M, 200M; builds on ADR-007
- [ADR-009](009-lr-decay.md) LR decay: 40%, "1 - sqrt" shape (2026-11-29, accepted): chosen 40% sqrt; against: 20% linear (control), 30% linear, 40% linear, 20% sqrt, 30% sqrt, 50% sqrt, 60% sqrt; builds on ADR-007, ADR-008
- [ADR-010](010-full-attention.md) Full attention: one layer (2026-11-29, accepted): chosen A1 one layer: 12×128 layer 6, 5×192 layer 3 (control); against: A2 12×128 layer 10, A3 12×128 layer 11, A4 12×128 Qwen pattern 3, 7, 11, A5 5×192 layers 1 and 3; builds on ADR-008, ADR-011, ADR-012, ADR-013
- [ADR-011](011-gdn-state-q16.md) GDN state on the board: Q16 on PIE, fast math (2026-11-29, accepted): chosen Q16 on PIE with fast math; against: fp32 (as in Qwen), fp16, int32, first int16, Q16 in C, Q16 entirely in PSRAM, int8 (postponed); builds on ADR-006
- [ADR-012](012-layout-5x192.md) Layout 5×192 (2026-11-29, accepted): chosen 5×192 working base; against: 12×128 finalist, 3×256; builds on ADR-007, ADR-008, ADR-011
- [ADR-013](013-selection-threshold.md) Selection threshold 0.002 from three seeds (2026-11-29, superseded by ADR-033): chosen A3 threshold 0.002 from four measurements; against: A1 every option on 3 seeds, A2 threshold ~0.0015 from three seeds; builds on ADR-008, ADR-009, ADR-012
- [ADR-014](014-nope.md) NoPE instead of RoPE (2026-11-29, accepted): chosen NoPE; against: RoPE on 16 dimensions (control); builds on ADR-012, ADR-013
- [ADR-015](015-window-512.md) Context window 512 (2026-11-29, accepted): chosen 512 (control); against: 448, 384; builds on ADR-002, ADR-011, ADR-012
- [ADR-016](016-moe.md) MoE: shared 192 + 24 experts of 192, 2 active (2026-11-30, accepted): chosen shared 192 + 24 of 192, 2 active; against: dense MLP 576 (control), 8 of 288, 2 active, 16 of 288, 2 active, 4 of 576, 1 active, shared 288 + 8 of 288, 1 active, shared 128 + 32 of 128, 3 active; builds on ADR-012, ADR-013, ADR-014
- [ADR-017](017-vocab-4096.md) Vocabulary 4096 (2026-11-30, accepted): chosen 4096 (control); against: 3072, 2048; builds on ADR-012, ADR-013, ADR-014
- [ADR-018](018-muon.md) Optimizer Muon 2.5e-3 (2026-11-30, accepted): chosen Muon 2.5e-3; against: AdamW 5e-3 (control), Muon 1e-2, Muon 5e-3, Muon 1.25e-3; builds on ADR-007, ADR-013, ADR-016
- [ADR-019](019-expert-pruning.md) Keep the whole expert pool, all 24 (2026-11-30, accepted): chosen all 24 (control); against: keep 22 by REAP, keep 20, keep 16, keep 14, keep 12 with finetune; builds on ADR-016, ADR-018
- [ADR-020](020-ngram-layer-recipe.md) N-gram layer: {2, 3}, table without weight decay (2026-11-30, superseded by ADR-023): chosen {2, 3} without weight decay; against: no layer (control), {2, 3} with weight decay, {2, 3, 4} with weight decay, {2, 3} full original recipe, {2, 3, 4} without weight decay; builds on ADR-013, ADR-016, ADR-018
- [ADR-021](021-gdn-key-heads.md) One GDN key head for three value heads (2026-12-01, accepted): chosen 1 key head for 3 value heads (control); against: 3 key heads, key = value; builds on ADR-013, ADR-016, ADR-018, ADR-020
- [ADR-022](022-gdn-heads-32x32.md) GDN heads 32×32 (2026-12-01, accepted): chosen 32×32; against: 64×64 (control), 64×32; builds on ADR-021, ADR-016
- [ADR-023](023-no-ngram-layer.md) No n-gram layer (2026-12-01, accepted): chosen without the layer, control; against: with the layer {2, 3} without weight decay; builds on ADR-022
- [ADR-024](024-qat-after-loops.md) QAT and the board only for the final base, after the loops (2026-12-01, accepted): chosen first the base choice and the loops, QAT and the board only for the winner; against: 4-bit QAT right after the long run, loops later; builds on ADR-002
- [ADR-025](025-loop-variants.md) Loops: which variants to train (2026-12-01, accepted): chosen MoLT-KV, 2 loops, U-MoLT 4+1, U-MoLT 3+2; against: base without loops (control), attention on layer 1 without loops (control), MoLT-KV, memory after layer 3, MoLT-KV, attention on layer 1, memory in the GDN layers, MoDA, loop over the residual stream, 3 loops, loop weight 1:2; builds on ADR-024, ADR-022, ADR-023
- [ADR-026](026-loops-umolt-3-2.md) Loops: U-MoLT 3+2, the final base (2026-12-01, accepted): chosen U-MoLT 3+2; against: base without loops (control), attention on layer 1 without loops (control), MoLT-KV, U-MoLT 4+1; builds on ADR-025
- [ADR-027](027-second-core-compute.md) Second core: SRAM compute in parallel with the weight stream (2026-12-01, accepted (2026-12-13: +14.7% without Wi-Fi, +12.1% streaming over Wi-Fi, the same tokens)): chosen the matrices, the output layer, the GDN and the attention heads split in halves over both cores; against: one core (control), parts of the token in SRAM on core 0 next to the weight stream (dropped: inside a layer there is almost nothing to overlap); builds on ADR-006, ADR-011, ADR-024
- [ADR-028](028-order-service-tokens.md) Orders made of service tokens (2026-12-01, accepted): chosen order made of service tokens; against: order in words, as in micro-qwen3 (control); builds on ADR-002, ADR-017, ADR-015
- [ADR-029](029-instruct-data.md) Instruction data: whole Instruct pairs, clean held-out sets (2026-12-01, accepted): chosen whole pairs, held-out stories removed from training, judged on the clean part; against: random windows, as in the published micro-qwen3 (control), whole pairs without cleaning; builds on ADR-002, ADR-028
- [ADR-030](030-instruction-metrics.md) Instruction metrics: every instruction measured on its own (2026-12-01, accepted): chosen bpb + words + ending + a detector per feature, requested against not requested; against: answer bpb only (control), quotes for dialogue only, as in micro-qwen3; builds on ADR-028, ADR-029
- [ADR-031](031-clean-instruction-stage.md) Instruction stage without QAT first (2026-12-01, accepted): chosen instruction stage in full precision first, QAT later on top of it, orders with the fields as in the dataset, to find the ceiling; against: instruction stage with QAT from the start, as micro-qwen3 (control), field dropout (only if a run shows the need); builds on ADR-024, ADR-026, ADR-029, ADR-030
- [ADR-032](032-drop-weak-features.md) Drop the weak features from the orders (2026-12-02, accepted (three seeds, ADR-033)): chosen foreshadowing and conflict dropped; against: all six features (control, run 1), twist dropped too; builds on ADR-030, ADR-031, ADR-033
- [ADR-033](033-three-seeds-every-comparison.md) Every comparison on three seeds (2026-12-02, accepted): chosen every variant on 3 seeds, mean ± std; against: one seed and a threshold from the seed noise (ADR-013, control); builds on ADR-013
- [ADR-034](034-field-dropout.md) Field dropout for the studio order (2026-12-02, rejected (three seeds: bad ending gains, twist and the words lose)): chosen plot and sentence each left out at random, half of the time; against: orders with every field the dataset pair has (control, run 2 of ADR-032); builds on ADR-031, ADR-032, ADR-033
- [ADR-035](035-studio-format-orders.md) Orders in the studio's format: three words and four switches (2026-12-03, rejected (step 1, three seeds: bad ending and the language gain, the words and dialogue lose)): chosen words and features only, no plot, no sentence, no summarize task; against: dataset orders with the plot, the sentence and the summarize task (control, run 2 of ADR-032), words, features and the sentence (first version of this ADR, withdrawn by the author before training), a plot field in the studio (rejected by the author: free text, no control over length or words, it can contradict the features); builds on ADR-031, ADR-032, ADR-033, ADR-034
- [ADR-036](036-replay.md) Replay of pretraining text in the instruction stage (2026-12-05, accepted: replay 3 of 32 (the author, 2026-12-06); replay 10 of 32 out (the words lose)): chosen replay, 3 of 32 windows; against: dataset orders without replay (control, run 2 of ADR-032), replay, 10 of 32 windows (rejected: the words lose), orders without the plot (ADR-034, ADR-035, rejected: the words lose); builds on ADR-031, ADR-033, ADR-034, ADR-035
- [ADR-037](037-qat-w4r.md) Quantization-aware training of the instruction model for the board (W4R) (2026-12-06, accepted): chosen QAT W4R, 30M tokens; against: no QAT (control: W4R of replay 3, seed 0, as trained); builds on ADR-024, ADR-026, ADR-036
- [ADR-038](038-commits-point-to-adrs.md) Commits point to ADRs, ADRs list no commit hashes (2026-12-12, accepted): chosen only the commit carries `ADR: NNN`; against: links both ways, the ADR lists the hashes (control, ADR-001); builds on ADR-001
- [ADR-039](039-colab-notebook.md) A Colab notebook repeats the whole recipe in PyTorch: fp16 compute with fp32 master weights on a T4 (2026-12-14, accepted): chosen fp16 compute with fp32 master weights and optimizer, bf16 on Ampere and later; against: pure fp32, pure fp16; builds on ADR-004, ADR-037
- [ADR-040](040-board-firmware.md) The board firmware: its own Wi-Fi network by default, stories made as in the studio (2026-12-14, accepted): chosen the board's own network by default, home Wi-Fi from `firmware/.env` as an option, the studio's word push, spelling automaton and min-p; against: home Wi-Fi from the build as the default (the bench firmware), greedy or plain sampling on the board; builds on ADR-005, ADR-027, ADR-037, ADR-039
<!-- /tree -->
