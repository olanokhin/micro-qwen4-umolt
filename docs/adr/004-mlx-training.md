# ADR-004. Training on MLX: bf16 with fp32 master weights, custom Metal kernels

- **Status:** accepted
- **Date:** 2026-11-29
- **Decided by:** the author (MLX instead of PyTorch, custom kernels); bf16 and the cache limit on Claude's proposal
- **Links:** builds on ADR-003
- **Branches:** PyTorch in Colab (control); PyTorch MPS on the Mac; MLX fp32 on ops; **MLX bf16 with fp32 master weights and custom Metal kernels (chosen)**
- **Plan section:** `docs/plan.md`, "Order" items 1 and 3, G (training budget)

## Context

The Qwen4 code is written in torch, and the micro-qwen3 base was trained in Colab on PyTorch. The plan draft of
27 November (`18b8035`) called for "the model in PyTorch (Colab) and in MLX (Mac)". A micro-qwen3 lesson: on this
same Mac the PyTorch notebook via MPS ran at 84 thousand tok/s, the MLX lab trainer at 245 thousand. On 28 November
the author asked: "We are on a MacBook. Why are we considering PyTorch again and not going straight to MLX?"
(translated from Russian)

mlx-lm has the same GDN cell, but its Metal kernel is only for the forward pass, and the path on ops loops over the
tokens. Every grid costs hours, so training speed directly sets the number of options we have time to test.

## Hypothesis

On the Mac MLX is the fastest; bf16 will speed up the step without losing quality if the GDN recurrence and the master
weights stay in fp32; fused Metal kernels will speed up the GDN layers, which eat the time of deep layouts.

## Options

| Option | What changes |
|---|---|
| PyTorch in Colab (control) | the micro-qwen3 path; GPU over the network, a separate notebook |
| PyTorch MPS on the Mac | the same Qwen code in torch; in micro-qwen3 three times slower than MLX |
| MLX fp32 on ops | chunked GDN with the triangular solve through products of square matrices |
| MLX bf16 + fp32 master weights + Metal kernels | GDN, convolution with SiLU, the output loss and RoPE as custom kernels |

## How we tested

Each kernel was checked before it was switched on: the output and the gradients equal the version on ops, the whole
model equals the step-by-step reference (`tests/test_model.py`, `tests/test_gdn_kernel.py`, `tests/test_ce_kernel.py`,
`tests/test_rope_kernel.py`). Time was measured on one layer or one step; bf16 quality was measured with a 5×192 run
on 50M tokens against the same in fp32.

## Results

| Step | Before | After | Commit |
|---|---|---|---|
| bf16, fp32 master weights | 5×192 44.5K tok/s; 12×128 26.5K | 52.5K (+18%); 32.3K (+22%) | `def2de0` |
| bf16, quality (50M) | 0.5588 bpb, 19.8 min | 0.5590, 17.1 min | `runs/lr-5x192-5e-3-fp32`, `runs/lr-5x192-5e-3` |
| GDN kernel, layer forward + backward | 74.5 ms (3 heads), 46.4 (2) | 24.1; 16.7; 5×192 step ×1.39 | `d1a31fa` |
| convolution + mask + SiLU | 13.8 ms; GDN layer 49.6 | 6.7; 41.2 | `0ed2bed` |
| GDN kernel, recompute chunk 32 | 21.8 ms (3 heads), 16.4 (2) | 16.5; 12.3 | `43d2759` |
| loss on bf16 logits, fp32 math | output + loss 48.0 ms | 24.6 | `4e689e1` |
| RoPE kernel, background batch preparation | | no separate number in the sources | `a5f0fd2` |

- After all the kernels, training on 200M (the trust threshold, plan G): 3×256 88K tok/s, 5×192 75K, 12×128 48K. For
  comparison, the first trainer check in fp32 gave ~39K on 5×192 (`44616dc`).
- The difference of 0.0002 bpb between fp32 and bf16 is smaller than the seed noise (±0.0007, ADR-013). The GDN kernel
  is even more accurate than the chunked version: that one loses ~1e-7 on the decay gradients because of subtractions
  in the cumulative sums.
- On 30 November the laptop froze and rebooted out of memory: training held 9.4 GB with 2.4 GB in use, the rest was
  held by the MLX buffer cache. After the cache limit of 1 GB (`--cache-gb`) a run holds 3.1 GB, 3.7 at peak, at the
  same speed (65.1K).

## Decision

Training only on MLX in `scripts/train.py`: bf16 for compute, the master weights and the GDN recurrence in fp32,
custom Metal kernels by default, the MLX cache no larger than 1 GB. The PyTorch notebook is not used on the Mac. The
author proposed the training kernel themselves: the ready mlx-lm kernel proves a kernel can be made, "only it is not
made for training".

## Consequences

- All runs since 29 November are in bf16 on the kernels; the fp32 runs of the learning rate grid were renamed to
  `*-fp32` and are not mixed directly with the new ones.
- The more GDN layers, the larger the kernel gain (×1.39 for 5×192, ×1.12 for 3×256 by the measurement of
  29 November): grids on deep layouts became cheaper. 12×128 still trains the slowest (48K against 75K for 5×192).
- Runs go one at a time: two at once do not fit into memory. If a run died without an error, check memory first
  (`footprint`, not RSS: Metal memory is not visible in RSS).

## Data and commits

- Code: `micro_qwen4/model.py`, `micro_qwen4/gdn_kernel.py`, `micro_qwen4/ce_kernel.py`, `micro_qwen4/rope_kernel.py`,
  `scripts/train.py`
- Runs: `runs/lr-5x192-5e-3-fp32`, `runs/lr-5x192-5e-3`
- Commits: `44616dc` the model on MLX, data, trainer; `def2de0` bf16 with fp32 master weights (+18–22%); `d1a31fa` GDN
  kernel forward and backward; `0ed2bed` GDN input kernels; `d394c9a` backward pass of the GDN kernel without a second
  forward; `4e689e1` output loss kernel; `43d2759` recompute chunk 32; `a5f0fd2` RoPE kernel and background batches;
  `5437bf7` MLX cache limit of 1 GB after the out-of-memory reboot
