# micro-qwen4-UMoLT

A small hybrid language model, **15,220,082 parameters**, that writes short stories to order: three words and a few
switches (dialogue, a bad ending, a moral, a twist). It is built for an ESP32-S3 microcontroller and runs in the
browser in [TensorLupa](https://tensorlupa.com), where every step of it can be inspected.

This is the author's version of a Qwen-style hybrid, not a small copy of Qwen. It starts from the architecture of
[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), whose code is in Hugging Face transformers as
the experimental Qwen4, hence the 4 in the name. At this scale the original recipe would have to keep the n-gram
layer; it was built, tested and taken out (ADR-023). In its place the model got loops from the
[Mixture-of-Loops Transformer](https://arxiv.org/abs/2611.34923) in a U-shaped form that Qwen does not have, hence
**UMoLT**.

> Not affiliated with Qwen or Alibaba Cloud. "Qwen" refers to the architecture that was the starting point. The
> weights, the vocabulary, the sizes and the loops are our own.

## At a glance

| | |
|---|---|
| parameters | 15,220,082 (about 3M active per token) |
| layers × width | 5 × 192 |
| layers | Gated DeltaNet, attention, Gated DeltaNet, then Gated DeltaNet and a layer that reads the loop memory |
| Gated DeltaNet | 3 value heads of 32 × 32, one key head shared by all three |
| attention | layer 2, 4 heads × 64, one key-value head, no position encoding; layer 5 reads only the loop memory |
| MLP | a mixture of experts: a shared expert and 24 experts of 192 neurons, 2 per token |
| loops | U-MoLT 3+2: layers 1 to 3 are the encoder, their output is the loop memory; layers 2 and 5 read it |
| vocabulary | 4,096 text tokens, `<\|endoftext\|>` and 31 slots for order markers (13 used) |
| context | 512 tokens |
| training | 514M tokens of TinyStories V2 from scratch, then 120M tokens of TinyStoriesInstruct orders with 3 of 32 windows of replayed pretraining text |
| in the browser | 8-bit weights, 15.6 MB |
| on the board | 4-bit (W4R) after quantization-aware training, 8.0 MB; it writes 35.6 tokens per second on one core of an ESP32-S3 microcontroller (33.6 while streaming over Wi-Fi) and 41.4 on both cores (37.9 streaming, ADR-027) |

## How it was made

Every fork of the design (layout, heads, attention, experts, vocabulary, optimizer, n-gram layer, loops, the
instruction stage, quantization) is an Architecture Decision Record in [`docs/adr/`](docs/adr/README.md): the
hypothesis, the grid of options, the runs, the numbers and what was chosen, with the branches that lost. The README
there has the index and the decision tree. ADR-001 to ADR-025 were reconstructed on 2026-12-01 from the run logs,
the git history and the working notes; from ADR-026 on, each ADR was opened before its runs.

Every comparison since ADR-033 runs on three seeds and is reported as mean ± std. A commit that records a decision
carries the line `ADR: NNN`: `git log --grep='ADR: 026'` lists the commits of one decision.

## What is in this repository

| Folder | Contents |
|---|---|
| `micro_qwen4/` | The model in MLX (`model.py`), Metal kernels for Gated DeltaNet, RoPE and the loss, the Muon optimizer, board rounding for QAT (`quant.py`) |
| `scripts/` | Data preparation, the trainer (`train.py`), the evals, the export to the C engine and the board image, and the grid scripts of every ADR |
| `esp/` | The C inference engine (`mq4.c`), the image format, and `host_check.c`, which runs the engine on a computer and compares it with MLX |
| `experiments/` | Board benchmarks (memory, layouts, Wi-Fi), the instruction eval detectors, data fit and overlap checks |
| `colab/` | The Colab notebook that trains the model from scratch in PyTorch (`train_micro_qwen4.ipynb`), its source and the PyTorch port of the model (`mq4_torch.py`) |
| `tests/` | Kernel and model tests |
| `docs/adr/` | The decision records |

The weights are on Hugging Face: [olanokhin/micro-qwen4-umolt](https://huggingface.co/olanokhin/micro-qwen4-umolt).

## Running it

On a Mac with Apple silicon:

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
export PY=.venv/bin/python
PYTHONPATH=. $PY -m pytest tests
```

The grid scripts in `scripts/*.sh` are the exact commands behind the ADRs. They expect the prepared datasets in
`data/` (built by `scripts/prepare_data.py` and `scripts/prepare_instruct.py` from TinyStories) and a working copy of
the one being trained in `data-hot/`, and write the runs to `runs/`. Training uses MLX only.

The C engine on a computer:

```bash
mkdir -p build && cc -O2 -o build/host_check esp/host_check.c esp/mq4.c esp/mq4_build.c esp/mq4_image.c -lm -lpthread
build/host_check model.mq4w img 150
```

### Train it on Colab

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olanokhin/micro-qwen4-umolt/blob/main/colab/train_micro_qwen4.ipynb)

The notebook repeats the whole recipe on a free T4 GPU in about 3.5 hours: the tokenizer and the data from
TinyStories, the base model, instruction tuning, and quantization-aware training for the board. Every step saves its
result to your Google Drive, so after a disconnect you run the notebook again and it continues where it stopped. At
the end you get the 8-bit file for the [TensorLupa](https://tensorlupa.com) studio, the 4-bit file for the board, and
the float32 weights. `QUICK = True` runs the whole chain on a small slice of the data in about 20 minutes.

The model in the notebook is a PyTorch port of the MLX code with the same parameter names; it was checked against MLX
on the published weights (ADR-039).

## Related

- [TensorLupa](https://tensorlupa.com): the studio where this model and micro-qwen3 run in the browser, with every
  step shown. Source: [olanokhin/tensorlupa](https://github.com/olanokhin/tensorlupa).
- [micro-qwen3](https://huggingface.co/olanokhin/micro-qwen3): the first model, Qwen3's architecture block by block,
  1M parameters.
- [micro-qwen3-esp32](https://github.com/olanokhin/micro-qwen3-esp32): micro-qwen3 on the ESP32-S3, with a page to
  flash a board from the browser.

## License

Apache 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The model was trained on
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), released under CDLA-Sharing-1.0, and on
[TinyStoriesInstruct](https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct) by the same authors, Eldan and
Li (2023); the TinyStoriesInstruct page states no license.

## References

- Qwen Team (2026). On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability.
  [Technical report](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf).
- Lianghui Zhu, Shijie Wang, Xinggang Wang, Jinze Bai, Bo Wang, Xiang Bai (2026).
  [Mixture-of-Loops Transformer](https://arxiv.org/abs/2611.34923). arXiv.
- Ronen Eldan, Yuanzhi Li (2023). [TinyStories: How Small Can Language Models Be and Still Speak Coherent
  English?](https://arxiv.org/abs/2305.07759)
