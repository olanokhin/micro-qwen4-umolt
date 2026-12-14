# micro-qwen4-UMoLT

[![Try it in TensorLupa](https://img.shields.io/badge/TensorLupa-try_in_browser-f2b33d)](https://tensorlupa.com/models/micro-qwen4-umolt) [![Flash a board from the browser](https://img.shields.io/badge/ESP32--S3-flash_from_browser-555)](https://tensorlupa.com/flash?m=q4) [![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-ffd21e)](https://huggingface.co/olanokhin/micro-qwen4-umolt) [![License: Apache 2.0](https://img.shields.io/badge/license-Apache_2.0-blue)](LICENSE) [![Ko-fi](https://img.shields.io/badge/Ko--fi-buy_me_a_coffee-ff5e5b?logo=ko-fi&logoColor=white)](https://ko-fi.com/olanokhin)

**On the site:** [About the model](https://tensorlupa.com/models/micro-qwen4-umolt) · [How it was made](https://tensorlupa.com/docs/model/how-micro-qwen4-was-made/)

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
| `firmware/` | The board's web demo (ESP-IDF): its own Wi-Fi network, a page that orders stories and streams them, the USB console; `release.sh` builds the one-file release image |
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

The notebook repeats the whole recipe on a T4 GPU in about 4.5 hours: the tokenizer and the data from TinyStories,
the base model, instruction tuning, and quantization-aware training for the board. Every step saves its result to your
Google Drive, so after a disconnect you run the notebook again and it continues where it stopped. At the end you get
the 8-bit file for the [TensorLupa](https://tensorlupa.com) studio, the 4-bit file for the board, and the float32
weights. `QUICK = True` runs the whole chain on a small slice of the data in about 20 minutes.

The full run was made in one session on a T4 paid with Colab compute units. On the free tier it can take several
sessions, and whether it fits is up to Colab: free notebooks run for at most 12 hours, often less, depending on
availability and on how much you used Colab lately; idle runtimes are stopped; the limits are not published and
change over time ([Colab FAQ](https://research.google.com/colaboratory/faq.html)). The notebook is built for this:

- Let it connect your Google Drive. Every step writes its result there, and the training steps also save a checkpoint
  every 10 minutes.
- Go step by step. The steps take about 25 minutes (data), 2.7 hours (base model, including about 8 minutes of the
  first compile), 30 minutes (instruction data), 40 minutes (instruction tuning) and 10 minutes (QAT). The base model
  is the longest one; start it at the beginning of a fresh session and keep the tab open.
- After a disconnect, or the next day if the free GPU time ran out, run the notebook again. Finished steps are skipped,
  and a training step goes on from its last checkpoint: you lose at most 10 minutes of training and the compile.

There is no guarantee that the free tier gives a GPU for long enough at a given time.

The model in the notebook is a PyTorch port of the MLX code with the same parameter names; it was checked against MLX
on the published weights (ADR-039).

## Run it on a board

You need an ESP32-S3 module with 16 MB flash and 8 MB PSRAM (N16R8).

**From a terminal, without ESP-IDF.** Download `micro-qwen4-umolt-esp32s3-v1.0.0.bin` from the
[latest release](../../releases/latest): it holds the bootloader, the partition table, the firmware and the model in
one file.

```bash
pip install esptool
esptool.py --chip esp32s3 --port PORT write_flash 0x0 micro-qwen4-umolt-esp32s3-v1.0.0.bin
```

**From source,** with ESP-IDF 5.3. The model is the 4-bit file from
[Hugging Face](https://huggingface.co/olanokhin/micro-qwen4-umolt) (`board/micro-qwen4-umolt-qat-w4r.mq4w`) or the one
your Colab run made; it goes into its own partition:

```bash
cd firmware
idf.py set-target esp32s3
idf.py -p PORT flash
esptool.py --chip esp32s3 --port PORT --after no_reset write_flash 0x210000 micro-qwen4-umolt-qat-w4r.mq4w
```

**Using it.** The board starts its own Wi-Fi network **micro-qwen4** (password `microqwen`). Join it and open
http://192.168.4.1. Type up to three words and switch on a dialogue, a bad ending, a moral or a twist if you like; the
story appears as it is written, in small batches every 50 ms, with the speed. Completion mode continues a text of your
own instead. The same seed writes the same story again, and the page shows the seed of every story. Two devices can
join at once: one story is written while the next one waits. The network name and password are `AP_SSID` and
`AP_PASS` at the top of `firmware/main/main.c`.

The USB console works too: type the start of a story, or `/words cat moon cake moral` to order one (the feature names
are `dialogue`, `bad-ending`, `moral` and `twist`); `/seed 278` before it fixes the seed of the next story.

The board makes a story the way the TensorLupa studio does: the order as special tokens, a growing push for the
requested words not used yet, a started word finished letter by letter, then top-k 40 and min-p 0.02 at temperature 0.6.
It writes about 38 tokens per second, 35 while streaming to the page. The model runs on core 1 and hands half of every
matrix to core 0, which also runs Wi-Fi and the web server (ADR-027).

**Join your home Wi-Fi instead (optional).** Copy `firmware/.env.example` to `firmware/.env`, fill in your network
name and password, and build from source as above. The board then joins your network and the page is at
http://micro-qwen.local (or the address the console prints). Delete `.env` to go back to the board's own network.

> A firmware built with `firmware/.env` contains your Wi-Fi name and password in plain form. Do not publish it, share
> the .bin or flash it to a board you give away. `firmware/release.sh` refuses to build while `.env` exists.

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
