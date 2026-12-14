# ADR-040. The board firmware: its own Wi-Fi network by default, stories made as in the studio

- **Status:** accepted
- **Date:** 2026-12-14
- **Decided by:** the author (the board's own network as the default, home Wi-Fi only as a build option with a warning); the studio's sampling on the board on Claude's proposal
- **Links:** builds on ADR-005, ADR-027, ADR-037, ADR-039
- **Branches:** home Wi-Fi from the build as the default (the bench firmware); **the board's own network by default, home Wi-Fi from `firmware/.env` as an option (chosen)**; greedy or plain sampling on the board; **the studio's word push, spelling automaton and min-p (chosen)**
- **Plan section:** none

## Context

The board benches (`experiments/board-bench/generate-wifi`) measured speed, not use: one fixed order, greedy tokens,
and the home network from a git-ignored `.env`. micro-qwen3's published firmware starts its own network instead, and
the browser flasher (tensorlupa.com/flash) writes one image to anyone's board, so that image cannot depend on a
network or carry one. The author asked for the same default for micro-qwen4: a self-contained firmware, with joining
the home network left as an option for those who build it themselves, and a warning that such a build holds the
Wi-Fi password and must not be published.

The studio makes a story from the order with more than sampling: a growing push (logit bias) for the requested words
not used yet, a spelling automaton that finishes a started word, the service ids masked, then top-k 40 and min-p 0.02
at temperature 0.6 (tensorlupa `engine/viz4.c`). The board image had no BPE merges, so the board could not encode the
words someone types.

## Decision

`firmware/` is the web demo: micro-qwen3's page and queue on the micro-qwen4 engine and the two-core split of ADR-027.

- **Network.** By default the board starts the network `micro-qwen4` (password `microqwen`) and serves the page at
  http://192.168.4.1. With `firmware/.env` (`WIFI_SSID`, `WIFI_PASS`) the build joins that network and answers at
  http://micro-qwen.local. The build reconfigures by itself when `.env` appears or goes away (checked with a fake
  network name). The README and the CMake output warn that such a build holds the password.
- **Release.** `firmware/release.sh MODEL VERSION` refuses to run while `.env` exists, builds from a clean folder,
  fails if the firmware has the home Wi-Fi code, and merges the bootloader, the partition table, the firmware and the
  model into one image for `write_flash 0x0`.
- **Stories.** The order as the model learned it (`<|endoftext|> USER WORDS ... FEATURES ... ASSISTANT`), then every
  step as the studio's `viz4.c`, with micro-qwen3's text code (`firmware/components/mqtext`, a copy of
  `microqwen.c`). Completion mode continues a text with no words pushed.
- **Image.** `scripts/pack_mq4w.py` writes the BPE merges into every image, the board's too (+23 KB). The published
  board file has to be packed again; its weights and tables do not change.
- **Memory.** The text buffers, the word push state, the job queue and the token buffer live in PSRAM: with Wi-Fi up,
  internal SRAM is the short resource (35 KB free after the server, as the bench's 38 KB).

## Results

On the author's board (ESP32-S3 N16R8), the published QAT model packed again with the merges:

| Check | Result |
|---|---|
| Engine vs the board-rounded reference | next token agrees at 46 of 48 positions |
| Console, order "dragon cookie school", seed 278 | 38.2 tok/s, all 3 words |
| Console, "cat moon cake" with a moral | 37.5 tok/s, all 3 words, the story ends with a lesson |
| Page stream over Wi-Fi (home Wi-Fi test build), "cat moon cake" with dialogue, seed 278, 3 runs | 35.3-35.6 tok/s, the same 132 tokens every run, all 3 words |
| Release image (10.2 MB) written at 0x0 | boots into the board's own network, the same story |

The bench gave 40.8 tok/s with Wi-Fi idle and 37.9 streaming for greedy tokens; the 2-3 tok/s here go to sampling
over the 4128 ids, the word push and printing. One early stream in the test ended after 30 tokens without its last
event; the next four runs were complete and it did not come back.

## Consequences

- The board writes the same kind of stories as the studio, from the 4-bit QAT weights. The studio's tested seeds do
  not carry over: the weights differ (8 bits there), so the same seed gives another story.
- The 4-bit file on Hugging Face and any Colab board file made before this change lack the merges and do not load in
  the firmware (it says so on the console).
- The text code is a third copy of micro-qwen3's `microqwen.c` (after micro-qwen3 and the studio); changes there have
  to be copied by hand.

## Data

- Firmware: `firmware/` (`main/main.c`, `main/index.html`, `release.sh`, `components/mqtext/`)
- Scripts: `scripts/pack_mq4w.py`
- Logs: console and stream captures of 2026-12-14, not kept (the home network address was in them)
