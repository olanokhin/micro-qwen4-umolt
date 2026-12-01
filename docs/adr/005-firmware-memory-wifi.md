# ADR-005. Firmware: 32 KB data cache, Wi-Fi in 50 ms batches

- **Status:** accepted
- **Date:** 2026-11-28
- **Decided by:** the author (50 ms batches); the 32 KB cache by measurement, on Claude's proposal
- **Branches:** cache 64 KB (control); cache 16 KB; **cache 32 KB (chosen)**; Wi-Fi code in flash; batches of 250 ms; batches of 1 s; the whole story at the end; **batches of 50 ms (chosen)**
- **Plan section:** `docs/plan.md`, V0 (memory measurement, P1, P2)

## Context

The micro-qwen4 model needs the board's internal memory: the GDN state and the KV cache of window 512 (ADR-002),
later the shared experts. Little of it is free: in the full micro-qwen3 web firmware 14 KB remained after Wi-Fi. The
author asked what the 512 KB is taken by and what can be shrunk. The largest adjustable reserve: the 64 KB data cache,
through which the weights from PSRAM and flash pass.

The second question: what the page costs. By the micro-qwen3 journal, sending every token gave 67 tok/s against 74
in the console, batches of 50 ms brought the page up to 72. The author proposed sending the whole story at the end.

## Hypothesis

The data cache can be made smaller without losing PSRAM speed. Rare sending will bring back the console speed but
take away the smoothness of the text on the page.

## Options

| Option | What changes |
|---|---|
| cache 64 KB (control) | as in micro-qwen3 |
| cache 32 KB / 16 KB | lines of 64 B / 32 B |
| Wi-Fi code in flash | `ESP_WIFI_IRAM_OPT=n`, `ESP_WIFI_RX_IRAM_OPT=n` |
| batches of 50 ms (control), 250 ms, 1 s, whole at the end | the interval for sending tokens to the page |

## How we tested

- Cache: `experiments/board-bench/membench`, the same 2 MB through the board's W4R kernel, 3 passes, no Wi-Fi.
- Memory with Wi-Fi (P2): a copy of the micro-qwen3 web firmware (`experiments/board-bench/wifi`), an order in the
  console "cat moon cake", seed 35, 160 tokens.
- Sending (P1): the board in station mode on the home network, name `micro-qwen.local` via mDNS; the page is opened
  from the Mac, the firmware cycles through the intervals, the story text is the same. At first P1 was dropped (an
  estimate from the journal, `a7ba493`); station mode made it possible to measure it without a phone.

## Results

| Data cache | Free internal (membench) | W4R from PSRAM | After Wi-Fi (web firmware) | Order in the console |
|---|---|---|---|---|
| 64 KB | 344 KB | 80.0 MB/s | 14 KB | 75.0 / 74.5 tok/s |
| **32 KB** | **375 KB (+31)** | **79.8** | **45 KB** | **74.5 / 74.6** |
| 16 KB | 374 KB | 54.0 (−32%) | | |
| 32 KB + Wi-Fi code in flash | | | 62 KB (+17) | 74.1 / 74.1 (−0.5%) |

Wi-Fi with the web server costs ~115 KB of internal memory: ~65 KB statically and ~50 KB at startup. Station mode with
mDNS is 3 KB more expensive than the access point (42 KB free after Wi-Fi against 45): mDNS 2.4 KB statically and
~5 KB at runtime.

| Sending to the page | Events per story | tok/s | Vs the console (74.5) |
|---|---|---|---|
| **batches of 50 ms** | 41 | 73.1 / 73.4 | −1.5% |
| batches of 250 ms | 10 | 73.9 / 74.0 | −0.7% |
| once per 1 s | 3 | 74.6 / 74.5 | 0 |
| whole at the end | 1 | 74.4 / 74.4 | 0 |

## Decision

- **Data cache 32 KB** in all micro-qwen4 firmware: +31 KB without losing speed; 16 KB adds no space (the same block
  is freed) and slows PSRAM down by a third.
- **The stream to the page in batches of 50 ms.** By the numbers Claude proposed 250 ms (−0.7%). The author looked at
  the page: "batches of 250 milliseconds already look choppy and in big chunks, while 50 milliseconds looks super
  smooth, and it costs only 1.5%" (translated from Russian). The old "minus 10%" referred to sending every token.
- The Wi-Fi code stays in IRAM. Flash gives +17 KB for −0.5% with Wi-Fi idle, but under streaming in micro-qwen3 it
  cost 67 → 64 tok/s (`wifi.log`: it suits the rare-sending mode); kept as a reserve, not included in the firmware.
- mDNS was kept; if 5 KB are short, they can be found by removing mDNS (the author's words). Station mode is only for
  lab builds with `.env`; the public firmware serves its own access point.

## Consequences

- The firmware `experiments/board-bench/layouts` and `generate` are built with `CONFIG_ESP32S3_DATA_CACHE_32KB=y`.
- The SRAM budget of the demo with Wi-Fi is counted from ~115 KB for Wi-Fi (ADR-022 and the SRAM block in V0).
- Wi-Fi also works during generation: core 0 is busy with the network, which is part of the argument for one core for
  the model (ADR-006).

## Data and commits

- Firmware: `experiments/board-bench/membench`, `experiments/board-bench/wifi`
- Logs: `experiments/board-bench/membench.log`, `experiments/board-bench/wifi.log`
- Commits: `26c4c0b` memory and cache measurement; `a7ba493` P2, 32 KB cache in the micro-qwen4 firmware; `16e460c`
  station mode from `.env`; `b3c73c4` mDNS; `28836fc` station memory with mDNS; `efcd3cf` P1 from the Mac; `e053b39`
  decision: batches of 50 ms
