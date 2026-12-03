<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# SparkModelBench v2 · Ling-3.2-air & LingSante-3.1-air-VL head-to-head on one Spark (2026-12-02)

Full [SparkModelBench v2](https://enntity.github.io/sparkmodelbench/) comparison on one idle NVIDIA DGX Spark (GB10, 128 GB unified memory) covering all five Ling-family entries on the public leaderboard:

- **SparkLing 0.1.5 (`Ling-3.2-air`)** — Atlas `f9d0ebf95` (`ghcr.io/enntity/atlas-sparkling:0.1.5`), NVFP4A16 checkpoint, FP16 latent MLA KV (262K window, 2.15M shared KV pool), native MTP K-ladder (`1:2, 4:1, 8:1`).
- **SparkLing 0.1.5 (`LingSante-3.1-air-VL`)** — same image and engine, NVFP4-RNE checkpoint with borrowed Ling-3.2-air MTP layer (131K window).
- **vLLM Nightly (`MTP ×3`)** — pinned vLLM nightly serving the same `Ling-3.2-air` NVFP4A16 checkpoint with 3-token MTP drafting (262K window).
- **Project Maya `v1.1.91` (`maya-ling`)** — [`mw00/project-maya`](https://github.com/mw00/project-maya) @ `ecda34a` compiled for CUDA `sm_121` `aarch64`, `--offload gpu` (100% GPU resident), `--drafting on`, 262K FP16 MLA KV, serving [`peasantsmith/Ling-3.2-air-Maya-GGUF`](https://huggingface.co/peasantsmith/Ling-3.2-air-Maya-GGUF) (`Ling-3.2-air-Maya-L-IQ3_S`, 59.2 GB, ~3.4 bpw).
- **`llama.cpp` + MTP (`Q4_K_M`)** — [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) @ `ee46715` compiled for CUDA `sm_121` (`llama-server -ngl 999 -c 262144 -np 8 --kv-unified --flash-attn on --jinja --spec-type draft-mtp`), serving [`bartowski/Ling-3.2-air-GGUF`](https://huggingface.co/bartowski/Ling-3.2-air-GGUF) (`Ling-3.2-air-Q4_K_M`, 80.4 GB).

SparkLing 0.1.5 and vLLM MTP ×3 retain their November 26–28 serving receipts (`decode`, `prefill`, `c4`, `concurrency`) with the three SparkModelBench v2 lanes (`quality` 12 tasks, `needles` 24 queries across 16K–128K, `fidelity` 46 short chunks + 32K codebase doc) backfilled on December 2. Project Maya and `llama.cpp` ran the complete SparkModelBench v2 suite plus RigMark concurrency end-to-end on December 2.

## Head-to-head summary

| Metric (`n=5` decode / `n=3` prefill, C4 & conc / `n=1` quality) | **SparkLing 0.1.5** (`Ling-3.2-air`) | SparkLing 0.1.5 (`LingSante VL`) | vLLM (`MTP ×3`) | Project Maya `v1.1.91` (`IQ3_S`) | `llama.cpp` + MTP (`Q4_K_M`) |
|---|---:|---:|---:|---:|---:|
| **SparkIndex (0–100)** | **94.1** | 89.7 | 78.3 | 61.5 | 52.5 |
| **RigMark Quality (12 tasks, 300 s)** | **9/12** (1,121.0 s) | **9/12** (**778.4 s**) | **9/12** (1,084.2 s) | 8/12 (919.4 s) | 8/12 (1,004.6 s) |
| **2-hop Needles (16K / 32K / 64K / 128K)** | **24/24** (6 · 6 · 6 · 6) | 16/18 (6 · 6 · 4 · *skip*) | **24/24** (6 · 6 · 6 · 6) | 23/24 (6 · 6 · 5 · 6) | 9/24 (5 · 3 · 1 · **0**) |
| Needles wall time (s) | **374.9** | 271.8 | 488.7 | 1,061.3 | 1,394.0 |
| **Fidelity · short NLL (24,856 tok)** | **1.5505** (Δ `+0.0027`) | **1.5555** (Δ `0.0000`) | **1.5452** (Δ `-0.0026`) | *unsupported (404)* | *omitted* |
| **Fidelity · 32K NLL (32,504 tok)** | **0.7045** (Δ `+0.0011`) | **0.7529** (Δ `0.0000`) | **0.7022** (Δ `-0.0012`) | *unsupported (404)* | *omitted* |
| **Decode · code / prose / struct (tok/s)** | **66.15** / 57.10 / **67.14** | 60.78 / 56.77 / 60.32 | 42.47 / 37.70 / 41.87 | 65.10 / **61.56** / 65.43 | 54.97 / 46.80 / 55.86 |
| Decode completion gates | **15/15** | 13/15 | 10/15 | 11/15 | 11/15 |
| **Cold prefill · 8K / 32K / 64K / 128K (tok/s)** | **3,730 / 3,476 / 3,042 / 2,408** | 3,712 / 3,468 / 3,042 / *skip* | 3,082 / 2,768 / 2,391 / 1,842 | *chat-only (404)* | */tokenize schema* |
| **Warm replay TTFT · 32K (s)** | **0.015** | **0.016** | 1.103 | — | — |
| **Staggered C4 · wall / max gap (s)** | 36.71 / 0.14 | **36.61** / 0.16 | 73.30 / 0.40 | 87.26\* / 0.30 | 123.22 / 3.82 |
| **Concurrency · C1 / C2 / C4 / C8 (agg tok/s)** | 56.5 / **84.4** / **125.8** / 141.5 | 53.4 / 79.5 / 104.3 / 129.4 | 41.5 / 73.1 / 112.2 / **174.4** | **58.5** / 60.5 / 60.8 / 61.1 | 46.0 / 71.9 / 98.4 / 140.3 |

\*Project Maya rejects `ignore_eos` with HTTP 400 (`maya-ling` does not expose `logit_bias`), so its staggered C4 lane ran with SparkModelBench's `--portable` mode; all 4 rounds × 4 streams completed `400/400` tokens cleanly through its FIFO single-stream queue.

## SparkIndex pillar breakdown

| Contender | Total | Quality (25) | Recall & Fidelity (20) | C4 (20) | Prefill (15) | Decode (12) | Concurrency (8) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SparkLing 0.1.5 (`Ling-3.2-air`)** | **94.1** | **20.0** | **20.0** | **20.0** | **15.0** | 11.9 | 7.2 |
| SparkLing 0.1.5 (`LingSante VL`) | 89.7 | 19.3 | 18.3 | **20.0** | 14.6 | 11.1 | 6.4 |
| vLLM Nightly (`MTP ×3`) | 78.3 | 18.3 | **20.0** | 13.0 | 11.3 | 7.6 | **8.0** |
| Project Maya `v1.1.91` (`IQ3_S`) | 61.5 | 17.0 | 15.1 | 11.9 | 2.2 | **12.0** | 3.3 |
| `llama.cpp` + MTP (`Q4_K_M`) | 52.5 | 17.0 | 8.1 | 8.7 | 2.2 | 9.8 | 6.6 |

## Observations

- **Distribution fidelity (`echo`):** SparkLing 0.1.5 and vLLM Nightly (`MTP ×3`) agree within `0.0053` nats short (`1.5505` vs `1.5452` over `24,856` tokens) and `0.0023` nats at 32K (`0.7045` vs `0.7022` over `32,504` tokens), with zero non-finite logprobs.
- **12-task RigMark Quality (`n=1`, 300 s):** All three official NVFP4 runs (`SparkLing` Ling-3.2-air, `LingSante VL`, and `vLLM`) passed `9/12`; both GGUF re-quants (`Project Maya IQ3_S` and `llama.cpp Q4_K_M`) dropped to `8/12`, failing `go-worker-pool`, `go-transfer-ledger`, `statement-redact`, and `multilingual-evidence`.
- **2-hop long-context retrieval:** `SparkLing` and `vLLM` passed `24/24` through 128K, and `Project Maya` held `23/24` (`6/6` at 128K) even at ~3.4 bpw `IQ3_S`. `llama.cpp` + MTP (`Q4_K_M`) degraded progressively with depth (`5/6` at 16K, `3/6` at 32K, `1/6` at 64K, `0/6` at 128K = `9/24`), returning wrong 8-digit values on 6 clean stops and hitting the 2,048-token cap on 9 queries.
- **Concurrency vs single-stream:** Project Maya reaches `65.1 / 61.6 / 65.4 tok/s` single-stream decode (edging SparkLing on prose at `61.6` vs `57.1` tok/s) but runs a serial FIFO queue (`58.5 → 61.1` aggregate tok/s across C1–C8, `87.3 s` C4 wall). `llama.cpp` scales multi-stream concurrency cleanly (`46.0 → 140.3` tok/s at C8) via `-np 8 --kv-unified`, at slower single-stream decode (`55.0 / 46.8 / 55.9`) and `123.2 s` C4 wall.

## Receipts

Unedited `result.json`, `needles.json`, `fidelity.json`, and competitor `concurrency.json` receipts live under `raw/` and are verified by `SHA256SUMS`. Interactive charts and per-task drilldowns live on the [SparkModelBench Public Leaderboard](https://enntity.github.io/sparkmodelbench/).
