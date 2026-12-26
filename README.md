> **This is a fork of [arnavprabhu/MacSeek](https://github.com/arnavprabhu/MacSeek) for older M-series Macs.** On an M2 Max, a
> smaller lookup table makes the 1-bit model 20 to 21% faster, and a cache rule that forgets old topics sooner adds 33 to 34% on the
> 3-bit model and 8% on the 1-bit model over mixed prompts. Output is identical. An optional Q8_0 mode (off by default, output not
> identical) frees memory for a bigger cache: 9.5 to 12.2 tok/s on the 3-bit model. It also adds support for the Cloudroom builds.
> Figures, settings and limits: **[docs/m-series.md](docs/m-series.md)**. Every number further down this page is upstream's, from an M5 Pro.

<div align="center">

# MacSeek

**Run DeepSeek-V4.1-Flash with 200K tokens of context on a 64 GB Mac.**

A from-scratch Metal inference engine for one model, tuned end to end:
a 223–233 GB GGUF served from a 64 GB laptop by streaming mixture-of-experts weights from SSD.

[![Platform](https://img.shields.io/badge/platform-macOS%20·%20Apple%20Silicon-000000?logo=apple&logoColor=white)](#requirements)
[![Metal 4](https://img.shields.io/badge/GPU-Metal%204-7b61ff)](#how-it-works)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)](#build)
[![API](https://img.shields.io/badge/API-OpenAI--compatible-10a37f)](#chat-server--api)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

<img src="assets/benchmark.svg" alt="MacSeek on DeepSeek-V4.1-Flash-1214 (64 GB M5 Pro): 499 tok/s prefill, 26.9 tok/s at 200K depth, up to 44.9 tok/s 0-ULP bit-exact speculative decode" width="860">

</div>

---

## The short version

DeepSeek-V4.1-Flash is a 384-expert mixture-of-experts model. Even at 1-bit-class quantization it is **223–233 GB**, about four times the memory of a 64 GB Mac. General-purpose runtimes can load it, but they page experts in through `mmap` faults and crawl: stock llama.cpp needs **58 minutes** to read a 200K-token prompt and then generates at **under 2 tokens per second**.

MacSeek is written for exactly this model on exactly this machine. It keeps the dense weights on the GPU, caches hot experts in a large arena, streams the rest from SSD in parallel, and predicts the next layer's experts before they are needed.

### Headline numbers

64 GB Apple M5 Pro (20-core GPU), batch size 1, default model **DeepSeek-V4.1-Flash-1214 (Unsloth `UD-IQ1_S`, 233 GB)**:

| Metric | Result |
|---|---:|
| Cold startup (warm shader cache) | **1.5–2.6 s** |
| Prefill, 16K prompt | **499 tok/s** |
| Prefill, 4K chunk at 199K depth | **427 tok/s** |
| Decode at 31K / 199K depth (warm) | **25.5 / 25.7 tok/s** |
| Speculative decode, CJK / C++ code | **44.9 / 44.2 tok/s** |
| Speculative decode, sustained at 199K | **26.9 tok/s** |
| 200K needle-in-a-haystack | **Pass**, bit-identical to non-spec |

### MacSeek vs llama.cpp at 200K context

DeepSeek-V4.1-Flash-1017 (Unsloth `UD-IQ1_S`), same 64 GB Mac:

| 200K workload | llama.cpp | **MacSeek** | Speedup |
|---|---:|---:|---:|
| Read a full 200K prompt | 57.1 tok/s (58 min) | **419 tok/s (8 min)** | **7.3×** |
| Prefill a 4K chunk at 199K depth | ~54 tok/s | **425–470 tok/s** | **~8×** |
| Sustained decode (3,000 tokens) | 1.91 tok/s | **22.6 tok/s** | **11.8×** |

### Speculative decoding by workload

Default model, `MACSEEK_SPEC=8` (on by default), 256-token generations. Output is **0 bytes different** from decoding one token at a time:

| Workload | Speed | Speedup vs no speculation | Draft acceptance |
|---|---:|---:|---:|
| CJK text | **44.86 tok/s** | 1.81× | 95.7% |
| C++ code | **44.23 tok/s** | 1.76× | 98.5% |
| Math | **33.05 tok/s** | 1.27× | 72.5% |
| Chat | **29.49 tok/s** | 1.18× | 77.8% |
| Python / prose / JSON | **25.52–26.37 tok/s** | 1.02–1.12× | — |
| 199K context, sustained 512 tokens | **26.94 tok/s** | 1.13× cold / 1.06× warm | 512/512 bit-exact |

### All three model builds

| Model / quant | Size | Prefill | Long-context decode | Quality / needle |
|---|---:|---:|---:|---|
| **1214 · Unsloth `UD-IQ1_S`** (default) | 233 GB | 499 tok/s @16K · 427 tok/s @4K chunk, 199K depth | 25.5 tok/s @31K · 25.7 tok/s @199K (warm); up to 44.9 tok/s with spec | 200K needle pass |
| 1214 · AtomicChat GSQ-RCO `IQ2_XXS-Engram-Q3_K` | 222.9 GB | 416 tok/s full 199K prompt (8 min) | 20.5 tok/s @31K · 18.2 tok/s @199K | 32K & 200K needle pass; 97.9% / 97.2% top-1 vs llama.cpp |
| 1017 · Unsloth `UD-IQ1_S` | 233 GB | 419 tok/s full 199K prompt (8 min) | 22.6 tok/s @200K sustained | 200K needle pass; 98.8% top-1, mean KL 0.002 |

Full methodology and raw numbers: [docs/modules/oracle.md](docs/modules/oracle.md).

## What makes MacSeek special

- **One model, one machine, tuned end to end.** Every kernel, schedule, and memory decision targets DeepSeek-V4.1-Flash on a 64 GB Apple Silicon Mac. Written from scratch in C++20, Objective-C++ and Metal Shading Language 4; there is no llama.cpp or ggml code in the engine.
- **A 233 GB model on a 64 GB Mac.** Dense weights (~6.6 GB) stay on the GPU. Hot experts are cached in a 45.4 GiB GPU arena (42% of all experts, 6,440 slots); the rest stream from SSD at ~13–15 GB/s with zero swap growth. A lightweight predictor fetches likely next-layer experts early.
- **Speculative decoding that is mathematically exact.** A built-in drafter proposes up to 7 tokens at a time, verified in one GPU pass. Output is bit-identical to normal decoding (0-ULP, 0-byte diff) and pushes code/CJK generation to ~45 tok/s.
- **Fast at 200K context.** Sparse attention with a lightning indexer and top-k pruning, chunked prefill that overlaps GPU work across layers, and pre-encoded command buffers keep the GPU busy. A 200K prompt is read in 8 minutes instead of llama.cpp's 58.
- **Hand-written Metal 4 kernels for every quantization** (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `Q2_K`, `Q3_K`, `IQ4_NL`, `Q4_0`, `Q5_K`, `Q6_K`, `Q8_0`, `BF16`), plus a persistent pipeline cache for 1.5–2.6 s startup.
- **Engram memory** (DeepSeek's n-gram lookup table, 84–103 GB) is fetched row by row from SSD and overlapped with computation, adding only ~0.02 ms in decode.
- **Instant follow-ups and save/resume.** State snapshots let a chat turn prefill only the new tokens, and a 200K context can be saved and reloaded bit-exactly.
- **OpenAI-compatible server and built-in web chat.** Streaming, tool calls, reasoning content, GPU sampling, and a chat UI at `http://127.0.0.1:8080`.
- **Every optimization is switchable.** Each sits behind a `MACSEEK_*` env var with the simple, correct path as a fallback.

<details>
<summary><strong>Technical deep dive</strong> (kernel names, schedules, and mechanisms)</summary>

- **Speculative decode internals.** Zero-weight multi-tier `SpecDrafter v6.2` paired with bit-exact multi-token verification: `virtual-ks` F32-staged `q_mv_b`, 0-ULP `IQ1_S`/`IQ2_XXS` `dot_b`, 3-way GPU-indirect routed gate+up deduplication, batched verify indexer/attention, and `< 3 µs` KV/compressor/Engram rollback.
- **Expert cache and I/O.** Up to 60 GiB unified GPU budget with a 45.40 GiB LFU slot-arena (41.9% of experts resident, zero swap growth). Two-Phase `GU-first` 384 KiB `F_NOCACHE` I/O (~13–15 GB/s), speculative LFU accounting, balanced per-layer scan-resistant prefill pinning, token-weighted prefill LFU, L0 token-ID memoization, and a `Q4_0` bias-corrected EMA next-layer predictor.
- **Encoding and prefill overlap.** Next-token decode command-buffer pre-encoding plus 2-CB progressive encoding for verify and post-verify decode (0.05–0.07 ms exposed encode latency). Prefill converts `P.x`/`P.qrn` to F16 once per layer and overlaps layer `l`'s tail MoE group with layer `l+1`'s attention via `MTLEvent` (499.2 tok/s @16K).
- **Kernel details.** Exact BF16 router (`-158 MB` DRAM/tok), 4-row `RawHdr`-hoisted routed-down matvec, register-dequant grouped MoE GEMMs on the Metal 4 tensor API, and persistent `MTLBinaryArchive` pipeline caching.
- **Long-context attention.** Lightning indexer, top-k selection over 200K positions, candidate-block pruning (`tile_qmask` skip + GPU-indirect dispatch), and pipelined folded-softmax two-pass sparse attention for prefill.
- **Engram scheduling.** Row-by-row SSD fetches overlapped with layer 0 in decode (0.02 ms exposed) and one chunk ahead in prefill.

</details>

<details>
<summary><strong>Full benchmark tables</strong> (all measured configurations and notes)</summary>

**DeepSeek-V4.1-Flash-1214 (Unsloth `UD-IQ1_S`, 233.0 GB, default):** 6.61 GB active dense weights (`Q6_K`/`Q5_K`/`Q8_0`), 115.2 GB routed experts (`IQ1_S`/`IQ2_XXS`), 45.40 GiB arena = 6,440 slots = 41.9% resident, 110.6 GB `IQ4_NL` Engram, 0-ULP bit-exact speculative decoding (`MACSEEK_SPEC=8` default on).

| Workload / Metric | MacSeek (1214 `UD-IQ1_S`) | Notes |
|---|---:|---|
| Cold startup (warm shader archive) | **1.5–2.6 s** | `MTLBinaryArchive` + `warmup_verify()` |
| Prefill, 16K prompt (4 × 4K chunks) | **499.2 tok/s** | Single-`x16` + `pchain` GPU overlap + balanced pinning |
| Prefill chunk (4K @ 31K / 199K depth) | **473.9 / 427.3 tok/s** | Zero swap growth |
| Decode `n=1` @ 31K (cold / warm, 256 tok) | **22.77 / 25.48 tok/s** | 96.0% expert hit rate, encode 0.05 ms |
| Decode `n=1` @ 199K (cold / warm, 256 tok) | **23.33 / 25.73 tok/s** | 96.6% expert hit rate |
| Live `--spec 8`: CJK / C++ code (256 tok) | **44.86 / 44.23 tok/s** | 95.7% / 98.5% draft accept (1.81× / 1.76× vs `n=1`) |
| Live `--spec 8`: Math / Chat (256 tok) | **33.05 / 29.49 tok/s** | 72.5% / 77.8% draft accept (1.27× / 1.18×) |
| Live `--spec 8`: 199K sustained (512 tok) | **26.94 tok/s** | 1.13× vs cold `n=1` (1.06× vs warm), 512/512 bit-exact |
| Live `--spec 8`: Python / Prose / JSON (256 tok) | **25.52–26.37 tok/s** | 1.02×–1.12×, zero novel-prose regression |
| Verify oracle ceilings (31K K=6 / 200K K=4 / 31K K=4) | **46.53 / 45.39 / 44.41 tok/s** | 0-ULP bit-exact, encode 0.07 ms/step |
| 200K needle-in-a-haystack (`SPEC=0` vs `SPEC=8`) | **pass (0-byte diff)** | Exact `MAPLE-7314-QUARTZ`, `swap_grew=false` |

**DeepSeek-V4.1-Flash-1214 (AtomicChat GSQ-RCO `IQ2_XXS-Engram-Q3_K`, 222.9 GB):** higher-precision experts (132.1 GB of `IQ1_M`/`IQ2_XXS`/`IQ2_XS`, +14.6% larger than 1017's `UD-IQ1_S`), `Q5_K` dense weights (5.86 GB), `Q3_K` Engram (84.5 GB).

| Metric | MacSeek (1214 AtomicChat) | Notes |
|---|---:|---|
| Cold startup (warm shader archive) | **1.4–2.5 s** | `MTLBinaryArchive` pipeline cache |
| Prefill, full 199K-token prompt | **416.1 tok/s (7m 58s)** | 429.8 @ 32K → 406.2 @ 196K, zero swap growth |
| Prefill chunk (4K @ 31K / 199K depth) | **441.8 / 423.5 tok/s** | 460.8 tok/s @ 31K with `MACSEEK_CHUNK=6144` |
| Decode @ 31K depth (warm, 256 tokens) | **20.48 tok/s** | 27.49 tok/s GPU-only (`PROF_FORCE=2`) |
| Decode @ 199K depth (512 tokens) | **18.15 tok/s** | 36.8 GiB expert arena, 93.6% hit rate |
| 32K & 200K needle-in-a-haystack | **pass** | Exact `MAPLE-7314-QUARTZ` |
| Quality vs 1214 llama.cpp oracle (`chat`) | **97.9% / 97.2% top-1** | Prefill / decode; median KL 0.0009 / 0.0006 |

**DeepSeek-V4.1-Flash-1017 (Unsloth `UD-IQ1_S`, 233.0 GB):**

| 200K workload | llama.cpp (best working config) | MacSeek (1017) | Speedup |
|---|---:|---:|---:|
| Prefill, full 199K-token prompt | 57.1 tok/s (58 min) | **419 tok/s (8 min)** | **7.3×** |
| Prefill chunk at 199K depth | ~54 tok/s | **425–470 tok/s** | **~8×** |
| Decode at 200K depth, sustained (3,000 tokens) | 1.91 tok/s | **22.6 tok/s** | **11.8×** |
| Decode at 200K depth, first 32 tokens (cold cache) | — | 16 tok/s | |
| 200K needle-in-a-haystack | pass | **pass** | |

Quality on 1017 is gated against llama.cpp's own logits on a fixed 8-prompt set (2,707 positions): **98.8% top-1 agreement, mean KL 0.002**, and 99.0% on the decode path. The remaining difference comes from accumulation order, not approximation. Runs are bit-reproducible: the same prompt gives the same tokens every time.

</details>

## Requirements

- Apple Silicon Mac with **64 GB** of unified memory and a fast internal SSD (tuned on an M5 Pro; other chips are untested)
- **macOS 26 or newer** (Metal 4), Xcode command line tools, CMake ≥ 3.26, Ninja (`brew install cmake ninja ccache`). No offline Metal compiler is needed.
- About **240 GB** of free disk for the model
- Optional, for the correctness and baseline tools only: Homebrew `llama.cpp`, Python 3

## Get the model

### 1. Download (recommended: DeepSeek-V4.1-Flash-1214)

**DeepSeek-V4.1-Flash-1214** — Unsloth `UD-IQ1_S` (**233.0 GB**, 5 split files, primary target):

```sh
pip install -U huggingface_hub
hf download unsloth/DeepSeek-V4.1-Flash-1214-GGUF \
  --include "UD-IQ1_S/*.gguf"
```

Or **DeepSeek-V4.1-Flash-1214** — AtomicChat GSQ-RCO `IQ2_XXS-Engram-Q3_K` (**222.9 GB**, 7 split files):

```sh
hf download AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF \
  --include "IQ2_XXS-Engram-Q3_K/*.gguf"
```

Or **DeepSeek-V4.1-Flash-1017** — Unsloth `UD-IQ1_S` (**233.0 GB**, 5 split files):

```sh
hf download unsloth/DeepSeek-V4.1-Flash-1017-GGUF \
  --include "UD-IQ1_S/*" \
  --revision 8a6ec9cf118e785a362ea94ee123c61c70553be6
```

> **Note:** Downloads resume automatically if interrupted. You only need the main split `.gguf` files (`00001-of-00005` … `00005-of-00005` for Unsloth 1214/1017, or `00001-of-00007` … `00007-of-00007` for AtomicChat 1214). The optional `mmproj` (vision) and `DSpark` (draft) files are not needed and are ignored by MacSeek. Keep all split files on your **internal SSD** — MacSeek streams experts straight from disk at ~13–15 GB/s, so external drives will bottleneck decode and prefill.

### 2. Where MacSeek looks (and how to use an existing download)

You do **not** need to copy or re-download files if you already fetched them with `hf`, `oMLX`, or another tool. MacSeek resolves the model in this order:

| Priority | Source | What to set / where it lives |
|---:|---|---|
| 1 | `MACSEEK_MODEL` | Full path to split 1 (e.g. `.../DeepSeek-...-00001-of-00005.gguf`) |
| 2 | `MACSEEK_MODEL_DIR` | Folder containing all split `.gguf` files (auto-finds `*-00001-of-*.gguf`) |
| 3 | Hugging Face hub cache | `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else `~/.cache/huggingface/hub` |
| 4 | oMLX models folder | `~/.omlx/models/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/<quant>/` or `~/.omlx/models/AtomicChat/...` |

**If you downloaded the files into a custom folder** (for example with `hf download --local-dir ~/models/flash-1214` or via a browser/download manager):

1. Make sure **all 7 (or 5) split `.gguf` files live together in one folder** with their original `-00001-of-00007.gguf` … `-00007-of-00007.gguf` filenames intact:
   ```sh
   mkdir -p ~/models/flash-1214
   mv ~/Downloads/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-0000*-of-00007.gguf ~/models/flash-1214/
   ```
2. Point MacSeek to that folder (add to `~/.zshrc` so it persists across terminals):
   ```sh
   export MACSEEK_MODEL_DIR="$HOME/models/flash-1214"
   # or point directly to split 1:
   # export MACSEEK_MODEL="$HOME/models/flash-1214/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00001-of-00007.gguf"
   ```
3. Check which model MacSeek picked up before starting:
   ```sh
   python3 tools/model_path.py
   ```

*If you want zero env vars at all, moving the split folder into `~/.omlx/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/IQ2_XXS-Engram-Q3_K/` or downloading via `hf download` without `--local-dir` lets MacSeek auto-detect it automatically.*

## Build

```sh
git clone https://github.com/arnavprabhu/MacSeek.git && cd MacSeek
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build
(cd build && ctest)          # kernel and module tests (synthetic data, no model needed for most)
```

## Chat server + API

```sh
tools/serve.sh               # builds if needed, loads the model (~2–3 s warm cache), serves http://127.0.0.1:8080
```

Open `http://127.0.0.1:8080` for the web chat, or use any OpenAI client:

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "deepseek-v4.1-flash",
  "messages": [{"role": "user", "content": "Explain mixture-of-experts in two sentences."}],
  "stream": true
}'
```

- Endpoints: `/v1/chat/completions` (streaming, tools, `reasoning_content`), `/v1/completions`, `/v1/models`, `/health`, `/props`, and live engine stats at `/v1/stats`
- Sampling: temperature, top_p, top_k, min_p, penalties, seed, stop, logit_bias
- Thinking mode: `reasoning_effort` or `chat_template_kwargs.thinking_mode`
- Details: [docs/serve.md](docs/serve.md)

Other commands: `macseek tokenize | detok | chat-format | gen | bench | logits | snapshot` (run `build/macseek` for usage). Only one process should load the model at a time; the tools take a lock (`tools/modellock.sh`).

## Let an AI agent do it

Paste this into Claude Code, Codex, OpenCode, or Cursor:

```text
Set up and launch MacSeek from https://github.com/arnavprabhu/MacSeek on this Mac:
1. Check prerequisites: Apple Silicon with >=64 GB RAM, macOS 26+ (Metal 4), >=240 GB free disk on the internal SSD, Xcode CLT, cmake, ninja, and ccache (install missing Homebrew tools).
2. Clone the repo (if not already in it), build Release (`cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && ninja -C build`), and run `ctest` inside `build/`.
3. Check if DeepSeek-V4.1-Flash-1214 (Unsloth `UD-IQ1_S`, 5 splits, or AtomicChat GSQ-RCO `IQ2_XXS-Engram-Q3_K`, 7 splits) or 1017 is already on disk (`~/.omlx/models`, `~/.cache/huggingface/hub`, `~/Downloads`, etc.). If found, either point `MACSEEK_MODEL_DIR` to the folder holding all split `.gguf` files or move them into `~/.cache/macseek/models/`. If not found, install `huggingface_hub` and download `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` (`--include "UD-IQ1_S/*.gguf"`).
4. Verify with a quick smoke test (`./build/macseek gen --chat -p "What is the capital of France?" -n 32`) confirming coherent output and zero swap growth, then start the chat server with `tools/serve.sh` and print the URL (http://127.0.0.1:8080) and the exact launch command for next time.
```

## How it works

Per decode token, ~6.15 GiB of dense weights (attention, shared expert, exact BF16 router, output head) stay resident on the GPU alongside a **45.40 GiB** expert arena (41.9% of all experts). Each of the 40 layers routes to 6 of 384 experts; the router result is handed to the CPU once per layer while the GPU runs the shared expert, cache hits cost nothing, and misses stream from SSD in Two-Phase `GU-first` chunks so routed gate+up starts before down finishes reading. A `Q4_0` bias-corrected EMA predictor prefetches likely next-layer experts early, while `SpecDrafter v6.2` proposes up to 7 draft tokens (`MACSEEK_SPEC=8`) verified in a single 0-ULP bit-exact multi-token pass using 2-CB progressive encoding. Prefill runs 4K-token chunks with single-`x16` input conversion, `pchain` GPU overlap between MoE tails and next-layer attention, and balanced per-layer LFU pinning.

| Doc | Covers |
|---|---|
| [SPEC.md](SPEC.md) | Model facts, forward pass, module interfaces, memory plan, correctness gates |
| [docs/integration.md](docs/integration.md) | Decode and prefill schedules |
| [docs/modules/store.md](docs/modules/store.md) | Expert cache, SSD streaming, engram rows, memory sizing |
| [docs/modules/quant.md](docs/modules/quant.md) | Quantized matvec / GEMM / MoE kernels |
| [docs/modules/attn.md](docs/modules/attn.md) | Sparse attention, indexer, compressed KV at 200K |
| [docs/modules/arch.md](docs/modules/arch.md) | Hyper-connections, router, engram, sampling |
| [docs/modules/dec_gpu.md](docs/modules/dec_gpu.md), [dec_sync.md](docs/modules/dec_sync.md) | Decode kernel fusion and CPU/GPU handshake |
| [docs/modules/tok.md](docs/modules/tok.md) | Tokenizer, chat template, HTTP server |
| [docs/modules/oracle.md](docs/modules/oracle.md) | Correctness oracle, quality gate, llama.cpp baseline |
| [docs/speculative.md](docs/speculative.md) | 0-ULP bit-exact speculative decoding (`SpecDrafter v6.2` + multi-token verification) |

## Correctness

Three gates: every kernel has a CPU reference and a ctest; algorithm invariants (chunked prefill equals one-shot, snapshot round trips are bit-exact); and a model-level gate that compares full logits at every position against the pinned baseline, plus a 200K needle test and a sustained decode run. See [SPEC.md §6](SPEC.md).

## Repository layout

```
src/core      Metal device, buffers, env flags        src/model    DS4.1 forward pass, decode/prefill, snapshots
src/gguf      GGUF parser                             src/tok      tokenizer, chat template, JSON
src/store     expert cache, SSD I/O, engram rows      src/server   OpenAI-compatible HTTP + SSE
src/kernels   Metal kernels + host encoders           src/app      macseek CLI
tests/        per-module tests + CPU references       bench/       microbenchmarks
tools/        quality gate, oracle, serve scripts     web/         chat UI
```

## Legacy: the llama.cpp recipe

Before the from-scratch engine, this repo (then called `deepseek-v4-flash-mac`) packaged a patched llama.cpp Metal runtime for the ISTA-DASLab GSQ-RCO IQ2_XXS quant, with setup scripts, RAM presets and a web console. It is kept, with its history, in [legacy/llama-cpp-recipe](legacy/llama-cpp-recipe/README.md). It is a separate way to run the model and shares no code with the engine.

## Acknowledgements

- [DeepSeek-AI](https://huggingface.co/deepseek-ai) for DeepSeek-V4.1-Flash and its reference implementation (in `reference/`, MIT)
- [Unsloth](https://huggingface.co/unsloth) for the UD-IQ1_S dynamic quant
- [llama.cpp](https://github.com/ggml-org/llama.cpp), used as the correctness oracle and baseline

## License

[MIT](LICENSE)
