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

<img src="assets/benchmark.svg" alt="MacSeek vs llama.cpp at 200K context: 7.3x faster prefill, 11.8x faster decode" width="860">

</div>

---

### Want your AI agent to do it for you?

Paste this into Claude Code, Codex, OpenCode, or Cursor:

```text
Set up and launch MacSeek from https://github.com/arnavprabhu/MacSeek on this Mac:
1. Check prerequisites: Apple Silicon with >=64 GB RAM, macOS 26+ (Metal 4), >=240 GB free disk on the internal SSD, Xcode CLT, cmake, ninja, and ccache (install missing Homebrew tools).
2. Clone the repo (if not already in it), build Release (`cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && ninja -C build`), and run `ctest` inside `build/`.
3. Check if DeepSeek-V4.1-Flash-1214 (AtomicChat GSQ-RCO IQ2_XXS-Engram-Q3_K, 7 splits) or 1017 (Unsloth UD-IQ1_S, 5 splits) is already on disk (`~/.cache/huggingface/hub`, `~/.omlx/models`, `~/Downloads`, etc.). If found, either point `MACSEEK_MODEL_DIR` to the folder holding all split `.gguf` files or move them into `~/.cache/macseek/models/`. If not found, install `huggingface_hub` and download `AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` (`--include "IQ2_XXS-Engram-Q3_K/*.gguf"`).
4. Verify with a quick smoke test (`./build/macseek gen --chat -p "What is the capital of France?" -n 32`) confirming coherent output and zero swap growth, then start the chat server with `tools/serve.sh` and print the URL (http://127.0.0.1:8080) and the exact launch command for next time.
```

---

## Why

DeepSeek-V4.1-Flash is a 384-expert mixture-of-experts model. Even at Unsloth's 1-bit-class UD-IQ1_S
quant it is **233 GB**, almost four times the memory of a 64 GB Mac. General-purpose runtimes can load it, but they
page experts in through `mmap` faults and crawl: stock llama.cpp needs **58 minutes** to read a 200K-token prompt and
then answers at **under 2 tokens per second**.

MacSeek is written for exactly this model on exactly this kind of machine. It keeps the dense weights on the GPU,
caches the hot experts in a large arena, reads the rest straight from SSD with parallel uncached I/O, and predicts
which experts the next layer will need before it asks for them.

## Results

Same 64 GB Mac (reference machine: Apple M5 Pro, 20-core GPU), batch size 1.

### DeepSeek-V4.1-Flash-1214 (AtomicChat GSQ-RCO `IQ2_XXS-Engram-Q3_K`, 222.9 GB)

Higher-precision experts (**132.1 GB** of `IQ1_M`/`IQ2_XXS`/`IQ2_XS`, +14.6% larger than 1017's `UD-IQ1_S`), `Q5_K` dense weights (5.86 GB), and `Q3_K` Engram (84.5 GB):

| | **MacSeek (1214)** | Notes |
|---|---:|---|
| Cold startup (warm shader archive) | **1.4–2.5 s** | `MTLBinaryArchive` pipeline cache |
| Prefill, full 199K-token prompt | **416.1 tok/s (7m 58s)** | `429.8 @ 32K → 406.2 @ 196K`, zero swap growth |
| Prefill chunk (4K @ 31K / 199K depth) | **441.8 / 423.5 tok/s** | `460.8 tok/s` @ 31K with `MACSEEK_CHUNK=6144` |
| Decode @ 31K depth (warm, 256 tokens) | **20.48 tok/s** | `27.49 tok/s` GPU-only (`PROF_FORCE=2`) |
| Decode @ 199K depth (512 tokens) | **18.15 tok/s** | 36.8 GiB expert arena, 93.6% hit rate |
| 32K & 200K needle-in-a-haystack | **pass** | exact `MAPLE-7314-QUARTZ` |
| Quality vs 1214 `llama.cpp` oracle (`chat`) | **97.9% / 97.2% top-1** | prefill / decode; median KL 0.0009 / 0.0006 |

### DeepSeek-V4.1-Flash-1017 (Unsloth `UD-IQ1_S`, 233.0 GB)

| | llama.cpp (best working config) | **MacSeek (1017)** | |
|---|---:|---:|---:|
| Prefill, full 199K-token prompt | 57.1 tok/s (58 min) | **419 tok/s (8 min)** | **7.3×** |
| Prefill chunk at 199K depth | ~54 tok/s | **425–470 tok/s** | **~8×** |
| Decode at 200K depth, sustained (3,000 tokens) | 1.91 tok/s | **22.6 tok/s** | **11.8×** |
| Decode at 200K depth, first 32 tokens (cold cache) | — | 16 tok/s | |
| 200K needle-in-a-haystack | pass | **pass** | |

Quality on 1017 is gated against llama.cpp's own logits on a fixed 8-prompt set (2,707 positions): **98.8 % top-1 agreement,
mean KL 0.002**, and 99.0 % on the decode path. The remaining difference comes from accumulation order, not
approximation. Runs are bit-reproducible: the same prompt gives the same tokens every time.

Full methodology and raw numbers: [docs/modules/oracle.md](docs/modules/oracle.md).

## Highlights

- **Written from scratch.** C++20, Objective-C++ and Metal Shading Language 4. No llama.cpp or ggml code in the engine;
  llama.cpp is used only as a correctness oracle and speed baseline.
- **Expert streaming that keeps up with the GPU.** LFU slot-arena expert cache sized from free memory with size-class
  coalescing, per-layer scan-resistant prefill pinning, 8-thread `F_NOCACHE` reads at ~13–15 GB/s, late next-layer
  prefill prefetching, decode next-layer prediction, and a GPU-side pointer table so a whole token runs in one command buffer.
- **Hand-written Metal kernels** for every quant across both 1214 and 1017 builds (`IQ1_S`, `IQ1_M`, `IQ2_XXS`,
  `IQ2_XS`, `Q2_K`, `Q3_K`, `IQ4_NL`, `Q5_K`, `Q6_K`, `Q8_0`, `BF16`), including register-dequant grouped MoE GEMMs on
  the Metal 4 tensor API, 4-byte aligned `Q5_K` matvec (~91–99% of DRAM BW), and persistent `MTLBinaryArchive` pipeline caching (~2 s cold startup).
- **Long-context attention** for DeepSeek's sparse/compressed attention: lightning indexer, top-k selection over
  200K positions, candidate-block pruning and a pipelined two-pass sparse attention for prefill.
- **Engram** n-gram memory (`Q3_K` 84.5 GB or `IQ4_NL` 103 GiB) fetched row by row from SSD, overlapped with layer 0
  in decode (`0.02 ms` exposed) and one chunk ahead in prefill.
- **Instant follow-ups.** State snapshots let a chat turn prefill only the new tokens; a 200K context can be saved
  and reloaded bit-exactly.
- **OpenAI-compatible server** with streaming, GPU sampling, tool calls, reasoning content, and a built-in web chat UI.
- **Every optimization is switchable.** Each one sits behind a `MACSEEK_*` env var with the simple, correct path
  as a fallback.

## Requirements

- Apple Silicon Mac with **64 GB** of unified memory and a fast internal SSD (tuned on an M5 Pro; other chips are
  untested)
- **macOS 26 or newer** (Metal 4). Xcode command line tools, CMake ≥ 3.26, Ninja (`brew install cmake ninja ccache`).
  The offline Metal compiler is not needed.
- About **240 GB** of free disk for the model
- Optional, for the correctness and baseline tools only: Homebrew `llama.cpp`, Python 3

## Get the model

### 1. Download (recommended: DeepSeek-V4.1-Flash-1214)

**DeepSeek-V4.1-Flash-1214** — AtomicChat GSQ-RCO `IQ2_XXS-Engram-Q3_K` (**222.9 GB**, 7 split files):

```sh
pip install -U huggingface_hub
hf download AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF \
  --include "IQ2_XXS-Engram-Q3_K/*.gguf"
```

Or **DeepSeek-V4.1-Flash-1017** — Unsloth `UD-IQ1_S` (**233.0 GB**, 5 split files):

```sh
hf download unsloth/DeepSeek-V4.1-Flash-1017-GGUF \
  --include "UD-IQ1_S/*" \
  --revision 8a6ec9cf118e785a362ea94ee123c61c70553be6
```

> **Note:** Downloads resume automatically if interrupted. You only need the main split `.gguf` files (`00001-of-00007` … `00007-of-00007` for 1214, or `00001-of-00005` … `00005-of-00005` for 1017). The optional `mmproj` (vision) and `DSpark` (draft) files are not needed and are ignored by MacSeek. Keep all split files on your **internal SSD** — MacSeek streams experts straight from disk at ~13–15 GB/s, so external drives will bottleneck decode and prefill.

### 2. Where MacSeek looks (and how to use an existing download)

You do **not** need to copy or re-download files if you already fetched them with `hf`, `oMLX`, or another tool. MacSeek resolves the model in this order:

| Priority | Source | What to set / where it lives |
|---:|---|---|
| 1 | `MACSEEK_MODEL` | Full path to split 1 (e.g. `.../DeepSeek-...-00001-of-00007.gguf`) |
| 2 | `MACSEEK_MODEL_DIR` | Folder containing all split `.gguf` files (auto-finds `*-00001-of-*.gguf`) |
| 3 | Hugging Face hub cache | `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else `~/.cache/huggingface/hub` |
| 4 | oMLX models folder | `~/.omlx/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/<quant>/` |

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

*(If you want zero env vars at all, moving the split folder into `~/.omlx/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/IQ2_XXS-Engram-Q3_K/` or downloading via `hf download` without `--local-dir` lets MacSeek auto-detect it automatically.)*

## Build

```sh
git clone https://github.com/arnavprabhu/MacSeek.git && cd MacSeek
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build
(cd build && ctest)          # kernel and module tests (synthetic data, no model needed for most)
```

## Chat server + API

```sh
tools/serve.sh               # builds if needed, loads the model (~2-3 s warm cache), serves http://127.0.0.1:8080
```

Open http://127.0.0.1:8080 for the web chat, or use any OpenAI client:

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "deepseek-v4.1-flash",
  "messages": [{"role": "user", "content": "Explain mixture-of-experts in two sentences."}],
  "stream": true
}'
```

Supports `/v1/chat/completions` (streaming, tools, `reasoning_content`), `/v1/completions`, `/v1/models`,
`/health`, `/props` and live engine stats at `/v1/stats`. Sampling: temperature, top_p, top_k, min_p, penalties,
seed, stop, logit_bias. Thinking mode: `reasoning_effort` or `chat_template_kwargs.thinking_mode`.
Details: [docs/serve.md](docs/serve.md).

Other commands: `macseek tokenize | detok | chat-format | gen | bench | logits | snapshot` (run `build/macseek`
for usage). Only one process should load the model at a time; the tools take a lock (`tools/modellock.sh`).

## How it works

Per decode token, ~5.9 GB of dense weights (attention, shared expert, router, output head) stay resident on the GPU.
Each of the 40 layers routes to 6 of 384 experts; the router result is handed to the CPU once per layer, cache hits
cost nothing, and misses are read from SSD in parallel while the GPU runs the shared expert. A predictor uses the
next layers' routers on the current hidden state to prefetch likely experts early. Prefill runs 4K-token chunks: all
experts a chunk touches are streamed through a ring while grouped GEMMs run on whatever is already resident.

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
| [docs/speculative.md](docs/speculative.md) | Why speculative decoding does not pay off here (measured) |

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

Before the from-scratch engine, this repo (then called `deepseek-v4-flash-mac`) packaged a patched llama.cpp Metal
runtime for the ISTA-DASLab GSQ-RCO IQ2_XXS quant, with setup scripts, RAM presets and a web console. It is kept,
with its history, in [legacy/llama-cpp-recipe](legacy/llama-cpp-recipe/README.md). It is a separate way to run the
model and shares no code with the engine.

## Correctness

Three gates: every kernel has a CPU reference and a ctest; algorithm invariants (chunked prefill equals one-shot,
snapshot round trips are bit-exact); and a model-level gate that compares full logits at every position against
the pinned baseline, plus a 200K needle test and a sustained decode run. See SPEC.md §6.

## Acknowledgements

- [DeepSeek-AI](https://huggingface.co/deepseek-ai) for DeepSeek-V4.1-Flash and its reference implementation
  (in `reference/`, MIT)
- [Unsloth](https://huggingface.co/unsloth) for the UD-IQ1_S dynamic quant
- [llama.cpp](https://github.com/ggml-org/llama.cpp), used as the correctness oracle and baseline

## License

[MIT](LICENSE)
