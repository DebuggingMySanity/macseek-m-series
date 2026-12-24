# MacSeek on other M-series Macs

This fork makes [MacSeek](https://github.com/arnavprabhu/MacSeek) faster on an older Apple Silicon chip and lets it load the
Cloudroom builds of DeepSeek-V4.1-Flash-1214. Upstream is tuned on an M5 Pro. Everything on this page was measured on **one**
machine: a 16-inch MacBook Pro, **M2 Max, 96 GB, macOS 27.2**. Other chips are untested; results from them are welcome.

## What changed

| Change | Effect on the M2 Max | Output |
|---|---|---|
| IQ1_S lookup table cut from 32 KB to 4 KB (`q_iq1s_e`) | Expert step 950 to 540 µs per layer; whole model +20 to 21% | Identical tokens |
| Expert prefetch recovers after memory pressure | Before, one early page-out could switch prefetch off for the rest of the run: 6.37 against 8.40 tok/s at the same 46 GiB cache | Identical tokens |
| Expert cache forgets old use sooner (`MACSEEK_LFU_PERIOD` 262144 to 8192) | Five mixed prompts: 3-bit model 7.2 to 9.7 tok/s (+33 to 34%), 1-bit model 15.0 to 16.2 (+8%) | Identical text |
| Shared experts that mix Q6_K and Q8_0 are re-encoded as Q8_0 at load | The Cloudroom files load | Near-lossless, not bit-exact against Q6_K |
| `bench_qmatvec --sweep` drops results faster than memory allows | Metal silently skips a dispatch above the pipeline's thread limit, which looked like a record | Benchmark only |

"Identical tokens" means the `tok_hash` printed by `macseek bench --stats` matched between the old and new code.

## Speed

One request at a time, no speculative decoding, `MACSEEK_MOEP_PATH=0`.

**Lookup table**, 1-bit model (`128G-IQ1_S`, 115.8 GB plus a 110.6 GB Engram file), 45 GiB expert cache, 256 tokens, runs alternated:

| Pair | Old shaders | New shaders | Gain |
|---|---:|---:|---:|
| 1 | 12.69 tok/s | **15.37 tok/s** | +21% |
| 2 | 11.31 tok/s | **13.62 tok/s** | +20% |

Both columns fell between the pairs. Compare within a pair, not across them.

**Cache rule**, five unrelated prompts in a row on one server (220 to 256 tokens each), greedy decoding, no speculative decoding:

| Prompt | 3-bit, old rule | 3-bit, new rule | 1-bit, old rule | 1-bit, new rule |
|---|---:|---:|---:|---:|
| Code after a 1,613-token prompt | 8.39 / 8.29 | **9.18** | 15.26 / 15.22 | **15.69** |
| Code from a short prompt | 7.61 / 7.52 | **9.25** | 15.08 / 15.05 | **16.03** |
| Essay | 5.68 / 5.64 | **9.78** | 13.92 / 13.95 | **16.26** |
| Meal planning | 7.24 / 7.24 | **10.03** | 15.36 / 15.33 | **16.59** |
| Explanation | 7.86 / 7.83 | **10.36** | 15.57 / 15.46 | **16.78** |
| All 1,172 tokens | 7.27 / 7.22 | **9.67** | 15.02 / 14.99 | **16.24** |

Tok/s; 54 GiB cache for the 3-bit model, 45 GiB for the 1-bit model; old rule run twice (before and after), new rule once. The cache
evicts the least-used expert, and the old setting halved its use counts only about every 1,090 tokens, so experts from the previous
topic filled the cache. Plain LRU (`MACSEEK_POLICY=lru`) was equally good on the 3-bit model (9.74 tok/s, one run). Replaying the
recorded requests without prefetch, reads fell from 0.78 to 0.33 GB per token (3-bit, second half); a perfect rule would need 0.14 GB.
On one continuous topic the rules are level: 9.28 tok/s new against 9.35 old (3-bit, 54 GiB, 384 tokens, one run each, same `tok_hash`).

**Cache size**, 3-bit model (`256G-IQ3_XXS`, 226.6 GB plus the same Engram file), old cache rule, 128 tokens after a 128-token warm-up,
two runs each:

| Expert cache | Speed | GPU per token | Waiting for the SSD |
|---:|---:|---:|---:|
| 39 GiB | 7.45 / 7.49 tok/s | 65 ms | 67 ms |
| 46 GiB | 8.40 / 8.37 tok/s | 64 ms | 54 ms |
| 50 GiB | 8.78 / 8.79 tok/s | 64 ms | 48 ms |
| 54 GiB | **9.29 / 9.32 tok/s** | 64 ms | 41 ms |
| No SSD wait at all (ceiling, wrong text) | 14.11 tok/s | 70 ms | 0 |

Settings that did not help the 3-bit model at 39 GiB (one run each): 16 I/O threads 7.06, 1,536 KB reads 6.60, two-layer lookahead
7.12, six predicted experts 7.33 tok/s.

These are short runs on short prompts. Long context was not tested on this machine.

## Running it on an M2

```sh
export MACSEEK_MODEL=/path/to/model.gguf
export MACSEEK_ENGRAM=/path/to/engram.gguf    # if the Engram table is a separate file
export MACSEEK_MOEP_PATH=0                    # the default prefill path gives wrong results in our M2 Max tests
export MACSEEK_ARENA_CAP_GB=54                # expert cache, for 96 GB with little else open
export MACSEEK_GPU_BUDGET_GB=74               # raise together with the cache
build/macseek serve -m "$MACSEEK_MODEL" --host 127.0.0.1 --port 8080
```

Use a smaller cache if other apps are open. If stderr says `memory growing: expert prefetch paused`, the cache is too big.

## Known limits

- `test_arch_hc` fails at T=1024 on the M2 Max, and `test_quant_moe_prefill` fails on path 1. Both also fail without these changes.
- The memory check compares with the previous check (every 64 tokens), so very slow growth does not pause prefetch.
- The Cloudroom models are third-party modified versions with refusals removed. This repo contains no model files.

## Credits

MacSeek is by Arnav Prabhu and the MacSeek contributors (MIT). The changes listed here were written by Claude (Claude Opus 5.6, in
Claude Code) at the direction of the repository owner.
