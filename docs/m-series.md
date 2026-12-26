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
| New option, **off by default**: `MACSEEK_DENSE_Q8=1` re-encodes the always-loaded BF16 matrices as Q8_0 while loading | 6.2 GiB less resident on the 3-bit model, 1.2 GiB on the 1-bit model. With the freed memory given to the cache: 9.5 to 12.2 tok/s (3-bit) | Not identical; no measurable loss on the 3-bit model, see [Quality](#quality-of-the-q8_0-option) |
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

**Q8_0 option and a bigger cache**, the same five prompts and 1,172 tokens, all with the new cache rule, no speculative decoding:

| Setup | 3-bit, all prompts | 1-bit, all prompts |
|---|---:|---:|
| Before: BF16, 54 GiB cache (3-bit) or 45 GiB (1-bit) | 9.46 / 9.38 / 9.55 | 15.64 / 15.80 |
| `MACSEEK_DENSE_Q8=1`, 54 GiB | 10.41 / 10.63 | |
| `MACSEEK_DENSE_Q8=1`, 60.2 GiB | 11.51 / 11.64 / 11.65 / 11.45 / 11.66 | |
| `MACSEEK_DENSE_Q8=1`, 64 GiB, `MACSEEK_CLASS_SLACK_PCT=0` | **12.14 / 12.29** | **15.73 / 18.60 / 18.72 / 17.66** |

Tok/s, every run listed. The option and the bigger cache were not separated on the 1-bit model.

- `MACSEEK_CLASS_SLACK_PCT=0` gives each layer exact-size slots (4,720 instead of 4,560 at 60 GiB). Alone it showed no clear gain:
  11.51 and 10.40 tok/s against 11.45 and 11.66.
- `MACSEEK_LFU_PERIOD=4096` with `MACSEEK_LFU_SAMPLE=256` on top made no difference (12.31 / 12.13).
- Some runs contain a slow spell of unknown cause, for example one prompt at 7.89 instead of about 11 tok/s. The machine was on a 40 W
  charger and partly running from its battery, which may be why. Slow runs are left in the table.
- At 64 GiB, prompts of 4,867 and 6,373 tokens caused no swap growth, but only about 10% of memory stayed free. Use 60 GiB or less if
  other apps are open.

## Quality of the Q8_0 option

**Token by token**, 3-bit model, 15 texts of at most 900 tokens (10,202 positions), full logits against the BF16 run. "Independent" texts
are source code, documentation, prose and maths; "own" texts are answers the BF16 model wrote itself. Two BF16 runs were bit-identical.

| Compared with BF16 | Texts | Mean KL | Same top token | NLL change per token |
|---|---|---:|---:|---:|
| Q8_0 option | independent | 0.0031 | 98.2% | -0.0013 ± 0.0016 |
| Q8_0 option | own | 0.0047 | 99.3% | +0.0008 ± 0.0019 |
| 1-bit model, for scale | independent | 0.2125 | 87.3% | +0.1445 ± 0.0122 |

(± is one standard error.) On the independent texts the actual next token was the top choice 80.7% of the time with BF16 and 80.8% with
Q8_0. Converting only the attention matrices or only the shared experts gave similar small differences; the output head alone gave almost none.

**Questions**, greedy decoding, thinking off, answers checked by code:

| 3-bit model | Reasoning | Coding |
|---|---:|---:|
| BF16 | 9 of 9 | 20 of 20 |
| Q8_0 option | 9 of 9 | 18 of 20 |

One reasoning question needed a 6,000-token limit instead of 3,000 for both. Two misses out of 20 fit chance after a small early change of
wording, but a small effect on code cannot be ruled out. The option was **not** checked for quality on the 1-bit model.

Long context was only checked with the built-in hidden-sentence test (`tools/prompts/long_needle_*`), on the 3-bit model with this option on, a 64 GiB cache and `MACSEEK_MAX_POS=262144`. It found the sentence both times:

| Prompt tokens | Found | Reading, tok/s | Total time |
|---:|---|---:|---:|
| 31,071 | yes | 114.5 | 4.6 min |
| 199,081 | yes | 104.5 | 31.8 min |

That shows it can retrieve one fact from a long prompt, not that reasoning over long text is unchanged.

## Running it on an M2

```sh
export MACSEEK_MODEL=/path/to/model.gguf
export MACSEEK_ENGRAM=/path/to/engram.gguf    # if the Engram table is a separate file
export MACSEEK_MOEP_PATH=0                    # the default prefill path gives wrong results in our M2 Max tests
export MACSEEK_ARENA_CAP_GB=54                # expert cache, for 96 GB with little else open
export MACSEEK_GPU_BUDGET_GB=74               # raise together with the cache
build/macseek serve -m "$MACSEEK_MODEL" --host 127.0.0.1 --port 8080
```

For the fastest setup measured here (output not identical, see above), use these instead:

```sh
export MACSEEK_DENSE_Q8=1
export MACSEEK_CLASS_SLACK_PCT=0
export MACSEEK_ARENA_CAP_GB=64
export MACSEEK_GPU_BUDGET_GB=77
export MACSEEK_SPEC=0
```

Use a smaller cache if other apps are open. If stderr says `memory growing: expert prefetch paused`, the cache is too big.

## Known limits

- `test_arch_hc` fails at T=1024 on the M2 Max, and `test_quant_moe_prefill` fails on path 1. Both also fail without these changes.
- The memory check compares with the previous check (every 64 tokens), so very slow growth does not pause prefetch.
- The Cloudroom models are third-party modified versions with refusals removed. This repo contains no model files.

## Credits

MacSeek is by Arnav Prabhu and the MacSeek contributors (MIT). The changes listed here were written by Claude (Claude Opus 5.6, in
Claude Code) at the direction of the repository owner.
