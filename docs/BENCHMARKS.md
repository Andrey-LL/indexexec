# Benchmarks — preliminary CPU evidence

> **Model-level throughput is not currently an output-equivalence claim.** See [the numerical audit](MODEL_VALIDATION.md) before interpreting source → IndexExec rates. Maple, Bonsai, and Medbit output parity is unresolved; Hy-MT2, Falcon3, and BitNet were measured across different builds. Raw rates below are retained as historical measurements, but no model-level speedup is claimed until the same-math comparison passes.

## Maple: AVX2 Q8 activation preparation

Reported experiment: CPU-only, 100-token prefill, no generation, 4 threads, F16 KV, batch/ubatch 128, 20 alternating pairs per variant. Model family: Maple, converted to Mask32. These are measurements reported by the project tester, not independently reproduced for this publication package.

| Variant | Median prefill (tokens/s) | Reported paired result |
| --- | ---: | ---: |
| Original Mask32 Q8 | 146.6 | baseline |
| Q8 preparation AVX2 | 154.1 | +5.2%; 16/20 pairs faster |

Reported 95% interval for the paired Q8 preparation improvement: +1.8% to +8.8%. The release candidate keeps this optimization optional and prefill-only.

## Decode: the Q8-preparation path is not a generation optimization

A separate four-thread decode run used the same Maple Mask32 model, F16 KV, CPU-only execution, batch/ubatch 128, and five 40-token generations per process. Five interleaved process pairs measured:

| Variant | Median decode | Range | Median vs baseline |
| --- | ---: | ---: | ---: |
| Baseline native Mask32 Q8 | 36.072 tok/s | 34.802–36.584 | — |
| Q8 preparation enabled globally | 35.406 tok/s | 34.375–35.706 | −1.8% |

The paired geometric-mean ratio was 0.9799, with a 95% interval of 0.9431–1.0181; the candidate was faster in 1/5 pairs. This run does not show a decode gain. The release candidate therefore gates the optional AVX2 preparation to the prefill execution phase (`phase == 1`); decode keeps the baseline quantizer. The phase-gated variant was source-reviewed and built, but this exact gated variant was not separately measured as a full-model decode A/B. Do not claim a decode speedup or a measured no-regression result from the global-opt-in table.

Raw per-process data: [prefill CSV](data/maple-q8-prep-prefill.csv) and [decode CSV](data/maple-q8-prep-decode.csv). Both files contain the measured throughput, per-process variance, and sampled clocks/temperatures; they omit local model paths.

This evidence compares two IndexExec paths, not IndexExec against upstream. Do not advertise a 30% improvement until matched, current-release baseline data establishes that claim.

## Reproduction information required before a stable release

Attach raw per-run CSV and exact commands; record CPU model, clock/power policy, OS, compiler, build flags, source and converted model SHA-256, runtime and library commit, prompt token count, KV type, batch/ubatch, thread count and active backend/mode. Report prefill and decode separately. For exact recodings, verify decoded weights and scale bits directly; do not use perplexity as a substitute for exact conversion checks. Use matched execution paths where available and retain failures.

These are project-reported measurements, not independently reproduced on another host. The CSVs and source/model hashes are included, but a stock llama.cpp comparison is not. Keep the claim limited to this within-IndexExec Maple prefill result.

## Source GGUF versus exact IndexExec recoding (i7-6700HQ, 2026-12-06; Maple follow-up 2026-12-07)

### Method

- Host: Intel Core i7-6700HQ, x86-64 AVX2, Linux; four threads pinned to CPUs 4–7; CPU-only (`-ngl 0`); governor reported as `powersave`.
- Workload: five repetitions each. Causal models used separate `pp128` and `tg40` cases (`-p 128 -n 40`, not `-pg`); embeddings used `-embd 1 -p 128 -n 0`. F16 K/V cache, batch/ubatch 128, mmap, Flash Attention off.
- Speed values in the summary table are medians of the five `tokens/s` samples; parenthesized values are the min–max range. This is a short local comparison, not a confidence interval.
- The package temperature sensor reached 97 °C during the earlier model runs; sampled CPU frequencies ranged from 0.8 to 3.5 GHz. Background desktop load was present. Maple’s corrected follow-up uses the exact `n0p0` source interpretation and repeated samples; the result remains device-specific and preliminary.
- Current IndexExec path: IndexExec source revision `b2e6dd5`, llama.cpp-indexexec runtime revision `7c4649f`, Release CPU build. The `llama-bench` binary SHA-256 is `b95ded5621ea84a2590b86362b74cc26b93dd8287e988bb0b2e387e0b1939d05`.
- Legacy source path for Hy-MT2, Falcon3, and BitNet: prebuilt Prism Runtime benchmark binary build `ee717eeb5` (build number 10844, Release, `GGML_NATIVE=ON`, `GGML_INDEXED_EXEC=ON`, OpenMP on; binary SHA-256 `453a6f10c3b1921a501f122bfaa217f8ad297fa8a58b52b68ff24fbb49dddbf7`; linked IndexedExec library SHA-256 `f86c9c47567f6ee0b6d19336fa3e63b364e27a0c99d359212c79965292f728a7`). The current release binary rejects these original source encodings. Their rows therefore compare the available source and converted execution paths across different runtime builds; they do not isolate a format-only effect.

### Results

| Model | Source → native format | Prefill source | Prefill IndexExec | Decode source | Decode IndexExec |
|---|---|---:|---:|---:|---:|
| Medbit 2B (embedding) | TQ1_0 → Mask32 | 24.04 (23.98–24.56) | 40.66 (38.24–49.24) | n/a | n/a |
| Hy-MT2 1.8B | STQ1_0 → Struct32 | 68.96 (65.22–72.09) | 112.98 (101.56–115.94) | 5.17 (4.90–5.21) | 27.83 (26.57–31.86) |
| Falcon3 1B | I2_V_4 → Mask32 | 93.19 (73.60–94.06) | 152.90 (147.13–160.43) | 8.27 (7.79–8.52) | 39.80 (39.32–40.13) |
| Maple Preview | TQ2_0 (`n0p0`) + Q4_K head → Mask32 + Q4_K head | 91.93 (81.41–98.48) | 153.63 (120.32–164.14) | 25.35 (16.54–34.91) | 39.24 (35.86–41.96) |
| Ternary-Bonsai-8B | PQ2_0 → Mask32_S128 | 7.88 (7.78–8.22) | 15.17 (13.75–15.52) | 5.64 (5.58–5.99) | 8.55 (7.21–9.21) |
| BitNet Embedding 0.6B | I2_S → Mask32_F32T | 141.55 (139.78–142.11) | 108.45 (96.01–114.46) | n/a | n/a |

All values are tokens/s. Embedding rows report `pp128`, not generation. Converted files were loaded and the applicable exact-conversion verifier had previously passed; no perplexity measurement was performed because the task here was throughput of exact recodings, not a new lossy quantization study. The source and native GGUF sizes and SHA-256 hashes are recorded in [`model-files.csv`](data/model-ab-2026-12-06/model-files.csv). Per-run measurements and sampled telemetry are in [`samples.csv`](data/model-ab-2026-12-06/samples.csv).

### Maple source-code normalization and follow-up

Maple is ternary under its model contract; a packed symbol value of `3` is not treated as evidence of a fourth weight. The source TQ2_0 packing uses the model-specific `n0p0` map; the alternate packed zero code was canonicalized to the other zero code only in a temporary benchmark copy so the generic GGML TQ2 reader sees the same trits. FP16 scales, metadata, and all other tensor bytes were preserved. This is exact codeword normalization, not four-state interpretation or requantization. The original source file was not modified. The source and native Mask32 model were run with the same Release `llama-bench` binary and runtime build.

Each path ran five `pp128` and five `tg40` repetitions in one process. The table reports the median and min–max range of those five samples; it is not a paired confidence interval. The CPU ran on four AVX2 threads pinned to CPUs 4–7, F16 KV, batch/ubatch 128, CPU-only, mmap, Flash Attention off. During these follow-up runs the sampled clocks were approximately 3.1–3.3 GHz; the thermal sensor readings varied from 71–88 °C. Treat the result as a local throughput comparison, not a platform-wide guarantee. Raw per-sample values and telemetry are in [`maple-n0p0-repeated.json`](data/model-ab-2026-12-06/maple-n0p0-repeated.json) and [`samples.csv`](data/model-ab-2026-12-06/samples.csv). The original and normalized source SHA-256 values, and the target SHA-256, are in [`model-files.csv`](data/model-ab-2026-12-06/model-files.csv).

### Scope and limitations

### VoxCPM2 speech generation (custom TTF runtime)

The VoxCPM2 source container uses a custom TTF graph and `rows5` packed ternary linear weights, rather than a standard llama.cpp GGUF architecture. The exact conversion preserves the graph, metadata, FP32 `.row_scale` tensors, adapters, biases, and every non-weight tensor. Each `.wpacked` matrix is decoded as trits and tiled into native Mask32; no weight approximation or requantization is performed. The converted model carries `ttf.layout.trits=indexexec_mask32_v1`. The separate VAE file was kept byte-for-byte identical for this run.

| Path | Model conversion | Audio duration | Median RTF (range) |
|---|---|---:|---:|
| Source TTF | rows5 | 4.96 s | 3.784 (3.503–4.110) |
| TTF + IndexExec Mask32 | rows5 → Mask32 | 4.96 s | 3.702 (3.318–4.072) |

Five alternating source/Mask32 process pairs were run on the Intel Core i7-6700HQ, four threads pinned to CPUs 4–7, CPU-only, same Q8 VAE, same TTF runtime build, `--seed 0`; each process included one warm-up and one measured generation. Lower RTF is faster. Although the unpaired medians differ by 2.2% in favor of Mask32, the median paired target/source RTF ratio is 1.055 (range 0.807–1.102), indicating no stable measured speedup; individual pairs disagree. Temperatures reached 96 °C and sampled clocks fell to 2.6–2.8 GHz during the run, so treat this as preliminary evidence only. Do not claim a VoxCPM2 speed gain from these measurements.

A separate fixed-prompt parity check (seed 12345) produced byte-identical WAV files: 153,644 bytes, SHA-256 `05f0687e911771a154b526e0c4b953120c4023b7e4838df42a233afdc77aa89e`. The measurement used a local experimental TTF runtime integration based on TTF source revision `59b3d15`; it is not the stock llama.cpp runtime and is not included in the public release candidate. Per-run timings and telemetry are in [`voxcpm2-ttf-ab.tsv`](data/voxcpm2-ttf-ab.tsv). Source, converted model, and VAE SHA-256 values are in [`voxcpm2-model-files.txt`](data/voxcpm2-model-files.txt).

GigaAM, T-RSI, PureByte, and ordinary Q4 models have no exact native recoding in these GGML benchmarks. Parakeet Redux is covered below.

The source and target files in each row are the model pairs under test. For source formats accepted by the current IndexExec release binary (Medbit, Maple, Bonsai), both were run with the same binary. For the other source encodings, the documented legacy binary was used only for the original file and the current binary for the converted file. Do not interpret those cross-build rows as a controlled kernel-only comparison. Do not generalize results beyond this laptop and these exact builds.


## Parakeet Redux (exact recoding; temporary integration)

Parakeet Redux's 264 packed ternary matrices and FP16 scales were converted to `Mask32_S128`. Validation found 603,979,776 exact trits, 4,718,592 exact FP16 scales, and 443 unchanged non-weight tensors. The local safetensors checkpoint and the author-packed GGUF were independently checked for byte-identical qweight and scale tensors. Converted GGUF SHA-256: `6e7900bf2d1a6dfbe3fa49e2473ab5717b8c5b084a621cd7036e4aa18d65af3a`.

Five source/native pairs used the same 7.435-second audio fixture, four pinned CPU threads, and the same temporary Parakeet runtime build. All five transcript hashes matched. The source author's ternary kernels had median processing time **702.87 ms** (RTFx 10.58); the native IndexExec path had **887.02 ms** (RTFx 8.38). The paired median RTFx ratio was 0.788, about 21% lower throughput for the native path in this test. This is a measured regression, not an acceleration claim.

The native test required temporary changes in `conformer.cpp` and `streaming_encoder.cpp` to preserve the custom GGML tensor through pointwise-convolution reshapes. Those changes are not in this release candidate. The conversion is exact, but out-of-box Parakeet runtime support is not claimed. Raw paired measurements and conversion counts are in [`parakeet-redux-ab.jsonl`](data/parakeet-redux-ab.jsonl), [`parakeet-redux-ab-summary.json`](data/parakeet-redux-ab-summary.json), and [`parakeet-redux-conversion-validation.json`](data/parakeet-redux-conversion-validation.json).


## Model-output parity audit (2026-12-07)

The full comparison used Runtime `7c4649f` and IndexExec `b2e6dd5`, one Release binary, CPU-only, four threads, Q8 activations, F16 KV and batch/ubatch 128. It compared all logits for the same prompt token IDs and teacher-forced continuation. The weight audit and output audit answer different questions.

| Model | Bitwise-different values | RMS error | Max absolute error | Top-1 rows different | Result |
|---|---:|---:|---:|---:|---|
| Maple Preview, normalized `n0p0` source | 25,373,301 / 25,373,312 | 0.674286 | 9.65971 | 0 / 167 | Unresolved; do not describe as harmless FP32 noise. |
| Ternary-Bonsai-8B | 25,328,661 / 25,328,723 | 0.135903 | 7.28832 | 2 / 167 | Unresolved; PQ2 Q8_K baseline-hoist control gave identical results. |
| Medbit 2B embedding | 2,560 / 2,560 | 0.00144441 | 0.0109746 | n/a | Numerical parity not established. |

Maple's source run used the temporary normalized source file with SHA-256 `96691638342a68e8d7f60f32e818053fea2a3453d7832ba07826faf0754839e1`; the original file was not modified. The normalization implements the model's `n0p0` contract without changing scales. The current `--ternary-code-map` option is not consumed by the TQ2_0 CPU dot kernel, so the normalized input—not that option—made the source run use the intended mapping.

Source inspection shows different FP32 FMA/reduction schedules between the source and native paths. This is a confirmed implementation difference but not a demonstrated explanation for the observed full-model error. A same-input matrix-operation comparison against an independent integer and scale reference is still required. Do not publish output equivalence or claim that all differences are ordinary rounding.

### BitNet throughput interpretation

The historical 141.55 → 108.45 tok/s BitNet embedding row is cross-build and not a matched kernel comparison. The old I2_S route uses the specialized `idxexec_x86_avx2_ternary4_ptq1_pair_v6_i2s_token_fma_asm` path with token-wide symmetric Q8 from F32 input. The current Mask32_F32T route uses the native scale-aware path, Q8_K blocks and LUT preparation. This is a plausible performance explanation, not a measured attribution; no same-build A/B or output parity check was completed.

A fresh Maple speed repeat on 2026-12-07 was rejected because the host was paging heavily with swap nearly full and the samples were unstable. It is not included in the speed claims.

