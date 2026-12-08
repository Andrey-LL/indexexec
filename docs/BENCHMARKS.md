# Benchmarks — preliminary CPU evidence

> **Model throughput is not correctness acceptance.** The current rerun records observed rates and explicitly marks same-build and cross-build pairs. A short Bonsai greedy sample matched, but full-logit parity is open. The Medbit embedding-vector test aborted in the harness. A prior Qcur matrix trace found equal integer sums but differing FP32 outputs after scale/reduction; that is an unresolved mismatch, not accepted rounding. The earlier Maple source-rate comparison used the wrong source file and is discarded. See [the numerical audit](MODEL_VALIDATION.md).

## Current release model A/B (2026-12-08)

Five alternating source/converted process pairs per metric for the models listed below, run on the Intel Core i7-6700HQ (AVX2), pinned to CPUs 4–7, four threads, CPU-only, F16 K/V, batch/ubatch 128, Flash Attention off, mmap. Maple has a separate ten-pair same-binary series documented below. Each process used one `llama-bench` repetition; sides alternated AB/BA. Prefill uses `-p 128 -n 0` (Maple uses `-p 100 -n 0`), decode uses `-p 0 -n 40`, and embedding uses `-embd 1 -p 128 -n 0`. The host governor was `powersave`. No calibrated temperature telemetry was available for the non-Maple series. Treat these as short local rates, not portable performance claims or confidence intervals.

Current IndexExec and Runtime source revisions are `4fe72739747cd2d8d502d710cb234c5cd44446b5` and `96ee6a1c4ab78da6f902ae7cc9af6d573c1b1e1f`. The current `llama-bench` binary SHA-256 is `4c638816611d053eadd7bd1f7cc35675844693b09735ffb786649321511d0188`.

| Model | Source → converted | Prefill/embedding source → IndexExec (tok/s) | Decode source → IndexExec (tok/s) | Build relation |
|---|---|---:|---:|---|
| Medbit 2B embeddings | TQ1_0 → Mask32 | 25.67 → 51.59 | n/a | Same Release binary |
| Ternary-Bonsai-8B | PQ2_0 group 128 → Mask32_S128 | 8.63 → 18.32 | 6.50 → 10.60 | Same Release binary |
| Hy-MT2 1.8B | STQ1_0 → Struct32 | 79.23 → 119.62 | 6.85 → 34.25 | Legacy source runner vs current Release |
| Falcon3 1B | I2_V_4 → Mask32 | 109.82 → 168.65 | 14.68 → 41.84 | Legacy source runner vs current Release |
| BitNet Embedding 0.6B | I2_S → Mask32_F32T | 182.68 → 131.68 | n/a | Author I2_S build vs current Release |
| Maple Preview | TQ2_0 n0p0 → Mask32 | 104.80 → 152.24 | 37.22 → 39.90 | Same Release binary; 10 paired runs |

The Medbit and Bonsai paths used the same current Release binary, but their rates alone do not prove equal outputs. Bonsai's model contract is ternary as specified by the model owner; no packed-code histogram was used to reclassify it. Its 8-token greedy output matched byte-for-byte; full logits were not compared. The Medbit vector extraction test hit `GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max)` on both files, so it produced no parity result.

Hy-MT2 and Falcon3 source-side numbers came from Runtime commit `12a94370b` and its legacy IndexedExec shared library (SHA-256 `661f6d8fe765e90b657e301e0ee06ac8adf31dcac440f7cf8ee60a9cf8536edd`); their targets use the current Release. BitNet source-side numbers came from the author's I2_S build at `390c30775`; its source benchmark binary SHA-256 is `b2ff32cceeb2fa7e4dca5551c956f6e9b0d340ac358914ac262324c5c795901f`. These are comparisons of complete execution paths across builds, not format-only kernel speedups. BitNet's current Mask32_F32T path is 28% slower than the author I2_S path in this embedding test; the cause has not been isolated.

The earlier Maple source-rate comparison used a different file and is invalid. The current source and Mask32 files both loaded in the same Release `llama-bench` binary, Runtime `96ee6a1` + IndexExec `4fe7273`. Ten alternating pairs measured 100-token prefill and 40-token decode in two five-pair series; the second series included one unrecorded warm-up per side and workload. Across all pairs, source/Mask32 medians were 104.80/152.24 tok/s prefill and 37.22/39.90 tok/s decode; the median paired ratios were 1.461× and 1.091×. Prefill favored Mask32 in every pair. Decode is noisy: paired ratios ranged 0.907×–1.995×, including unusually slow source samples. The laptop reached 95 °C; sampled average core clocks were around 3.1–3.3 GHz. These rates are observations, not a stable decode-gain claim or output-parity result. See the [sanitized per-process Maple samples](data/model-ab-2026-12-08/maple-samples.csv) and [full Maple run record](data/model-ab-2026-12-08/maple-report.md). The independent tile-by-tile source/target audit passed for 291 tensors and 19,579,011,072 converted parameters. A second full converter regeneration was stopped after the temporary 5.9-GB output made no progress for over eleven minutes; its partial temporary output was removed, and the source and converted model files were not changed.

Deterministic converter `--verify --strict-native` regenerated and byte-compared Medbit (210 converted tensors), Hy-MT2 (224), Falcon3 (126), and BitNet (196). Converter CTest fixtures passed for nine source encodings, multi-expert tails, scale bits, Struct32 states, and corrupted-input rejection. IndexExec CTest passed 4/4; Runtime's targeted graph and converter tests passed 2/2 with the installed-library search path set. A general GGUF Python reader could not reshape the custom STQ1_0 and I2_V_4 source tensors, so those two real-file checks used the Runtime converter's deterministic regeneration path instead.

No full-logit parity has been recorded for Hy-MT2, Falcon3, BitNet, or Maple. The numerical audit reports exact integer sums and differences after FP32 scale/reduction for the tested Bonsai and Medbit Qcur calls. These mismatches remain unresolved. The current model speeds must not be presented as a verified same-output speedup.

The sanitized per-process data for the five non-Maple model pairs is [`model-ab-2026-12-08/samples.csv`](data/model-ab-2026-12-08/samples.csv); Maple's separate 40-sample file is [`maple-samples.csv`](data/model-ab-2026-12-08/maple-samples.csv). Neither includes local model paths, prompts, output tokens or model payloads. GGUF pair hashes are listed in the [model-file inventory](data/model-ab-2026-12-06/model-files.csv).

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

## Historical source GGUF and IndexExec benchmark runs (i7-6700HQ)

### Method

- Host: Intel Core i7-6700HQ, x86-64 AVX2, Linux; four threads pinned to CPUs 4–7; CPU-only (`-ngl 0`); governor reported as `powersave`.
- Workload: five repetitions each. Causal models used separate `pp128` and `tg40` cases (`-p 128 -n 40`, not `-pg`); embeddings used `-embd 1 -p 128 -n 0`. F16 K/V cache, batch/ubatch 128, mmap, Flash Attention off.
- Speed values in the summary table are medians of the five `tokens/s` samples; parenthesized values are the min–max range. This is a short local comparison, not a confidence interval.
- The package temperature sensor reached 97 °C during earlier model runs; sampled CPU frequencies ranged from 0.8 to 3.5 GHz. Background desktop load was present. The later Maple audit found that the source file used in the source/target comparison did not match the actual source/target pair; discard those rates.
- Current IndexExec path: IndexExec source revision `b2e6dd5`, llama.cpp-indexexec runtime revision `7c4649f`, Release CPU build. The `llama-bench` binary SHA-256 is `b95ded5621ea84a2590b86362b74cc26b93dd8287e988bb0b2e387e0b1939d05`.
- Legacy source path for Hy-MT2, Falcon3, and BitNet: prebuilt Prism Runtime benchmark binary build `ee717eeb5` (build number 10844, Release, `GGML_NATIVE=ON`, `GGML_INDEXED_EXEC=ON`, OpenMP on; binary SHA-256 `453a6f10c3b1921a501f122bfaa217f8ad297fa8a58b52b68ff24fbb49dddbf7`; linked IndexedExec library SHA-256 `f86c9c47567f6ee0b6d19336fa3e63b364e27a0c99d359212c79965292f728a7`). The current release binary rejects these original source encodings. Their rows therefore compare the available source and converted execution paths across different runtime builds; they do not isolate a format-only effect.

### Results

| Model | Source → native format | Prefill source | Prefill IndexExec | Decode source | Decode IndexExec | Status |
|---|---|---:|---:|---:|---:|
| Medbit 2B (embedding) | TQ1_0 → Mask32 | 24.04 (23.98–24.56) | 40.66 (38.24–49.24) | n/a | n/a | Same build; outputs differ. |
| Hy-MT2 1.8B | STQ1_0 → Struct32 | 68.96 (65.22–72.09) | 112.98 (101.56–115.94) | 5.17 (4.90–5.21) | 27.83 (26.57–31.86) | Different Runtime builds; output parity untested. |
| Falcon3 1B | I2_V_4 → Mask32 | 93.19 (73.60–94.06) | 152.90 (147.13–160.43) | 8.27 (7.79–8.52) | 39.80 (39.32–40.13) | Different Runtime builds; output parity untested. |
| Maple Preview | TQ2_0 n0p0 + Q4_K head → Mask32 + Q4_K head | 91.93 (81.41–98.48) | 153.63 (120.32–164.14) | 25.35 (16.54–34.91) | 39.24 (35.86–41.96) | INVALID: source copy did not match target model. |
| Ternary-Bonsai-8B | PQ2_0 → Mask32_S128 | 7.88 (7.78–8.22) | 15.17 (13.75–15.52) | 5.64 (5.58–5.99) | 8.55 (7.21–9.21) | Same build; output mismatch. |
| BitNet Embedding 0.6B | I2_S → Mask32_F32T | 141.55 (139.78–142.11) | 108.45 (96.01–114.46) | n/a | n/a | Different builds and activation contracts. |

All values are tokens/s; embedding rows report pp128, not generation. These are historical measurements, not validated same-output speedups. The Maple row is invalid and excluded from claims. Per-run measurements are retained in the data directory; no model files or activations are included.

### Maple source-pair audit correction

The actual Maple TQ2_0 n0p0 source and Mask32 target agree exactly on the audited Qcur matrix: 4,194,304 trits and 16,384 FP16 scales. However, the temporary source copy used for the old benchmark is not an exact normalization of that source. On this same matrix, it differs from the actual source in 2,694,852 of 4,194,304 decoded symbols and in 31,402 scale-payload bytes.

Consequently, the old Maple full-logit comparison and its source-to-target throughput row are invalid. Do not use the reported 91.93 → 153.63 prefill or 25.35 → 39.24 decode rates as a matched-model comparison. A separate direct matrix test used the real Qcur weights with deterministic synthetic Q8_K codes and scales; 256 integer group sums and all tested FP32 outputs matched bitwise across the source and IndexExec paths. This synthetic-input result does not replace a real-activation or full-model test. See the [numerical audit](MODEL_VALIDATION.md) for the full matrix-level findings.

## Audio models

### VoxCPM2 speech generation (custom TTF runtime)

The VoxCPM2 source container uses a custom TTF graph and `rows5` packed ternary linear weights, rather than a standard llama.cpp GGUF architecture. The exact conversion preserves the graph, metadata, FP32 `.row_scale` tensors, adapters, biases, and every non-weight tensor. Each `.wpacked` matrix is decoded as trits and tiled into native Mask32; no weight approximation or requantization is performed. The converted model carries `ttf.layout.trits=indexexec_mask32_v1`. The separate VAE file was kept byte-for-byte identical for this run.

| Path | Model conversion | Audio duration | Median RTF (range) |
|---|---|---:|---:|
| Source TTF | rows5 | 4.96 s | 3.784 (3.503–4.110) |
| TTF + IndexExec Mask32 | rows5 → Mask32 | 4.96 s | 3.702 (3.318–4.072) |

Five alternating source/Mask32 process pairs were run on the Intel Core i7-6700HQ, four threads pinned to CPUs 4–7, CPU-only, same Q8 VAE, same TTF runtime build, `--seed 0`; each process included one warm-up and one measured generation. Lower RTF is faster. Although the unpaired medians differ by 2.2% in favor of Mask32, the median paired target/source RTF ratio is 1.055 (range 0.807–1.102), indicating no stable measured speedup; individual pairs disagree. Temperatures reached 96 °C and sampled clocks fell to 2.6–2.8 GHz during the run, so treat this as preliminary evidence only. Do not claim a VoxCPM2 speed gain from these measurements.

A separate fixed-prompt parity check (seed 12345) produced byte-identical WAV files: 153,644 bytes, SHA-256 `05f0687e911771a154b526e0c4b953120c4023b7e4838df42a233afdc77aa89e`. The measurement used a local experimental TTF runtime integration based on TTF source revision `59b3d15`; it is not the stock llama.cpp runtime and is not included in the public release candidate. Per-run timings and telemetry are in [`voxcpm2-ttf-ab.tsv`](data/voxcpm2-ttf-ab.tsv). Source, converted model, and VAE SHA-256 values are in [`voxcpm2-model-files.txt`](data/voxcpm2-model-files.txt).

GigaAM, T-RSI, PureByte, and ordinary Q4 models have no exact native recoding in these GGML benchmarks. Parakeet Redux is covered below.

The source and target files were run as recorded in each historical row. For Medbit, Maple, and Bonsai the same binary accepted both files, but Maple's temporary source copy was later found not to match the actual source/target pair; its row is invalid. For other source encodings, the documented legacy binary was used only for the original file and the current binary for the converted file. Cross-build rows are not controlled kernel-only comparisons. Do not generalize results beyond this laptop and these exact builds.


## Parakeet Redux (exact recoding; temporary integration)

Parakeet Redux's 264 packed ternary matrices and FP16 scales were converted to `Mask32_S128`. Validation found 603,979,776 exact trits, 4,718,592 exact FP16 scales, and 443 unchanged non-weight tensors. The local safetensors checkpoint and the author-packed GGUF were independently checked for byte-identical qweight and scale tensors. Converted GGUF SHA-256: `6e7900bf2d1a6dfbe3fa49e2473ab5717b8c5b084a621cd7036e4aa18d65af3a`.

Five source/native pairs used the same 7.435-second audio fixture, four pinned CPU threads, and the same temporary Parakeet runtime build. All five transcript hashes matched. The source author's ternary kernels had median processing time **702.87 ms** (RTFx 10.58); the native IndexExec path had **887.02 ms** (RTFx 8.38). The paired median RTFx ratio was 0.788, about 21% lower throughput for the native path in this test. This is a measured regression, not an acceleration claim.

The native test required temporary changes in `conformer.cpp` and `streaming_encoder.cpp` to preserve the custom GGML tensor through pointwise-convolution reshapes. Those changes are not in this release candidate. The conversion is exact, but out-of-box Parakeet runtime support is not claimed. Raw paired measurements and conversion counts are in [`parakeet-redux-ab.jsonl`](data/parakeet-redux-ab.jsonl), [`parakeet-redux-ab-summary.json`](data/parakeet-redux-ab-summary.json), and [`parakeet-redux-conversion-validation.json`](data/parakeet-redux-conversion-validation.json).


## Matrix and full-model numerical audit (2026-12-07)

The previous Maple full-model run used a source copy that does not match the actual source/target pair. Its logit statistics are discarded. The exact weight audit of the actual Maple source and Mask32 target passes for the tested Qcur matrix, and a synthetic-Q8 direct matrix test matched all 256 INT32 group sums and FP32 outputs bitwise.

For Bonsai and Medbit, separate Qcur matrix traces used actual graph activations. The Q8_K codes/scales and independent INT32 group sums matched. Source kernels matched the integer-dot reference; IndexExec scalar and SIMD paths matched each other. In those Qcur matmul checks, the first observed output difference appears only after FP32 scale application/reduction:

- Bonsai Qcur, two graph calls: RMS abs 3.35038785e-9 / max 2.98023224e-8, then RMS abs 3.01472636e-9 / max 2.23517418e-8.
- Medbit Qcur: 1,975/2,560 output values differ; RMS abs 1.06170774e-7, max abs 4.76837158e-7, max 906 ULP.

This locates the difference in the tested Qcur matmul only; it does not locate the first divergent node of either full graph or explain every full-model output difference. In particular, the Medbit comparison is an embedding-output test whose recorded result is produced by GET_ROWS; the Qcur matmul check is separate and does not explain it. Integer accumulation partitioning does not cause a different exact integer sum; the measured Qcur difference occurs in the later floating scale/reduction stage. No numerical tolerance or output-equivalence claim is established. Details are in the [numerical audit](MODEL_VALIDATION.md).

### BitNet throughput interpretation

The historical 141.55 → 108.45 tok/s BitNet embedding row is cross-build and not a matched kernel comparison. The old I2_S route uses the specialized `idxexec_x86_avx2_ternary4_ptq1_pair_v6_i2s_token_fma_asm` path with token-wide symmetric Q8 from F32 input. The current Mask32_F32T route uses the native scale-aware path, Q8_K blocks and LUT preparation. This is a plausible performance explanation, not a measured attribution; no same-build A/B or output parity check was completed.

A fresh Maple speed repeat on 2026-12-07 was rejected because the host was paging heavily with swap nearly full and the samples were unstable. It is not included in the speed claims.

