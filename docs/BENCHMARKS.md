# Benchmarks — preliminary CPU evidence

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

Attach raw per-run CSV and exact commands; record CPU model, clock/power policy, OS, compiler, build flags, source and converted model SHA-256, runtime and library commit, prompt token count, KV type, batch/ubatch, thread count and active backend/mode. Report prefill and decode separately. Compare the same model with matching weights and activation contract wherever possible. If different formats/quantization are used, identify the numerical difference explicitly. Include quality/logit comparisons, not only throughput. Use paired alternating runs and retain failures.

These are project-reported measurements, not independently reproduced on another host. The CSVs and source/model hashes are included, but a stock llama.cpp comparison is not. Keep the claim limited to this within-IndexExec Maple prefill result.
