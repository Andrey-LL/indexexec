# Model numerical validation status

Updated 2026-12-07. This note separates exact weight conversion, model-output comparison, and throughput. They are different checks.

## What the conversion audit proves

The GGUF audits compare decoded ternary codes and stored scale bits under each model's declared packing contract. They do not prove that the two runtime kernels execute the same arithmetic or produce the same logits. No perplexity result is used as a substitute for exact conversion or output checks.

Maple's source used in the benchmark is a temporary normalized copy, SHA-256 `96691638342a68e8d7f60f32e818053fea2a3453d7832ba07826faf0754839e1`. It was derived from source SHA-256 `221f792cc9760d27a34f449b4229e258fa968a63bd4213993e45d9c0bb477a9e` by canonicalizing the alternate packed zero code according to the fixed `n0p0` model contract. FP16 scales and all other tensor data were kept unchanged. The original source file was not modified. The benchmark therefore did not depend on the `--ternary-code-map` flag; inspection shows that flag is parsed and passed through, but the TQ2_0 CPU dot kernel itself still interprets each code as `q - 1`. Do not use the flag as if it changes the source kernel.

## Same-runtime output comparisons

The source and converted models were loaded sequentially by the same Release Runtime build (`llama.cpp-indexexec` `7c4649f`) with IndexExec `b2e6dd5`, CPU-only, four threads, Q8 activations, F16 KV, batch/ubatch 128. Causal-model checks used the same 128 prompt token IDs and teacher-forced continuation. The comparison records every returned logit; it is not a perplexity test.

| Model | Weight audit | Output comparison | Status |
|---|---|---|---|
| Maple Preview | Exact TQ2 `n0p0` trits and FP16 scales after the documented zero-code canonicalization | 25,373,301 / 25,373,312 values differ bitwise; RMS 0.6743, max absolute difference 9.6597; top-1 differs in 0 / 167 rows | **Unresolved numerical mismatch.** The source and target accumulation schedules differ, but that has not been shown to explain this error. |
| Ternary-Bonsai-8B | Exact PQ2_0 to Mask32_S128 weights and FP16 scales under the fixed model contract | 25,328,661 / 25,328,723 values differ bitwise; RMS 0.1359, max absolute difference 7.2883; top-1 differs in 2 / 167 rows | **Unresolved numerical mismatch.** Enabling `GGML_CPU_PQ2_Q8K_BASELINE_HOIST=1` produced identical comparison statistics. |
| Medbit 2B embedding | Exact TQ1_0 trits and FP16 scales | 2,560 / 2,560 embedding values differ bitwise; RMS 0.001444, max absolute difference 0.010975, cosine 0.999809 | **Numerical parity not established.** |

These are correctness mismatches, not accepted tolerances. If the weight trits/scales and activation integer codes/scales are identical, the integer dot product must be identical regardless of how its terms are partitioned, provided there is no overflow. A different chunking of exact integer accumulation cannot explain these results. If scale application or activation quantization differs, then the operation contracts are not identical and that difference must be measured explicitly. Until the first divergent matrix operation is found against an independent integer-dot-and-scale reference, treat the model-output mismatch as a bug or an unverified contract difference. Do not attribute it to harmless FP32 reduction noise or claim output equivalence.

The Maple parity run used the normalized source copy above. It is therefore not invalidated by the unused flag, and its mismatch remains a real unresolved result.

## Throughput observations and comparability

The numbers below are historical end-to-end measurements on one i7-6700HQ system (four threads, CPU-only, F16 KV, batch/ubatch 128). Keep the raw rates, but do not describe them as speedups for equivalent outputs while the status column is unresolved.

| Model | Prefill, source → IndexExec (tok/s) | Decode, source → IndexExec (tok/s) | Comparability |
|---|---:|---:|---|
| Medbit 2B embedding | 24.04 → 40.66 | — | Same build; embedding output differs as above. |
| Hy-MT2 1.8B | 68.96 → 112.98 | 5.17 → 27.83 | Different Runtime builds; output parity was not checked. |
| Falcon3 1B | 93.19 → 152.90 | 8.27 → 39.80 | Different Runtime builds; output parity was not checked. |
| Maple Preview | 91.93 → 153.63 | 25.35 → 39.24 | Same build and normalized source; output mismatch above. |
| Ternary-Bonsai-8B | 7.88 → 15.17 | 5.64 → 8.55 | Same build; output mismatch above. |
| BitNet Embedding 0.6B | 141.55 → 108.45 | — | Different builds and different kernel/activation contracts; not an apples-to-apples format comparison. |

### Why the BitNet row is not a fair kernel comparison

The old source build (`ee717eeb5`) routes I2_S through the older IndexedExec operation path and its specialized `idxexec_x86_avx2_ternary4_ptq1_pair_v6_i2s_token_fma_asm` kernel. That path consumes the source F32 activation vector and uses the token-wide symmetric-Q8 contract. The current build (`7c4649f` / IndexExec `b2e6dd5`) runs Mask32_F32T through the native scale-aware path, which prepares Q8_K blocks and builds their LUTs. The old path also comes from a different Runtime and library build.

A specialized old leaf can explain why the historical source path is fast, but the existing data does not isolate that cause. The −23% figure is a cross-build end-to-end observation, not evidence that exact scale preservation or the Mask32 format is intrinsically slower. No same-build kernel A/B or output parity check for BitNet was completed.

## Audio models

- **VoxCPM2:** a fixed-prompt test produced byte-identical WAV output for the source and converted TTF paths. The five-pair timing data showed no stable speed gain; keep it separate from GGUF token-throughput results.
- **Parakeet Redux:** all five tested transcript hashes matched, while the native path was slower (median 887 ms versus 703 ms). The test required temporary graph reshape changes not present in the release Runtime, so this is not out-of-box support.

No local model paths, prompts, weight files, or activation dumps are included in this report.
