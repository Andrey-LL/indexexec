# Numerical validation status

Updated 2026-12-07. This report separates three checks: exact weight storage, matrix arithmetic, and full-model outputs.

## 1. Weight storage

For Maple TQ2_0 n0p0 to Mask32, the independent audit of the actual source/target pair found exact agreement on the tested Qcur matrix: 4,194,304 trits and 16,384 FP16 scales.

The temporary “normalized source” used in the earlier full-model comparison was not an exact normalization of the source file available for this audit. On the same Qcur matrix it differs from the actual source in 2,694,852 of 4,194,304 decoded symbols and in 31,402 bytes of scale payload. Therefore the earlier Maple logits and source-to-target throughput numbers do not describe the same model pair and are invalid for parity or speedup claims. The original source-to-Mask32 weight audit and the old normalized-copy run are separate facts.

The Bonsai and Medbit matrix traces below also checked the actual matrix codes and scale bits used by those operations. These matrix-level checks do not by themselves establish that every tensor in each complete model was audited in this run.

## 2. Direct matrix arithmetic checks

The results in this section are historical and predate the source-contract fix
in section 2.1. They describe the earlier generic Mask32 floating reduction,
not the current candidate.

The results in this section are historical and predate the source-contract fix in section 2.1. They describe the earlier generic Mask32 floating reduction and must not be read as results for the current candidate.

The direct harness compared an independent per-output/per-scale-group INT32 dot reference, the source CPU kernel, and IndexExec scalar and AVX2 paths. Its computational source and IndexExec core/assembly match IndexExec commit e016b2a. No full model was loaded for this harness.

| Model / operation | Activation input | INT32 group sums | Source kernel vs reference | IndexExec scalar vs AVX2 | First observed difference |
|---|---|---|---|---|---|
| Maple, Qcur, first 32 outputs, K=2048 | Deterministic synthetic Q8_K codes and scales; identical input supplied to both paths | All 256 groups exact | Source AVX2 and generic paths: 0 mismatches | Bitwise identical | None; all tested FP32 outputs also match the reference bitwise |
| Ternary-Bonsai-8B, Qcur, two graph calls | Actual graph activation; Q8_K codes and scales match | All tested group-sum hashes match the independent reference and each other | Source output matches its integer-dot reference | Output hashes match | FP32 scale/reduction result: call 1 RMS abs 3.35038785e-9, max 2.98023224e-8; call 2 RMS abs 3.01472636e-9, max 2.23517418e-8 |
| Medbit 2B, Qcur matmul diagnostic (separate from embedding output) | Actual graph activation; Q8_K codes and scales match | All tested group-sum hashes match the independent reference and each other | Source AVX2 output matches the reference | Scalar and SIMD outputs are bitwise identical | FP32 scale/reduction result: 1,975/2,560 outputs differ; RMS abs 1.06170774e-7, max abs 4.76837158e-7, max 906 ULP |

For Bonsai and Medbit, the checked integer dot products are exact. The first measured matrix-level difference appears after those sums, during floating scale application/reduction. The source and IndexExec paths use different floating reduction schedules. This locates the first divergence; it does not declare the difference acceptable or prove it is the only cause of later full-model divergence.

For Maple, exact arithmetic was demonstrated only for the stated matrix tile with synthetic Q8 input. It was not tested with the actual activation captured from a valid full-model source run. The Medbit Qcur diagnostic is a separate matmul check; it is not the operation that produced the Medbit embedding result.

## 2.1 Source execution-contract checks (2026-12-07)

The corrected native path selects the source activation quantization and FP32
reduction schedule while keeping the packed Mask32 weight payload unchanged.
The Release test invokes the stock CPU graph or `vec_dot` for the source tensor
and compares it bitwise with the converted Mask32 graph using the same
quantized activation bytes. It covers TQ1_0 (K=256, 512), TQ2_0 (K=512),
Q2_0 (K=256), PQ2_0 (K=128, 256, 384, including the Q8_K baseline-hoist
path), and PTQ1_0 (K=384). Additional cases start with F32 inputs and use the
stock activation quantizer before comparison. Two more graph cases compare
the I2_V_4 token-Q8 and Pair-v6 Q8_0 contracts against independent integer-dot
references. All 19 synthetic cases passed on the local AVX2 Release build.
IndexExec CTest passed 5/5; Runtime bundled CTest passed 3/3 including the
converter; the same graph and parity checks passed with the installed package
through `LLAMA_USE_SYSTEM_GGML`, and its converter test passed separately.
The four IndexExec parity/graph tests also passed with AddressSanitizer and
UndefinedBehaviorSanitizer enabled; that run found and led to a fix for an
unaligned token-scale workspace offset.

These tests use synthetic matrices with exact, varied FP16 scales and a partial
N tile. They cover only the listed matrix paths and independent references for
the two custom contracts; they do not compare against the original specialized
I2_S, I2_V_4, or Pair-v6 kernels. Full-model outputs, audio models, and
performance remain untested. No model-equivalence or speedup claim follows
from these matrix tests.

## 3. Full-model output comparisons

The older full-model runs used Runtime 7c4649f and IndexExec b2e6dd5. They must not be conflated with the direct matrix harness above.

| Model | Historical full-output result | Current interpretation |
|---|---|---|
| Maple Preview | 25,373,301 / 25,373,312 values differed bitwise; RMS 0.6743; max abs 9.6597; top-1 matched in 167/167 rows | **Discard.** The source run used the non-equivalent temporary normalized copy described above. No valid full-model source/target parity result is available. |
| Ternary-Bonsai-8B | 25,328,661 / 25,328,723 values differed bitwise; RMS 0.1359; max abs 7.2883; top-1 differed in 2/167 rows | The output mismatch is real for that run. A separate Qcur matrix trace found exact integer sums and a small FP32 post-reduction difference; it does not yet locate the first divergent node of the full graph. Propagation through later operations has not been traced. |
| Medbit 2B embedding | 2,560/2,560 values differed bitwise; RMS 0.001444; max abs 0.010975; cosine 0.999809 | The output mismatch is real for that run. The recorded embedding result comes from GET_ROWS: the base embedding lookup hash matches, while subsequent recorded GET_ROWS outputs differ. The available hash trace records GET_ROWS outputs but not the gathered row IDs or decoded values, so the exact row/decode result has not been isolated. The separate Qcur matmul diagnostic does not explain this embedding mismatch. |

An exact integer dot product cannot differ because its terms were partitioned differently, provided there is no overflow. That is not what the Bonsai and Medbit matrix traces found: their integer sums match, then their floating results diverge under different scale/reduction schedules. This is an observed implementation difference, not a blanket explanation for the full-model output deltas. No output-equivalence claim or numerical tolerance is established.

## 4. Historical throughput and comparability

These are raw historical rates from one i7-6700HQ system (four threads, CPU-only, F16 KV, batch/ubatch 128). Except for the invalid Maple pair, values are retained as measurements, not validated same-output speedups.

| Model | Prefill, source → IndexExec (tok/s) | Decode, source → IndexExec (tok/s) | Status |
|---|---:|---:|---|
| Medbit 2B embedding | 24.04 → 40.66 | — | Same build; embedding GET_ROWS outputs differ. |
| Hy-MT2 1.8B | 68.96 → 112.98 | 5.17 → 27.83 | Different Runtime builds; output parity not checked. |
| Falcon3 1B | 93.19 → 152.90 | 8.27 → 39.80 | Different Runtime builds; output parity not checked. |
| Maple Preview | — | — | Historical rates 91.93 → 153.63 prefill and 25.35 → 39.24 decode are invalid: the source file did not match the target model. |
| Ternary-Bonsai-8B | 7.88 → 15.17 | 5.64 → 8.55 | Same build; output mismatch remains, first matrix trace locates a small FP32 post-reduction difference. |
| BitNet Embedding 0.6B | 141.55 → 108.45 | — | Historical cross-build result from the pre-fix target path; not a matched comparison. |

The historical BitNet comparison is not a kernel-only A/B. The old I2_S route
uses a specialized assembly kernel with token-wide symmetric Q8. The target
binary in that historical run used the pre-fix generic Mask32 path with Q8_K
blocks and LUT preparation. The corrected I2_S-to-Mask32_F32T contract now
uses token-wide symmetric Q8 and preserves the FP32 tensor scale. No matched
full-model parity or speed rerun has been completed for that corrected path;
the old throughput difference does not explain its performance.

A separate within-IndexExec Q8-preparation A/B is documented in BENCHMARKS.md. It compares two paths on the same converted model and is independent of the invalid Maple source-to-target comparison above.

No local model paths, prompts, weight bytes, activation dumps, or raw logits are included here.
