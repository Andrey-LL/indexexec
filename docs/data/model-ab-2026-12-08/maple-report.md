# Maple source vs Mask32 — current Release A/B (2026-12-08)

## Result

The source Maple GGUF **was measured** in the same current Release `llama-bench` binary as its Mask32 conversion. Both files loaded successfully. The source was reported by the runtime as `maple 20B TQ2_0 - 2.06 bpw ternary`.

Ten interleaved process pairs were collected in two five-pair series. In the first series, paired median throughput was **100.87 → 151.35 tok/s prefill** (+47.3%) and **36.11 → 37.67 tok/s decode** (+3.2%). A second series, with one unrecorded warm-up process per side/workload, measured **106.89 → 153.34 tok/s prefill** (+44.9%) and **38.19 → 41.60 tok/s decode** (+10.9%). Across all ten pairs, the median of paired target/source ratios was **1.461× prefill** and **1.091× decode**.

These are observed rates, not output-equivalence sign-off. Prefill direction was consistent across the ten pairs. Decode is noisy: the paired ratios range from 0.907× to 1.995×, including unusually slow source samples. Do not describe the decode result as a stable gain.

## Workload and build

- Device: Intel Core i7-6700HQ, AVX2, Linux; four threads pinned to CPUs 4–7; CPU-only.
- Both sides used the same `llama-bench` binary (SHA-256 `4c638816611d053eadd7bd1f7cc35675844693b09735ffb786649321511d0188`), Runtime `96ee6a1`, and IndexExec `4fe7273`.
- Prefill: 100 prompt tokens, zero generated; decode: zero prompt tokens, 40 generated.
- Batch/ubatch 128; F16 K/V; flash attention off; mmap; one measured repetition per process. Side order alternated AB/BA within each pair.
- CPU governor was `powersave`; sampled average core clocks were around 3.1–3.3 GHz. Thermal-zone readings reached 95 °C. These readings and the raw samples are included to make the variability visible; no confidence interval is claimed.
- The current exact source/Mask32 conversion was independently audited earlier: 291 tensors and 19,579,011,072 converted parameters under the declared Maple `n0p0` map. This benchmark did not modify either model file.

## Throughput

The first and second series are shown separately; the second has explicit, unrecorded warm-up runs before its measured pairs. “Paired median” is the median of five target/source ratios within that series.

| Workload | Series | Source median | Mask32 median | Paired median ratio |
|---|---|---:|---:|---:|
| Prefill 100 | Initial | 100.87 tok/s | 151.35 tok/s | 1.473× (+47.3%) |
| Prefill 100 | Warm-up excluded | 106.89 tok/s | 153.34 tok/s | 1.449× (+44.9%) |
| Prefill 100 | All 10 pairs | 104.80 tok/s | 152.24 tok/s | 1.461× (+46.1%) |
| Decode 40 | Initial | 36.11 tok/s | 37.67 tok/s | 1.032× (+3.2%) |
| Decode 40 | Warm-up excluded | 38.19 tok/s | 41.60 tok/s | 1.109× (+10.9%) |
| Decode 40 | All 10 pairs | 37.22 tok/s | 39.90 tok/s | 1.091× (+9.1%) |

Per-process rates, pair order, CPU frequency, temperature, and build IDs are in [`maple-samples.csv`](maple-samples.csv). The file contains no local absolute paths, prompts, output tokens, model bytes, or activation data.

## Correctness status

The same-binary run establishes that both files load and provides an apples-to-apples full-model throughput comparison. It does not prove complete model-output parity. The prior Maple source comparison using a different temporary source copy remains invalid and is not included here. The exact source-to-Mask32 weight audit and the earlier synthetic-Q8 matrix test passed; full-logit parity for this current pair has not been run.
