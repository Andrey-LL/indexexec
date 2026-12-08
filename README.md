# IndexExec

[Русский](README.ru.md) · [Formats](docs/FORMATS.md) · [Benchmarks](docs/BENCHMARKS.md)

**Native ternary matrix execution for GGML.**

IndexExec is a GGML-derived tensor library specialized for ternary weight matrices. It provides native Mask32 and Struct32 execution on x86-64 AVX2 and ARM64 NEON, while retaining GGML's graph execution, thread pool, memory management and backend interfaces.

The companion [llama.cpp-indexexec](https://github.com/Andrey-LL/llama.cpp-indexexec) runtime integrates IndexExec as an installed GGML package and provides an offline GGUF converter.

## Features

- Mask32: general ternary weights in {-1, 0, +1}.
- Struct32: structured ternary quartets with exactly one zero and three signed nonzero weights.
- Native CPU `MUL_MAT` and `MUL_MAT_ID` kernels for supported tensor shapes; hand-written AVX2 and NEON assembly.
- Q8_K activation quantization by default; optional L1-Q8, Q7, Q6, Q5 and Q4 activation modes.
- Offline conversion to the persisted tiled format. No IndexExec weight repacking or persistent cache is needed at inference time.
- GGML CMake package integration (`ggml::ggml`).

## Scope and compatibility

This is an independently maintained derivative, not an official GGML release or a drop-in replacement for arbitrary versions of GGML. The custom tensor types require a compatible runtime and converted GGUF model. Native CPU builds currently target ELF x86-64 and ARM64. The x86 optimized kernels require AVX2, FMA and F16C. The ARM optimized kernels require NEON. Other platforms and native CUDA execution are not part of this release's support claim. TurboQuant KV-cache extensions are outside the project scope.

## Build and install

Linux, GCC or Clang, CMake and a C++17-capable toolchain. Build for the target machine:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_INDEXEXEC_NATIVE=ON -DGGML_BUILD_TESTS=ON \
  -DGGML_BUILD_EXAMPLES=OFF -DGGML_CUDA=OFF \
  -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_INSTALL_PREFIX="$PWD/install"
cmake --build build --parallel
ctest --test-dir build --output-on-failure
cmake --install build
```

Use the installed package with a compatible runtime. Do not mix its headers or shared objects with a stock GGML installation. See the [runtime README](https://github.com/Andrey-LL/llama.cpp-indexexec) for the corresponding build and conversion commands.

## Activation modes

The default is `q8`. A runtime that supplies the logical execution phase can select different modes for prompt processing and generation:

```sh
export GGML_CPU_INDEXEXEC_ACT_PREFILL=q8
export GGML_CPU_INDEXEXEC_ACT_DECODE=q8
```

Accepted values: `q8`, `l1q8`, `q7`, `q6`, `q5`, `q4`. Lower precision and L1-constrained modes are not guaranteed to preserve model quality. Already quantized Q8_K input retains its original codes and scales. The optional AVX2 Q8 preparation optimization, when included, can be selected with `GGML_CPU_INDEXEXEC_Q8_PREPARE_AVX2=1`; it does not change the weight format.

## Performance

One CPU-only Maple Mask32 experiment, 100-token prefill, four threads and F16 KV, found 146.6 tokens/s with the original IndexExec Mask32 path and 154.1 tokens/s with optional AVX2 Q8 preparation (+5.2% across 20 paired runs). A separate 40-token decode A/B found 36.1 tokens/s baseline and 35.4 tokens/s with that optimization enabled globally; the paired interval crossed zero. The release path therefore enables this optional optimization only for prefill. These are within-IndexExec results, not a comparison against stock llama.cpp, and do not imply a cross-platform gain. See [benchmarks](docs/BENCHMARKS.md), including raw per-run CSVs.

### Model throughput rerun (2026-12-08)

Five alternating source/converted process pairs per measurement for Medbit, Bonsai, Hy-MT2, Falcon3 and BitNet; Maple has ten pairs across two series (see below). Runs used the Intel Core i7-6700HQ, CPUs 4–7, four threads, CPU-only, F16 K/V, batch/ubatch 128. Prefill and 40-token decode are separate. Embedding rows use `-embd 1`; they are not generation throughput. These are measured execution-path rates, not a correctness sign-off. The current Release builds are IndexExec `4fe7273` and Runtime `96ee6a1`.

| Model | Conversion | Prefill / embedding, source → IndexExec (tok/s) | Decode, source → IndexExec (tok/s) | Comparison |
|---|---|---:|---:|---|
| Medbit 2B embeddings | TQ1_0 → Mask32 | 25.67 → 51.59 | — | Same Release binary; embedding-vector parity remains unverified. |
| Ternary-Bonsai-8B | PQ2_0 → Mask32_S128 | 8.63 → 18.32 | 6.50 → 10.60 | Same Release binary; fixed ternary model contract; 8-token greedy output matched, full-logit parity not established. |
| Hy-MT2 1.8B | STQ1_0 → Struct32 | 79.23 → 119.62 | 6.85 → 34.25 | Cross-build source baseline; not a kernel-only ratio. |
| Falcon3 1B | I2_V_4 → Mask32 | 109.82 → 168.65 | 14.68 → 41.84 | Cross-build source baseline; not a kernel-only ratio. |
| BitNet Embedding 0.6B | I2_S → Mask32_F32T | 182.68 → 131.68 | — | Cross-build author I2_S baseline; IndexExec is 28% slower in this embedding test. |
| Maple Preview | TQ2_0 n0p0 → Mask32 | 104.80 → 152.24 (1.46× paired median) | 37.22 → 39.90 (1.09× paired median) | Same Release binary; 10 paired runs; output parity not checked. |

Hy-MT2 and Falcon3 source numbers use the earlier source-format runner; BitNet uses the author's I2_S runner. Their converted targets use the current Release build, so the cross-build numbers describe those complete paths and do not isolate the matrix kernel. The earlier Maple source comparison used a different file and is discarded; the current Maple row is a new same-binary comparison on ten alternating pairs. Its prefill favored Mask32 in every pair, while decode was variable. See the [Maple run record](docs/data/model-ab-2026-12-08/maple-report.md).

The converter's deterministic `--verify --strict-native` pass regenerated and byte-compared Medbit (210 converted tensors), Hy-MT2 (224), Falcon3 (126), and BitNet (196). An independent tile-by-tile audit of Maple passed for 291 tensors, including 19,579,011,072 converted parameters under its declared `n0p0` map. Bonsai follows the fixed user-provided ternary contract and is not reclassified by a generic packed-code histogram. Synthetic converter tests cover nine source encodings, tails, scale bits, and corruption rejection.

Model-output acceptance is still open. The current Medbit embedding extraction test aborted in the harness before returning vectors; an earlier full-model run recorded a real GET_ROWS output mismatch, so Medbit is not considered parity-passed. Bonsai's short greedy sample matched, but a separate Qcur trace recorded exact integer sums followed by differing FP32 outputs after scale/reduction; that mismatch is not accepted as harmless. Hy-MT2, Falcon3 and BitNet full output parity was not checked. See the [numerical audit](docs/MODEL_VALIDATION.md); throughput alone does not establish mathematical parity.

The 80 per-process samples for Medbit, Bonsai, Hy-MT2, Falcon3 and BitNet are in [CSV](docs/data/model-ab-2026-12-08/samples.csv); Maple's 40 additional samples are in [a separate CSV](docs/data/model-ab-2026-12-08/maple-samples.csv). File hashes for the GGUF pairs are recorded in the [model-file inventory](docs/data/model-ab-2026-12-06/model-files.csv). Previous model-rate tables below are historical and superseded where they overlap with this rerun.

VoxCPM2 and Parakeet Redux were tested in their separate audio integrations, not this Release build. The prior VoxCPM2 fixed-seed WAV matched byte-for-byte, with no stable speed gain. Parakeet transcripts matched in five pairs, but its temporary native path was slower and needed graph changes not included in this Release Runtime. Details and limits are in the [benchmark record](docs/BENCHMARKS.md).

### Historical model throughput (superseded where rerun above)

The older measurements below are retained as history only; use the 2026-12-08 table above for current rates. They are raw rates, not validated same-output speedups. See the [numerical audit](docs/MODEL_VALIDATION.md) before interpreting them.
## Attribution and license

Derived from [GGML](https://github.com/ggml-org/ggml) and code from the [llama.cpp](https://github.com/ggml-org/llama.cpp) family, including [PrismML's fork](https://github.com/PrismML-Eng/llama.cpp). Upstream copyright and license notices are retained. The original IndexExec-specific contributions and project documentation are licensed under Apache-2.0; inherited and third-party code remains under its respective original license. The audited GGML MIT license is preserved at [`licenses/LICENSE-GGML-MIT.txt`](licenses/LICENSE-GGML-MIT.txt). See [`NOTICE`](NOTICE), [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), and [upstream provenance](docs/UPSTREAM.md).
