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

> The figures below predate the source-contract parity fix. They are historical and must be repeated before being attributed to the current release candidate.


One CPU-only Maple Mask32 experiment, 100-token prefill, four threads and F16 KV, found 146.6 tokens/s with the original IndexExec Mask32 path and 154.1 tokens/s with optional AVX2 Q8 preparation (+5.2% across 20 paired runs). A separate 40-token decode A/B found 36.1 tokens/s baseline and 35.4 tokens/s with that optimization enabled globally; the paired interval crossed zero. The release path therefore enables this optional optimization only for prefill. These are within-IndexExec results, not a comparison against stock llama.cpp, and do not imply a cross-platform gain. See [benchmarks](docs/BENCHMARKS.md), including raw per-run CSVs.

### Historical model throughput (not validated as same-output speedups)

> Every model rate in this table predates the source-contract fix and needs a matched rerun before it can describe the current release candidate.


The measurements below are historical end-to-end throughput on one i7-6700HQ system (four threads, CPU-only, F16 KV, batch/ubatch 128). They are raw rates, not validated same-output speedups. See the [numerical audit](docs/MODEL_VALIDATION.md) before interpreting them.

| Model | Weight conversion | Prefill, source → IndexExec (tok/s) | Decode, source → IndexExec (tok/s) | Output/comparison status |
|---|---|---:|---:|---|
| Medbit 2B embeddings | TQ1_0 → Mask32 | 24.04 → 40.66 | — | Same build; recorded embedding GET_ROWS outputs differ. |
| Hy-MT2 1.8B | STQ1_0 → Struct32 | 68.96 → 112.98 | 5.17 → 27.83 | Different builds; output parity not checked. |
| Falcon3 1B | I2_V_4 → Mask32 | 93.19 → 152.90 | 8.27 → 39.80 | Different builds; output parity not checked. |
| Maple Preview | TQ2_0 n0p0 → Mask32 | — | — | Historical source pair was invalid; discard its throughput and logit comparison. |
| Ternary-Bonsai-8B | PQ2_0 → Mask32_S128 | 7.88 → 15.17 | 5.64 → 8.55 | Full outputs differ; separate Qcur test has exact integer sums and a small FP32 post-reduction difference. |
| BitNet Embedding 0.6B | I2_S → Mask32_F32T | 141.55 → 108.45 | — | Different builds and kernel/activation contracts; not a matched comparison. |

The prior Maple source-to-target benchmark used a temporary source copy that did not match the actual source: on the audited Qcur matrix, 2,694,852 of 4,194,304 decoded symbols and 31,402 scale-payload bytes differed. Discard its full-logit and throughput results. The actual source-to-Mask32 Qcur weight audit passed; a separate synthetic-Q8 matrix test matched all 256 integer groups and tested FP32 outputs bitwise. See the numerical audit for scope and limits.

The old BitNet path used a specialized I2_S assembly kernel and token-wide symmetric Q8. The target in the historical cross-build run used the pre-fix generic Mask32 path with Q8_K blocks; it was not a matched kernel comparison. The corrected I2_S-to-Mask32_F32T contract now uses token-wide symmetric Q8 and retains the FP32 tensor scale. Its full-model parity and speed have not yet been rerun.

VoxCPM2's custom TTF test produced byte-identical WAV output for one fixed prompt and showed no stable speed gain. Parakeet Redux produced matching transcripts in five tests but was slower and required temporary graph changes. Details and limitations are in [the benchmark record](docs/BENCHMARKS.md).

Parakeet Redux was also recoded exactly to `Mask32_S128`. Five audio source/native pairs produced matching transcripts, but the native path was slower in this test (887 ms versus 703 ms median processing time). The test used temporary reshape support not yet present in the release Runtime, so this is not an out-of-box compatibility claim. See [the benchmark record](docs/BENCHMARKS.md).
## Attribution and license

Derived from [GGML](https://github.com/ggml-org/ggml) and code from the [llama.cpp](https://github.com/ggml-org/llama.cpp) family, including [PrismML's fork](https://github.com/PrismML-Eng/llama.cpp). Upstream copyright and license notices are retained. The project is distributed under the MIT license for MIT-licensed components; other third-party components retain their applicable licenses. See [LICENSE](LICENSE) and [upstream provenance](docs/UPSTREAM.md).
