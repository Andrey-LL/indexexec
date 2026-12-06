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

## Attribution and license

Derived from [GGML](https://github.com/ggml-org/ggml) and code from the [llama.cpp](https://github.com/ggml-org/llama.cpp) family, including [PrismML's fork](https://github.com/PrismML-Eng/llama.cpp). Upstream copyright and license notices are retained. The project is distributed under the MIT license for MIT-licensed components; other third-party components retain their applicable licenses. See [LICENSE](LICENSE) and [upstream provenance](docs/UPSTREAM.md).
