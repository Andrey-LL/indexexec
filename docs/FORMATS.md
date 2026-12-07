# Native ternary formats

The following describes the existing IndexExec private type assignments, not standard GGUF type allocations.

| Format | Type ID | Quartet codes | Scale granularity | Physical storage |
| --- | ---: | --- | --- | --- |
| Struct32 | 153 | 32 states (one zero, 3 signs) | FP16 per 256 K values | 1 byte per quartet |
| Mask32 | 154 | 81 valid ternary states | FP16 per 256 K values | 1 byte per quartet |
| Mask32_S64 | 155 | same Mask32 codes | FP16 per 64 K values | same code plane, exact source scales |
| Mask32_S128 | 156 | same Mask32 codes | FP16 per 128 K values | same code plane, exact source scales |
| Mask32_F32T | 157 | same Mask32 codes | one FP32 per tensor | code plane plus 4-byte scale footer |
| Mask32_S32 | 158 | same Mask32 codes | FP16 per 32 K values | same code plane, exact source scales |
| Mask32_S16 | 159 | same Mask32 codes | FP16 per 16 K values | same code plane, exact source scales |
| Mask32_S128_Q8_0 | 160 | same Mask32 codes as S128 | FP16 per 128 K values | S128 payload; Q8_0 activation contract |
| Mask32_TOKEN_Q8 | 161 | same Mask32 codes | FP16 per 256 K values | Mask32 payload; token-wide symmetric Q8 contract |
| Mask32_Q8_0 | 162 | same Mask32 codes | FP16 per 256 K values | Mask32 payload; Q8_0 activation contract |
| Mask32_TQ12_Q8_K | 163 | same Mask32 codes | FP16 per 256 K values | Mask32 payload; stock TQ1/TQ2 Q8_K arithmetic contract |

Types 160–163 are execution-contract selectors, not new packed weight encodings: each stores the same code and scale bytes as its base Mask32 layout. The type ID preserves the source activation quantization and, for TQ1/TQ2, the stock floating lane-reduction schedule. Do not relabel an alias as its base type when writing GGUF; that would select a different computation. Q8 mode is the stock-parity contract. Optional L1-Q8 and lower-bit activation modes intentionally select different activation values and are outside exact source parity.

All layouts use output tiles of 32 channels. The Mask32 code plane is unchanged across scale variants: each weight is still represented by disjoint positive/negative masks. For a finite FP16 group size G, all code blocks for a tensor are stored first, followed by the FP16 scale plane. Each output tile stores K*8 code bytes and (K/G)*64 scale bytes. K must be divisible by G. Partial output tiles add padding. For G=256 this is 2.0625 bits per weight, excluding GGUF metadata/alignment; smaller scale groups use more scale bytes. Mask32_F32T stores the code plane followed by one exact 4-byte FP32 tensor scale.

Scale variants change only where the original scale is applied; they do not requantize the ternary codes or combine neighboring scales. The converter selects a variant from the source format's declared scale granularity. S32 and S16 provide exact destination layouts for source decoders that establish those group sizes; the current converter does not claim an input codec with 32- or 16-value scales until one is implemented.

Struct32 uses K blocks of 256 inputs. Each tile/block has 2048 code bytes and 64 bytes of FP16 weight scales, with all code blocks stored before the scale plane. A full tile/block contains 8192 logical weights; physical storage is 2.0625 bits per weight including scales, excluding GGUF metadata/alignment. Struct32's logical 5-bit code does **not** imply a 1.25-bit physical format in this implementation.

For Mask32, the low nibble selects positive weights and the high nibble selects negative weights. Legal ternary codes have disjoint masks. Each quartet corresponds to four consecutive K indices.

For Struct32, the lower four bits encode the zero position and relative signs, and bit 4 negates the canonical state. The first nonzero coefficient in a canonical state is positive. For quartet q within a 256-input block, lane j uses input index `64*(q/16)+(q%16)+16*j` (integer division). See the native decoder and converter tests for the exact contract.

For an unviewed Mask32 tensor with scale group G, K divisible by G, N output channels and E experts:

```
tiles = ceil(N / 32)
bytes = E * tiles * (K * 8 + (K / G) * 64)
code_offset = (expert * tiles + tile) * K * 8
scale_offset = E * tiles * K * 8 + (expert * tiles + tile) * (K / G) * 64
```

For Mask32_F32T, `bytes = E * tiles * K * 8 + 4`; the exact FP32 scale is the final four bytes.

The integer dot product is scaled per K block using an FP32 activation scale and FP16 weight scale. Q8 mode does not introduce extra activation requantization beyond Q8_K. L1-Q8 and lower-bit activation options are separate numerical contracts.

The converter runs offline. It must not be used to reinterpret a model's existing bytes without an explicit source-format contract. Custom IDs may conflict with other forks; use a compatible build and preserve the original model. Unsupported shapes, row-lookup tensors, arbitrary tensor views or sharding must not silently enter the native kernel.
