# Native ternary formats

The following describes the existing IndexExec private type assignments, not standard GGUF type allocations.

| Format | Type ID | Quartet codes | Physical storage |
| --- | ---: | --- | --- |
| Struct32 | 153 | 32 states (one zero, 3 signs) | 1 byte per quartet |
| Mask32 | 154 | 81 valid ternary states | 1 byte per quartet |

Both layouts use output tiles of 32 channels and K blocks of 256 inputs. Each tile/block has 2048 code bytes and 64 bytes of FP16 weight scales, with all code blocks stored before the scale plane. A full tile/block contains 8192 logical weights; physical storage is 2.0625 bits per weight including scales, excluding GGUF metadata/alignment. Partial output tiles add padding. Struct32's logical 5-bit code does **not** imply a 1.25-bit physical format in this implementation.

For Mask32, the low nibble selects positive weights and the high nibble selects negative weights. Legal ternary codes have disjoint masks. Each quartet corresponds to four consecutive K indices.

For Struct32, the lower four bits encode the zero position and relative signs, and bit 4 negates the canonical state. The first nonzero coefficient in a canonical state is positive. For quartet q within a 256-input block, lane j uses input index `64*(q/16)+(q%16)+16*j` (integer division). See the native decoder and converter tests for the exact contract.

For an unviewed tensor with K divisible by 256, N output channels, E experts and a singleton fourth axis:

```
blocks = K / 256
tiles = ceil(N / 32)
bytes = E * tiles * blocks * 2112
code_offset = ((expert * tiles + tile) * blocks + block) * 2048
scale_offset = E * tiles * blocks * 2048 + ((expert * tiles + tile) * blocks + block) * 64
```

The integer dot product is scaled per K block using an FP32 activation scale and FP16 weight scale. Q8 mode does not introduce extra activation requantization beyond Q8_K. L1-Q8 and lower-bit activation options are separate numerical contracts.

The converter runs offline. It must not be used to reinterpret a model's existing bytes without an explicit source-format contract. Custom IDs may conflict with other forks; use a compatible build and preserve the original model. Unsupported shapes, row-lookup tensors, arbitrary tensor views or sharding must not silently enter the native kernel.
