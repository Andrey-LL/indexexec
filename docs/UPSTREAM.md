# Upstream provenance

IndexExec is a GGML-derived project. The source tree includes code from the GGML and llama.cpp families, including the PrismML llama.cpp fork.

## Source history

The imported source history does not identify a verified upstream base commit. The project does not claim an exact fork point. Copyright headers, `AUTHORS` data where present, and component license files remain in the tree. The original root GGML MIT license from the audited source snapshot is preserved at `licenses/LICENSE-GGML-MIT.txt`; project-specific IndexExec contributions are covered by the root Apache-2.0 license. See `NOTICE` and `THIRD_PARTY_NOTICES.md`.

## Paired release source

The paired release is maintained on the `private-seed/1.0` branch in both repositories. The current cleanup commits are based on the audited heads IndexExec `637701df2f7df9b03d117dbfde9267a9d3c98bdf` and Runtime `7d862a0f8c147bdf23415bbd553bc89125a8b5d4`; use the branch heads for the resulting source pair.

The Runtime contains the matching embedded GGML source. These hashes identify the current paired source snapshot; they do not imply compatibility with arbitrary GGML or llama.cpp revisions.

## Measurements

The model throughput table was produced with IndexExec `4fe72739747cd2d8d502d710cb234c5cd44446b5` and Runtime `96ee6a1c4ab78da6f902ae7cc9af6d573c1b1e1f`. Subsequent changes to the paired release snapshot are limited to documentation, licensing, installation metadata, and source-tree cleanup; the measurements are not a fresh build of the current commits. See `docs/BENCHMARKS.md` and the per-run records.
