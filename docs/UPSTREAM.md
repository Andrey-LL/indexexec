# Upstream provenance — release preparation record

Known source families:
- https://github.com/ggml-org/ggml
- https://github.com/ggml-org/llama.cpp
- https://github.com/PrismML-Eng/llama.cpp

The audited private snapshot is `67f476966c527f4e68baab3639d038c6a78d2b0d` (GGML package version 0.21.0). It has a single root commit. Exact upstream base commit(s) have not been independently established. Before publishing, recover them from the original development checkout and record the URL, branch, full commit SHA, imported paths and retained copyright notices. If unavailable, describe the code as a derivative snapshot with unverified exact base, rather than inventing a fork point. Preserve upstream and third-party notices. This record is not a claim that all inherited code is original IndexExec work.

## License scope

The project-specific contributions and documentation are licensed under Apache-2.0. The root GGML MIT license from the audited source snapshot is preserved verbatim at `licenses/LICENSE-GGML-MIT.txt`. This does not relicense inherited or third-party code. Keep all source-file notices, `AUTHORS` where present, and component license files.
