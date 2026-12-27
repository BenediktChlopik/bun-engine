# Third-Party Dependencies

> **Priority: [3 bit first](../docs/decisions/0008-three-bit-first.md).** Bantam (below) is the part that serves 3-bit files with the boards; Xbyak and stb belong to the ternary host engine.

Vendored, license-verified dependencies: header-only ones for bun-engine's standalone C++20 host engine (`host/`), and one whole engine.

| Library | Version / Commit | License | Path | Purpose |
|---|---|---|---|---|
| **Xbyak** (`herumi/xbyak`) | `v7.46` (`707a5374562cf6c68843846a996de35f8f5ebc6c`) | BSD-3-Clause | `third_party/xbyak/` | Runtime x86-64 AVX2/FMA/F16C/BMI2 JIT microkernel emitter for specialized Qwen4-35B-A3B kernels (`PTQ1_0`, `Q4_K`, `Q6_K`, `BF16`, GQA-8 FA) |
| **stb_image** (`nothings/stb`) | `v2.34` (the copy in `llama.cpp/vendor/stb` @ `104431274`, LF line endings) | MIT or public domain (dual, see the end of the file) | `third_party/stb/stb_image.h` | Decodes the pictures of image requests (PNG, JPEG, BMP, GIF, ...) in `host/src/vision/image_io.cpp`. It is the decoder the oracle's `mtmd` library uses, at the same version, so both start from identical pixels. Compiled only into `bun_engine_vision`. |
| **RustingStrata** ([Vasyl Trefilov](https://github.com/RustingStudio/RustingStrata)) | `1.9.0` (`b876e3354661acabd0f569c964ebaa4296e9e791`) | [RustingStrata License 1.0](rustingstrata/LICENSE.md): no resale as an engine, keep the notice and credit, say what was changed | `third_party/rustingstrata/` | Second Qwen4 engine for the GTX 1660 and RTX 2060 (`scripts/bantam.sh rusting`). The source as published, to be patched here; left out: `tools/deepseek_ref/server.log`. **Changes by us (2026-12-27):** all off unless asked. `src/draftbridge.rs` (new): DraftBridge (arXiv 2612.23924) as one verified chain, with `STRATA_DRAFTBRIDGE=1`. `src/specfit.rs` (new): SpecFit (arXiv 2610.15417); with `STRATA_SPECFIT=1` its chain form sets the draft length (the paper's tree choice is there, unused). `src/gpu_model.rs`: the two in `spec_step` and `hybrid_spec_step`; with context drafts `STRATA_SNAP_DRAFTS` (8 with DraftBridge) keeps more rollback states than `--mtp`; a step that drafted nothing does not count as a miss. `src/ngram.rs`: round times for DraftBridge's gate. `src/lib.rs`: the two modules. List further changes here. |
| **Bantam** ([fork](https://github.com/BenediktChlopik/bantam)) | git submodule | MIT | `third_party/bantam/` | llama.cpp on the GPU for everything but the routed experts; used unmodified ([`docs/bantam.md`](../docs/bantam.md)). Not vendored: `git submodule update --init` |

Notes:
- `E:\Projects\llama.cpp` (`flufy3d/llama.cpp`, `master @ 104431274`) is an external local checkout used strictly as the numerical oracle and baseline benchmark, not vendored here.
