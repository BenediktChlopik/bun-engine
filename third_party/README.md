# Third-Party Dependencies

> **Priority: [3 bit first](../docs/decisions/0008-three-bit-first.md).** Bantam (below) is the part that serves 3-bit files with the boards; Xbyak and stb belong to the ternary host engine.

Vendored, license-verified header-only dependencies for bun-engine's standalone C++20 host engine (`host/`), and the engines as git submodules
(`llama.cpp`, `strata`, `rustingstrata`, `bantam`): their versions are the recorded commits, our changes are in [`patches/`](../patches).

| Library | Version / Commit | License | Path | Purpose |
|---|---|---|---|---|
| **Xbyak** (`herumi/xbyak`) | `v7.46` (`707a5374562cf6c68843846a996de35f8f5ebc6c`) | BSD-3-Clause | `third_party/xbyak/` | Runtime x86-64 AVX2/FMA/F16C/BMI2 JIT microkernel emitter for specialized Qwen4-35B-A3B kernels (`PTQ1_0`, `Q4_K`, `Q6_K`, `BF16`, GQA-8 FA) |
| **stb_image** (`nothings/stb`) | `v2.34` (the copy in `llama.cpp/vendor/stb` @ `104431274`, LF line endings) | MIT or public domain (dual, see the end of the file) | `third_party/stb/stb_image.h` | Decodes the pictures of image requests (PNG, JPEG, BMP, GIF, ...) in `host/src/vision/image_io.cpp`. It is the decoder the oracle's `mtmd` library uses, at the same version, so both start from identical pixels. Compiled only into `bun_engine_vision`. |
| **Bantam** ([fork](https://github.com/BenediktChlopik/bantam)) | git submodule | MIT | `third_party/bantam/` | llama.cpp on the GPU for everything but the routed experts; used unmodified ([`docs/bun-engine.md`](../docs/bun-engine.md)). Not vendored: `git submodule update --init` |
| **RustingStrata** ([upstream](https://github.com/RustingStudio/RustingStrata)) | git submodule, held at `v1.9.1` | RustingStrata License 1.0 | `third_party/rustingstrata/` | Third engine for Qwen4 (`bin/bun-engine rusting`). Uses RustingStrata by Vasyl Trefilov. |

Notes:
- `E:\Projects\llama.cpp` (`flufy3d/llama.cpp`, `master @ 104431274`) is an external local checkout used strictly as the numerical oracle and baseline benchmark, not vendored here.
