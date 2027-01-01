# Third-party code

Nothing here is copied into this repository. Every engine is a git submodule: the recorded commit is its version, our changes are the patches in
[`patches/`](../patches), and a build fetches and patches it by itself (`scripts/engines.py`).

| Engine | License | Path | What for |
|---|---|---|---|
| **llama.cpp** ([upstream](https://github.com/ggml-org/llama.cpp)) | MIT | `third_party/llama.cpp/` | Muse and Qwen4 on GPUs and boards (`bin/bun-engine build`). With the changes of Bantam, tandem.cpp and others: their licences are in `patches/llama.cpp/` |
| **Strata** ([upstream](https://github.com/Niko1221/Strata)) | MIT | `third_party/strata/` | Qwen4 on GPUs (`bin/bun-engine strata`) |
| **RustingStrata** ([upstream](https://github.com/RustingStudio/RustingStrata)) | RustingStrata License 1.0 | `third_party/rustingstrata/` | Held at `v1.9.3`. The standard engine for Qwen4 and Muse (`bin/bun-engine rusting`). Uses RustingStrata by Vasyl Trefilov. |
| **TritFabric** ([upstream](https://github.com/flufy3d/TritFabric)) | MIT | `third_party/tritfabric/` | bun-engine's own engine, what drives the FPGA boards, and their hardware design (`bin/bun-engine build-host`) |
| **free-llm-proxy-router** ([upstream](https://github.com/kaiser-data/free-llm-proxy-router), (c) kaiser-data) | MIT | `third_party/freellm-proxy/` | no engine: the proxy to free models on the internet ([FreeLLM](../docs/freellm.md), `bin/bun-engine freellm build`). Held at `v0.1.24`; built with Go and its modules as pinned in `go.sum` |
| **Bantam** ([fork](https://github.com/BenediktChlopik/bantam)) | MIT | `third_party/bantam/` | only its launcher `run.sh` and the model download. The downloaded models lie in this folder |

TritFabric brings two libraries along: **Xbyak** v7.46 (BSD-3-Clause; writes the AVX2 code at run time) and **stb_image** v2.34 (MIT or public domain;

Pictures: `docs/media/trailer-thumbnail.png` comes unchanged from TritFabric (MIT, its `docs/media/`). The banner (`docs/media/repo-banner.svg` and `.png`) and the screenshot `docs/media/web-ui.png` (our own page with example data) were made for bun-engine and are under its [licence](../LICENSE).
reads the pictures of image requests).
