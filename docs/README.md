# Documentation index

**Start with the [README](../README.md):** RustingStrata is the standard engine, its patches are in [RUSTING_PATCHES.md](../RUSTING_PATCHES.md). **Main models:** [decision 0008](decisions/0008-three-bit-first.md), [Bantam and 3-bit experts](bantam.md) and [Muse](muse.md). The architecture documents below are about the ternary path.

| Document | Purpose |
|---|---|
| [`install.md`](install.md) | Installation step by step, also for AI agents; NixOS, Docker, troubleshooting. |
| [`overview.md`](overview.md) | How it works, what this fork adds to TritFabric, and the diagrams: who talks to whom, one request, where the code is, builds, several PCs, releases. |
| [`commands.md`](commands.md), [`fieldtest.md`](fieldtest.md) | The command line and the web page, also as a systemd service; measuring and testing on your own PC. |
| [`rustingstrata.md`](rustingstrata.md), [`llama-cpp.md`](llama-cpp.md), [`strata.md`](strata.md), [`fpga.md`](fpga.md) | The four engines: set up, tune, options. |
| [`long-chats.md`](long-chats.md) | Kept thinking, chats on the SSD or longer than the window, going in circles, a program that hangs up. |
| [`quiet-hours.md`](quiet-hours.md) | An address that is always there, tasks for later, tuning at night, when nothing was to do. |
| [`pools.md`](pools.md), [`two-pcs.md`](two-pcs.md) | Several models behind one address; several PCs, one model on two PCs, a gaming PC that helps. |
| [`swarm.md`](swarm.md) | Several small models of the pool instead of one: router, workers, judge. Off by default, not measured. |
| [`extras.md`](extras.md) | Embeddings, mathematics that is checked, speech. |
| [`vectors.md`](vectors.md) | Vektoranschlüsse: embedding databases on the web page and over HTTP, the JEPA connector. |
| [`freellm.md`](freellm.md) | Free models of providers on the internet behind one address; off until switched on, what is asked leaves the PC. |
| [`harness.md`](harness.md) | A second web interface, CPM-o Desktop of OpenBMB: an agent that talks and does tasks with our model. |
| [`speed.md`](speed.md), [`results.md`](results.md) | Figures, estimates and bottlenecks; every measured result. Testers' hardware and logs: issue #142. |
| [`jepa.md`](jepa.md) | What JEPA can bring here, what is built, papers. |
| [`rusting-research.md`](rusting-research.md) | What was researched for small cards. Forks: [#115](https://github.com/BenediktChlopik/bun-engine/issues/115). Papers and which of them are built: [#114](https://github.com/BenediktChlopik/bun-engine/issues/114). |
| [open work, as issues](https://github.com/BenediktChlopik/bun-engine/issues/93), [`security.md`](security.md), [`../CHANGELOG.md`](../CHANGELOG.md) | Open work, the security review, what changed. |
| [`ternary.md`](ternary.md) | Ternary GGUF models from Hugging Face: what runs, what is blocked, what was tested. |
| [`lookup.md`](lookup.md) | `--lookup` with RustingStrata, and Strata's from project files and earlier requests (after AgSpec): use, what is kept in memory, measured gain. |
| [`lora.md`](lora.md) | A coding LoRA for Qwen4: data, training, llama.cpp and Strata, comparison. |
| [`decisions/0008-three-bit-first.md`](decisions/0008-three-bit-first.md) | **Current priority:** 3-bit Qwen4 and Muse. |
| [`architecture.md`](architecture.md) | Specialized Qwen4-35B-A3B dataflow, 4.5 GiB DDR4 map, C++20 host & FPGA matrix core. |
| [`decisions/0006-qwen4-specialized-engine.md`](decisions/0006-qwen4-specialized-engine.md) | Architecture decision: Qwen4-35B-A3B + C++20/Clang/AVX2/Xbyak host + single FPGA matrix core. |
| [`decisions/0007-prefill-ddr4-residency.md`](decisions/0007-prefill-ddr4-residency.md) | Phase-level DDR4 residency: paired decode / long-prefill maps. |
| [`benchmarking.md`](benchmarking.md) | How to measure: texts, warm-up, repetitions, window lengths, one command per run; time per layer (CSV). |
| [`muse.md`](muse.md) | Muse Glimmer 1.5 30B (dense) on GPUs + boards; how the UD-IQ3 experts got around the 32-byte rule. |
| [`faq.md`](faq.md) | Questions people asked: model quality, multi-card, CPU choice, the card's names, Quartus license, JTAG, cooling, flash boot, server speed and cache. |
| [`server.md`](server.md) | `bun-engine-server`: start / stop, OpenAI-compatible API, reasoning efforts, the three-layer prefix cache, opencode setup, performance and tuning. |
| [`../fpga/spec/ddr4_map_and_abi.md`](https://github.com/flufy3d/TritFabric/blob/226e6eb/fpga/spec/ddr4_map_and_abi.md) | Frozen 4.50 GiB DDR4 memory map, BAR0 registers, and ABI 1.0 descriptor specification. |
| Issue [#140](https://github.com/BenediktChlopik/bun-engine/issues/140) (German title) | Measured milestone reports (`m2b`–`m7`), archived; final summary `m6-128k-and-hardening.md`. |

## Reading order

1. [`../README.md`](../README.md) for the one-page summary and build/reproduce commands.
2. [`architecture.md`](architecture.md) for how the C++20 host engine and FPGA 1768 matrix core fit together.
3. [`decisions/0006-qwen4-specialized-engine.md`](decisions/0006-qwen4-specialized-engine.md) and [`decisions/0007-prefill-ddr4-residency.md`](decisions/0007-prefill-ddr4-residency.md) for the design rationale.
4. [`../reports/m6-128k-and-hardening.md`](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/m6-128k-and-hardening.md) for the full end-to-end results on silicon.
- [gpu-launches.md](gpu-launches.md): CUDA kernel launches per token, existing fusions, ranked candidates (counted without a GPU)
- [bitstream-decision.md](bitstream-decision.md): is a new FPGA bitstream worth it
