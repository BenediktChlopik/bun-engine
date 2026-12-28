# Uses for Arria 10 boards (FPGA 1768 / Catapult v3) in local LLM serving, as of 2026-12-24

> **Note (2026-12-25):** the priority is now [3-bit models](../../docs/decisions/0008-three-bit-first.md). This is an earlier record; its findings and numbers are unchanged and apply to the setup it names.

Arithmetic base used throughout (all speeds derived from it are ESTIMATES, not measurements):
ceiling tok/s = DDR bytes per second / weight bytes read per token. One board = 36.47 GB/s measured, 4.5 GB usable. "Realistic" = assumed 50-70 % of ceiling.

## Published FPGA LLM inference results

### Takeaway
The fast published numbers are on HBM or on-chip SRAM parts (U280, V80), not DDR4 cards. I found no published measurement for LLM drafting, BitNet or MoE offload on a plain Arria 10 DDR4 card other than the TritFabric project.

### Cited Findings
- TritFabric on one FPGA 1768 + i7-5820K, no GPU, measured: 20.87 tok/s (64k decode), 30.35 with lossless n-gram speculation (B=4); host only 15.30. MIT code. — [TritFabric](https://github.com/flufy3d/TritFabric)
- Same board: DDR4 36.47 GB/s, about 25 W (estimate by the author), Quartus Prime Pro 25.1, build about 3.3 h. — [TritFabric](https://github.com/flufy3d/TritFabric)
- TerEffic (ternary, AMD U280 with 460 GB/s HBM, 42 MB SRAM, 150 MHz): 370M model fully on-chip on 2 cards 16,300 tok/s (batch 1); 1.3B HBM-assisted on 1 card 1,489 tok/s; 2.7B 727 tok/s; 7B about 290 tok/s is a projection. The design uses 3,041 DSPs and 760-781K LUTs. — [TerEffic](https://arxiv.org/html/2502.16473v2)
- TeLLMe (AMD KV260, 17.1 GB/s theoretical DDR, 4.8 W): BitNet 0.73B, 25 tok/s decode, 143 tok/s prefill. — [TeLLMe v2](https://arxiv.org/pdf/2510.15926)
- HeteroReason (FPGA drafter + RTX 3090 target, U280/V80, draft Qwen2.5 0.5B): latency only 1.01-1.12x better on U280 and 1.26-1.42x on V80 versus the weak GPU baseline; comparable to the strong baseline on V80; some results are simulation plus on-board mix. — [HeteroReason](https://arxiv.org/html/2609.28717)
- HyCoInfer (2x V100 + U280, FPGA as extra decode worker for many requests): up to 4.11x request goodput versus cloud-only vLLM at 500 Mbps. This is a cloud-edge serving scenario, not single-user speed. — [HyCoInfer](https://arxiv.org/html/2611.22086)

### Inferences
- TeLLMe reaches about 21 % of its bandwidth ceiling (17.1 / (0.73e9 x ~0.2 B) ≈ 117 tok/s ceiling vs 25 measured). Low-end DDR FPGA designs can be far below the ceiling.
- TerEffic numbers do not transfer: the 1768 has about 1/13 of U280's bandwidth, 8.4 MiB SRAM (vs 42 MB) and 1,518 DSPs.
- MoE expert offload is already the best-proven use of this card (the existing project). Published HeteroReason gains show that an FPGA drafter gives small gains even on far stronger boards.

### Gaps
- No published BitNet/ternary decode result on Arria 10 with DDR4 found.
- The DFVG FPGA-drafter paper (cited by HeteroReason) was not located or read.

## Small models standalone on 1-4 boards (and as helpers)

### Takeaway
A small ternary LLM is feasible and could be a separate "second assistant" at tens of tok/s per board (estimate), but it needs a new RTL path (attention/KV) and does not speed up the 35B model. A plain small LLM drafter on the FPGA is too slow to help a 30-45 tok/s GPU target.

### Cited Findings
- On-chip memory 8.4 MiB, 1,518 DSPs, 427K ALMs; DDR4 36.47 GB/s; PCIe Gen3 x8 7.1 GB/s. — [TritFabric](https://github.com/flufy3d/TritFabric)
- DFlash2 drafter for Qwen4-35B-A3B has about 395M parameters (81 BF16 tensors); reported mean acceptance length 4.35 (temp 1.0) / 4.66 (greedy) on a GB300 with an NVFP4 target; no throughput number. (Secondary source, blog.) — [MindStudio](https://www.mindstudio.ai/blog/qwen4-35b-dflash2-speculative-decoding/)
- In this user's fork, DFlash2 currently sits on the main GPU and takes VRAM from the expert cache; never run with the real file. — local file docs/bun-engine.md
- MTP draft head: the fork already puts the draft layer's experts (blk.40) on the boards; 74-93 % of guesses right as measured by Bantam; untested on hardware. — local files docs/bun-engine.md and README.md

### Inferences (all ESTIMATES)
- BitNet-2B-class (2.4B weights, 2 bit packed ≈ 0.6 GB): ceiling 36.47/0.6 ≈ 60 tok/s on one board; realistic 30-40. Effort: high (new attention + KV + tokenizer host path, weeks to months).
- 0.7B ternary (≈0.18 GB): ceiling ≈ 200 tok/s; realistic 50-130 (TeLLMe-like efficiency would give ≈ 45). Does not fit on-chip (8.4 MiB), so no TerEffic-style SRAM speed.
- 4B ternary (≈1 GB): ceiling ≈ 36 tok/s. 8B ternary (≈2 GB): ≈ 18 tok/s on one board, fits in 4.5 GB.
- LLM drafter: 0.8B at Q4 (≈0.5 GB) → ceiling ≈ 70 tok/s, realistic ≈ 40. Draft and verify run one after the other, so a drafter not much faster than the target (30-45 tok/s) makes things slower. Not recommended.
- Block drafter DFlash2 (395M): one pass yields a whole block, so bandwidth is not the limit (≈0.4 GB at 8 bit → ≈ 90 passes/s ceiling; 4 bit ≈ 180). Compute: 395M MAC per position, 8-16 positions ≈ 3-6 GMAC; at an assumed 0.5-1 TMAC/s this is 3-13 ms per pass. Benefit is mainly freeing GPU VRAM (~0.4-0.8 GB, depending on quantization) and GPU time; needs transfer of target hidden states over PCIe and a new diffusion/attention kernel. Gain in tok/s unknown, probably small; effort high.
- Embeddings / reranker (encoder is compute-bound; MACs ≈ params x tokens): MiniLM-class 22M, 128 tokens ≈ 2.8 GMAC → ≈ 90-350 texts/s. bge-m3 / bge-reranker-v2-m3 class (≈570M), 512 tokens ≈ 290 GMAC → only ≈ 2-3 passages/s; reranking 20 passages ≈ 7-12 s. Large embedders/rerankers are poor on this card; a GPU or even CPU is the simpler place.
- Whisper-small-class STT: roughly 150-200 GMAC per 30 s audio window in the encoder (my rough count) → ≈ 0.2-0.4 s per window, far faster than real time on paper. Needs conv front end + encoder/decoder attention kernels; effort high. Useful only if speech is wanted and the GPUs should stay free.
- TTS: small TTS models usually run in real time on a CPU, so the FPGA adds little (background knowledge, not sourced here).
- On 1-4 boards, different jobs can be split per board (e.g. board 1-3 experts, board 4 a helper), but every new model type is separate RTL/host work.

### Gaps
- No measured Arria 10 numbers found for Whisper, TTS, modern embedders or rerankers. The one Arria 10 ML figure found was a SegNet CNN (432.8 GOP/s using 100 % DSPs) — [EDSSA](https://pmc.ncbi.nlm.nih.gov/articles/PMC7411893/) — which suggests my 0.5-1 TMAC/s assumption may be optimistic.
- DFlash2 internal layer count/width and exact compute cost not verified.

## Board-to-board links (QSFP) and pipelining

### Takeaway
The QSFP+ port works on this card at 40 GbE (shown by one open project), so chaining boards is possible. Layer pipelining does not raise single-stream tok/s; it mainly helps capacity and batched requests, and PCIe through the host is already enough for the small activations.

### Cited Findings
- One QSFP+ port per card, connected to the FPGA through a DS250DF810 retimer, which defaults to 25 Gb/s per lane and must be reprogrammed (10.3125 or 12.5 Gb/s) for 40/50 Gb links. — [catapult-v3-smartnic-re](https://github.com/tow3rs/catapult-v3-smartnic-re)
- pixelflut-fpga: 40GBASE-R link between two such cards over passive QSFP+ cables, verified on hardware, 56.8 million packets/s, no CRC errors in 318 million packets; retimer must be set again after each power cycle. — [pixelflut-fpga](https://github.com/chdxD1/pixelflut-fpga)
- TerEffic 2-card pipeline: for a single request only one card is active; with batching the pipeline roughly doubles throughput (to 32,600 tok/s); link latency under 0.1 %. — [TerEffic](https://arxiv.org/html/2502.16473v2)
- TritFabric's shell does not use QSFP. — local file docs/faq.md
- The fork's multi-card mode splits each matrix's rows across boards (parallel, not pipeline) over PCIe; not tested on real boards. Its model estimate (no GPU, R630): 1/2/3 boards ≈ 22 / 26-30 / 33-38 tok/s. — local file docs/multicard.md

### Inferences
- 40 GbE = 5 GB/s raw; a 2048-wide activation is 8 KB, so the link would be ample. It saves host round trips (author measured 1.42 ms PCIe overhead per step on one card) rather than adding bandwidth.
- For one user, splitting rows/experts in parallel (existing design) raises tok/s; pipelining layers does not. With 2 boards in a DAC-cable pair or 4 in a chain (4 boards have only one QSFP cage each: a daisy chain would need breakout/lane splitting or a switch) the RTL effort (MAC, retimer setup, flow control) is weeks to months for little gain.
- 4 boards = 18 GB DDR4: could hold a larger ternary model standalone, but single-stream speed stays ≈ 36 GB/s / bytes-per-token in a pipeline.

### Gaps
- No LLM project using the QSFP port of this card found. Whether 4x10G breakout works on this card is untested in anything I found.

## Existing open projects for this board

### Takeaway
There is one LLM engine for this card (TritFabric); the rest are bring-up, pinout, networking and graphics projects that are useful as building blocks.

### Cited Findings
- TritFabric: ternary Qwen4-35B-A3B MoE engine, C++ host + Arria 10 RTL, MIT. — [TritFabric](https://github.com/flufy3d/TritFabric)
- MS-FPGA1768-Hardware-Lab: hello world, PCIe Gen3, DDR4, partial reconfiguration over PCIe (about 8 s per persona), telemetry; MIT; fan mandatory (130 °C without). — [Hardware Lab](https://github.com/flufy3d/MS-FPGA1768-Hardware-Lab)
- catapult-v3-smartnic-re: pinouts, BOM, Quartus reference projects. — [tow3rs](https://github.com/tow3rs/catapult-v3-smartnic-re)
- thinkoco/microsoft_fpga: USB-Blaster plugin, PCIe/DDR4 demo, OpenCL BSP 18.1 (listed by the Hardware Lab). — [Hardware Lab sources](https://github.com/flufy3d/MS-FPGA1768-Hardware-Lab)
- pixelflut-fpga: 40 GbE + DDR4 + PCIe design. — [pixelflut-fpga](https://github.com/chdxD1/pixelflut-fpga)
- SRU: fixed-function graphics processor on the same shell. — [SRU](https://github.com/flufy3d/SRU)

### Inferences
- Partial reconfiguration over PCIe (~8 s) could let one board switch role (experts vs. speech/embedding persona), but TritFabric's shell is described as a flat shell, so this would need integration work.
- Ranking of uses by gain per effort: (1) keep boards on MoE experts / cache misses and test on real hardware (code exists; low-medium effort); (2) use lossless n-gram speculation with batched verify on the boards (measured +45 % on the no-GPU setup, 20.87→30.35; medium effort to bring into the fork; gain with GPUs unknown); (3) MTP draft-layer experts on boards (already coded); (4) standalone small ternary LLM as second assistant (high effort, adds a second model, not speed); (5) STT/embeddings (high effort, niche); (6) QSFP pipelining (high effort, little single-user gain).
- "Drastically higher tps" for the 35B model is not supported by anything found: decode is bandwidth-bound and one board adds 36 GB/s, far less than a modern GPU.

### Gaps
- The FPGA AI Suite (Altera) has PCIe design examples ([handbook](https://www.intel.com/content/www/us/en/docs/programmable/863373/2025-3/the-design-examples.html)); whether it can be ported to this board and supports transformer/speech models on Arria 10 was not checked.
