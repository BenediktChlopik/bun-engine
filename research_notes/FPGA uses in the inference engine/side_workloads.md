# Side workloads for the FPGA 1768 boards next to a GPU-served main model (as of 2026-12-25)

> **Note (2026-12-25):** the priority is now [3-bit models](../../docs/decisions/0008-three-bit-first.md). This is an earlier record; its findings and numbers are unchanged and apply to the setup it names.

Legend: "measured" = measured by the source on its own hardware; "EST" = my arithmetic, not a measurement. Nothing here was run on this setup.

## What can today's bitstream compute, and how fast?

### Takeaway
The core is a matrix times activation engine: about 0.16 TMAC/s for Q4_K, about 0.8 TMAC/s for ternary and only about 0.012 TMAC/s for BF16 per board (derived from on-board measurements). Attention, softmax, convolution and KV cache stay on the host, so for dense Q4_K side models one board computes about as fast as a desktop CPU, not like a GPU.

### Cited Findings
- The FPGA implements a single streaming matrix core; no attention, state or KV logic. 1,518 DSPs, 8.4 MiB SRAM, 4.50 GiB DDR4 at 36.4 GB/s. — [fpga/README.md](https://github.com/flufy3d/TritFabric/blob/226e6eb/fpga/README.md)
- Formats: PTQ1_0 (ternary), Q4_K, Q6_K, BF16, F32. Limits: Q4_K/Q6_K input width K <= 4096 and a multiple of 256; PTQ1 K in {512, 1024, 2048}; batch B up to 64. — [core README](https://github.com/flufy3d/TritFabric/blob/226e6eb/fpga/rtl/core/README.md)
- Measured on a real board at 175 MHz: Q4_K 4.5 MiB matrix takes 33,889 cycles at B=1, 36,139 at B=4, 143,198 at B=16. Ternary 0.439 MiB takes 7,146 cycles at B=16; BF16 reaches 1.5 GB/s at B=16. DMA 7.08 GB/s, round trip 2.7 us. — [G4 on-board report](../../reports/m4-gate-g4-onboard.md)
- Host Q4_K kernel: 10.8 GB/s per thread for one token on a 2-core cloud Xeon. — [docs/bantam.md](../../docs/bantam.md)
- The bitstream is not in this repo (release of the original project); Quartus Prime Pro is paid, a full build takes 5-6 hours. — [README](../../README.md), [bitstream-decision](../../docs/bitstream-decision.md)
- Current bitstream uses 66 % of ALMs; about 70 % is called the comfortable limit. — [bitstream-decision](../../docs/bitstream-decision.md)

### Inferences
- From the cycle counts (Q4_K about 0.5625 B per weight): Q4_K = about 41 GMAC/s at B=1 and 163 GMAC/s at B>=4; ternary about 800 GMAC/s at B=16; BF16 about 12 GMAC/s. These replace the 0.5-1 TMAC/s assumption in the earlier note [fpga_uses.md](<../Mehr Nutzen für die FPGAs/fpga_uses.md>), which was too optimistic for Q4_K.
- Ternary speed only helps models that exist as ternary weights in the PTQ1 layout. No ternary embedding, speech, vision or guard model was found, and converting one needs source weights plus retraining or quality validation. Side models would therefore run as Q4_K/Q6_K.
- Q8_0 and F16 side-model files (typical for mmproj and audio) are not core formats; they would have to be requantized to Q6_K/Q4_K (quality to be checked). F16 is not BF16.
- The host code that already offloads dense Q4_K matrices from llama.cpp (Muse path) is the natural starting point for any side model served by llama.cpp; whether it works unchanged on a second architecture is untested.
- DDR4 is largely filled by experts when a board serves the 35B model, so a side model realistically needs a board of its own or a reserved region (repacking).
- Effort scale used below (rough EST for one person who knows the code): S = days to 2 weeks (host only, matrices fit the limits); M = 3-8 weeks (new host backend, per-layer attention on CPU); L = months (new RTL: conv, attention, KV).
- One real argument for offload: CPU and RAM are shared with the main server (expert misses), so CPU side work may slow the main chat, while idle boards do not. Nobody has measured this; the repo offers `bench --with` for it.

### Gaps
- Core numbers are per matrix pass; end-to-end speed of a many-small-matrices side model (PCIe round trips, host attention) is unknown.
- The user's host CPU is unknown. The GPUs are assumed to be RTX 2060 / GTX 1660 6 GB as in the README.

## Embeddings and reranking (RAG, code search)

### Takeaway
The best technical fit of all side models (pure matrix work, batched, shapes likely fit), but no faster per board than a CPU for interactive queries. Only bulk re-indexing on 4 boards is a plausible, modest win; a small model on the CPU is the simple answer.

### Cited Findings
- Qwen3-Embedding-0.6B: 0.6B parameters, up to 1024 dimensions, 32K context, 100+ languages including programming languages; rerankers exist at 0.6B/4B/8B. — [model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
- Measured, i7-13700H CPU: about 1.1 s per item with Qwen3-Embedding-0.6B, batching hardly helps, about 1.7 GB RSS (item length not stated; software was not llama.cpp-optimised as far as described). — [lilting.ch](https://lilting.ch/en/articles/qwen3-embedding-qdrant-cpu-benchmark)
- Measured, laptop CPU, ms per query-document pair: MiniLM-L-6 int8 40.6; bge-reranker-base int8 175; bge-reranker-v2-m3 int8 ONNX 492, Q8_0 via llama-server/Ollama 900. 20 candidates: about 1 s / 3.5 s / 10 s. — [tiebreak README](https://raw.githubusercontent.com/zaidwhy/tiebreak/main/README.md)
- A published FPGA transformer overlay reaches 40 GOPS on BERT on a much larger U55C (3,612 DSPs); the K80 GPU comparison is on power efficiency only. — [ADAPTOR](https://arxiv.org/html/2411.18148v4)

### Inferences (EST)
- Qwen3-Embedding-0.6B: about 0.44B matmul weights (embedding table excluded), 512-token chunk about 225 GMAC: about 1.4 s per chunk on one board (Q4_K, B>=4), plus host attention. 4 boards about 3 chunks/s. Indexing 1M tokens of code: about 45 min on 1 board, 11 min on 4.
- Shapes (hidden 1024, 16 x 128 heads, FFN 3072, from memory of the Qwen3-0.6B config, verify) are multiples of 256, so they pass the K rule. MiniLM (384) and Jina/others with 768 are fine only if multiples of 256 (768 is, 384 is not and needs padding).
- bge-reranker-v2-m3 (about 0.3B matmul weights, 512 tokens, about 160 GMAC): about 1 s per pair per board, so 20 pairs on 4 boards about 5 s. Not better than CPU (0.5-0.9 s per pair measured above, though on shorter SciFact inputs).
- GPU: would be far faster (seconds for the whole index batch) but the 6 GB cards are full; a 0.6B model takes about 0.5-1 GB VRAM away from the expert cache.
- RAM: 0.5-2 GB on the host; fits next to 43 GiB only if headroom remains above the dual-server budget.
- Effort: M. Option without FPGA: hours (second llama-server with --embedding on CPU).

### Gaps
- No measured CPU tok/s for Qwen3-Embedding on llama.cpp with a stated CPU and chunk length; no FPGA embedding measurement on Arria 10.

## Vision encoder and image preprocessing

### Takeaway
The mmproj tower is the slowest side task on CPU (14 s for a 1280x800 screenshot), so it matters, but one board with today's core is not faster than the CPU on the matrix part; 4 boards would roughly halve the time at best. A GPU is the real fix if VRAM can be found. Preprocessing stays on the CPU.

### Cited Findings
- Qwen4-35B vision tower: 27-layer ViT + merger, 0.45B parameters, Q8_0 (614 MB) or F16 (899 MB), currently host-only. — [architecture.md](../../docs/architecture.md), [server.md](../../docs/server.md)
- Measured on the original project's dev box, CPU: 640x384: tower 2.5 s (attention 0.3 s); 1280x800: 14.4 s (attention 5.5 s), plus 10.7 s trunk prefill. Embeddings are cached per picture. Resize is Pillow bicubic on the host. — [server.md](../../docs/server.md)
- This fork's Strata launcher starts with `--vision no`. — [scripts/launchers/strata.py](../../scripts/launchers/strata.py)
- In the Muse path `--mmproj` runs the encoder on the CPU. — [muse.md](../../docs/muse.md)

### Inferences (EST)
- 1280x800 = 4,000 patches x about 0.43B weights = about 1.7 TMAC of linear layers. CPU did this in about 8.9 s (14.4 - 5.5), about 0.19 TMAC/s. One board at 0.16 TMAC/s: about 10 s, i.e. no gain. 4 boards row-split: about 2.6 s + 5.5 s attention = about 8 s versus 14.4 s.
- Tower width 1152 (from memory) is not a multiple of 256: padding to 1280, or an RTL change. Also needs requantizing to Q6_K.
- Attention between patches (quadratic) cannot run on the core.
- GPU (background knowledge, not sourced): a 6 GB GTX 16/RTX 20 card encodes such an image in about a second or two, but needs about 0.6-1 GB for the projector. Temporarily taking the second GPU is likely the better engineering option.
- Image preprocessing (decode, bicubic resize, patchify) is milliseconds of CPU work and needs filter/convolution logic the core lacks. CPU is simply better.
- Effort: M-L (tower matmuls through descriptors, requantization, bit-exactness lost).

### Gaps
- No vision tower timing for Qwen4 mmproj on the user's GPUs found; a web search gave no usable encoder benchmark.

## Speech-to-text

### Takeaway
Use the CPU. A small Whisper runs many times faster than real time there; large Whisper on the boards is possible on paper but needs new host code for a gain only under heavy transcription load.

### Cited Findings
- Measured, faster-whisper `small`, i7-12700K 8 threads, 13 min audio: int8 1m42s, int8 batch 8: 51 s; whisper.cpp fp32 2m05s. GPU RTX 3070 Ti large-v2 int8: 59 s, batched 16 s. — [faster-whisper README](https://raw.githubusercontent.com/SYSTRAN/faster-whisper/master/README.md)
- GPU turbo int8 uses about 1.5 GB VRAM (13 min audio in 19.6 s, GPU not named). — [faster-whisper issue 1030](https://github.com/SYSTRAN/faster-whisper/issues/1030)
- German fine-tunes of large-v3-turbo exist (ggml and CTranslate2). — [primeline model](https://huggingface.co/primeline/whisper-large-v3-turbo-german), [ggml conversion](https://huggingface.co/cstr/whisper-large-v3-turbo-german-ggml)
- Parakeet TDT 0.6B v3 covers 25 European languages incl. German; int8 encoder 622 MB. — [ONNX card](https://huggingface.co/CoderViking/parakeet-tdt-0.6b-v3-onnx)
- A CGRA/FPGA-prototype Whisper study offloads dot products; even its projected ASIC (13.5 s for 10 s audio with whisper-tiny) is far behind a Jetson AGX Orin (1.6 s). — [arXiv 2511.02269](https://arxiv.org/html/2511.02269v1)

### Inferences (EST)
- CPU: `small` is about 8x real time (15x batched). large-v3-turbo is several times heavier in the encoder; expect around real time to a few x on a 6-8 core CPU (not benchmarked).
- large-v3-turbo encoder about 1 TMAC per 30 s window: about 6 s per board (Q4_K/Q6_K), about 1.5 s on 4. Whisper pads short utterances to 30 s, so a 3 s voice command also costs 6 s on one board. GPU is under 1 s.
- The encoder has a convolution front end and attention; only linear layers move to the board.
- Effort: M-L. With several LAN users dictating now and then, a CPU service (or Parakeet) is enough.

### Gaps
- No sourced CPU timing for large-v3-turbo with a named CPU and none for Parakeet v3 German on CPU. German quality of the small models was not compared.

## Text-to-speech

### Takeaway
CPU is simply better. TTS models are small and convolutional; the board offers nothing.

### Cited Findings
- Measured on Ryzen 7 5700X, core-hours per hour of audio: Piper 0.35, Kokoro 1.3. — [Picovoice benchmark](https://picovoice.ai/docs/benchmark/tts/)
- German Piper voice de_DE-thorsten-medium exists. — [model](https://huggingface.co/Trelis/piper-de-de-thorsten-medium)
- German Kokoro is available as community fine-tunes ("Martin"). — [model](https://huggingface.co/prinzsimo/Kokoro-82M-German-Martin)

### Inferences
- Piper is about 3x faster than real time on one core; Kokoro on a few cores is real time or better. No GPU or FPGA needed. FPGA effort would be L (convolutions, vocoder) for no benefit.

### Gaps
- Voice quality for German was not assessed.

## Guard / safety model

### Takeaway
Technically possible (same class as the embedder) but of little value on a trusted LAN with a few users; if wanted, run it on the CPU.

### Cited Findings
- Qwen3Guard-Gen-0.6B: Qwen3-based, 119 languages, safety categories incl. jailbreak; the page lists the size as 0.8B. A Stream variant exists. — [model card](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B), [Stream](https://huggingface.co/Qwen/Qwen3Guard-Stream-0.6B)

### Inferences (EST)
- A 1,000-token check is about 0.45 TMAC: about 3 s on one board (Q4_K), similar order on a CPU (0.2 TMAC/s gives 2 s). Verdict generation at B=1 runs at only 41 GMAC/s on the board (about 90 tok/s).
- Effort: M (same backend as embeddings, plus KV cache and attention on host).

### Gaps
- No measured CPU latency for Qwen3Guard found.

## Small LLM for background agents

### Takeaway
Do not build a small-model path: the boards already run a 35B second model (AitherZeal, about 20 tok/s on one board) via `dual`, which is the most useful side workload and exists today (untested on Linux).

### Cited Findings
- Board server AitherZeal: 20-21 tok/s on 1 board (measured without a GPU), 26-30 on 2 and 33-38 on 3 (estimates); about 43 GiB RAM keeps everything in memory; weaker answers than the main model. `dual --strata` runs it beside the GPU server. — [README](../../README.md)
- BitNet 2B4T: 2B parameters, mainly English training data, 29 ms per token on an i7-13800H with 8 threads (measured). — [technical report](https://arxiv.org/html/2504.12285v1)

### Inferences (EST)
- A dense 2B Q4_K model on one board at B=1: about 41 GMAC/s, roughly 20-25 tok/s, which is no better than a CPU and worse in quality than the 35B board server. With 4 users batched, 163 GMAC/s gives more aggregate.
- BitNet's English focus makes it a poor choice for German chat.
- Coding agents send long prompts; board prefill speed decides usefulness, measure it.
- Effort: existing `dual`: S (needs boards, bitstream, packed images and `hotness_3domain.json`, which is not in the repo per README). Own small model: M-L.

### Gaps
- How much the two servers slow each other is unmeasured.

## Draft models

### Takeaway
No new drafter on the boards. DFlash2 is BF16, which is the core's worst format, and even requantized it is too slow to clearly pay off; the MTP draft layer's experts are already on the boards.

### Cited Findings
- DFlash2 for Qwen4-35B: about 395M parameters in BF16, 5 layers, hidden 2048, block of 8, reads target layers 19-35; pooled mean acceptance length 4.35 / 4.66 (blog, secondary). — [MindStudio](https://www.mindstudio.ai/blog/qwen4-35b-dflash2-speculative-decoding/)
- DFlash paper experiments are on H200/B200 GPUs; no CPU or FPGA results. — [arXiv 2602.06036](https://arxiv.org/html/2602.06036v1)
- MTP: 74-93 % of guesses right as measured by Bantam. — [README](../../README.md)

### Inferences (EST)
- One block: 8 x 0.395B = 3.2 GMAC. BF16 at 12 GMAC/s: about 0.26 s (unusable). Q4_K at 163 GMAC/s: about 20 ms per board plus host attention and transfer of target hidden states, versus roughly 20-30 ms per main-model step. 4 boards: about 5 ms in the ideal case. Benefit would be freed VRAM; effort M-L and the boards then cannot do other work.
- This corrects the earlier 3-13 ms estimate.
- Lossless n-gram drafting needs no model and is already the cheaper option.

### Gaps
- No DFlash2 CPU timing found; accuracy of a Q4_K drafter unknown.

## Other workloads and overall ranking

### Takeaway
Ranking by value per effort: (1) second 35B server on the boards (exists); (2) bulk embedding/re-indexing on a spare board (M, modest); (3) vision tower on 4 boards (M-L, at best about 2x); everything else stays on CPU or GPU. If the board server is in use, CPU services for embeddings, speech and TTS are the pragmatic choice.

### Cited Findings
- Power about 25 W per board (author's estimate). — [TritFabric](https://github.com/flufy3d/TritFabric)
- PCIe slots: GPU plus 3 boards needs 4, two GPUs plus 4 boards need 6. — [README](../../README.md)

### Inferences
| Workload | Model / size | Boards (EST) | CPU | GPU (6 GB, full) | Effort | Verdict |
|---|---|---|---|---|---|---|
| Second LLM for agents | AitherZeal 35B | about 20 tok/s, 1 board | n/a | no room | S | do it |
| Embeddings, bulk | 0.6B | 1.4 s/chunk/board | about 1 s/item | fast, costs VRAM | M | only for large re-indexing |
| Reranker | 22M-0.6B | about 1 s/pair (large) | 40 ms-0.9 s | fast | M | CPU, small model |
| Vision tower | 0.45B | 10 s (1), 8 s (4) | 14 s | about 1-2 s | M-L | GPU if possible |
| Speech-to-text | 0.2-0.8B | 6 s per 30 s window | small: 8-15x real time | very fast | M-L | CPU |
| Text-to-speech | under 0.1B | no fit | real time on 1-4 cores | not needed | L | CPU |
| Guard | 0.6-0.8B | about 3 s/1k tokens | about 2 s | fast | M | skip or CPU |
| Drafter | 0.4B | 20 ms/block (Q4_K) | too slow (assumed) | current home | M-L | no |
| Image preprocessing | none | no conv/filters | milliseconds | not needed | L | CPU |

- Other candidates: context compaction, summaries, chat titles and commit messages for several users need no new code if sent to the board server. A small fill-in-the-middle code model would hit the same B=1 limit as other small LLMs.
- RAM with 43 GiB: the dual setup already uses about that much, so extra CPU models (embedder, Whisper small, Piper: roughly 3-5 GB together, EST) may push the host into needing more RAM.

### Gaps
- No real-board measurement of any side workload exists; the first step would be CPU services plus `bench --with` to see whether they disturb the main server at all. Only if they do is offload worth coding.
