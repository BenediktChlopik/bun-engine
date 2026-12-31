# Serving, engines and hardware

Notes dated 2026-12-26. Window: mainly July-December 2026. All arXiv papers listed with details were opened via Firecrawl (selected full-text passages, not whole papers). Items marked "abstract only" were seen only as search abstracts. None of the IDs is on the already-known list. "Exact" means output unchanged; "Effort" (S/M/L) is our own estimate. Month is the arXiv month.

## Which engine and offload papers help a local hybrid MoE engine on consumer GPUs?

### Takeaway
FreeToken is the only engine paper found with strong popularity. For the 35B MoE, the most useful newer ideas are request-batch sizing (BigRabbit), llama.cpp-based expert placement (Ostinato, ATSInfer) and placement-independent exactness (IsoMoE, TwinCore).

### Cited Findings
- **FreeToken: Efficient Edge-Native MoE Serving with Bandwidth-Adaptive Execution** (Aug). [arXiv](https://arxiv.org/abs/2608.16157). Adapts CPU-GPU expert/state placement to bandwidth; evaluated on >20 MoE models including Qwen3.6-35B-A3B; 77-83 tok/s on that model in BF16 on RTX 5090, 1.8-2.3x the strongest baseline. Code: [repo](https://github.com/FlashML-org/FreeToken). Gain: faster decode and agent turns. Exact: not across placements, per [IsoMoE](https://arxiv.org/abs/2611.27604), which reports that halving FreeToken's expert cache changed all 56 outputs. Effort L. Popularity: [109 HF upvotes, #1 paper of the day](https://huggingface.co/papers/2608.16157); [#049 by upvotes in August](https://paperpulse.ifsp.dev/month/2026-08); [18,144 GitHub stars](https://github.com/FlashML-org/FreeToken).
- **BigRabbit: Concurrent Local MoE Serving with Dynamic Right-Sized Batching** (Dec). [arXiv](https://arxiv.org/abs/2612.22935). Picks how many requests to run together by trading request state against expert cache, with a unified VRAM pool and host-backed pause; up to 1.75x decode throughput over Strata (1.39x average on coding agents), one losing case (0.93x); tested on RTX 4090/5090/A6000. Gain: several users. Exact: not checked. Effort M. Popularity: no popularity signal found ([no HF page](https://huggingface.co/papers/2612.22935)).
- **IsoMoE** (Nov). [arXiv](https://arxiv.org/abs/2611.27604). Makes output bitwise identical whichever device holds each expert (GPU kernel reproduces CPU arithmetic, lossless 12-bit BF16 experts, AVX-512); reports llama.cpp outputs change when expert placement changes; decode 1.26x average, 1.54x max over the fastest baseline. Gain: exact hybrid offload. Exact: yes. Effort L. Popularity: no popularity signal found (no HF page).
- **TwinCore: Native-Exact Heterogeneous CPU-GPU Serving** (Dec). [arXiv](https://arxiv.org/abs/2612.28716). AVX2 CPU kernels matching the GPU math; a conventional hybrid diverged on 42.68% (HumanEval) and 82.00% (GSM8K) of trajectories while the exact path matched all 38,442 tokens; a few percent overhead (2.29% and 5.70% in two configurations); uses FP8. Exact: yes. Effort L. Popularity: no popularity signal found (no HF page).
- **Ostinato** (Nov). [arXiv](https://arxiv.org/abs/2611.11533). Keeps the most-routed experts resident and always computed on GPU, with one CUDA graph per GPU for decode; on 4x RTX 4090D with DeepSeek-V4-Flash saves 40.1% request time vs llama.cpp default layer placement and 26.1% vs [llama.cpp's expert-cache PR](https://github.com/ggml-org/llama.cpp/pull/29887). Gain: llama.cpp-style offload with 1+ GPUs. Exact: bitwise identical to a synchronous reference under the same placement (not across placements). Effort M. Popularity: no popularity signal found (no HF page).
- **Tideway** (Nov). [arXiv](https://arxiv.org/abs/2611.14848). One expert pool over VRAM/RAM/SSD, sized per prefill/decode phase, keeping CUDA graph replay; RTX 5090 with Qwen3.6-35B-A3B and others; 1.97x average, up to 3.18x over the fastest baseline. Exact: not stated. Effort L. Popularity: [11 HF upvotes, 15 GitHub stars](https://huggingface.co/papers/2611.14848).
- **ATSInfer: Automated Tensor Scheduling for Hybrid CPU-GPU LLM Inference on Consumer Devices** (Jul). [arXiv](https://arxiv.org/abs/2607.10183). Built on llama.cpp; tensor-level placement, asynchronous CPU-GPU execution and load-aware transfer for dense and MoE; load-awareness cuts time-per-token increase under external load by 13%/38%. Gain: applies to the dense 30B too. Exact: not stated. Effort M. Popularity: [2 HF upvotes](https://huggingface.co/papers/2607.10183).
- **The Other Half of the Memory Wall: Serving 35B MoEs from SSD with Trained Routing Prediction** (Sep). [arXiv](https://arxiv.org/abs/2609.18063). Predicts the next layer's routing one token ahead and uses the prediction as the routing, with a recovery LoRA; Qwen3.6-35B-A3B int4 at about 20 tok/s in 3 GiB on a Mac mini M4 Pro (Apple, not NVIDIA). Exact: no. Effort L (training). Popularity: [39 HF upvotes; HF page shows 9.9k GitHub stars for the linked repo](https://huggingface.co/papers/2609.18063).
- **Myla** (Dec). [arXiv](https://arxiv.org/abs/2612.13878). Runtime for older GPUs with expert-granular residency and fused CPU kernels; 1.35x geomean over tuned llama.cpp on seven lean Maxwell-to-Turing systems, batch 1. Exact: not claimed. Effort M. Popularity: no popularity signal found (no HF page).
- **PDScope** (Oct). [arXiv](https://arxiv.org/abs/2610.39216). Separate expert prediction and scheduling for prefill and decode on CPU-GPU MoE; RTX 3090 and A100; reports up to 2.9x KTransformers in decode and 8.6x in prefill. Exact: not stated. Effort L. Popularity: no popularity signal found (no HF page).
- **Achieving Cloud-Grade SLOs for Local MoE Inference through CPU-GPU Hybrid Design** (Jun, OSDI'26). [arXiv](https://arxiv.org/abs/2606.10493). Prefills on GPU by streaming weights, separates prefill and decode inside one node, interleaves two micro-batches in batched decode (+50% throughput), AVX-512 FP8 CPU kernel; dual-socket server CPU plus 1-2 RTX 5090-class GPUs; 28 tok/s on INT4 DeepSeek-R1, 1.25x KTransformers. Gain: several users, long prompts. Exact: keeps original weights and routing; bit-exactness not seen. Effort L. Popularity: [accepted at OSDI'26](https://www.usenix.org/conference/osdi26/presentation/wang-wenxin); HF page not checked.
- Abstract only: SSD-LLaMA [2609.18110](https://arxiv.org/abs/2609.18110) (SSD-based very large MoE on a PC); [Adaptive Expert Assignment](https://arxiv.org/abs/2610.23006) (Oct, CPU-or-transfer choice per missed expert).

### Inferences
- The setups read did not list an RTX 3060, so none of the speedups should be assumed for it.
- AVX-512 or large dual-socket requirements (IsoMoE, OSDI local paper) may not fit a desktop host.
- The project's AGENTS.md targets one RTX 3060 12 GB, 24 GB RAM and a Ryzen 7 5800X (AVX2), with Strata as the main Qwen path. So AVX-512 work and two-GPU work are outside the current scope, and BigRabbit (compared against Strata) is the closest match.

### Gaps
- ATSInfer headline speedups were not captured. No HF check for SSD-LLaMA or Adaptive Expert Assignment.

## What helps several users and hybrid recurrent state?

### Takeaway
Hybrid-model prefix caching (HiState, Premix, SuffixReplay) and cheaper state writes (DeltaLog) target the recurrent-attention cost directly. None has a large popularity signal.

### Cited Findings
- **HiState** (Oct). [arXiv](https://arxiv.org/abs/2610.41508). Prefix cache that puts recurrent checkpoints on SSD and KV in fast memory with an adaptive interval, on vLLM; p99 time-to-first-token up to 5.73x better than vLLM-Marconi. Exact: restores real checkpoints (not stated by paper). Effort M. Popularity: [HF page exists](https://huggingface.co/papers/2610.41508), count not captured.
- **Premix** (Dec). [arXiv](https://arxiv.org/abs/2612.17776). Models all cache types and their dependencies for hybrid LLMs to drive eviction, tiering, prefetch and scheduling; vLLM on B200 with Qwen3.8-27B among others; 2.8-7.1x throughput on average. Exact: cache management only (our reading). Effort M-L. Popularity: no popularity signal found (no HF page).
- **Just Let Linear States Forget the Distant Past (SuffixReplay)** (Sep). [arXiv](https://arxiv.org/abs/2609.33477). Rebuilds linear-attention state by replaying a short suffix from stored anchors; in SGLang; over 99% of full-prefill quality on average for Qwen3.6-27B, 91-96% on OLMo-Hybrid; storage 0.36-0.51x. Exact: no. Effort M. Popularity: [9 HF upvotes](https://huggingface.co/papers/2609.33477).
- **DeltaLog** (Aug). [arXiv](https://arxiv.org/abs/2608.15533). Logs small deltas and merges the full recurrent state every M steps; state materialization is 25.2%-44.6% of decode latency in Qwen3.6-35B-A3B at batch 64-256; 1.57x GDN kernel speedup at M=8, batch 128 on H200. Exact: not bit-exact by construction (our reading of the 16-bit factors). Effort M. Popularity: no popularity signal found (no HF page).
- **Decode-Latency Feedback Prefill** (Sep). [arXiv](https://arxiv.org/abs/2609.38386). A controller resizes the prefill chunk from the observed token interval; P99 inter-token latency -27.7% with exact outputs on Qwen3-0.6B/A100, but TTFT p99 +34.8% and no generalization to 8B/32B or two GPUs. Exact: yes. Effort S. Popularity: no popularity signal found (no HF page).
- **ReaDy** (Oct). [arXiv](https://arxiv.org/abs/2610.20503). Speculative drafter that reads the target's recurrent state; Qwen3.8-27B on B200, 3.16x over plain decoding, 7.97% over DSpark; [code](https://github.com/StartLuxLabs/ReaDy). Exact: speculative verification (exactness not checked). Effort L (train drafter). Popularity: [9 HF upvotes](https://huggingface.co/papers/2610.20503).
- **ReSink** (Dec). [arXiv](https://arxiv.org/abs/2612.32186). Restores the attention sink when prefix KV is evicted but recurrent state is kept, which otherwise breaks generation in hybrid models; lets KV be dropped. Exact: no versus full KV (our reading; it recovers the boundary position only). Effort M. Popularity: [71 HF upvotes, #3 paper of the day](https://huggingface.co/papers/2612.32186).
- **LLM-42: Enabling Determinism in LLM Inference with Verified Speculation** (Jan, SOSP'26, outside window). [arXiv](https://arxiv.org/abs/2601.17768). Abstract only. [SOSP'26 accepted list](https://sigops.org/s/conferences/sosp/2026/accepted.html).
- Abstract only: ReplaySSM [2610.13778](https://arxiv.org/abs/2610.13778); FastRebase [2612.28739](https://arxiv.org/abs/2612.28739); WEAVE [2611.36893](https://arxiv.org/abs/2611.36893); SamePath [2612.11575](https://arxiv.org/abs/2612.11575).

### Inferences
- DeltaLog's gains are measured at large batch; for a few users they are likely small.
- ReSink matters only if the engine evicts KV while keeping recurrent state.

### Gaps
- No paper here was validated on a 12 GB consumer card (as far as the passages read show).

## What helps two consumer GPUs?

### Takeaway
Two PCIe-specific papers exist; both are communication scheduling and neither has a popularity signal.

### Cited Findings
- **Efficient Expert-Parallel Communication on PCIe-Connected Consumer GPUs (ThunderEP)** (Sep). [arXiv](https://arxiv.org/abs/2609.40093). Without GPU peer-to-peer, removes ring relays and uses DMA copy engines and cheaper sync; vLLM on RTX 4090/5090; dispatch 2.00x, combine 1.53x over NCCL, up to 1.66x end to end. Exact: not stated (communication only). Effort M. Popularity: no popularity signal found (no HF page).
- **CoordFlow** (Dec). [arXiv](https://arxiv.org/abs/2612.33453). Time-shares PCIe links so GPU collectives and host copies do not collide; vLLM/SGLang; TTFT up to 2.19x and time-between-tokens 1.48x better. Exact: scheduling only. Effort M. Popularity: no popularity signal found (no HF page).

### Inferences
- With exactly two GPUs, ThunderEP's relay removal saves no data movement; only the copy and sync parts would help.

### Gaps
- No paper on dense-model splitting across two consumer GPUs inside llama.cpp was found in this search.

## What is there for FPGA boards?

### Takeaway
FPGA work is early and unpopular; only the DeltaNet tile is close to the recurrent layer.

### Cited Findings
- **The State Is Not the Bottleneck: paged-state Gated DeltaNet tile** (Nov). [arXiv](https://arxiv.org/abs/2611.18422). One layer of a 369M hybrid model on Agilex 5 at 75 MHz, 11.32 ms per token for that layer (v2); matches its fixed-point reference bit for bit (not fp32). Effort L. Popularity: no popularity signal found (no HF page).
- **HyCoInfer** (Nov). [arXiv](https://arxiv.org/abs/2611.22086). Cloud GPU prefill, decode on GPUs plus edge FPGA with compressed KV; up to 4.11x goodput vs cloud vLLM at 500 Mbps. Exact: no. Effort L. Popularity: no popularity signal found (no HF page).
- **HeteroReason** (Sep). [arXiv](https://arxiv.org/abs/2609.28717). Draft model on FPGA, verification on GPUs over PCIe for reasoning; 1.01-1.42x latency, partly simulated. Exact: no. Effort L. Popularity: no popularity signal found (no HF page).
- Abstract only: FPGA transformer inference survey [2609.01212](https://arxiv.org/abs/2609.01212).

### Inferences
- None of these justifies FPGA work for throughput on a 30-35B model at this time.

### Gaps
- No multi-board, PCIe-attached FPGA result for a model near 35B was found.

## Which engine papers were most discussed this year?

### Takeaway
Among local engines, attention concentrates on FreeToken and on the Strata GitHub repository; for conferences, per-paper popularity was not obtainable.

### Cited Findings
- HF monthly top-100 by upvotes ([Jul](https://paperpulse.ifsp.dev/month/2026-07), [Aug](https://paperpulse.ifsp.dev/month/2026-08), [Oct](https://paperpulse.ifsp.dev/month/2026-10), [Dec](https://paperpulse.ifsp.dev/month/2026-12)): engine-related entries are FreeToken (97), Embodied.cpp 2607.02501 (56, robot runtime), TokenRouter 2610.12242 (142, request routing across models), ReSink (73).
- Related model/quantization entries in [September](https://paperpulse.ifsp.dev/month/2026-09), not opened: "Why Gated DeltaNet Survives 4-Bit Quantization" [2609.04098](https://arxiv.org/abs/2609.04098) (80 upvotes); DeepSeek-V4.1-Flash KV compression [2609.19969](https://arxiv.org/abs/2609.19969) (180).
- GitHub stars on 2026-12-26: [Niko1221/Strata](https://github.com/Niko1221/Strata) 69,394 (local MoE engine created 2026-09-24; no paper found); [ktransformers](https://github.com/kvcache-ai/ktransformers) 19,819; [FreeToken](https://github.com/FlashML-org/FreeToken) 18,144; [llama.cpp](https://github.com/ggml-org/llama.cpp) 140,753.
- [OSDI'26 program](https://www.usenix.org/conference/osdi26/technical-sessions) also has Strata (hierarchical context caching, a different system from the repository), Prism, EcoServe, Kairox.
- [SOSP'26 accepted](https://sigops.org/s/conferences/sosp/2026/accepted.html): LLM-42, Batched in Back, Beyond Utilization.
- MLSys'26: an author reports that [BLASST won best research paper](https://www.linkedin.com/posts/cameronshinn_at-mlsys-26-our-paper-blasst-skip-softmax-activity-7488305035005616129-dozY); the [citation page](https://mlsys.org/2026/papers/impact) showed only older years in the part read.

### Inferences
- Most new systems papers are too recent to have citations; upvotes and stars are the only usable signals.

### Gaps
- No November top-100 engine entry of relevance was seen in the filtered view. No award information for SOSP'26. No citation counts per 2026 paper.
