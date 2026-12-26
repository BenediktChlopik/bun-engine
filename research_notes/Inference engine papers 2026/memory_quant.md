# Memory and quantization: popular recent papers (Jul-Dec 2026)

Method: each arXiv abstract page below was fetched via Firecrawl on 2026-12-26 (abstract level only, not full text). Popularity from Hugging Face paper pages / monthly listings and GitHub. IDs in already_known_arxiv_ids.txt were excluded.

## Recurrent / hybrid layers of the 35B MoE

### Takeaway
The most practical new work for recurrent linear attention is deferred state write-back (DeltaLog, ReplaySSM), speculation-aware verification (SpecLA) and prefix caching (SuffixReplay, HiState); community attention is small except for ReplaySSM, which has a vLLM RFC.

### Cited Findings
- **ReplaySSM: Cache SSM Inputs, Not State** (October 2026). Keeps a state checkpoint plus recent layer inputs so the state is written only periodically; reports 1.20-1.47x decode at batch 256 in vLLM on Mamba-2/GDN. — [arXiv 2610.13778](https://arxiv.org/abs/2610.13778)
  - Popularity: 1 HF upvote — [HF page](https://huggingface.co/papers/2610.13778); open vLLM RFC [#47572](https://github.com/vllm-project/vllm/issues/47572) opened by an author; SGLang port RFC [#28511](https://github.com/sgl-project/sglang/issues/28511) (status Closed, reason not read); code [repo](https://github.com/Johnny-Liou/ReplaySSM)
- **DeltaLog: Deferred Materialization of Recurrent States for Linear Attention Decoding** (August 2026). Appends compact state updates to a bounded log and merges them periodically (GDN, KDA, RWKV6); 1.05-1.20x end-to-end, state write traffic up to 7.83x lower. — [arXiv 2608.15533](https://arxiv.org/abs/2608.15533)
  - Popularity: no popularity signal found (no Hugging Face paper page) — [HF URL checked](https://huggingface.co/papers/2608.15533)
- **SpecLA: Efficient Speculative Decoding for Linear-Attention Models** (July 2026). Verifies draft chains/trees on recurrent states and commits only the accepted path; up to 1.70x on H100 with a GDN-1.3B target. — [arXiv 2607.16673](https://arxiv.org/abs/2607.16673)
  - Popularity: page exists, no upvote count shown — [HF page](https://huggingface.co/papers/2607.16673)
- **Just Let Linear States Forget the Distant Past: Prefix Caching via Suffix Replay for Hybrid LLMs** (September 2026). Rebuilds recurrent state at any page boundary by replaying only a recent suffix of inputs; keeps 91.4-100% of quality with 0.36-0.51x the storage of SGLang's checkpoint cache (tested incl. Qwen3.6-27B). — [arXiv 2609.33477](https://arxiv.org/abs/2609.33477)
  - Popularity: 9 HF upvotes — [HF page](https://huggingface.co/papers/2609.33477)
- **HiState: Hierarchical Prefix Cache Management for Hybrid LLM Serving in Agentic Workloads** (October 2026). Keeps many recurrent checkpoints on SSD and KV in fast memory, since a hit needs only one checkpoint; up to 5.73x p99 TTFT in vLLM on agent traces. — [arXiv 2610.41508](https://arxiv.org/abs/2610.41508)
  - Popularity: page exists, no upvote count shown — [HF page](https://huggingface.co/papers/2610.41508)
- **LinearSpec: Drafting from the Target's Memory for Long-Context Speculative Decoding in Hybrid Vision-Language Models** (December 2026). A drafter that reads the target's GDN states and last attention KV cache instead of building its own; on 128K documents 17% faster than DFlash, run in SGLang on Qwen3.5-4B. — [arXiv 2612.02985](https://arxiv.org/abs/2612.02985)
  - Popularity: no popularity signal found (no Hugging Face paper page) — [HF URL checked](https://huggingface.co/papers/2612.02985)
- **FastRebase: Online Low-Rank State Compression for Linear-Attention Decoding** (December 2026). Holds recurrent state as low-rank history plus residual buffer; 67-87% less state traffic, 1.49-2.39x end-to-end at batch 128 on H100. — [arXiv 2612.28739](https://arxiv.org/abs/2612.28739)
  - Popularity: no popularity signal found (no Hugging Face paper page) — [HF URL checked](https://huggingface.co/papers/2612.28739)
- **cuDNN Linear Attention: Optimized Mamba-2, GDN, GDP, KDA, and GDN-2 Kernels for NVIDIA GPUs** (November 2026). Open-source fused linear-attention kernels, up to 7.1x over Triton reference on GB200. — [arXiv 2611.36424](https://arxiv.org/abs/2611.36424)
  - Popularity: no popularity signal found (no Hugging Face paper page) — [HF URL checked](https://huggingface.co/papers/2611.36424); kernels ship in cuDNN per abstract
- **Windowed-MTP: Removing the Full-Context Draft-KV Tax at Million-Token Context** (July 2026). Limits only the draft head's attention to a window plus sink, 1.28-1.44x per decode step over native MTP on hybrid targets at 1M. — [arXiv 2607.21535](https://arxiv.org/abs/2607.21535)
  - Popularity: 1 HF upvote, 5 GitHub stars — [HF page](https://huggingface.co/papers/2607.21535); merged in SGLang [PR #32673](https://github.com/sgl-project/sglang/pull/32673) on Sep 22, 2026

### Inferences
(Gain, exactness and effort below are the researcher's judgement, not claims of the papers. S = days, M = 1-3 weeks, L = more.)
- 2610.13778: gets less state memory traffic and near-free speculative rollback (pointer move). Exact: Mathematically the same recurrence; floating-point bits may differ (approximate if a low-precision checkpoint copy is used). Effort: M.
- 2608.15533: gets the same idea as ReplaySSM, expressed as a log. Exact: Paper says model semantics unchanged; bit-exactness with eager update not guaranteed. Effort: M.
- 2607.16673: gets a design for drafting on the hybrid model without per-token state snapshots. Exact: Yes for greedy/target distribution in principle, up to float reordering in batched verification. Effort: L.
- 2609.33477: gets prefix reuse after edits without dense state checkpoints. Exact: No (approximate state). Effort: M.
- 2610.41508: gets an exact checkpoint-tiering policy for agent sessions on 12 GB. Exact: Yes (restores saved states). Effort: S-M.
- 2612.02985: gets a VRAM-free-draft-cache design for long context. Exact: Yes (speculative decoding leaves output unchanged per the paper). Effort: L (needs a trained drafter).
- 2612.28739: gets smaller/faster states, mainly for batched decode. Exact: No. Effort: L.
- 2611.36424: gets design techniques only (fusing L2 norm and gates); the kernels target Blackwell, not an RTX 3060. Exact: Numerically equivalent, not bit-exact. Effort: L to port.
- 2607.21535: gets cheaper MTP drafting and smaller draft KV at 256K. Exact: Yes (target verification stays full context). Effort: S.

### Gaps
- Single-stream (batch 1) gains of ReplaySSM, DeltaLog and FastRebase on consumer Ampere GPUs were not found; abstracts report datacenter GPUs or large batch.
- No llama.cpp adoption found for any of these state-update papers (search was not exhaustive).

## KV cache compression and long context

### Takeaway
The best-noticed papers need retrained models (DeepSeek-V4.1-Flash, MSA2, HiLS, GVA); for existing checkpoints the candidates are lossless GAAC, Random Attention eviction, the ReSink fix and mixed-format paging (Minima-KV).

### Cited Findings
- **GAAC: Lossless KV Compression for Bandwidth-Efficient LLM Inference on Personal Devices** (October 2026). Compresses BF16 exponents for 1.405-1.407x bit-exact KV (only 1.09-1.30x on FP8), decoded inside the attention kernel. — [arXiv 2610.38210](https://arxiv.org/abs/2610.38210)
  - Popularity: no popularity signal found (no Hugging Face paper page) — [HF URL checked](https://huggingface.co/papers/2610.38210); code [repo](https://github.com/Intelligent-Microsystems-Lab/GAAC)
- **Minima-KV: Retention-Preserving KV Cache Compression with Mixed-Format Paged Attention** (August 2026). Keeps recent/anchor KV pages in FP8 and older ones in packed 3-bit (TQ3), attended without a dense copy; 3.5x vs BF16 on Qwen3.6-27B. — [arXiv 2608.23834](https://arxiv.org/abs/2608.23834)
  - Popularity: 1 HF upvote — [HF page](https://huggingface.co/papers/2608.23834)
- **KV Cache Compression Through the Lens of Transform Coding** (August 2026). Attention-aware calibrated bit allocation, near-lossless at about 5.8x on Llama-3.1-8B and Qwen2.5-7B. — [arXiv 2608.14191](https://arxiv.org/abs/2608.14191)
  - Popularity: no popularity signal found (no Hugging Face paper page) — [HF URL checked](https://huggingface.co/papers/2608.14191)
- **The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache** (December 2026). One shared 2 KB int4 code per token for all layers, attended directly in a Triton kernel (64-72x smaller). — [arXiv 2612.40502](https://arxiv.org/abs/2612.40502)
  - Popularity: 10 HF upvotes, 12 GitHub stars — [HF page](https://huggingface.co/papers/2612.40502); news item on [aiweekly](https://aiweekly.co/alerts/2kb-token-paper-compresses-kv-cache-64-72x-across-all-layers-lifts-decoding)
- **Random Attention: Rethinking KV Cache Eviction for Efficient Reasoning** (September 2026). Keeps the prompt and randomly evicts reasoning-trace KV per head, matching scored eviction with 32-43% higher throughput than the strongest baseline in vLLM. — [arXiv 2609.03430](https://arxiv.org/abs/2609.03430)
  - Popularity: 93 HF upvotes (month listing showed 68), 75 GitHub stars — [HF page](https://huggingface.co/papers/2609.03430)
- **ReSink: Why Retaining Recurrent State Breaks Attention Sinks in Hybrid LLM** (December 2026). Evaluates only the boundary token from zero recurrent state, preventing repetition loops after KV eviction in hybrid models. — [arXiv 2612.32186](https://arxiv.org/abs/2612.32186)
  - Popularity: 71 HF upvotes (month listing showed 67) — [HF page](https://huggingface.co/papers/2612.32186)
- **DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression** (September 2026). A new 552B MoE whose cross-layer KV reuse, FP4 KV and bounded replay cut KV to 890 bytes/token in HBM. — [arXiv 2609.19969](https://arxiv.org/abs/2609.19969)
  - Popularity: 222 HF upvotes — [HF page](https://huggingface.co/papers/2609.19969); vLLM support in [releases](https://github.com/vllm-project/vllm/releases); SGLang cookbook [page](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx)
- **MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale** (December 2026). Block-sparse attention designed with GPU kernels in mind, used in MiniMax-M4. — [arXiv 2612.07395](https://arxiv.org/abs/2612.07395)
  - Popularity: 60 HF upvotes — [HF page](https://huggingface.co/papers/2612.07395)
- **Hierarchical Sparse Attention Done Right: Toward Infinite Context Modeling** (July 2026). Learned chunk-selection sparse attention; existing models can be converted by continued pretraining. — [arXiv 2607.02980](https://arxiv.org/abs/2607.02980)
  - Popularity: 80 HF upvotes, 155 GitHub stars — [HF page](https://huggingface.co/papers/2607.02980)
- **Grouped Value Attention: Efficient KV Caching via On-Demand Key Reconstruction** (September 2026). Stores only values and reconstructs keys, about 45-47% fewer cache scalars than GQA; shown at 350M scale. — [arXiv 2609.13285](https://arxiv.org/abs/2609.13285)
  - Popularity: 58 HF upvotes — [HF page](https://huggingface.co/papers/2609.13285)
- **FlashPrefill V2: Block-Sparse Prefill Attention for Long-Context LLM Serving** (August 2026). Training-free block-sparse prefill with paged KV, large speedups at 128K on H20. — [arXiv 2608.19758](https://arxiv.org/abs/2608.19758)
  - Popularity: 15 HF upvotes, 35 GitHub stars — [HF page](https://huggingface.co/papers/2608.19758)

### Inferences
(Gain, exactness and effort below are the researcher's judgement, not claims of the papers. S = days, M = 1-3 weeks, L = more.)
- 2610.38210: gets about 26% less resident KV with no quality change if the cache is BF16. Exact: Yes, KV values are preserved bit for bit. Effort: M.
- 2608.23834: gets a paging layout for 256K on 12 GB. Exact: No. Effort: M-L.
- 2608.14191: gets a better low-bit KV scheme than uniform quantization. Exact: No. Effort: M.
- 2612.40502: gets very long context, but needs a trained encoder/decoder per model; only shown on Qwen3-4B and Llama-3.1-8B. Exact: No. Effort: L.
- 2609.03430: gets a trivial eviction policy for long chains of thought. Exact: No. Effort: S.
- 2612.32186: gets stable context shifting/eviction for the hybrid 35B; under 0.7% overhead. Exact: No relative to full context (only matters when KV is evicted). Effort: S.
- 2609.19969: gets ideas only (FP4 KV, replaying instead of persisting KV); architecture-bound. Exact: Not applicable to other models. Effort: L.
- 2612.07395: gets ideas for block selection/offload; needs a model trained for it. Exact: Not applicable. Effort: L.
- 2607.02980: gets little without retraining. Exact: No. Effort: L.
- 2609.13285: gets nothing for existing checkpoints. Exact: Not applicable. Effort: L.
- 2608.19758: gets much faster long prefill on dense layers if the kernel is ported. Exact: No. Effort: L.

### Gaps
- No paper was verified that tests KV compression on Muse Glimmer 30B or on an RTX 3060 at 256K.
- Many other KV-quantization abstracts surfaced in search (e.g. DEFECT, SealKV, RAPID, D-Quant) but their popularity and pages were not checked, so they are omitted.

## Very low bit quantization

### Takeaway
Disaggregated Quantization is the clearly noticed one and even reports llama.cpp numbers; Tetra, SAGE and FluxBin are usable 1-3 bit kernel work with little or no traction. All change outputs.

### Cited Findings
- **Disaggregated Quantization: Specializing LLM Prefill and Decode** (September 2026). Uses different weight/compute formats for prefill and decode, streaming a prefill checkpoint from SSD; 1.78x TTFT at 8K on Qwen3.8-27B in llama.cpp. — [arXiv 2609.26333](https://arxiv.org/abs/2609.26333)
  - Popularity: 84 HF upvotes (month listing 83), 48 GitHub stars — [HF page](https://huggingface.co/papers/2609.26333); code [repo](https://github.com/IST-DASLab/disaggregated-quantization)
- **Tetra: Serving Leech-Lattice Quantized LLMs at 2.7 Bits per Parameter** (September 2026). Lattice codebook decoded by table lookups inside the matrix-vector product; far above llama.cpp IQ2_XXS in MMLU at 4B but below AWQ 4-bit. — [arXiv 2609.35465](https://arxiv.org/abs/2609.35465)
  - Popularity: page exists, no upvote count shown — [HF page](https://huggingface.co/papers/2609.35465); code [repo](https://github.com/pjmalandrino/llvq)
- **SAGE: Pushing 2-Bit Vector-Quantized LLMs toward Real-World Usability** (October 2026). 2-bit vector quantization with a custom CUDA kernel; keeps 95.3% of BF16 average score on Qwen3-30B-A3B. — [arXiv 2610.14745](https://arxiv.org/abs/2610.14745)
  - Popularity: no popularity signal found (no Hugging Face paper page) — [HF URL checked](https://huggingface.co/papers/2610.14745); [repo](https://github.com/Zincwolf/sage) has 7 stars
- **FluxBin: Flexible LUT-based Ultra-low-bit LLM Inference by Algorithm-Kernel Synergy** (August 2026). Near-binary weights with a lookup-table CUDA kernel, up to 5.92x speedup (A100). — [arXiv 2608.15602](https://arxiv.org/abs/2608.15602)
  - Popularity: no popularity signal found (no Hugging Face paper page) — [HF URL checked](https://huggingface.co/papers/2608.15602); code [repo](https://github.com/nicyyyy/FluxBin)
- **RotaryQuant: Fitting 120B MoE Models on Consumer Hardware via Fused Compressed-Space Attention** (August 2026). Role-based 2/4/8-bit weights plus 3-bit rotated KV attended directly, on Apple Metal. — [arXiv 2608.08081](https://arxiv.org/abs/2608.08081)
  - Popularity: no popularity signal found (no Hugging Face paper page) — [HF URL checked](https://huggingface.co/papers/2608.08081)

### Inferences
(Gain, exactness and effort below are the researcher's judgement, not claims of the papers. S = days, M = 1-3 weeks, L = more.)
- 2609.26333: gets faster/more accurate prefill alongside existing GGUF decoders. Exact: No. Effort: M-L (a trained NVFP4 prefiller targets newer GPUs).
- 2609.35465: gets a fitting-in-VRAM option at about 2.7 bits. Exact: No. Effort: L.
- 2610.14745: gets a 2-bit path for a 30B MoE. Exact: No. Effort: L.
- 2608.15602: gets kernel ideas for 1-bit-class layers. Exact: No. Effort: L.
- 2608.08081: gets the KV rotation recipe (Hadamard plus 4x4 rotations). Exact: No. Effort: M (KV part; kernels are Metal).

### Gaps
- No popular (upvoted) 2026 H2 paper on ternary weights suitable for these models was verified; FPGA ternary work was not assessed for popularity beyond Chimera.

## GPU kernels, local MoE offload, drafting and FPGA

### Takeaway
For consumer GPUs the relevant items are CPU-GPU/multi-GPU MoE engines and DSpark drafting (already in llama.cpp); the new low-precision attention kernels target Blackwell or AMD and do not transfer to an RTX 3060.

### Cited Findings
- **DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation** (July 2026). Parallel drafter with a light sequential head and load-aware verification length. — [arXiv 2607.05147](https://arxiv.org/abs/2607.05147)
  - Popularity: 55 HF upvotes — [HF page](https://huggingface.co/papers/2607.05147); [DeepSpec repo](https://github.com/deepseek-ai/DeepSpec) 7.4k stars (covers several drafters); llama.cpp support referenced in [issue #27089](https://github.com/ggml-org/llama.cpp/issues/27089)
- **Ostinato: Low-Latency CPU-GPU MoE Inference for Local Agents** (November 2026). One static cross-layer GPU expert pool, cold experts on CPU, one CUDA graph per decode step on multi-GPU; median tool-turn waits 2.5-6.6x lower. — [arXiv 2611.11533](https://arxiv.org/abs/2611.11533)
  - Popularity: no popularity signal found (no Hugging Face paper page) — [HF URL checked](https://huggingface.co/papers/2611.11533)
- **Tideway: Phase-Aware Tiered Memory Management for MoE Inference on Consumer Devices** (November 2026). Treats RAM and VRAM as one pool with different layouts for prefill and decode; on average 1.97x end-to-end. — [arXiv 2611.14848](https://arxiv.org/abs/2611.14848)
  - Popularity: 11 HF upvotes, 15 GitHub stars — [HF page](https://huggingface.co/papers/2611.14848)
- **Efficient Expert-Parallel Communication on PCIe-Connected Consumer GPUs** (September 2026). ThunderEP replaces NCCL ring staging with DMA transfers, up to 1.66x end-to-end on RTX 4090/5090. — [arXiv 2609.40093](https://arxiv.org/abs/2609.40093)
  - Popularity: no popularity signal found (no Hugging Face paper page) — [HF URL checked](https://huggingface.co/papers/2609.40093)
- **TwinCore: Native-Exact Heterogeneous CPU-GPU Serving for Memory-Constrained MoE Models** (December 2026). AVX2 kernels that reproduce GPU tensor-core logits bit for bit for CPU-run cold experts (tested on Qwen4-35B-A3B-FP8). — [arXiv 2612.28716](https://arxiv.org/abs/2612.28716)
  - Popularity: no popularity signal found (no Hugging Face paper page) — [HF URL checked](https://huggingface.co/papers/2612.28716)
- **Lossless but Not Free: An Empirical Anatomy of Speculative Decoding on Consumer Hardware** (July 2026). Measurement study showing speculation often slows down on consumer hardware unless verification is truly batch-parallel. — [arXiv 2607.17283](https://arxiv.org/abs/2607.17283)
  - Popularity: no popularity signal found (no Hugging Face paper page) — [HF URL checked](https://huggingface.co/papers/2607.17283)
- **Chimera: A Configurable LLM Decode Accelerator Architecture with Compute-Memory-Floorplan Co-Design for HBM-Equipped Multi-Die FPGAs** (November 2026). FPGA decode designs incl. hybrid linear-attention and MoE up to 80B on an Alveo U280. — [arXiv 2611.21677](https://arxiv.org/abs/2611.21677)
  - Popularity: no popularity signal found (no Hugging Face paper page) — [HF URL checked](https://huggingface.co/papers/2611.21677)
- **Hardware-Aware FP4 FlashAttention-4** (September 2026). FP4 attention kernel for Blackwell. — [arXiv 2609.04105](https://arxiv.org/abs/2609.04105)
  - Popularity: no popularity signal found (no Hugging Face paper page) — [HF URL checked](https://huggingface.co/papers/2609.04105)
- **Fused-Softmax for efficient quantized attention** (November 2026). Folds an approximate softmax into the GEMMs on AMD CDNA4. — [arXiv 2611.09225](https://arxiv.org/abs/2611.09225)
  - Popularity: no popularity signal found (no Hugging Face paper page) — [HF URL checked](https://huggingface.co/papers/2611.09225); kernels ship in AMD AITER per abstract

### Inferences
(Gain, exactness and effort below are the researcher's judgement, not claims of the papers. S = days, M = 1-3 weeks, L = more.)
- 2607.05147: gets a stronger drafter option where a DSpark checkpoint exists. Exact: Yes, target-verified. Effort: M.
- 2611.11533: gets expert placement for 1-2 consumer GPUs. Exact: Not stated; CPU and GPU math may differ slightly. Effort: M-L.
- 2611.14848: gets offload design if weights spill. Exact: Expected same model math; not verified. Effort: L.
- 2609.40093: gets faster two-GPU expert parallel. Exact: Yes in principle (communication only). Effort: M.
- 2612.28716: gets exact hybrid offload that keeps prefix caches valid. Exact: Yes, bit-exact on eligible steps. Effort: L.
- 2607.17283: gets a checklist for enabling drafting. Exact: Yes. Effort: S.
- 2611.21677: gets a reference for optional FPGA boards (requires HBM FPGA). Exact: Depends on quantization; not verified. Effort: L.
- 2609.04105: gets nothing on RTX 3060. Exact: No. Effort: L.
- 2611.09225: gets nothing directly on NVIDIA Ampere. Exact: No. Effort: L.

### Gaps
- FPGA coverage is thin: only one FPGA paper was read.
- GitHub stars were not retrieved for several repos (page extraction omitted them); those are reported as no signal only where no other signal exists, and stars may exist.
