# Faster decoding: recent papers for a small local inference engine (researched 2026-12-26)

## Which recent papers are the most noticed, and what would the engine get from each?

### Takeaway
The only items with strong popularity or adoption are DSpark (in llama.cpp and vLLM, DeepSpec repo about 7.4k stars), LiLiCorr (in llama.cpp), SpecPilot (242 stars, tested on Muse-Glimmer-30B) and BlockPilot (63 upvotes); most other useful papers have little or no popularity signal. For the recurrent hybrid 35B MoE, the relevant line is DASH, SpecLA, Twig/Bole and Uno-on-Qwen3.8, all measured on datacentre GPUs, none on an RTX 3060.

"Exact" below means the authors state output matches the target (greedy) or its distribution; batched verification can still flip floating-point near-ties. Effort (S/M/L) is my estimate, not from the papers. All arXiv URLs were opened through the Firecrawl research reader or metadata tool. None are in the already-known ID list.

### Cited Findings

#### A. Already in llama.cpp, or directly about Muse Glimmer

1. **DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation** (Jul 2026), https://arxiv.org/abs/2607.05147
   - Plain: a parallel block drafter with a small left-to-right head that also predicts how far to verify.
   - Gets: `--spec-type draft-dspark` in llama.cpp; currently only Qwen3-backbone drafts — [llama.cpp speculative.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)
   - Paper reports 60-85% faster per-user speed than MTP-1 in DeepSeek-V4 serving (server scale) — [arXiv](https://arxiv.org/abs/2607.05147)
   - Exact: yes (speculative verification). Effort: S if a DSpark draft exists for the model, L if one must be trained.
   - Popularity: 55 HF upvotes ([HF](https://huggingface.co/papers/2607.05147)); DeepSpec repo 7,375 stars, 711 forks ([GitHub](https://github.com/deepseek-ai/DeepSpec)); llama.cpp ([docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)) and vLLM ([model card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-DSpark)).

2. **LiLiCorr: Lightweight Likelihood Correlation of Parallel Drafts** (Aug 2026), https://arxiv.org/abs/2608.20530
   - Plain: a tiny scorer picks a coherent path through the DFlash drafter's top-k candidates.
   - Gets: `draft-lilicorr` in llama.cpp — [docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)
   - Acceptance length +7 to 19% over DFlash, head costs about 3% of block latency (Qwen3 4B/8B, H100) — [arXiv](https://arxiv.org/abs/2608.20530)
   - Exact: yes. Effort: S with a matching checkpoint, L to train.
   - Popularity: 1 HF upvote ([HF](https://huggingface.co/papers/2608.20530)); adopted in llama.cpp ([docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)).

3. **SpecPilot: Autonomous Algorithm Discovery and Systems Optimization for Speculative Decoding** (Nov 2026), https://arxiv.org/abs/2611.02501
   - Plain: coding agents tune a speculative decoding stack per deployment (trees, two-level verification, a lossless 12-bit weight format).
   - Results: speedup over AR raised from stock 4.46x to 10.87x (one request) with no training; evaluation includes Muse-Glimmer-30B with a DFlash2 drafter on RTX PRO 6000 (2.21x gain over stock) — [arXiv](https://arxiv.org/abs/2611.02501)
   - The 12-bit "W12" format grew the KV pool 2.54x on Muse-Glimmer-30B and its kernel beat cuBLAS by 1.18-1.68x on RTX PRO 6000 — [arXiv](https://arxiv.org/abs/2611.02501)
   - Gets: ideas for best-first draft trees and 12-bit lossless weights; code public. Exact: yes (authors: lossless, token-checked). Effort: M (trees), L (W12 kernels).
   - Popularity: 242 stars, 14 forks ([GitHub](https://github.com/StargazerX0/SpecPilot)); 20 HF upvotes ([HF](https://huggingface.co/papers/2611.02501)).
   - llama.cpp's `draft-dflash2` exists (blog-based, no arXiv ID cited) — [docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)

4. **Arbora: Candidate-Aware Mixture of Speculators for Block Diffusion Drafters** (Nov 2026), https://arxiv.org/abs/2611.38735
   - Plain: keeps a frozen DFlash2 drafter but verifies a tree of its best paths, ranked by a learned scorer.
   - +25.5% accept length, +21.6% throughput over DFlash2; code released — [arXiv](https://arxiv.org/abs/2611.38735)
   - Exact: yes. Effort: M (train a small scorer, tree verify). Popularity: no popularity signal found (HF page not checked).

#### B. Recurrent / linear-attention hybrid targets (the 35B MoE)

5. **DASH: Drafting from Activations and State of Hybrids** (Dec 2026), https://arxiv.org/abs/2612.38234
   - Plain: the drafter also reads the model's linear-attention recurrent state.
   - Qwen3.8-27B: 7.07 accepted tokens per round vs 4.37 for DFlash2; faster in vLLM and SGLang — [arXiv](https://arxiv.org/abs/2612.38234)
   - Gets: the best-matching drafter design for a GDN hybrid; needs training (5.85B tokens). Exact: yes under greedy (divergences are bf16 near-ties per authors). Effort: L.
   - Popularity: no popularity signal found.

6. **SpecLA: Efficient Speculative Decoding for Linear-Attention Models** (Jul 2026), https://arxiv.org/abs/2607.16673
   - Plain: verifies draft chains/trees on recurrent layers and recovers the accepted state from compact factors instead of snapshots.
   - Up to 1.70x over AR (GDN-1.3B, H100); in its controlled study, acceptance p of 0.5-0.6 gave slowdown on the 1.3B pair — [arXiv](https://arxiv.org/abs/2607.16673)
   - Gets: the rollback recipe for a recurrent model. Exact: yes. Effort: L.
   - Popularity: no popularity signal found (HF page shows no upvotes: [HF](https://huggingface.co/papers/2607.16673)).

7. **Twig: Parallel and Memory-Efficient Tree Speculative Decoding for Hybrid-Attention LLMs** (Aug 2026), https://arxiv.org/abs/2608.01651 (the v1 text opened is titled "Bole: Efficient Tree Speculation for Hybrid-Attention Language Models")
   - Plain: verifies all tree nodes through recurrent layers in parallel and keeps only the chosen state.
   - Verification 3.4-7.7x faster in the linear-attention part; transient state memory 82-99x smaller; up to 4.72x AR decode throughput in SGLang on Qwen3.5 models; agent traces in evaluation — [arXiv](https://arxiv.org/abs/2608.01651)
   - Gets: memory-light tree verification. Exact: yes. Effort: L.
   - Popularity: no popularity signal found ([HF](https://huggingface.co/papers/2608.01651) shows no upvotes).

8. **Making Self-Drafting Fast on a Hybrid Model: A Study of Uno on Qwen3.8-27B** (Dec 2026), https://arxiv.org/abs/2612.33910
   - Plain: the model drafts for itself using small LoRA adapters; a half-depth version is faster.
   - One H200, one request: 3.6x AR and 9.6% faster than DFlash2; verifies GDN layers without per-token state; checkpoints and vLLM code released — [arXiv](https://arxiv.org/abs/2612.33910)
   - Exact: yes (greedy). Effort: L. Popularity: no popularity signal found.

9. **SoloSpec: Turning Any LLM into Its Own Diffusion Drafter** (NVIDIA, Dec 2026), https://arxiv.org/abs/2612.23239
   - Plain: a LoRA turns the frozen model into its own block drafter, with no second model or second KV cache.
   - Up to 3.7x AR at batch 1 across dense, MoE and hybrid targets; drafting can use low precision, fewer experts and sparse attention while verification stays exact; released on HF — [arXiv](https://arxiv.org/abs/2612.23239)
   - Gets: saves drafter VRAM, important on 12 GB. Exact: yes. Effort: S-M if a released adapter matches the model, L otherwise. Coverage of the user's two models was not confirmed.
   - Popularity: no popularity signal found ([HF](https://huggingface.co/papers/2612.23239) shows no upvotes).

10. **LinearSpec: Drafting from the Target's Memory** (Dec 2026), https://arxiv.org/abs/2612.02985
    - Plain: the drafter reuses the hybrid model's recurrent states and attention KV instead of its own cache.
    - Matches DFlash on short prompts, 17% faster on 128K page-image documents (Qwen3.5-4B, SGLang, A100) — [arXiv](https://arxiv.org/abs/2612.02985)
    - Exact: yes. Effort: L. Popularity: no popularity signal found (HF page not checked).

#### C. Coding and agent workloads, drafting from context

11. **DraftBridge: Bridging Neural Drafts and Context Reuse** (Dec 2026), https://arxiv.org/abs/2612.23924
    - Plain: uses the neural draft's first tokens to look up matching text in the prompt and splices it into the draft tree.
    - 1.05-3.83x over five existing drafters on code editing; index runs on CPU (<0.3 ms/round); no new training — [arXiv](https://arxiv.org/abs/2612.23924)
    - Exact: yes. Effort: M (needs tree verification). Popularity: no popularity signal found.

12. **Oilbird: Training-Free Speculative Decoding with Keys the Verifier Already Computes** (Aug 2026), https://arxiv.org/abs/2608.03839
    - Plain: besides exact text matches, looks up past positions with similar hidden states.
    - +24-29% accepted length on three lookup drafters; 4.4x AR on API-Bank tool calling vs 2.0x for EAGLE-3 — [arXiv](https://arxiv.org/abs/2608.03839)
    - Exact: yes. Effort: M. Popularity: no popularity signal found.

13. **CoPyro: Feeding Copy Proposals to Parallel Drafters** (Nov 2026), https://arxiv.org/abs/2611.27217
    - Plain: n-gram copies are given to DFlash-style drafters as input hints.
    - Acceptance +2-5% (100K-sample training), about 1-2% for a better-trained DFlash; code "will be released" — [arXiv](https://arxiv.org/abs/2611.27217)
    - Exact: yes. Effort: L (retrain) for a small gain. Popularity: no popularity signal found.

14. **Native Draft Architectures for Speculative Decoding in the Coding Era (Spancast)** (Dec 2026), https://arxiv.org/abs/2612.05048
    - Plain: a non-transformer drafter built for code that drafts branches in parallel.
    - Claims best acceptance and lowest inter-token latency over learned and retrieval baselines across 17 targets; transfers zero-shot to unseen targets — [arXiv](https://arxiv.org/abs/2612.05048)
    - Exact: yes. Effort: L (custom architecture). Popularity: 3 HF upvotes ([HF](https://huggingface.co/papers/2612.05048)), 3 stars.

15. **DLite: History-free Speculative Decoding for Agentic AI** (Oct 2026), https://arxiv.org/abs/2610.23787
    - Plain: the drafter keeps no history cache and relies on the target's hidden states.
    - Up to 70% longer acceptance than DSpark; about 2x end-to-end on SWE-Bench (Qwen3 4B/8B) — [arXiv](https://arxiv.org/abs/2610.23787)
    - Exact: yes. Effort: L (train). Popularity: 22 HF upvotes ([HF](https://huggingface.co/papers/2610.23787)); 56 stars ([GitHub](https://github.com/SJTU-DAI-Sys/DLite)).

16. **TraceSpec: Speculative Decoding for LLM Agents** (Oct 2026), https://arxiv.org/abs/2610.41177
    - Plain: measures where drafting fails inside agent runs and trains the drafter on those states.
    - 12.5-22.6% faster replay than DSpark; code released — [arXiv](https://arxiv.org/abs/2610.41177)
    - Exact: yes (drafter-training change only). Effort: L. Popularity: no popularity signal found.

17. **Grammar-as-a-Drafter** (Nov 2026), https://arxiv.org/abs/2611.28349
    - Plain: tokens that a JSON/tool-call grammar forces are put into the draft and accepted without computing their logits.
    - On Qwen3.5-35B-A3B MTP acceptance 1.99 to 5.31 (JSON benchmark); 2.24x over MTP in vLLM on A100 at batch 1 — [arXiv](https://arxiv.org/abs/2611.28349)
    - Exact: **no**. Output obeys the grammar but tokenization of forced text can differ from grammar-masked decoding — [arXiv](https://arxiv.org/abs/2611.28349)
    - Effort: M. Popularity: no popularity signal found.

18. **ETA: Exit on Tool Arrival in Speculative Agent Loops** (Nov 2026), https://arxiv.org/abs/2611.23239
    - Plain: a side request guesses the tool call early; once it is stable and the result is back, thinking is cut off.
    - 1.13-1.33x faster agent tasks, 24% fewer tokens on one suite — [arXiv](https://arxiv.org/abs/2611.23239)
    - Exact: **no** (truncates reasoning; action quality reported non-inferior). Effort: M (harness level). Popularity: no popularity signal found.

#### D. Drafter tuning and hardware behaviour

19. **BlockPilot: Instance-Adaptive Policy for Diffusion-based Speculative Decoding** (Jun 30, 2026), https://arxiv.org/abs/2606.31315
    - Plain: a small classifier picks the draft block size once per request after prefill.
    - 4.20x speedup, acceptance 5.92 on Qwen3-4B at T=1 — [arXiv](https://arxiv.org/abs/2606.31315)
    - Exact: yes. Effort: S-M. Popularity: 63 HF upvotes, 62 stars ([HF](https://huggingface.co/papers/2606.31315), [GitHub](https://github.com/AMAP-ML/BlockPilot)).

20. **Windowed-MTP: Removing the Full-Context Draft-KV Tax** (Jul 2026), https://arxiv.org/abs/2607.21535
    - Plain: the MTP drafter only looks at the first few and most recent tokens.
    - No training or new kernel; reclaims >99% of draft KV at 1M context; 1.2-1.6x faster than native MTP there (B200). The problem it solves is mostly a long-context one — [arXiv](https://arxiv.org/abs/2607.21535)
    - Exact: yes (up to bf16 near-ties). Effort: S. Popularity: 1 HF upvote ([HF](https://huggingface.co/papers/2607.21535)), 5 stars.

21. **AngelSpec: Real-World High Performance Speculative Decoding** (Tencent, Jul 2026), https://arxiv.org/abs/2607.25852
    - Plain: use an MTP drafter for chat and a block drafter for code/math, and adapt verification depth.
    - 1.98-2.40x AR on an MoE (Hy3-A21B), 10.5-11.8% above DFlash; training framework released — [arXiv](https://arxiv.org/abs/2607.25852)
    - Gets: policy of choosing the drafter per workload. Exact: yes. Effort: M. Popularity: 4 HF upvotes ([HF](https://huggingface.co/papers/2607.25852)).

22. **Lossless but Not Free: Speculative Decoding on Consumer Hardware** (Jul 2026), https://arxiv.org/abs/2607.17283
    - Plain: measurements showing when speculation slows things down.
    - 3 of 5 configurations got slower (draft not faster than the small target, or "parallel" verification run serially on quantized Metal); best 1.61x. Apple laptop, not NVIDIA — [arXiv](https://arxiv.org/abs/2607.17283)
    - Gets: a check to run first (does verify cost stay flat with batch size?). Effort: S. Popularity: no popularity signal found.

23. **Spec-MK: Draft and Target in One Persistent MegaKernel** (Dec 2026), https://arxiv.org/abs/2612.30452
    - Plain: overlaps drafting and verification on one GPU inside one kernel launch.
    - 1.24-1.33x over SGLang, but only on B200 with a 1.7B model — [arXiv](https://arxiv.org/abs/2612.30452)
    - Exact: preserves speculative verification. Effort: L, low priority. Popularity: no popularity signal found (HF page not checked).

#### Context: llama.cpp options usable today
- llama.cpp supports draft-model, EAGLE-3, DFlash, DFlash2, DSpark, LiLiCorr and several n-gram modes; drafts are target-specific for the hidden-state methods, and the `ngram-mod` notes say MoEs need long drafts — [llama.cpp speculative.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)

### Inferences
- Suggested order for this engine: (1) enable existing llama.cpp n-gram / DFlash2 / DSpark / LiLiCorr paths where a draft for Muse Glimmer exists; (2) add context-lookup trees (DraftBridge, Oilbird); (3) for the 35B recurrent MoE, implement state rollback (SpecLA/Twig) before training any drafter.
- On 12 GB cards, drafters without their own KV cache (SoloSpec, LinearSpec, DLite) are attractive, but all numbers come from datacentre or workstation GPUs.
- The project's AGENTS.md names the 35B MoE as Qwen4-35B-A3B (run on Strata) and says Muse Glimmer's fast mode already drafts from repeated text plus a small DFlash2 model, so items 3, 4, 11, 12 and 13 extend an existing path. That the Qwen3.5/3.8 hybrid results carry over to Qwen4-35B-A3B is my assumption.
- AGENTS.md sets the target PC to one RTX 3060 12 GB with 24 GB RAM, so two-GPU ideas are outside the default scope.

### Gaps
- No citation counts were collected; popularity is HF upvotes, GitHub stars and engine adoption only. "No popularity signal found" mostly means the HF paper page returned 403 and no repo stars were checked.
- Adoption in SGLang/vLLM was not systematically checked beyond what is stated.
- No paper found that measures on RTX 3060 class cards, dual consumer GPUs, or FPGA-assisted drafting for these methods.
- Whether released drafters exist for the user's exact 35B MoE, and whether llama.cpp's hidden-state drafters work with recurrent targets, was not verified.
- DFlash2 is documented as a blog post; no arXiv paper was found for it.
- Search coverage is not exhaustive: many Nov/Dec 2026 drafter variants (e.g. SEED, JetSpec++, HeadStart, Wavefront, DNeo) were seen in search results but not read.
