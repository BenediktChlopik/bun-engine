# JEPA ideas for inference of an existing, frozen text LLM (as of 29 December 2026)

Reading guide. **Read** = I read full-text passages. **Abstract** = only the abstract was available, so numbers are the authors' claims without setup details. **Estimate** = my own. StepJEPA (2611.40377) is excluded. No result below was measured on a 6 GB card, a GTX 1660, an RTX 2060 or an RTX 3060.

Overview:

| Idea | Frozen LLM + small add-on? | Really JEPA? | Best number found | Value here |
|---|---|---|---|---|
| LLM-JEPA type losses | No, trains the LLM (full or LoRA) | Yes | 57.3 -> 70.4 % on one synthetic regex task; later audit: null | None for speed |
| Feature-level drafters (DFlash etc.) | Yes | No | DFlash 2.2-3.6x vs MTP 1.8-2.3x, on a B200 | Only real if experts are cheap; must be tested offloaded |
| Expert routing predictor, exact | Yes | No (imitates router logits) | -5 to -14 % time per token; or -38 to -60 % throughput | Doubtful over PCIe; possible for SSD -> RAM |
| Routing predictor used AS routing (Edge0) | Heads + LoRA; changes output | No | +80 to +84 % on a 16 GB M2 reading from SSD | Closest match to the 16 GB RAM / SSD problem |
| Predict hot experts for prompts (PDScope) | Yes, 1-4 MB per layer | No | 2.5-10.3x prefill, whole system, 24 GB cap | Mostly scheduling, not prediction |
| Soft-token context compression | Yes for some (Boa, LatComm) | No (distillation) | CompLLM: up to 4x faster first token at 2x compression | Attacks the right bottleneck, lossy, no Qwen4 weights found |

## 1. LLM-JEPA and other text JEPAs / next-latent prediction

### Takeaway
All of them change how an LLM is trained. None makes a frozen LLM faster or gives it more context; the most direct independent test found no reliable gain.

### Cited Findings
- LLM-JEPA adds a latent prediction loss between paired views (e.g. text and code) to the normal token loss. Llama-3.2-1B on NL-RX-SYNTH, full fine-tuning: 57.29 ± 5.32 -> 70.42 ± 2.36 %; LoRA rank 512: 50.18 -> 72.41 % (read) — [LLM-JEPA, 2509.14252](https://arxiv.org/abs/2509.14252)
- Gains on ordinary Q&A are about one point: NQ-Open 20.12 -> 21.59 %, HellaSwag 69.40 -> 70.51 % (read) — [2509.14252](https://arxiv.org/abs/2509.14252)
- Cost: the authors state about twice the training compute, plus two hyperparameters needing a grid search. With the token loss removed entirely, accuracy is 0 % (read) — [2509.14252](https://arxiv.org/abs/2509.14252)
- Code: github.com/rbalestr-lab/llm-jepa, named in the abstract; repository not opened — [2509.14252](https://arxiv.org/abs/2509.14252)
- DLLM-JEPA works on masked-diffusion LLMs, not autoregressive ones: 33 % fewer training FLOPs than LLM-JEPA, up to +18.7 points on GSM8K with LLaDA-8B (abstract) — [2606.00091](https://arxiv.org/abs/2606.00091)
- JEPA-Reasoner is a separately trained 0.9B model, compared with a same-data baseline; not an add-on (abstract) — [2512.19171](https://arxiv.org/abs/2512.19171)
- HiLP (hierarchical latent prediction) is a pre-training loss, positioned against MTP and "NextLat". It claims more efficient speculative decoding, but the abstract has no number (abstract) — [2608.05806](https://arxiv.org/abs/2608.05806)
- VL-JEPA predicts text embeddings and decodes only when needed: 2.85x fewer decoding operations at similar performance. It is its own vision-language model, not a text LLM add-on (abstract) — [2512.10942](https://arxiv.org/abs/2512.10942)

### Inferences
- Not usable with frozen Qwen4. A LoRA on a 35B MoE with a doubled training cost is not realistic on one 12 GB card (estimate).
- HiLP is the only text-JEPA-like work found with a stated link to speculative decoding, and it needs pre-training.

### Gaps
- HiLP full text and numbers: fetch refused. NextLat itself was not looked up.

## 2. Speculative decoding by predicting hidden states or latents

### Takeaway
Drafters with a frozen target work and exist for Qwen MoE, including a third-party DFlash2 for Qwen4-35B-A3B. They are not JEPA, and all gains found are for models fully in fast memory.

### Cited Findings
- **DFlash for Qwen3.6-35B-A3B** (z-lab, 0.4B parameters, Apache-2.0, SGLang). Developer's measurement on one B200, one request: 2.24-3.61x over no speculation; best MTP setting 1.81-2.26x. Accept length at block 16: 5.1-7.6, against 5.1-6.8 for 15-step MTP (read) — [model card](https://huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash)
- **DFlash2 for Qwen4-35B-A3B**, attributed to RadixArk. Independent blog measurement, DGX Spark (128 GB unified), vLLM, NVFP4 (read) — [ai-muninn](https://ai-muninn.com/en/blog/dgx-spark-qwen4-35b-a3b-vllm-dflash2)
  - No speculation about 64-70 tok/s; DFlash2 99.0 on news, 73.5 Chinese, 79.6 English, 175.2 code.
  - Against Qwen's updated MTP (7 December, 2 draft tokens), second box: code 171.8 vs 111.2; English 83.4 vs 83.5; Chinese 87.4 vs 85.2; news 95.3 vs 88.2.
  - Extra accepted tokens per step: 1.683 (DFlash2, up to 7 proposed) vs 1.212 (new MTP).
- ChainFlow drafts by flow matching over the target's hidden states: +39 % over EAGLE-3 and +11 % over DFlash in vLLM on Qwen3.5 models; authors say code and drafters are open (abstract) — [2611.08669](https://arxiv.org/abs/2611.08669)
- Smallest trainable head found: an MLP on the frozen target's hidden state predicting 1-3-word phrases. Qwen3-4B, one A5000, batch 1, versus HuggingFace generate(): 21.94M parameters give 2.39x GSM8K, 1.54x MT-Bench; a 3.43M head keeps 92.3 % of the larger head's GSM8K tokens per pass. Output equals greedy decoding (abstract) — [2611.12464](https://arxiv.org/abs/2611.12464)
- Long context: released short-context drafters can run unchanged up to 2M tokens if their attention window is bounded and positions re-based (abstract) — [2610.20865](https://arxiv.org/abs/2610.20865)
- Speculation with offloaded experts: SP-MoE uses the draft phase to prefetch experts; 1.07-3.5x faster per token than prior methods (abstract) — [2510.10302](https://arxiv.org/abs/2510.10302)

### Inferences
- "JEPA-like" is a loose label here. These drafters use the target's hidden states and are judged by token acceptance; no paper found presents an explicit JEPA drafter.
- With experts on the CPU, checking k drafted tokens costs up to k times the expert work, minus overlap. The B200/Spark factors therefore do not transfer; the project's own MTP result (+0 to +16 %, repo note) fits this (estimate).
- Code is where DFlash2 clearly beats new MTP (about 1.5x); for plain text it is a tie. A 0.4B-class drafter would also take VRAM away from experts (size of the Qwen4 drafter unknown).
- A phrase-type head of 3-22M parameters is plausible to train on a 12 GB card from hidden states saved by the engine (estimate; untested on MoE).

### Gaps
- No measurement found of DFlash/EAGLE/ChainFlow with CPU-offloaded experts on small cards.
- Link, size and licence of the Qwen4 DFlash2 drafter not verified. Training cost of DFlash not stated on its card.

## 3. Predicting MoE expert routing ahead

### Takeaway
Routing is predictable (about 90 %) with a small trained network and a frozen model, but over PCIe with one user this buys little or does harm. It pays where load latency, not bandwidth, is the limit, as in SSD streaming. The predictors imitate the router; none found is a JEPA.

### Cited Findings
**Positive, exact or near-exact model**
- "Speculating Experts": the current residual stream plus a per-layer default vector predicts next-layer experts without training. A trained 17M-parameter network reaches about 90 % average hit rate on Qwen3-30B-A3B after 4M tokens, trained by KL against the real router (read) — [2603.19289](https://arxiv.org/abs/2603.19289)
- Its gain is 5-14 % less time per token. Copying is 84-88 % of token time and compute 8-13 %, and that compute share is the ceiling. Cards: A6000, A100, GH200, batch 1. Executing wrong guesses degraded Qwen3-30B on GSM8K/AIME24 because early layers are hard to predict (read) — [2603.19289](https://arxiv.org/abs/2603.19289). Code named: github.com/axonnai/yalis, branch offload_prefetch (not opened)
- **PDScope** (prompt and decode treated separately): per-layer predictors of 1.2-4.2 MB, 0.12-0.48 ms. Top-6 hit rate 92-97 % for Qwen, but counted with a ±2 rank tolerance. Trained offline on 16 % of ShareGPT (read) — [2610.39216](https://arxiv.org/abs/2610.39216)
- PDScope whole system: 2.5-10.3x prefill and 2.1-6.1x decode over existing systems, GPU memory capped at 24 GB. Asynchronous I/O alone gives 1.67-1.88x in prefill; predictor plus scheduler together 1.39-2.06x. Its advantage also holds on a V100 with PCIe 3.0 (read) — [2610.39216](https://arxiv.org/abs/2610.39216)
- SeqMoE predicts several layers and steps ahead as sequence modelling: 96.97 % hit rate and 80.22 % of full-load speed, with 45 % of experts resident (abstract) — [2609.12978](https://arxiv.org/abs/2609.12978)

**Edge0: the prediction replaces the router** (read) — [2609.18063](https://arxiv.org/abs/2609.18063)
- Base Qwen3.6-35B-A3B, 40 layers x 256 experts, d_model 2048: same shape as this project's Qwen4 model.
- A head per layer predicts layer N+1's routing from layer N's state at the previous token. Input 2560 (state + two expert one-hots), hidden width 512, 33 heads.
- 16 GB MacBook M2, weights not fitting in RAM, on-demand -> with prediction: 1.8 -> 3.3 tok/s (8 experts), 3.5 -> 6.4 (4 experts), 4.8 -> 8.6 (2 experts). Bytes read stay nearly equal; the gain is hidden load latency.
- Mac mini M4 Pro 24 GB: about 20 tok/s in 3 GiB, but 19.9 tok/s with the predictor switched off. The gain vanishes on fast storage with warm caches.
- Quality vs fp16: average 79.2 vs 83.2; AIME 86.6 vs 92.7. This includes int4 and only 4 experts per token.
- Heads alone gave collapsed, repetitive text. A LoRA trained on about 2 million rows plus on-policy distillation was needed.
- Prefill loads whole layers; the authors say there is nothing to predict there.
- Only an MLX (Apple) backend exists; CUDA is planned structure, not code. Apache-2.0 framework and weights are named in the paper: github.com/Edge0-AI/Edge0.

**Negative**
- **WiSP** (Nokia), Qwen3-30B-A3B, RTX 3090, PCIe 4.0, one user: turning prefetch on cut decode by 38-60 % (5.47 -> 3.37 and 6.94 -> 2.79 tok/s) and made the first token 1.6-1.9x slower. PCIe is already full. Only 44-48 % of a layer's top-8 experts repeat between adjacent tokens. Its predictor was a simple co-activation table, not a trained network (read) — [2606.21868](https://arxiv.org/abs/2606.21868)
- WiSP's positive result is caching: paging only used experts gives up to 2.0x over static layer offload (read) — [2606.21868](https://arxiv.org/abs/2606.21868)
- Bevy: prefetching can hurt once a GPU expert cache exists, since the remaining misses are the hard-to-predict ones. It interleaves several requests instead: up to 3.46x over llama.cpp, 1.55x over the best prefetching baseline (abstract) — [2611.04794](https://arxiv.org/abs/2611.04794)

### Inferences
- The findings agree: prediction cannot add bandwidth. It helps when it hides latency (SSD) or picks which experts stay resident.
- For this project, computing cold experts on the CPU avoids the copy altogether, so PCIe prefetch while writing is unlikely to help. SSD -> RAM read-ahead under the 16 GB cap is the case closest to Edge0's gain (estimate).
- An exact variant is possible: use predictions only as read-ahead hints and keep the true router. Output stays identical and no LoRA is needed; wrong guesses cost only extra reads. Edge0 did not measure this variant.
- For prompts, large pieces touch most experts of a layer, so "which experts" matters less than ranking them by token count and overlapping copies. PDScope's ablation points to asynchronous copying first.
- Training heads of about 1.4M parameters each (about 48M for 33) fits a 12 GB card if the engine exports hidden states and router choices (estimate). Edge0's LoRA stage does not look feasible there.
- A JEPA version (predict the next hidden state, then apply the real router) is conceivable, but the routing target is known exactly, so direct router distillation is the simpler and better-matched loss.

### Gaps
- No published measurement on 6 GB cards or for Qwen4. PDScope code availability not found. Edge0 repository and Bevy full text: fetch refused, so contents and any training code are unverified.

## 4. Context / prompt compression through latents

### Takeaway
Frozen-target compressors exist and attack the prompt-reading bottleneck directly, but they are lossy, trained per target model, and no Qwen4-35B-A3B weights were found. They are distillation or autoencoding, not JEPA.

### Cited Findings
All from abstracts:
- **Boa**: a Mamba compressor feeds a frozen LLM, trained by matching next-token distributions. Up to 16x compression, about ten times faster than Transformer compressors, meant to run per query — [2610.33006](https://arxiv.org/abs/2610.33006)
- **CompLLM**: compresses segments independently, so they can be cached and reused. At 2x compression, up to 4x faster first token and half the KV cache, with comparable quality on long Q&A — [2509.19228](https://arxiv.org/abs/2509.19228)
- **LatComm**: frozen encoder LLM and a different frozen receiver, joined by trained cross-attention. On QuALITY 57x less receiver input and 3x faster answers; quality is reported against single-vector baselines, not full text — [2610.26840](https://arxiv.org/abs/2610.26840)
- **Latent Context Compilation**: a throwaway LoRA per context yields buffer tokens for a frozen Llama-3.1-8B at 16x. Each context needs its own optimisation — [2602.21221](https://arxiv.org/abs/2602.21221)
- **Coca-Cola**: compresses agent tool output into latent tokens: 70-89 % fewer tokens, 24-56 % less run time, on four search-QA sets — [2611.06500](https://arxiv.org/abs/2611.06500)
- **LCLM**: 0.6B encoder + 4B decoder at 4x/8x/16x, trained on nearly 400B tokens per model, so far beyond this project — [2606.09659](https://arxiv.org/abs/2606.09659)

### Inferences
- If n-fold fewer tokens reach the MoE, prompt time falls by up to about n, minus compressor time (estimate). This is the largest theoretical lever here for reading.
- Training needs gradients through, or at least many output distributions from, the 35B target. Gradients through an offloaded 35B MoE on 12 GB are likely impractical (estimate).
- Risk is highest for code, numbers and exact quotes. Loss-free reuse of the KV cache for repeated prefixes should come first (engineering judgement).

### Gaps
- Quality loss versus full text is not quantified in the abstracts. No MoE target of the 35B class found. LCLM full text: fetch refused.

## 5. Honest negative evidence, and what is only called JEPA

### Takeaway
The strongest direct test of JEPA losses on an LLM is a null result, and theory shows a perfect latent loss need not keep the useful information.

### Cited Findings
- **JEPA audit**: 22 auxiliary losses on Llama-3.2-1B with LoRA, on the same type of regex task as LLM-JEPA. Best single gain +2.53 points; none survives multiple-testing correction. Full fine-tuning, 5 seeds: +0.04 (p = 0.96) and +0.52 points (p = 0.28). Hidden geometry changed, task accuracy did not (abstract) — [2605.15394](https://arxiv.org/abs/2605.15394)
- This conflicts with LLM-JEPA's +13 points on NL-RX-SYNTH — [2509.14252](https://arxiv.org/abs/2509.14252). The full-tuning null concerns one "decoder-visible" JEPA loss, so it is not an exact replication.
- LeJEPA's SIGReg in LLM pre-training (110M parameters, 10B tokens): hidden states became more uniform, but the effect did not reach the KV cache, and the retrofits tested on a frozen trunk failed to reproduce the cache effect (abstract) — [2607.17019](https://arxiv.org/abs/2607.17019)
- Constructed counterexamples: globally optimal JEPA/LeJEPA codes can reach 1 % accuracy where the input permits 99 % (abstract; a mathematical worst case, not an experiment) — [2612.26987](https://arxiv.org/abs/2612.26987)
- Outside text, JEPA pre-training for time series helped some backbones and hurt others (abstract) — [2609.31680](https://arxiv.org/abs/2609.31680)

### Inferences
Two tests for the label: is the target a learned latent, and is collapse a risk?
- Router predictors: fixed target (router output) -> ordinary distillation.
- DFlash, phrase heads: token targets -> ordinary drafting. ChainFlow: transport over the target's hidden states -> generative feature modelling.
- Soft-token compressors: output-distribution matching or reconstruction -> distillation / autoencoding.
- With a frozen LLM the target latents cannot collapse, so JEPA's special machinery (EMA teacher, SIGReg) has no job. What remains is feature regression. That is useful, but not a JEPA advantage.

### Gaps
- I found no paper showing a JEPA loss beating plain distillation for draft, routing or compression on a frozen LLM. Limited search, so absence is not proof.

## 6. What this suggests for the project

### Takeaway
Nothing JEPA-specific is worth building for text inference now. Two related, cheap checks are.

### Cited Findings
- Basis: SSD latency gain in [Edge0](https://arxiv.org/abs/2609.18063); PCIe negative result in [WiSP](https://arxiv.org/abs/2606.21868); Qwen4 drafter measurements at [ai-muninn](https://ai-muninn.com/en/blog/dgx-spark-qwen4-35b-a3b-vllm-dflash2).

### Inferences
1. **Offline routing test, no engine change to output**: log hidden states, routing and SSD waits; test whether "apply the next router to the current state" and a small head predict the experts that miss RAM. Stop if misses are not predicted much better than by frequency, or if SSD waiting is a small share of token time.
2. **DFlash2 vs updated MTP with offloaded experts**, on code first. Stop if extra expert work eats the gain. Also check whether the engine's MTP weights predate Qwen's 7 December update.
3. Leave aside: LLM-JEPA losses, PCIe prefetch while writing, self-trained context compressors.

### Gaps
- All transfer to GTX 1660 / RTX 2060 / RTX 3060 is untested.

## Method and access notes
- About 19 web calls. Firecrawl credits ran out midway. Four WebFetch calls were refused by the permission layer and not retried: github.com/Edge0-AI/Edge0, arxiv.org/abs/2608.05806, arxiv.org/html/2606.09659, arxiv.org/html/2611.04794.
- IDs and titles come from the paper index. Papers marked "abstract" were not opened in full. No code was downloaded or run.
