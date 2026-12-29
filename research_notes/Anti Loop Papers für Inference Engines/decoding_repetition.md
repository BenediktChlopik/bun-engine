# Decoding-Time Repetition Loops: Causes, Detection, Breaking (no retraining)

Research date: 29 December 2026. Dates are the arXiv month from the ID unless noted otherwise.

**Evidence labels**
- **[READ]** = paper body opened. The reading went through a fetch tool that returns an extract, so check table numbers in the paper before quoting them as exact.
- **[ABSTRACT]** = only the abstract was read (body blocked by a rate limit, or not opened).
- **[ISSUE]** = user report on GitHub/Hugging Face, not a controlled measurement.

**Needs** column: T = token history only, L = logits, H = hidden states, P = trained probe, KV = cache access, W = one-time weight edit.

## What causes repetition loops, and do low-bit quantization, pruning or MoE make them more frequent?

### Takeaway
Loops start when the model lands in a state with no clear next step. They then lock because repeated text raises its own probability and truncation (top-p, min-p) deletes the exit. Uncalibrated 3-bit and heavy pruning clearly raise loop rates; the damage is in loop *entry*, not in stronger self-reinforcement. Good calibrated or dynamic low-bit quants are much better. No controlled loop measurement for Qwen4-35B-A3B at IQ3_XXS was found.

### Cited Findings

**Mechanism**
- Self-reinforcement: the more often a sentence is repeated in the context, the higher the probability of repeating it again; sentences with high initial probability reinforce more strongly. [ABSTRACT], 2022-06 — [Learning to Break the Loop / DITTO](https://arxiv.org/abs/2206.02369)
- **Truncation locks the loop.** Under top-p with threshold > 0.5 a position is locked exactly when the loop token's raw probability reaches the threshold. In the last ten repetitions, the share of locked units over 11 open models was: pure sampling 0%; top-p 0.9 71-100%; **min-p 0.1 85-100%**; temperature 0.7 before top-p 89-100%; presence penalty 1.0 19-100%; windowed frequency penalty 0.5 15-99%; full-context frequency penalty 0%; DRY 0-2%. Temperature 0.7 moves lock onset from repetition 10-13 to 4-6. [READ], 2026-10, v2 3 Nov 2026 — [When Do Repetition Loops Lock?](https://arxiv.org/html/2610.24715)
- Low temperature in reasoning models: greedy loop rates (a 30-gram occurring at least 20 times) were R1-Distill-Qwen 1.5B 76%, 7B 49%, 32B 37%; R1-Distill-Llama-8B 54%; Phi-4-reasoning 43%; QwQ-32B 4%. Larger models loop less, distilled students more. Higher temperature reduces loops but leaves outputs longer than needed; the authors call it a stopgap. No repetition penalty, quantization or MoE tested. Code: github.com/microsoft/llm-looping. [READ], 2025-12 — [Wait, Wait, Wait...](https://arxiv.org/html/2512.12895)
- Repetition neurons: deactivating them cuts repetitive samples by up to 25% (35% tuned); authors attribute roughly 30% of the problem to them, about 70% stays unexplained. Perplexity degrades moderately. Gemma-2B, Pythia-2.8B, LLaMA-3.2-3B, LLM-jp-1.8B. [READ], 2024-10 — [Repetition Neurons](https://arxiv.org/html/2410.13497)
- Induction heads dominate the output logits during repetition and shut out other heads. [ABSTRACT], 2025-05 — [Induction Head Toxicity](https://arxiv.org/abs/2505.13514)
- Counter-evidence: only repetition induced by in-context copying uses a dedicated head network; naturally occurring repetition has no defined circuit and attends to low-information tokens (fallback behaviour). [ABSTRACT], 2025-04 — [Repetitions are not all alike](https://arxiv.org/abs/2504.01100)
- Drift/merge view: two time scales measured from prompts explain 93.8% of the variance in mean log collapse time over 16 models. The proposed fix is fine-tuning. [ABSTRACT], 2026-12 — [Drifting and Merging](https://arxiv.org/abs/2612.30866)

**Hybrid recurrent layers (Gated DeltaNet; same layer family as Qwen4-35B-A3B)**
- Qwen4-35B-A3B combines Gated DeltaNet linear attention, sparse attention, a 256-expert MoE, an n-gram embedding table and an MTP head. [ABSTRACT], 2026-12 — [Qwen4-35B-A3B on One H100](https://arxiv.org/abs/2612.17856)
- **Recurrent memory that is too long feeds loops.** In Qwen3.5-2B/4B/9B, one scalar per recurrent head sets the decay rate. Halving the decay rate (kappa 0.5) raised looping traces in the 2B model from 13 to 87 on MATH-Dev and from 47 to 455 on GSM8K. [READ], 2026-11 — [Forget Faster, Think Shorter](https://arxiv.org/pdf/2611.40077)
- Doubling the decay rate on all heads (kappa 2) shortened thinking by 11.7-18.6% on held-out MATH-500 with no detected accuracy loss, but **barely changed loop counts** (13 to 14 and 47 to 65). — [same paper](https://arxiv.org/pdf/2611.40077)
- A selective edit of only four Gated DeltaNet head scalars, chosen by a rule from the base model alone, raised MATH-500 accuracy by about 14 points in 2B, 4B and 9B models without hurting copying. Under forced termination the gain stayed detectable in only one of four settings. The alternative "escape" edit (hijacking a late loop-detecting MLP neuron) **halves verbatim copying** and did not transfer. [ABSTRACT], 2026-12 — [Beyond Loop Escape](https://arxiv.org/abs/2612.19633)

**Quantization**
- **Best controlled study.** 84 compressed variant-task combinations on six reasoning models: severe compression (3-bit or 50% sparsity) raised non-termination in 48 of 49 combinations. Uncalibrated 3-bit (RTN) and pruning produce periodic loops, and doubling the budget resolves only 1% of them. Calibrated GPTQ 3-bit mostly produces long traces *without* a loop. "Compression does not make repetition more self-reinforcing": compressed models start loops from states the dense model leaves. [READ], 2026-12 — [How Compression Breaks Long Chain-of-Thought](https://arxiv.org/html/2612.11997)
  - Qwen3-4B, MATH, 16k budget, truncated traces: dense 4.5%, RTN 4-bit 7.6%, GPTQ 3-bit 38.0%, RTN 3-bit 77.4%. Loop share of errors: RTN 3-bit 0.87, GPTQ 3-bit 0.05.
  - Real llama.cpp formats, MATH-500 accuracy, Qwen3-4B: Q3_K_S 0.890, Q3_K_M 0.903, Q2_K 0.792, **IQ1_S 0.000** (0.999 unfinished). Qwen3-1.7B: Q3_K_S 0.683, Q2_K 0.417. IQ3_XXS was not listed.
  - Code: Qwen3-4B HumanEval dense 0.944, GPTQ 3-bit 0.387, RTN 3-bit 0.030.
  - What helps: longer calibration (GPTQ 3-bit, 512 to 2,048 tokens: 0.575 to 0.723). At equal memory, a calibrated 4-bit larger model beats every 3-bit variant.
- 3-bit GPTQ Qwen3-4B hits the length limit in 97.6% of responses at temperature 0.3 and 83.7% at 0.6, against 5.5% and 2.6% for BF16; the text says reasoning collapses into repetition. Fix in the next section. [READ], 2026-11 — [TempQuant](https://arxiv.org/html/2611.22128)
- 2-bit GPTQ: loop rate 90.2% for Qwen3-8B, 18.0% for Qwen3-32B. [READ], 2026-06 — [Extreme Low-Bit Inference in Reasoning Models](https://arxiv.org/html/2606.02011)
- 3-bit AWQ raised "overthinking" errors on MATH-500 from 19 to 139; loops were not measured separately. [READ], 2026-05 — [Quantized Reasoning Models Think They Need to Think Longer](https://arxiv.org/pdf/2606.00206)
- AWQ int4 on Qwen3-8B flattens individual token distributions while making the meanings more repetitive. No significant content effect at 14B and 32B. [ABSTRACT], 2026-09 — [Quantization Amplifies Determinism](https://arxiv.org/abs/2609.07901)

**MoE and expert pruning**
- **A large MoE at 2-bit dynamic quantization did not loop.** Ornith-1.5-122B: unpruned UD-IQ2_XXS 0 loops in 120 problems, unpruned UD-Q4_K_XL 0 loops. After pruning experts from 256 to 64 per layer: 44 of 120 hit the limit, all 44 in verbatim loops. The authors blame pruning, not 2-bit. [READ], 2026-11 — [Reasoning Again with a Quarter of the Experts](https://arxiv.org/pdf/2611.20419)
- Heavily pruned MoE coding models "collapse into repetition" when running freely while teacher-forced perplexity stays low, so perplexity does not reveal the problem. [READ], 2026-07 — [Half the Experts, All the Code](https://arxiv.org/pdf/2607.16721)
- Pruning in general amplifies loops at almost unchanged perplexity; persistence depends on the probability mass left for plausible alternatives. The fix there is fine-tuning. [ABSTRACT], 2026-08 — [FOCUS & RePAIR](https://arxiv.org/abs/2608.26676)
- Sparse against dense: an instruction-tuned MoE (Mixtral-8x7B) was as stable across temperatures as a dense model; instruction tuning mattered, not sparsity. This measured output stability on arithmetic, not loops. [ABSTRACT], 2026-01 — [Reliability Under Randomness](https://arxiv.org/abs/2601.00942)
- Qwen3.6-35B-A3B (Q4_K_M) looped in 9 of 200 generations (4.5%), against 15.6% for Qwen3-4B with the same sampler and prompts. [READ] — [When Do Repetition Loops Lock?](https://arxiv.org/html/2610.24715)
- On loop-provoking enumeration prompts Qwen3.6-35B-A3B NVFP4 looped in 72 of 285 (25.3%); presence penalty 1.5 lowered this to 30 (10.5%). Model card, judged by an LLM, no date given; the remedy offered is a fine-tune. — [AntiLoop model card](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-AntiLoop-NVFP4)

**Vendor guidance for this exact model**
- Unsloth, page updated 28 Dec 2026: thinking mode temperature **1.0**, top-p 0.95, top-k 20, min-p 0, presence penalty 0, repetition penalty 1.0. For the *smallest* quants (UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS) it warns of loops and uses **min-p 0.01 and presence penalty 1.5**. UD-IQ3_XXS is not in that loop-prone list. No measurements given. — [Unsloth Qwen4-35B-A3B](https://unsloth.ai/docs/models/qwen4-35b-a3b)

### Inferences
- For IQ3_XXS the most likely failure is entering a loop from a degraded state, so detection plus a redraw should pay off more than a stronger permanent penalty.
- Running a coding agent at low temperature (0.2-0.6) is a loop risk for a 3-bit model specifically. The vendor's 1.0 fits the TempQuant and compression-study data.
- The recurrent-decay results make Gated DeltaNet decay scalars a plausible model-side knob for Qwen4, but this was tested only on Qwen3.5 up to 9B, and the two papers disagree on whether faster decay reduces loops (all heads: no; four selected heads: accuracy up, with the abstract crediting such edits with ending or preventing loops).

### Gaps
- No paper found that measures loop rate for Qwen4-35B-A3B or for IQ3_XXS.
- No controlled MoE-against-dense comparison of loop rate at the same bit width found.
- "Beyond Loop Escape": body not readable (rate limit three times; GitHub repo fetch blocked). Head-selection rule and scalar values are therefore missing.

## Which decoding-time methods exist, what do they cost, and which help or harm coding and reasoning?

### Takeaway
The most useful new item is a **count term** that closes a proven blind spot in DRY; used *instead of* DRY's length term it kept benchmark accuracy, while DRY itself cost 2.5 to 14.2 points on math reasoning. The second is a cheap near-periodic loop detector followed by a **redraw** or forced answer. Multiplicative repetition penalty is clearly harmful for JSON and code.

### Cited Findings

**Overview**

| Method | Needs | Cost | Main measured effect | Code |
|---|---|---|---|---|
| Count term / DRY-C (2026-10) | T+L | ~5% slower than DRY (100.4 vs 105.6 tok/s) | loops at length limit 150 to 0 in 1,800 | no link found |
| LZ penalty (2025-04, rev. 2026-08) | T+L | 0.03-0.55% throughput | near-zero loops at temperature 0 | none found |
| Shift-match detector + close thinking (2026-12) | T | 1.9 ms CPU per check, every 256 tokens | 29-64% fewer tokens, accuracy +0.04-0.17 | none found |
| Tail-match stop + redraw (2026-11) | T | string compare every 256 chars | 89 to 104 of 130 solved | promised later |
| Loop rescue (2026-06) | T | small; rerun is expensive | 17.2% to 74.2% MATH-500 at 2-bit | yes |
| TempQuant, global (2026-11) | L (offline) | none at runtime | 33.8% to 51.0% MATH at 3-bit | none found |
| WordSaladChopper (2025-11) | H+P | ~5 ms per paragraph, can run async | length -25 to -57% | yes |
| PREWARN probes (2026-11) | H+P | no extra forward pass (frozen probe) | alarm 137-232 tokens before onset | yes |
| LoopGuard (2604) | T+L+KV | O(256) per step; no timing given | loop rate 100% to ~1.5% | none found |
| TRC (2026-09) | H | not visible | loop rate -57% on average | none found |
| RMR (2026-05) | KV | every 10 steps; no timing given | non-collapse 8% to 56% at T 0.7 | yes |
| RPG grammar penalty (2025-05) | T+L+grammar | O(n log n) detection | HumanEval 0.301 to 0.325 | yes |
| Antislop backtracking (2025-10) | T+L+rollback | -69% to -96% throughput (worst case) | not a loop benchmark | yes |

**A. Penalties beyond DRY**

- **DRY's blind spot and the count term** [READ] — [When Do Repetition Loops Lock?](https://arxiv.org/html/2610.24715)
  - DRY's sequence breakers (newline, colon, quote, asterisk) reset the match, so a loop made of short breaker-free runs gets only a bounded penalty. Units with a longest run of 6 tokens stayed locked 61% of the time under DRY, with 8 tokens 0.2%. All 199 loops that survived DRY in llama.cpp had runs of 7 or fewer. Structured text (JSON, lists) is where this happens and where loops are most common (21% and 16% of structured prompts, against 0% and 7% of prose).
  - Count term: penalty = lambda * b_c^(c(v) - c0) once c(v) >= c0. c(v) = how often, within the window, the current last 24 tokens were already followed by token v. Defaults: 24 tokens, c0 = 2, b_c = 3, window 4096. Applied to breaker tokens too. DRY-C takes the maximum of this and the DRY penalty.
  - Effect: 1,800 structured generations on five models: loops 167 to 34, loops at the length limit 150 to 0. Loops that still appear end after a median of 5-6 repetitions. "Count only" left one generation at the limit.
  - **DRY harms reasoning accuracy** (default / DRY / DRY-C): Qwen3-4B GSM8K 94.4 / 91.9 / 92.3; Qwen3-4B MATH-500 **83.0 / 68.8 / 69.4**; Llama-3.1-8B GSM8K 83.4 / 78.3 / 78.3; Llama MATH-500 50.2 / 38.8 / 39.4. *Count only* stayed within -1.0 to +0.2 points of default (all confidence intervals include zero).
  - JSON that parses (45 generations per cell): Qwen3-4B default 26.7%, DRY 31.1%, count only 44.4%; Llama 13.3 / 26.7 / 26.7%. Removing DRY's breakers instead roughly halves JSON validity.
  - Costs: count only loses 4.2-6.5 points of item coverage against DRY on four of five models. Requested verbatim copying falls sharply under DRY and DRY-C. One seed for the reasoning benchmarks. Author affiliation is a school of art and design; no independent replication found. The lambda used for the count term was not clearly stated in the extract.
- **The DRY paper itself** reports no capability loss: AWQ 4-bit Llama-3-70B, MT-Bench 8.95 to 8.97, MMLU 79.2 to 79.1, GSM8K 92.1 to 92.0; suffix extension (SER@4) 0.088 to 0.042; GPT-OSS-120B 0.076 to 0.039. Repetition penalty there cost GSM8K 92.1 to 88.4 and no-repeat n-gram 92.1 to 81.2. Overhead 0.4% at 4K and 2.6% at 128K context. No code benchmark, no speculative decoding. Main evaluation used at most 256 new tokens. [READ], 2026-08 — [Don't Repeat Yourself](https://arxiv.org/html/2608.22761); **contradicted for reasoning traces by** [2610.24715](https://arxiv.org/html/2610.24715)
- **LZ penalty**: adds alpha times the change in LZ77 code length to each logit. alpha 0.15, window 512, buffer 32. Overhead on SGLang: 0.55% (1.5B), 0.14% (7B), 0.03% (32B). Keeps QwQ-32B and R1-Distill-14B usable at temperature 0 with effectively zero degenerate repetition and no loss on GPQA/AIME, where frequency and repetition penalty still looped in up to ~4%. Weak on requested repetition. DRY and quantized models not compared. [READ] — [LZ Penalty](https://arxiv.org/html/2504.20131)
- **RPG** (code only): a grammar automaton finds repeated *structure*, then decays the critical token by 0.9^count. CodeLlama-7B: HumanEval greedy 0.301, RPG 0.325, **repetition penalty 0.092**; MBPP 0.396 / 0.421 / 0.143. Needs a grammar per language; 1,024-4,096 token outputs. Code: github.com/LYC127/RPG. [READ], 2025-05 — [Rethinking Repetition Problems in Code Generation](https://arxiv.org/html/2505.10402)
- **VCM**: scales the penalty by the logit standard deviation and adds a PMI term; claims negligible overhead and better reasoning accuracy at high temperature. Code: github.com/AetherDing/VCM. [ABSTRACT], 2026-06 — [Variance-Calibrated Modulation](https://arxiv.org/abs/2606.22511)
- **Bayesian Repetition Penalty**: a frozen output-layer bias; 2-gram repetition 0.073 to near 0 on one 1.5B model. Weak evidence, and the bias is accumulated by averaging rather than computed per request. [ABSTRACT], 2026-07 — [Bayesian Repetition Penalty](https://arxiv.org/abs/2607.22694)

**B. Penalties that do harm**

- **Multiplicative repetition penalty corrupts JSON.** It branches on the sign of raw logits, whose zero point is arbitrary. On 200 real JSON schemas (Qwen2.5-Coder-7B): validity 0.97 without; 0.955 at 1.1; **0.23 at 1.3**; llama.cpp with its default 64-token window at 1.3: 0.12. Applying it to log-softmax values keeps 0.97 at the same setting but suppresses less, so it must be recalibrated. Subtractive penalties (presence, frequency) do not have the zero-point defect; their JSON effect was not measured. DRY not tested. Also reports that llama.cpp's `--repeat-last-n -1` was clamped to 0 and silently disabled the penalty (issue #25388). Code: github.com/captainpete/repetition-penalty-gauge. [READ], 2026-07 — [Gauge dependence](https://arxiv.org/html/2607.09791)
- In compressed reasoning models a mild repetition penalty of 1.1 *helped*: Qwen3-4B Wanda-50% 0.43 to 0.59, RTN 3-bit 0.18 to 0.29, GPTQ 3-bit 0.58 to 0.63, dense unchanged (MATH). No setting recovered dense accuracy. [READ] — [How Compression Breaks Long CoT](https://arxiv.org/html/2612.11997)
- DRY in tool use, user report on Qwen3.6-35B-A3B in llama.cpp, 18 Jul 2026: DRY 0.75/2.0/2048 with thinking gave 179-334 degenerated names and correct paths in 11% of cases; without DRY 0 and 100%. On a Q4_K_M variant 2-5 and 0% against 0 and 100%. Only a few runs, one user, not confirmed by maintainers. [ISSUE] — [llama.cpp #20837](https://github.com/ggml-org/llama.cpp/issues/20837)
- Penalties can be silently ignored: Ollama's Go runner accepted and discarded repeat/presence/frequency penalties for Qwen3.5 (reported 27 Feb 2026, no fix linked). [ISSUE] — [ollama #14493](https://github.com/ollama/ollama/issues/14493)

**C. Temperature and entropy**

- **TempQuant**: search one temperature/top-p pair that brings the quantized model's token distribution closest to the full-precision one, on a few hundred unlabelled responses. For 3-bit GPTQ Qwen3-4B at requested temperature 0.6 the best pair was **1.01 and top-p 1**. MATH: 23.7% default, 33.8% vendor recipe, 51.0% TempQuant, 53.5% with the presence penalty added; length-limit hits 89.0 / 67.0 / 47.5 / 29.0%. Runtime cost zero. At requested temperature 1.0 it brings nothing on average (38.25 against 37.90). A per-token version adds 18-34% time. Math only, no code. [READ] — [TempQuant](https://arxiv.org/html/2611.22128)
- Temperature on compressed Qwen3-4B (MATH accuracy at 0.3 / 0.6 / 1.0): RTN 3-bit 0.08 / 0.18 / 0.25; Wanda-50% 0.27 / 0.43 / 0.58; the dense model is insensitive (0.933-0.940). [READ] — [How Compression Breaks Long CoT](https://arxiv.org/html/2612.11997)
- Entropic Online Sampling re-solves the temperature per prefix under a cross-entropy budget. Theory plus entropy experiments; no loop or task numbers in the abstract. [ABSTRACT], 2026-10 — [Online Temperature Sampling](https://arxiv.org/abs/2610.15043)

**D. Detect, then act (the most relevant group)**

- **Shift-match detector** — tolerates near-verbatim loops [READ] — [How Compression Breaks Long CoT](https://arxiv.org/html/2612.11997)
  - Rule: the last 2,048 tokens match a copy of themselves shifted by some period p <= 1,024 on at least 90% of positions. Checked every 256 tokens from token 3,072.
  - Action: close the reasoning and allow at most 768 answer tokens.
  - Cost 1.9 ms CPU per check. Detects 0.97-1.00 of looped traces, false positives at most 2.9% of traces; fires on at most 0.16% of dense/mild traces that would have ended correctly. Fires ~1.8k tokens after onset.
  - Effect: 3-bit RTN and Wanda-50% on Qwen3-4B/8B: accuracy +0.04-0.17 with 29-64% fewer tokens; never worse than -0.003 over 67 combinations. But forcing an answer recovers only a median of 20% of the compression loss.
- **Tail-match stop plus redraw** [READ] — [Reasoning Again with a Quarter of the Experts](https://arxiv.org/pdf/2611.20419)
  - Rule: for a period P up to 6,000 characters the last max(5P, 200) characters equal the stretch P earlier; checked every 256 characters. Caught 72 of 74 looping replies, 2 false stops in 360 finished ones.
  - Action: discard and redraw with a **new seed**, up to three draws. Final set (130 problems): 89 to 104 solved by redrawing alone.
  - Presence penalty 1.5 over a 20,480-token window (llama.cpp's default window is only 64) raised solved from 71 to 86 of 120 and cut loops at the limit from 44 to 25.
- **Loop rescue**: a 20-gram occurring at least 4 times within 1,024 tokens. If a parseable answer already exists, commit it; otherwise rerun in FP16. Qwen3-8B 2-bit MATH-500 17.2% to 74.2%, length -92%; Qwen3-32B 65.0% to 73.2%. Most of the gain on the 8B relies on the FP16 rerun. Code: github.com/brain-lab-research/quantized-reasoning. [READ] — [Extreme Low-Bit Inference](https://arxiv.org/html/2606.02011)
- **WordSaladChopper**: a one-layer classifier on the last-layer hidden state at each "\n\n" token. Chops at 2 consecutive flagged long paragraphs and continues with the fixed sentence "I can find a clearer solution if I focus on the core problem." At temperature 0, length -25 to -57%, accuracy between -2.5 and +1.2 points. Catches semantic repetition too. One classifier per model (1,000 traces); accuracy only 78-88% on Qwen3-8B; quantization untested. Code: github.com/wenyaxie023/WordSaladChopper. [READ] — [Word Salad Chopper](https://arxiv.org/html/2511.00536)
- **PREWARN**: linear probes on hidden states alarm a median of 137-232 tokens *before* onset on Apertus-8B and Llama-3.1-8B, but after onset on Mistral-7B, at ~5% false alarms. **No untrained baseline (entropy, n-gram, log-probability) warned much better than chance**, so token/logit signals detect a loop but do not predict it. Probes and code: github.com/swiss-ai/degeneration-probe. [READ] — [Detection Is Not Early Warning](https://arxiv.org/html/2611.16803)
- **LoopGuard**: token diversity and compression ratio over 256 tokens plus a run of top-1 probability > 0.9; on alarm it removes the repeated tail from the KV cache. Loop rate 93.5-100% down to 1.3-2.7%. Only Qwen3-1.7B and Llama-3.2-1B, loop-inducing prompts, no comparison with DRY or penalties. [READ], 2026-04 — [LoopGuard](https://arxiv.org/html/2604.10044)
- **Antislop sampler** (rollback blueprint): on a match, go back to the first token of the pattern, reduce its probability, resample with min-p. Throughput -69% at 1,000 patterns, up to -96% at 8,000. Aimed at stock phrases in creative writing, not loops. Code: github.com/sam-paech/auto-antislop. [READ], 2025-10 — [Antislop](https://arxiv.org/html/2510.15061)

**E. Hidden-state, neuron and feature steering**

- **TRC**: scales selected residual-stream coordinates at one shallow layer. Loop rate -57% on average, mostly on vision-language models under attack prompts; MMLU change within 2 points. Authors say it reduces repetition less than plain no-repeat blocking. [READ, truncated], 2026-09 — [Residual Stream Dynamics](https://arxiv.org/html/2609.38802)
- **SAE feature deactivation**: average repeat score 0.18-0.36 down to 0.10-0.14 on GPT2-small, Gemma-2-2B, Llama-3.1-8B. Needs a sparse autoencoder trained for the model. [READ], 2025-04 — [Repeat Curse](https://arxiv.org/html/2504.14218)
- **RMR**: damps up to 8 dominant directions in the value cache every 10 steps. Non-collapsed texts at temperature 0.7: 8% to 56%. Only long-form prose, no code or reasoning, no penalty comparison, no timing. Extension to state-space models is claimed, not tested. [READ], 2026-05 — [Geometric Regulation](https://arxiv.org/html/2605.00435)

**F. Production report**
- Batch code-interpretation: beam search with early stopping fixed all three loop types, presence penalty only one of three. Beam search multiplies the compute. [ABSTRACT], 2025-12 — [LLM Repetition Problem in Production](https://arxiv.org/abs/2512.04419)
- Rule-based clean-up of finished code (DeRep) raised Pass@1 by 208.3% over greedy across 19 code models. This is post-processing, not a sampler. [ABSTRACT], 2025-04 — [Code Copycat Conundrum](https://arxiv.org/abs/2504.12608)

### Inferences
- **Priority 1: count term, default without DRY's length term.** It needs only token history and logits and targets short-line loops in JSON, lists and code that DRY misses. A rolling hash of the last 24 tokens mapped to follower counts would make it a near-constant-time lookup per token (own design idea; the paper does not describe an algorithm).
- **Priority 2: extend the existing guard.** It requires exact blocks of at most 512 tokens. The shift-match rule also catches loops with a changing number or word, and periods up to 1,024. At 30-70 tokens/s, 256 tokens take about 3.7-8.5 s, so 1.9 ms is negligible.
- **Priority 3: change the action from "stop" to "rewind and redraw".** Rewind to the loop onset, use a new seed with truncation relaxed or the count term active for a short stretch. Papers support redrawing from the start and show that top-p/min-p remove the exit; **rewinding to the onset after a detected loop was not found as a measured method**. A recurrent model needs a saved recurrent state at the rewind point, since that state cannot be cropped like a KV cache.
- **DRY should be off by default for coding agents.** Evidence: accuracy losses in 2610.24715 plus one user report on the predecessor model. The DRY paper's opposite result comes from non-reasoning 70B chat use, so the two do not strictly collide.
- **min-p needs care:** 0.1 locked 85-100% of units. Whether 0.01 is harmless was not measured.
- Hidden-state methods (TRC, RMR, SAE) are not worth building now: no code benchmarks, no hybrid models, and probes must be trained per model.

### Gaps
- No decoding-time anti-loop method was found tested on a hybrid recurrent MoE, on IQ3_XXS, or on a coding-agent benchmark (SWE-bench type).
- LZ penalty and count term were not compared with each other anywhere found.
- No-repeat n-gram size and budget of "Think-Budget + No-Rep" (Qwen3.6-27B and the MoE DeepSeek-V4-Flash; thinking -24 to -43%, accuracy same or better) could not be read; abstract only — [2612.12635](https://arxiv.org/abs/2612.12635)
- No paper measuring contrastive search/decoding on current reasoning or code models was found in these searches; it was not searched for by name.

## How do these methods interact with speculative decoding / MTP and with tool calls / JSON?

### Takeaway
Penalties stay correct under MTP only if each draft position is judged with *its own* logical history and rejected drafts are rolled back out of the sampler state. For tool calls, avoid multiplicative penalties and DRY. No paper measured MTP drafts as a cause or cure of loops.

### Cited Findings

**Speculative decoding / MTP**
- Correctness contract: speculation preserves the output distribution only if each verified position's processor sees exactly that position's logical prefix, in the state sequential decoding would have. Defect classes: wrong context; stateful processors advanced by rejected drafts without rollback; stop-rule overshoot; wrong returned records. "Cropping the target cache does not restore processor state." Real defects were found in llama-cpp-python (processors read unverified drafts) and Transformers (guidance, watermarking); the repetition penalty itself passed in llama-cpp-python. DRY, MTP and SGLang not tested. [READ], 2026-11 — [Testing Processor Contracts in Speculative Decoding Engines](https://arxiv.org/pdf/2611.04042)
- **Measured speed cost of a penalty under speculation:** TokenSwift with a windowed repetition penalty (1,024 tokens, 1.13-1.2): speedup falls from 3.58x to 3.27x with min-p and from 3.53x to 3.42x with top-p, while Distinct-n diversity rises from 0.12 to 0.69 (min-p). Smaller windows accept more but repeat more. Code: github.com/bigai-nlco/TokenSwift. [READ], 2025-02 — [TokenSwift](https://arxiv.org/html/2502.18890v2)
- Draft acceptance as a signal: it tracks the target model's token entropy and is logged for free; on tool calls a small same-family drafter adds 0.017-0.019 AUROC for error detection, on math and QA practically nothing. Loops not studied. [ABSTRACT], 2026-12 — [Speculative Decoding Already Knows Where Your Model Is Unsure](https://arxiv.org/abs/2612.35041)
- User report, 13 Jul 2026: endless reasoning (45K+ tokens) on Qwen3.6-35B-A3B in llama.cpp was blamed on "MTP + thinking"; five days later the same user corrected this and named DRY as the real cause. [ISSUE] — [llama.cpp #20837](https://github.com/ggml-org/llama.cpp/issues/20837)

**Tool calls / JSON**
- Multiplicative penalty 1.3: valid JSON 97% to 23%. — [Gauge dependence](https://arxiv.org/html/2607.09791)
- DRY's quote/colon/newline breakers protect JSON but open the blind spot; the count term keeps the breakers and closes it. JSON tested, tool calls not. — [When Do Repetition Loops Lock?](https://arxiv.org/html/2610.24715)
- Not every tool-call loop is a sampler problem: with Qwen3.5-35B-A3B and Qwen3-Coder-Next the same `read` call repeated beyond ~30k tokens; changing penalties did not help, making the optional parameter required did (6 Mar 2026). [ISSUE] — [llama.cpp #20164](https://github.com/ggml-org/llama.cpp/issues/20164)

**Reference API**
- vLLM offers `repetition_detection` with `max_pattern_size`, `min_pattern_size`, `min_count`; all default to 0 (off); generation ends early on a hit. Docs of 29 Dec 2026. — [vLLM sampling params](https://docs.vllm.ai/en/latest/api/vllm/sampling_params.html)

### Inferences
- With 1-3 drafts the count term must be evaluated for each draft position with the preceding drafts appended *temporarily*; commit hashes and counts only for accepted tokens. The same applies to the loop guard's history.
- MTP makes loops *faster*, not rarer: loop tokens are highly predictable, so acceptance should be near its maximum inside a loop. Long runs of fully accepted drafts could serve as a free trigger for running the detector, not as proof of a loop, since legitimate copying looks the same. Neither point was measured in a source found.
- Once a penalty pushes against the loop token, MTP drafts will be rejected for those steps. This costs speed only briefly; drafting could be paused during an active escape.
- Inside a tool call or schema-constrained output, prefer detection plus redraw over logit changes, and exempt copied arguments (paths, old/new strings of an edit) from penalties.

### Gaps
- No measurement found of loop rate with MTP on against off.
- No paper found that tests anti-repetition samplers on real tool calls (for example BFCL) or on edit commands that require verbatim copying.
- SGLang's and llama.cpp's own handling of repetition detection was not checked: the developer search was unavailable. The parallel engine researcher should cover it.

### Source access problems (for the report writer)
- Firecrawl credits ran out after the paper searches, so most papers were read through a fetch tool instead.
- Not readable: body of 2612.19633 and 2612.12635 (arXiv rate limit), and github.com/skethz/beyond-loop-escape (permission request timed out).
- Several long papers were cut at 100,000 characters: 2611.22128, 2609.38802, 2611.16803, 2611.04042, 2611.40077, 2512.12895, 2504.14218. Missing details there may exist in the appendices.
