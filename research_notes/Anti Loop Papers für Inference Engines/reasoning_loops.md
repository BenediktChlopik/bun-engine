# Loops and overthinking inside the thinking block: detection and intervention at inference time

Researched 29 December 2026. **[FT]** = passages, tables or method sections of the paper were read. **[A]** = only the abstract was read. Dates are the version dates that the paper index returned; the arXiv number gives the month of first submission. "pp" = percentage points. Points marked "inference" are ours, not from a paper.

## 1. Which training-free methods need only token history and logits, and which need hidden states or a probe?

### Takeaway
Three cheap signals fit a llama.cpp-like engine and need no training: density of uncertainty phrases, ratio of recent to overall token entropy, and entropy after a trial `</think>`. The first two need no extra forward pass, and they are the closest match to "goes round in different words". On code, only the phrase-density rule kept full accuracy in an independent audit, and it saved few tokens. Direct detection of paraphrased repetition works well only with a second model that compares paragraphs in pairs.

### Cited Findings

**A. Token history only (no logits, no extra pass)**

- **Statistical Early Stopping** [FT], 2602.13935, version 22 July 2026. — [Source](https://arxiv.org/abs/2602.13935), [code](https://github.com/Xieyangxinyu/reasoning_uncertainty)
  - Signal: arrivals of 102 uncertainty phrases (impossibility, speculation, insufficiency), found with a token trie. After a hit, at least 5 tokens are skipped. Checked every 250 tokens.
  - Two rules: "Renewal" (arrival rate significantly above normal) and "Maxwise" (phrases per token above a conformal threshold).
  - Calibration: traces of the target model on ordinary solvable questions (200 GSM8K questions). No failure examples needed.
  - Result, mean over 12 models (including Qwen3-8B/14B/32B): Renewal stops wrongly on 0.75-3.75% of solvable questions and stops on 47-71% of unsolvable ones. A plain length limit stops wrongly on 0.6-20.7% and catches 9-62%.
  - Token savings on unsolvable questions: 38-63% (Renewal), 41-70% (Maxwise).
  - Limit: built for ill-posed questions, not for loops on solvable tasks. What happens after the stop is left to the operator (for example "I don't know").
- **Backtracking bursts** [FT], 2605.27965, 27 May 2026. — [Source](https://arxiv.org/abs/2605.27965)
  - Signal: reconsiderations that cluster (gap of 500 words or less). One early correction is harmless; late clusters mark wrong traces. 6,000 Qwen3-8B AIME traces.
  - Accuracy of the retained traces at 5k words: 68.2% / 60.2% (AIME24/25) against 45.7% / 35.9% for a hard cut, but the policy drops 49-65% of traces there. At 12k words the hard cut is slightly better (80.6 / 71.7 against 79.4 / 69.3).
  - Limit: backtracks are scored by an annotator model and the policy has a trained prefix score, so it is not usable as published. The burst idea is.
- **Verbatim detectors used inside thinking** (settings, for comparison with the existing 4x512-token rule):
  - Some 20-gram occurs at least 4 times in the last 1,024 tokens [FT], 2606.02011, 1 June 2026. — [Source](https://arxiv.org/abs/2606.02011)
  - The last 2,048 tokens match a shift of themselves (period up to 1,024) on at least 90% of positions; checked every 256 tokens from token 3,072 on [FT], 2612.11997, 7 December 2026. This tolerates small differences between cycles. — [Source](https://arxiv.org/abs/2612.11997)
  - For a period P of up to 6,000 characters, the last max(5P, 200) characters repeat; checked every 256 characters. Stopped 72 of 74 runaway replies and would have stopped 2 of 360 good ones [FT], 2611.20419, 16 November 2026. — [Source](https://arxiv.org/abs/2611.20419)
  - Paragraph rule: overlap of 8-character shingles with an earlier paragraph of at least 0.8; under 1 ms per check [FT], 2612.00779, 1 December 2026. Not back to back, so it also catches "A B A C A". — [Source](https://arxiv.org/abs/2612.00779)

**B. Logits of the running stream (no extra pass)**

- **RPDI-EE (path deviation)** [FT], 2603.14251, 15 March 2026. — [Source](https://arxiv.org/abs/2603.14251)
  - Signal: mean token entropy of the last 512 tokens divided by mean entropy of the whole thinking so far. Exit at a ratio of 2.0 or more, evaluated only at step boundaries. O(1) per token with two running sums.
  - Rationale: most tokens have almost no entropy; words such as "wait", "but", "alternatively" carry it. The mean is a soft count of them.
  - Qwen3-30B-A3B-Thinking (MoE): accuracy 87.3 → 89.1, tokens 9,970 → 9,613 (about 4% fewer). Qwen3-235B: 87.6 → 89.7. R1-distilled models: +5.1 pp on average.
  - The authors say that it stops only when the model is stuck, so savings are small.
  - Limit: math and science only, greedy decoding, no code test. Evaluated at every token instead of at boundaries, it loses 2.8 pp.
  - Independent check: ROM's baseline table has a method "RPDM", which appears to be this one (the citation was not resolved). It was almost neutral on Qwen3-8B: 66.15 → 65.91 accuracy, 4,274 → 4,300 tokens, with an 8,192-token cap. — [Source](https://arxiv.org/abs/2603.22016)
- **Entropy change point (CUSUM)** [A], 2606.02020, 1 June 2026. Finds the switch from an "uncertainty region" to a "confidence region". 63.06% accuracy with 11.1% fewer tokens; 3.28 pp above DEER and 4.36 pp above Dynasor. — [Source](https://arxiv.org/abs/2606.02020)
- **LEASH** [A], 2511.04654, 6 November 2025. Entropy slope plus top-logit margin. 30-35% fewer tokens but 10 pp accuracy loss. — [Source](https://arxiv.org/abs/2511.04654)
- **Penalty on overthinking words** [FT], 2606.00206, 29 May 2026. Prevention, not detection; see question 3. — [Source](https://arxiv.org/abs/2606.00206)
- **NoWait** [A], 2506.08343, 10 June 2025. Bans "Wait", "Hmm" and similar. 27-51% shorter thinking on five R1-style series. — [Source](https://arxiv.org/abs/2506.08343)

**C. Logits after a short probe (`</think>` appended on a side branch)**

- **EAT, entropy after `</think>`** [FT], 2509.26522, 30 September 2025. — [Source](https://arxiv.org/abs/2509.26522)
  - Signal: at every blank line, append `</think>` plus "Final answer:" and take the entropy of the next token. Exit when its moving variance (alpha 0.2) falls below a threshold (for example 1e-3).
  - Cost: one forward pass per check, about one extra token; under 0.1 s even at 8K context.
  - 12-22% fewer tokens on MATH-500 and AIME25 without loss, better than a fixed budget there. A small proxy model can compute it (1.5B for a 70B).
  - Limit: on unfiltered GPQA no gain, and for unsolvable questions the authors call the plain token budget preferable, because the entropy stays high and unstable.
  - In another paper's comparison: Qwen3-4B 76.8 → 73.4, Qwen3-14B 81.5 → 78.3 accuracy. — [Source](https://arxiv.org/abs/2604.04930)
- **DEER** [FT], 2504.15895, 22 April 2025. — [Source](https://arxiv.org/abs/2504.15895)
  - Signal: at "Wait"-type words a trial answer is generated; exit if its mean confidence exceeds 0.95.
  - Qwen3-8B: 71.9 → 73.8 accuracy with 38% fewer tokens (seven math/science sets).
  - Probe overhead can cancel the gain: on Qwen3-4B-Thinking DEER cut tokens by 32-44% on two sets, yet latency rose. — [Source](https://arxiv.org/abs/2509.24248)
- **CoDE-Stop** [FT], 2604.04930, version 14 August 2026. — [Source](https://arxiv.org/abs/2604.04930)
  - Like DEER, plus a "degeneration score" that adds up steps where confidence is low and not improving. This is the only probe method here that also stops *stuck* traces rather than only finished ones.
  - Total cost including probes: Qwen3-4B 7,218 → 5,389 tokens, accuracy 76.8 → 75.4. Qwen3-14B 6,684 → 4,037, accuracy 81.5 → 78.0 (GPQA 63.6 → 53.0).
- **TRACE** [A], 2604.17304, 19 April 2026. Answer consistency plus confidence over several steps; 25-30% fewer tokens, accuracy within 1-2%. — [Source](https://arxiv.org/abs/2604.17304)
- **E-processes** [A], 2610.25212, 18 October 2026. Stopping rule with no calibration data, with a commit stream and an abstain stream. — [Source](https://arxiv.org/abs/2610.25212)
- **ES-CoT** [A], 2509.14004, 17 September 2025. Run length of identical trial answers; 16% fewer tokens. — [Source](https://arxiv.org/abs/2509.14004)

**D. A second model or an embedding (direct detection of paraphrased repetition)**

- **Server-side Quality Checker** [FT], 2612.00779, 1 December 2026. The closest published match to the open problem: a server (SGLang) that checks each thinking paragraph while the model writes. — [Source](https://arxiv.org/abs/2612.00779)
  - "Does the last paragraph restate one of the previous six?", asked **pair by pair**: a stock Qwen3.8-27B or a decision-trained 35B-A3B finds about 81% of paraphrased restatements at 1% false alarms and 96-97% at 5% (AUC 0.99). A stock Qwen3.5-35B-A3B finds 59% and 87%.
  - Asked about the whole preceding text: only 41-58% at 1% false alarms. Asked about the whole response: AUC 0.70-0.77.
  - Default threshold 0.5 is unusable (26-57% of normal paragraphs flagged); 0.9 gives 97% detection with 6% false alarms.
  - Cost: about 90-110 ms per paragraph on a separate GPU.
  - End to end, adding a model check on top of the rules was *worse* than rules alone (severe loops 3.8% against 1.7%).
  - Limit: the paraphrases are synthetic, with no human labels.
- **PUMA** [FT], 2605.17672, 17 May 2026. — [Source](https://arxiv.org/abs/2605.17672), [code](https://github.com/giovanni-vaccarino/PUMA)
  - Signal: a small trained detector marks a step (200-1,000 characters) as redundant to the previous one. Only then is a trial answer probed (confidence 0.98 and agreement).
  - "Loop Breaker": after 50 steps, several redundant steps in a row end thinking if the best trial answer so far had confidence of at least 0.8. Without it, token savings fall from 35.6% to 22.6%.
  - Qwen3-30B-A3B-Thinking (MoE): accuracy 81.7 → 82.5, 28.2% fewer tokens. LiveCodeBench: -1.5 and -0.5 pp with 18-19% fewer tokens (R1-Distill-7B, Nemotron-8B).
  - Detector time: 0.4-1.1% of wall time on their server. Trained on other models' traces, so no training per target model.
- **GLOBE** [A], 2610.25970, 19 October 2026. Embeds each segment; stops when the path keeps reversing direction with little net progress, combined with trial answers. 49.7% fewer tokens at accuracy comparable to full thinking, on two models. — [Source](https://arxiv.org/abs/2610.25970)
- **REFRAIN** [A], 2510.10103, 11 October 2025. Finds steps that are both reflective and redundant; a bandit adapts the threshold. 20-55% fewer tokens. — [Source](https://arxiv.org/abs/2510.10103)
- **Warning on cosine thresholds** [A], 2608.10216, 10 August 2026. Embedding similarity measures change of wording more than change of meaning; balanced accuracy never exceeded 0.70 over 90 configurations. Tested on agent gates, not on thinking loops. — [Source](https://arxiv.org/abs/2608.10216)

**E. Hidden states or a trained probe**

| Method | Signal and size | Result | Source |
|---|---|---|---|
| **Circular Reasoning / LoopBench** [FT], 2601.05693, 9 Jan 2026 | Linear classifier on the mean last-layer state of each sentence, plus CUSUM | Finds 64-76% of statement loops, about 40-50 sentences (1,300-1,870 tokens) before the text repeats. **False alarms 24-34%** (Qwen3-8B: 64% found, 30% false) | [Source](https://arxiv.org/abs/2601.05693) |
| **ROM** [FT], 2603.22016, version 10 Aug 2026 | Head on a layer at 83-90% depth (attention pooling to 1,024, recurrent cell 1,024, 2 outputs); 0.07-0.25% of the model's parameters. Trained in under 1 h on 1,533 samples, one head per model | 28-77% shorter, accuracy equal or better in 22 of 25 settings. No code benchmark. Overhead given as under 0.5% (abstract) and about 5% (appendix) | [Source](https://arxiv.org/abs/2603.22016), [code](https://github.com/SaFo-Lab/ROM) |
| **SpecExit** [FT], 2509.24248, 29 Sep 2025 | Three extra outputs on the **MTP/draft layer**: confidence, progress, remaining length. No probe pass. Exit only at paragraph breaks | Qwen3-4B-Thinking: MATH-500 6,719 → 4,777 tokens (96.6 → 96.8); HumanEval+ 5,079 → 4,319 (90.9 → 89.6). Up to 2.5x lower latency than plain speculative decoding | [Source](https://arxiv.org/abs/2509.24248), [code](https://github.com/Tencent/AngelSlim) |
| **LYNX** [A], 2512.05325, 5 Dec 2025 | Probe at "hmm"/"wait" tokens with conformal control; trained once on math | 35-65% fewer tokens on math sets | [Source](https://arxiv.org/abs/2512.05325) |
| **BELT** [A], 2610.30450, 21 Oct 2026 | Probe that predicts current and future answers | Qwen3-1.7B: 41% fewer tokens without loss; transfers from math to code and agent tasks | [Source](https://arxiv.org/abs/2610.30450) |
| **TERMINATOR** [A], 2603.12529, version 13 Nov 2026 | Trained on first-answer positions | Own report: 14-55% shorter. In the independent audit it collapsed (math/science 0.766 → 0.286 on R1-Qwen3-8B) | [Source](https://arxiv.org/abs/2603.12529), [audit](https://arxiv.org/abs/2611.00166) |
| **Early non-convergence probe** [A], 2607.21433, 23 Jul 2026 | Linear probe at token 150 | AUC only 0.61 | [Source](https://arxiv.org/abs/2607.21433) |

### Inferences
- For reasoning that goes round in different words, the two signals without an extra pass are complementary: phrase density needs only token ids, the entropy ratio needs the target model's logits. MTP verification already produces those logits for every accepted token.
- On a recurrent model such as Qwen4, any `</think>` probe changes the recurrent state. The engine must save and restore that state around the probe, so the cost is one token plus one state copy per check. No paper opened here measured this.
- SpecExit is the best structural fit for an engine with MTP heads, but it needs training of extra outputs on the MTP layer.
- A second checker model does not fit beside a 35B model on a 6-12 GB card.

### Gaps
- No paper was found that tests a purely token-based detector for *paraphrased* loops (compression ratio or n-gram novelty over a window) on thinking models with accuracy numbers.
- The size of PUMA's detector and whether it runs on a CPU were not found in the passages read.
- 2609.38817 (RADAR, attention patterns before loops) [A] reports earlier warning than text repetition but gives no numbers in the abstract. — [Source](https://arxiv.org/abs/2609.38817)

## 2. What should happen after stopping?

### Takeaway
Forcing `</think>` is good when the answer already appeared in the thinking, and weak when it did not: in compressed models it recovers a median of only 20% of the lost accuracy. The better-supported order is: rewind or redraw first with changed sampling, then close thinking when the retry budget is used up. A generic inserted note has little support; a specific clue helps.

### Cited Findings
- **Force only.** Over 12 severe compression cases, closing the thinking recovers 1-43% of the loss, median 20%. Closing at loop onset is as good as closing at the 16k budget (0.24 against 0.23 correct over 3,066 looped traces), so tokens inside the loop are wasted. Only 16 of 1,508 loops ended by themselves with a doubled budget [FT]. — [2612.11997](https://arxiv.org/abs/2612.11997)
- **Commit or restart, depending on whether an answer exists.** On 2-bit Qwen3-8B: loop found and an answer already present → return it; no answer → rerun in FP16. MATH-500 17.2 → 74.2%, and 92% shorter traces in the paper's "process-degraded" group. Much of the gain comes from the FP16 rerun, which a consumer card cannot do [FT]. — [2606.02011](https://arxiv.org/abs/2606.02011)
- **Redraw with a new seed (same model, same bits).** A 2-bit MoE with three quarters of its experts removed, on LiveCodeBench: solved problems rise from 89 to 104 of 130 with up to three draws. This is verbatim-loop detection, not paraphrase detection [FT]. — [2611.20419](https://arxiv.org/abs/2611.20419)
- **Rewind, then close.** Quality Checker with simple rules on 289 loop-prone prompts [FT]: — [2612.00779](https://arxiv.org/abs/2612.00779)

  | Setting | Severe loops | Answer written | Mean tokens |
  |---|---|---|---|
  | Off | 5.2% | 91.7% | 3,655 |
  | Up to 3 rewinds, then let it run | 1.7% | 91.7% | 3,768 |
  | Up to 2 rewinds, then close thinking | **0.3%** | **94.1%** | **3,342** |

  - A rewind drops one paragraph, changes the seed and keeps the temperature at 0.7 or higher.
  - It works with recurrent layers (48 Gated DeltaNet + 16 attention layers): state checkpoints every 64 tokens, so tens to about 100 tokens are recomputed.
  - Caveats: single samples, the metric is defined by the same rules, and answer correctness was not measured.
- **A clue helps, a new seed alone much less.** For a different fault (model denies having a tool), a new seed lowers the error from 69% to 47%; writing the checker's specific clue into the thinking lowers it to 11%. Only 8 cases; in 1 of 64 runs the model copied the hint until the length limit [FT]. — [2612.00779](https://arxiv.org/abs/2612.00779)
- **Rollback with tighter sampling: small and not transferable.** MGT-B on a 4-bit R1-Distill-1.5B: 64-token margin, temperature 0.6, repetition penalty 1.1, n-gram block, at most three rerolls. MATH-500 +1.67 pp (CI 0.47 to 2.80), Omni-MATH -0.07 pp. Rollback alone 54.0% and repetition penalty alone 52.2%, both below the untouched 55.2% on that seed [FT]. — [2607.20129](https://arxiv.org/abs/2607.20129)
- **Restart before the wrong turn.** TAAR trains a policy that predicts where the "trap" begins, cuts there, and for hard cases raises the temperature or adds a restart phrase. 89% of failures in its curated set are such traps [A]. — [2601.11940](https://arxiv.org/abs/2601.11940)
- **Temperature.** Higher temperature reduces loops but the traces stay much longer than needed; the authors call it a stopgap [A]. — [2512.12895](https://arxiv.org/abs/2512.12895)
- **`</think>` often does not end the reasoning.** After a forced `</think>` the model may go on reasoning in the answer and write a second `</think>`: Qwen3-14B 1.3-2.8% of cases, QwQ-32B 23-34%; answers with a second `</think>` are typically 2 to over 10 times longer [FT]. — [2609.03633](https://arxiv.org/abs/2609.03633), [code](https://github.com/Seunghee-Koh/Spurious-CoT-Termination)
  - Blocking a second `</think>` does not fix this; the reasoning just continues.
  - A transition sentence *before* `</think>` ("Based on the reasoning up until now, I will now present my final answer.") reduces the effect at accuracy comparable to their attention method.
- Independent confirmation: continuation words such as "wait" appear after nearly 50% of early exits on Qwen3.5-4B [FT]. — [2611.00166](https://arxiv.org/abs/2611.00166)

### Inferences
- The project's own failed trial (note plus blocking the next token, 8 against 10 correct) fits this evidence: a generic note adds no new information, and blocking tokens does not create a clean transition. With 22 prompts the difference of 2 is also within noise.
- Two untested but supported variants: (1) rewind to the start of the last paragraph group with a new seed and temperature of at least 0.7, at most twice, then close; (2) only the plain transition sentence before `</think>`, without blocking a token.
- Before closing, a check for "answer already stated" (code block, final line) separates the good case for forcing from the bad one.

### Gaps
- No paper was found that compares close, rewind, higher temperature and phrase insertion head to head on the same looping prompts with correctness as the metric.
- No study of loops on instruction-following tasks (IFEval) was found.

## 3. Evidence on low-bit models, small or MoE thinking models, and coding

### Takeaway
At about 3 bits, longer and unfinished thinking is well documented, but how strong it is depends on the quantizer and its calibration data. For hybrid models there is a second cause: rounding of the recurrent state. On coding tasks, confidence-based early exit cost 5 to 17 points on Qwen3.5 in an independent audit, while the phrase-density rule cost nothing.

### Cited Findings

**Quantization**
- 3-bit weights or 50% pruning raise non-termination in 48 of 49 cases, also on HumanEval and LiveCodeBench, and real llama.cpp kernels (Q3_K_S, Q3_K_M, Q2_K, IQ1_S) reproduce the simulated damage. Uncalibrated 3-bit gives verbatim loops; **GPTQ 3-bit gives long traces without a loop**, many of which end with more budget. Larger models suffer less (Qwen3-14B keeps at least 84% of its accuracy scale at 3 bits) [FT]. — [2612.11997](https://arxiv.org/abs/2612.11997)
- The loop detector of that paper closed thinking with no significant loss in 67 model-task combinations and 29-64% fewer tokens for loop-prone compressors; false alarms at most 2.9% of traces [FT]. — [2612.11997](https://arxiv.org/abs/2612.11997)
- Calibration data decides: Qwen3-4B-Thinking at 3-bit GPTQ writes 56-87% more when calibrated on WikiText, and -8% to +13% when calibrated on its own reasoning traces [A]. — [2612.01177](https://arxiv.org/abs/2612.01177)
- Quantized models pick "wait", "but", "alternatively" too often. Subtracting a fixed penalty (0.5 to 4.0) from 50 such tokens shortens thinking by 12-23% with equal or better mean accuracy, at no compute cost. Examples: GPTQ 3-bit R1-Distill-14B LiveCodeBench 42.2 → 47.4; R1-Distill-7B 27.2 → 26.5. The best penalty was chosen after the sweep, so the numbers are optimistic [FT]. — [2606.00206](https://arxiv.org/abs/2606.00206)
- That penalty did little for a badly damaged MoE: Qwen3.5-35B-A3B W4A4 MATH-500 49.6 → 52.2, LiveCodeBench 16.6 → 18.3 [FT]. — [2612.12491](https://arxiv.org/abs/2612.12491)
- **RAPS**, 8 December 2026: probes for a short answer at intervals chosen per question and stops when two consecutive probes agree. Needs a small calibration set. For code it probes a *plan* (algorithm, key idea, complexity), not code [FT]. — [2612.12491](https://arxiv.org/abs/2612.12491)

  | Qwen3.5-35B-A3B, greedy | MATH-500 acc / tokens | LiveCodeBench acc / tokens |
  |---|---|---|
  | BF16 | 95.4 / 6,378 | 49.1 / 23,759 |
  | GPTQ W4A4, untouched | 49.6 / 20,052 | 16.6 / 30,749 |
  | W4A4 + DEER | 71.4 / 14,125 | 20.0 / 28,387 |
  | W4A4 + RAPS | 93.8 / 9,351 | 25.7 / 24,542 |

  Caveat: W4A4 also quantizes activations to 4 bits, which GGUF weight-only formats do not.

**Hybrid models (recurrent + attention)**
- Storing the Gated DeltaNet state in bf16 with normal rounding makes Qwen3.5-9B hit the 32K cap 223 instead of 118 times; accuracy falls from 85.6 to 70.8, LiveCodeBench from 46.3 to 32.9. FP32 state, or stochastic rounding at bf16, removes it [FT], 9 November 2026. — [2611.12127](https://arxiv.org/abs/2611.12127)
- Same paper: for a Qwen3.5 config without an explicit setting, vLLM 0.33 uses the model dtype (usually bf16), SGLang 0.5.21 uses FP32 [FT]. — [2611.12127](https://arxiv.org/abs/2611.12127)
- Doubling the decay rate of all recurrent heads (one checkpoint edit, no training, no decoding change) shortens thinking on Qwen3.5-2B/4B/9B by 11.7-18.6% on held-out MATH-500 with no detected accuracy loss (9B: 96.4 → 98.0). Tested only on math, only up to 9B [FT], 29 November 2026. — [2611.40077](https://arxiv.org/abs/2611.40077)

**MoE**
- Qwen3-30B-A3B results: RPDI-EE +1.8 pp with 4% fewer tokens ([2603.14251](https://arxiv.org/abs/2603.14251)); PUMA +0.8 pp with 28% fewer ([2605.17672](https://arxiv.org/abs/2605.17672)).
- Near 2 bits, much of the loss in MoE models is thinking that never closes (up to 47% of remaining errors for GPTQ), traced to about 2% of routed experts. The fix is in quantization: keep those experts at higher precision [A], 27 November 2026. — [2611.37751](https://arxiv.org/abs/2611.37751)
- Counter-evidence: a 122B MoE at 2 bits without pruning looped on 0 of 120 LiveCodeBench problems; pruning, not quantization, caused the loops [FT]. — [2611.20419](https://arxiv.org/abs/2611.20419)

**Coding**
- **Independent audit** of ten methods, 30 October 2026. LiveCodeBench v6 Lite accuracy [FT]: — [2611.00166](https://arxiv.org/abs/2611.00166), [code](https://github.com/hung20gg/audit-early-stopping)

  | Method | Qwen3.5-4B | Qwen3.5-9B |
  |---|---|---|
  | Full thinking | 0.424 | 0.530 |
  | No thinking | 0.254 | 0.356 |
  | Statistical Early Exit (phrase density 0.025, every 256 tokens) | **0.426** | **0.535** |
  | DEER | 0.370 | 0.445 |
  | EntroCut | 0.323 | 0.385 |
  | CoDE-Stop | 0.316 | 0.364 |

  The phrase-density rule keeps accuracy but "provides little reduction in total token cost" across settings (paraphrased from the paper).
- Why code is harder: the first 20 tokens of a trial solution are imports and signatures, so confidence says nothing about the solution [FT]. — [2611.00166](https://arxiv.org/abs/2611.00166)
- Conflict: DEER's own paper reports *no* loss on code (LiveCodeBench Qwen3-8B 64.7 → 65.1 with 52% fewer tokens; Qwen3-14B 73.4 → 74.1 with 34% fewer) [FT]. Models and accounting differ (Qwen3 against Qwen3.5). — [2504.15895](https://arxiv.org/abs/2504.15895)
- **Reasoning-trace overflow in code**, 4 November 2026, seven small models, 32k budget [FT]: 94% of overflowed generations contain a verbatim loop (Qwen3-8B 98%, Qwen3-32B 85%). But 99% of generations that think over 16k tokens *and still answer* have no loop, so length alone is a poor loop signal. — [2611.06095](https://arxiv.org/abs/2611.06095), [code](https://github.com/itsluketwist/think-overflow)

**Qwen3.6 and Qwen4**
- Qwen3.6-27B W4A4: a 16k thinking budget plus a "do not re-check" prompt: GPQA 162 → 173 of 198 correct, 9,924 → 7,578 tokens. At truncation `</think>` was outside the top 20 candidates in all 9 cases; with natural stops it ranks first [FT], 8 December 2026. — [2612.12635](https://arxiv.org/abs/2612.12635)
- Qwen4-35B-A3B appears in one stopping paper: a gate that *abstains* after 400 thinking tokens on medical questions raises accuracy on answered questions from 45.4 to 57.3% at 39.2% coverage, with 80.2% fewer tokens [A], 19 December 2026. — [2612.31769](https://arxiv.org/abs/2612.31769)

### Inferences
- First check for this engine: is the recurrent state kept in FP32? If it is stored in 16 bits with normal rounding, that alone can produce the symptom.
- Second check: was the 3-bit GGUF calibrated on reasoning traces? "GPTQ 3-bit gives long traces without a loop" matches the reported "different words each time".
- For coding agents, trial-answer confidence (DEER, CoDE-Stop, EntroCut) should stay off by default.

### Gaps
- No anti-loop or early-exit study on Qwen4-35B-A3B with coding tasks was found.
- No test of thinking early exit on SWE-bench was found. The SWE-bench papers found concern stopping the whole agent run, which others cover.
- No measurement for GGUF 3-bit mixes on a MoE hybrid was found; the llama.cpp evidence is for Qwen3-1.7B and 4B.

## 4. Which papers say that such methods do not work, or that a fixed budget is as good?

### Takeaway
Several careful 2026 papers find that adaptive stopping saves less than advertised once probe costs are counted, and that a moderate fixed budget is a strong baseline. The clearest failures are "stop when trial answers agree" and stopping rules moved to a new task without recalibration.

### Cited Findings
- **Audit of ten methods** [FT], 30 October 2026: no method wins consistently. The best efficiency score is 0.468 on a 0-1 scale against an oracle budget, and below 0.15 on code for four of five models. In 63 of 64 comparisons, correct answers after early exit are less well justified. — [2611.00166](https://arxiv.org/abs/2611.00166)
- **Stable answers are not finished reasoning** [A], 9 September 2026: none of 3,520 agreement rules passed preset safety and savings gates. At 32% savings, one stop in nine fires on an answer that the model later drops. DEER passed the same gates. — [2609.09989](https://arxiv.org/abs/2609.09989)
  - Same direction on Qwen3.5-9B: stopping when three forced answers agree costs 2.4-9.2 points [A], 1 November 2026. — [2611.02278](https://arxiv.org/abs/2611.02278)
  - Conflict: RAPS uses agreement of two *widely spaced* probes and gains on damaged W4A4 models. — [2612.12491](https://arxiv.org/abs/2612.12491)
- **Learned rule against fixed budget** [A], 29 June 2026: neither is better throughout. The learned rule saves 10.4-17.0 pp more on free-form math with Qwen3, at 2.4-2.9 points lower accuracy than full thinking. The cheaper family changes with the risk target in 8 of 15 settings, and rules moved to another task broke the risk limit in 18 of 44 pairs. — [2606.30852](https://arxiv.org/abs/2606.30852)
- **Overthinking rarely destroys answers** [A], 16 November 2026: in six models, falling accuracy curves come from which chains are still running, not from chains losing correct answers. A perfect stopping rule would gain at most 1.8 and 2.5 points on the 1.5B and 7B models. — [2611.21946](https://arxiv.org/abs/2611.21946)
  - Conflict: another study puts the drop from the best point to full thinking at 9.03 points over six models, with 64.3% of thinking tokens after that point [FT], 9 October 2026. This uses hindsight. — [2610.13570](https://arxiv.org/abs/2610.13570)
- **Fixed budgets work on code** [FT]: forcing the answer after a set budget gives "more direct control" than prompts. Most models improve steeply in the first few thousand thinking tokens, then level off; the larger Qwen3 models still gain from bigger budgets on hard problems. Llama-R1-8B falls from about 15k to 7.9k output tokens at its best budget. Just *stating* an 8k budget in the prompt is weak control. — [2611.06095](https://arxiv.org/abs/2611.06095)
- **Budget too small is harmful** [FT/A]: cutting s1-32B at 2,000 tokens costs 10.8 points ([2612.02436](https://arxiv.org/abs/2612.02436)). DeepSeek-V3.2 scores 53% without reasoning but 17% with reasoning cut at half its budget ([2602.14444](https://arxiv.org/abs/2602.14444)).
- **Separate budgets for thinking and answer** [A], 8 May 2026: with one shared limit, long thinking crowds out the answer; on Qwen3, non-thinking mode matched or beat thinking on GSM8K and MATH-500 at every budget up to 2,048 tokens. — [2605.07686](https://arxiv.org/abs/2605.07686)

### Inferences
- The existing fixed budget is a sound default. The realistic gain from an extra detector is saving time on stuck requests, not higher accuracy.
- Suggested order by evidence and cost: (1) verify FP32 recurrent state; (2) paragraph-overlap rule plus shifted-match rule, checked every 256 tokens; (3) phrase density and entropy ratio, first in log-only mode to measure false alarms on real agent traffic; (4) on a hit, up to two rewinds with a new seed, then `</think>`; (5) marker penalty as an optional setting.
- Thresholds must be calibrated on the project's own coding traffic, since rules carried to a new task often failed.

### Gaps
- No paper compares a fixed budget with a detector on coding agents for a quantized Qwen MoE.
- StratEdit (static edit of under 0.3% of weights, also on Qwen3.5-35B-A3B; 2612.04220, 2 December 2026) reports about 50-70% shorter MATH traces at higher accuracy on that model. Code release, code-task results and behaviour under low-bit quantization were not found. — [Source](https://arxiv.org/abs/2612.04220)
- The Firecrawl credits ran out near the end. Papers marked [A] were not checked beyond their abstracts.
