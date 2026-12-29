# Loop guards in inference engines, loops in Qwen3.5 / 3.6 / 4, and loadable remedies

Status: 29 December 2026. Confidence labels: **[code]** = read in the engine's source (shallow clone, commit given); **[page]** = page opened; **[title only]** = only title/state/date seen in a GitHub search result, page NOT opened. Unless stated, web pages were read through a fetch tool that summarises the page, so wording is paraphrased; numbers were copied from that output. Papers marked "passages" were read as body excerpts, not cover to cover.

## 1. Which engines DETECT loops, since when, with which parameters, and what happens?

### Takeaway
Three engines ship real detection: vLLM (exact, off by default, since v0.17.0), ExLlamaV3 (exact and near-exact, off by default, the most mature detector found), and Ollama (one token repeated >100 times, always on, returns an error). All three STOP the answer; none found in released code closes `<think>` and continues. llama.cpp, SGLang, TensorRT-LLM, KoboldCpp, mlx-lm and RustingStrata showed no loop detector in current source.

### Cited Findings

**vLLM**
- Introduced by PR #35451 "[Core] Add optional flags to check for repetitive token patterns in engine output", merged 2026-03-03; absent in tag v0.16.0 (2026-02-24), present in v0.17.0 (2026-03-06) [code: tags compared] — [repo](https://github.com/vllm-project/vllm), [v0.17.0 docs](https://docs.vllm.ai/en/v0.17.0/api/vllm/sampling_params/)
- Request field `repetition_detection` with `max_pattern_size` (default 0 = off), `min_pattern_size` (default 0, treated as 1), `min_count` (default 0, must be >= 2 when active). Unset by default — [vLLM docs](https://docs.vllm.ai/en/latest/api/vllm/sampling_params/)
- Algorithm [code, commit bad9164, 2026-12-29]: after each output token, for every pattern length from min to max, tests whether the tail is that pattern repeated `min_count` times. EXACT back-to-back token repetition only. On a hit: status `FINISHED_REPETITION`, `stop_reason = "repetition_detected"`; the request ENDS. It does not close the reasoning block. The check is skipped until `min_tokens` is reached — [vllm/v1/core/sched/utils.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/utils.py)
- Open proposals showing the gaps [title only, state as of 2026-12-29]: [#52677](https://github.com/vllm-project/vllm/pull/52677) break reasoning loops by forcing the reasoning end sequence (opened 2026-08-18, 38 comments); [#51036](https://github.com/vllm-project/vllm/pull/51036) server-side default; [#46700](https://github.com/vllm-project/vllm/pull/46700) cap the window to bound scheduler CPU (filed as security); [#73449](https://github.com/vllm-project/vllm/pull/73449) make the check linear-time; [#65654](https://github.com/vllm-project/vllm/pull/65654) support in Responses/Messages. None is in main history since 2026-09-01.

**ExLlamaV3** (all [code], v1.7.6, commit a7c9ade, 2026-12-25 — [repo](https://github.com/turboderp-org/exllamav3), file `exllamav3/generator/loop_detect.py`)
- History: first version 2026-04-04; rewritten "New and improved loop detection" 2026-10-29; ported to C++ 2026-12-20. The C++ version is in v1.7.6 but not in v1.7.5 (2026-12-19).
- Switch: job argument `stop_on_loop` = False (default) / True / dict of settings. On a hit: generation ends with `eos_reason "loop_detected"`.
- Method: hashes each 6-token gram, looks up earlier positions, tracks candidate periods ("runs"). Tolerates small edits between copies, and up to 5% drift of the period.
- Defaults: period up to 32768 tokens. Exact loop = 4 repetitions AND >= 1024 tokens (recent match rate >= 0.995). Near-exact loop = 8 repetitions AND >= 8192 tokens, >= 50% matched, recent match >= 0.75. A run dies after 24 unmatched tokens.
- False-positive protection: repetitions whose differences come from the PROMPT are exempt (transcribing/comparing prompt items); output with fewer than 12 distinct tokens in the last 256 needs exact, or near-exact for 2400 tokens.
- Cost stated in the file: O(1) amortised per token, about 20 KiB growing to about 2.6 MiB.
- Stated weakness: long lists of nearly identical items (boilerplate code, JSON) look the same as a runaway enumeration; hence the high thresholds.

**Ollama** ([code], commit 58d821d, 2026-12-28 — [repo](https://github.com/ollama/ollama), `llm/llama_server.go`)
- Always on: counts identical consecutive streamed pieces (whitespace trimmed); above 100 it aborts with the error "prediction aborted, token repeat limit reached". Only catches period-1 loops, not repeated sentences.
- Commit "raise token repeat limit to 100 and return error instead of silently closing" (#18374), 2026-09-10. The idea dates from 2024: [#3080](https://github.com/ollama/ollama/pull/3080) [title only].
- MLX runner has no such check merged: [#19422](https://github.com/ollama/ollama/pull/19422) is open since 2026-10-31 [title only]. Configurable limit proposed in [#14523](https://github.com/ollama/ollama/pull/14523), open since 2026-03-01 [title only].

**llama.cpp** ([code], commit 4ce0974, 2026-12-28 — [repo](https://github.com/ggml-org/llama.cpp))
- No loop detector in `common`, `tools`, `src`. Two proposals: [#22007](https://github.com/ggml-org/llama.cpp/pull/22007) "sampling: add segment-level repetition loop detection" (opened 2026-04-16, still open, 13 comments) and [#26039](https://github.com/ggml-org/llama.cpp/pull/26039) "server: add optional repetition detection" (opened 2026-07-23, closed, 0 comments) [both title only]. Neither number appears in master's commit titles since 2026-02-01, so #26039 looks closed unmerged. REASONS NOT FOUND (pages blocked, see Gaps).
- Building blocks that exist: `--reasoning-budget N` and `--reasoning-budget-message` (text injected before the end-of-thinking tag); per-request `reasoning_budget_tokens` (#23116, 2026-07-13); and "support manually triggering the reasoning budget end sequence" (#23949, 2026-06-01).
- Default windows: `penalty_last_n = 64`, `dry_penalty_last_n = 64`, DRY multiplier 0 (off), base 1.75, allowed length 2 (`common/common.h`).

**No loop detector found in source (keyword search, not a proof)** [code]
- SGLang (0af75c1d, 2026-12-28): none. A "repetition truncation logit processor" ([#27778](https://github.com/sgl-project/sglang/pull/27778), 2026-06-10) is closed and not in main's history [title only].
- TensorRT-LLM (aa5d2b4b, 2026-12-29): only `no_repeat_ngram_size` (a ban, not detection).
- KoboldCpp (e44117d, 2026-12-23): only banned strings/tokens found.
- mlx-lm (bd0c171, 2026-12-16): only repetition/presence/frequency penalties, default window 20 tokens.
- RustingStrata upstream (6204c2e, 2026-12-28): penalties, DRY and a thinking budget, no detector. Useful detail in `src/ops.rs`: penalties are not applied between the `<tool_call>` tags.

**LM Studio**: no built-in detector found; a community plugin exists — [repetition-guard](https://lmstudio.ai/siqyin/repetition-guard) (28 downloads, last updated 12 October, MIT)
- Watches thinking, answer and tool-call arguments separately. Rule 1: tail repeats a unit of 1-24 characters >= 10 times. Rule 2: the same 32-character window recurs >= 4 times in the tail. Inside code blocks thresholds are x3; Markdown table lines are ignored. Aborts, keeps the text so far, and marks a running tool call as failed — [generator.ts](https://lmstudio.ai/siqyin/repetition-guard/files/src/generator.ts)

**Measured value of detection (papers)**
- Closing the reasoning at detection matched the accuracy of forcing an answer at the full budget with 29-64% fewer tokens for loop-dominated compressors; for Qwen3-4B/8B at naive 3-bit or 50% pruning accuracy rose 0.042-0.167. No significant loss in 67 model-task combinations. Raising the budget from 16k to 32k tokens resolved only about 1% of loops — [arXiv 2612.11997](https://arxiv.org/abs/2612.11997), 2026-12-07 (passages)
- Same paper: rolling back 64 tokens before the loop and resampling rescued only 3-15% of looped traces. One check cost 1.9 ms CPU per 256 tokens.
- Stop and redraw from scratch with a new seed (max 3 draws) lifted an expert-pruned 2-bit 122B MoE in llama.cpp from 89 to 104 of 130 LiveCodeBench problems. Rule, on text only: for a period P <= 6000 characters, the last max(5P, 200) characters equal the stretch P earlier, checked every 256 characters. It stopped 72 of 74 runaway replies (median 6,003 tokens) and wrongly 2 of 360 good ones — [arXiv 2611.20419](https://arxiv.org/abs/2611.20419), 2026-11-16 (passages)
- 2-bit Qwen3-8B on MATH-500: 17.2% -> 74.2% with "loop rescue" (some 20-gram >= 4 times within the last 1024 tokens; then return an answer already present, otherwise rerun in FP16) — [arXiv 2606.02011](https://arxiv.org/abs/2606.02011), 2026-06-01 (passages)

### Inferences
- The own guard (block <= 512 tokens, 4x back to back, then close `<think>`) already does something no released engine was found to do. Its blind spots compared with the others: periods above 512 tokens, and near-exact loops (counter increments, changed words).
- Rolling back a few tokens is weak; closing `<think>` or a full redraw has better evidence.
- Default 64-token penalty windows (llama.cpp) cannot see longer loops. See the 20,480-token window in section 2.
- A naive "test all periods per token" check is quadratic; vLLM has open PRs about exactly that. A k-gram hash (ExLlamaV3) avoids it.

### Gaps
- Reviewer arguments, benchmarks and rejection reasons for llama.cpp #22007/#26039, vLLM #52677/#51036/#73449 and SGLang #27778: these six pages needed a permission that was not answered in time, so they were not opened. Worth opening by hand, above all #52677 and #22007.
- No user benchmark of vLLM's or ExLlamaV3's detector was found.

## 2. How often do Qwen3.5 / 3.6 / 4 loop, and is it sometimes the engine?

### Takeaway
Best match to this project: at about 2.1-2.4 bits, Qwen3.6-35B-A3B ends in verbatim loops in 7-23% of LiveCodeBench answers versus 1.5% at BF16. For Qwen4 no measured loop rate was found; Unsloth only says its smallest quants (IQ1_S, IQ1_M, IQ2_XXS) sometimes loop, and IQ3_XXS is not on that list. Engine faults are a real cause, and the precision of the recurrent state is the best-measured one.

### Cited Findings

**Official sampler values**

| Model, mode | temp | top_p | top_k | min_p | presence | repetition | Source |
|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B thinking | 1.0 | 0.95 | 20 | 0 | **0.0** | 1.0 | [Qwen card](https://huggingface.co/Qwen/Qwen4-35B-A3B), [Unsloth](https://unsloth.ai/docs/models/qwen4-35b-a3b.md) |
| Qwen4-35B-A3B non-thinking | 0.7 | 0.80 | 20 | 0 | 1.5 | 1.0 | same |
| Qwen4 UD-IQ1_S / IQ1_M / IQ2_XXS | as mode | | | **0.01** | **1.5** | | [Unsloth](https://unsloth.ai/docs/models/qwen4.md) |
| Qwen3.6-35B-A3B thinking, general | 1.0 | 0.95 | 20 | 0 | **1.5** | 1.0 | [Qwen card](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) |
| Qwen3.6-35B-A3B thinking, precise coding | 0.6 | 0.95 | 20 | 0 | 0.0 | 1.0 | same |
| Qwen3.5 thinking, general | 1.0 | 0.95 | 20 | 0 | 1.5 | off | [Unsloth](https://unsloth.ai/docs/models/qwen3.5.md) |
| Qwen3.5 thinking, precise coding | 0.6 | 0.95 | 20 | 0 | 0.0 | off | same |

- CONFLICT: for Qwen3.6 general thinking, the Qwen card says presence 1.5, Unsloth says 0.0 — [Unsloth Qwen3.6](https://unsloth.ai/docs/models/qwen3.6.md)
- Qwen4 and Qwen3.6 cards: presence penalty may be set 0-2 against endless repetition, at the risk of language mixing and slightly lower quality. The Qwen4 card has no separate coding preset; `preserve_thinking` is ON by default there, but OFF by default in Qwen3.6.
- Unsloth Qwen4 pages (updated 2026-12-28): the loop settings for the three small quants are applied automatically; no loop rate is published; UD quants were refreshed on 28 December ("UD v3.5").

**Measured loop rates**
- Qwen3.6-35B-A3B, share of answers that never close `</think>` and end in verbatim repetition (3 samples per problem, budgets 100K / 70K tokens) — [RTAQ, arXiv 2611.37751](https://arxiv.org/abs/2611.37751), 2026-11-27, Table 4 (passages):

| Expert weights | LiveCodeBench v6 | GPQA |
|---|---|---|
| BF16 | 1.5% | 0.7% |
| GPTQ 2.25 bit | 23.2% | 12.5% |
| MC-MoE 2.36 bit | 6.9% | 5.6% |
| GSQ 2.13 bit | 14.0% | 3.0% |
| RTAQ 2.02 bit | 9.4% | 4.7% |

- Same paper: cutting the reasoning at the BF16 length and appending `</think>` recovered 41% (GPTQ) and 55% (MC-MoE) of the non-terminated failures on LiveCodeBench. When the quantized model does finish thinking, its accuracy is close to BF16 for the better methods.
- Qwen3.6-35B-A3B NVFP4 (about 4 bit) on 285 loop-provoking prompts, temp 0.7: 25.3% loops without penalty, 10.5% with presence 1.5 — [LoopHard](https://huggingface.co/datasets/N8Programs/LoopHard). Provocation set, not everyday use.
- COUNTER-EVIDENCE: a 122B MoE in llama.cpp (Ornith-1.5, not Qwen) showed 0 of 120 loops at UD-IQ2_XXS and at Q4_K_XL; the loops came from removing experts, not from 2-bit — [arXiv 2611.20419](https://arxiv.org/abs/2611.20419)
- Penalty window matters: presence 1.5 over a **20,480-token** window cut looping runs from 44 to 25 of 120 for that pruned model; the authors chose it because many repeated blocks exceed the server's 64-token default. On a second test the gain was not significant — same paper
- 3-bit in general: severe compression raised non-termination in 48 of 49 combinations. Uncalibrated 3-bit mostly loops; calibrated GPTQ 3-bit mostly rambles without a loop. A repetition penalty of 1.1 raised accuracy of damaged Qwen3-4B variants (0.18 -> 0.29 at naive 3-bit) and left the dense model unchanged — [arXiv 2612.11997](https://arxiv.org/abs/2612.11997)
- Temperature: all open reasoning models tested loop at low temperature, less as it rises; harder problems loop more. Older Qwen distils at temperature 0: 1.5B 76%, 7B 49%, 32B 37%, QwQ-32B 4% — [arXiv 2512.12895](https://arxiv.org/abs/2512.12895) (v1, 2025-12-15, passages)
- Greedy decoding also hurts small Qwen3.5: loop share 45.8% (4B) and 32.8% (9B) greedy, while only 2-3% hit the limit under the sampled protocol with presence penalty — [arXiv 2612.19633](https://arxiv.org/abs/2612.19633), 2026-12-12 (passages)
- Hobby test, Qwen3.5-35B-A3B: with llama.cpp default sampling ALL quants looped on a prose task (19-21k words); with Unsloth values none did; the author credits presence 1.5 — [strix-benchmarks](https://slb350.github.io/strix-benchmarks/quantization)
- User report 2026-04-29: Qwen3.6-35B-A3B in coding agents loops in FP8, INT4 and NVFP4, with and without `preserve_thinking`; repetition 1.1 + temp 0.4 held until about 30k context — [NVIDIA forum](https://forums.developer.nvidia.com/t/qwen-qwen3-6-35b-a3b-and-fp8-has-landed/366822/180)

**Engine faults that look like model loops**
- **Recurrent state precision (Qwen hybrids).** Storing the Gated DeltaNet state in bf16 instead of FP32 raised runs hitting the 32K cap from 118 to 223 of 590 on Qwen3.5-9B; accuracy fell 85.6% -> 70.8%. With a 128K budget, 85% of the runs that never finished were exact loops. Stochastic rounding at the same width restored it (113 caps, 85.6%). Qwen3-Next-80B-A3B was affected only mildly (16 -> 24) — [arXiv 2611.12127](https://arxiv.org/abs/2611.12127), 2026-11-09 (passages)
- Qwen4's checkpoint config specifies FP32 for this state: 60 MiB per sequence; 30 of 40 layers use it — [arXiv 2612.17856](https://arxiv.org/abs/2612.17856), 2026-12-11 (passages). That paper's SGLang runs nevertheless used `--mamba-ssm-dtype bfloat16`.
- llama.cpp creates its recurrent memory as F32 (`src/llama-model.cpp`). A CUDA commit of 2026-12-22 (#34787) allows BF16 for some inputs of the gated-delta-net decode step (q, k, x), but its code comments say the stored state stays F32 [code].
- **Dropping KV while keeping the recurrent state** (sliding window, context shift, KV eviction) drives hybrids into loops. In the harshest test (KV fully dropped) `<think>` loop rates were 56.3% for Qwen3.6-35B-A3B and 78.1% for Qwen3.5-27B, versus 0% for pure-attention Qwen3. The proposed training-free fix, ReSink, brought both to 0% — [arXiv 2612.32186](https://arxiv.org/abs/2612.32186), 2026-12-19 (passages)
- **Penalties silently ignored:** Ollama's Go runner accepted but discarded repeat/presence/frequency penalties for Qwen3.5 (reported 2026-02-27; issue still open) — [ollama #14493](https://github.com/ollama/ollama/issues/14493). Penalties are passed on in the current llama-server path [code].
- **Lost reasoning history:** llama.cpp's WebUI dropped reasoning from earlier tool rounds despite `preserve_thinking`; fixed 2026-04-23 — [llama.cpp #22255](https://github.com/ggml-org/llama.cpp/issues/22255)
- **Chat template:** community template v20 for Qwen3.5/3.6 caused repeated agent actions; its author says v21 (2026-07-02) fixes `preserve_thinking` loops — [discussion 39](https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates/discussions/39) (author's claim, not verified)
- **Tool call inside `<think>`:** Qwen3.5/3.6 stop early; closed 2026-11-14. One user also blamed MTP plus thinking for 45K-token loops, another blamed DRY for degeneration (both unverified) — [llama.cpp #20837](https://github.com/ggml-org/llama.cpp/issues/20837)
- **Batching/cache bug:** oMLX 0.3.7 looped with Qwen3.6-35B-A3B, 0.3.6 did not; users report it gone in 0.3.8 — [omlx #934](https://github.com/jundot/omlx/issues/934)
- **CUDA 13.2:** Unsloth warns of gibberish; use below 13.2 or 13.3. For gibberish it also suggests bf16 KV cache — [Unsloth Qwen3.6](https://unsloth.ai/docs/models/qwen3.6.md)
- **Bad quant files:** Qwen3.5 dynamic quants with MXFP4 layers were blamed for garbage/repetition and replaced on 2026-02-27 — [discussion 5](https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/discussions/5)
- **Sensitive tensors:** `ssm_out` at q2_k and any `attn_*` tensor hurt hybrids most; `ffn_up_exps`/`ffn_gate_exps` tolerate 3 bit — [Unsloth GGUF benchmarks](https://unsloth.ai/docs/models/qwen3.5/gguf-benchmarks.md) (measured as KLD, not loops)

### Inferences
- At IQ3_XXS a loop rate between the BF16 and 2-bit rows above is plausible, but not measured. Methods and tensor mixes differ, so do not interpolate a number.
- First checks in the own engines, before any new guard: (1) is the recurrent state FP32 on every card and in every checkpoint/restore; (2) does any path drop KV but keep the state; (3) which penalty window is active.
- Presence 1.5 is Qwen's general advice but 0.0 for precise coding, so for coding agents it fits better as an escalation after a detected loop than as a default.

### Gaps
- No measured loop rate for Qwen4 at any quantization; none for IQ3_XXS of any Qwen MoE.
- No controlled measurement of attention-KV quantization (q8/q4) against loop rate for these models found.
- Not checked: the precision of RustingStrata's state on the GPU. Its CPU interfaces use f32 [code].

## 3. Cheap model-side remedies, and what can be downloaded

### Takeaway
There is ONE directly relevant download: AntiLoop for Qwen3.6-35B-A3B (25.3% -> 3.5% loops on its own test). Nothing equivalent was found for Qwen4, and no anti-loop control vector for any Qwen MoE. The most interesting training-free idea for this architecture is changing four decay scalars in Gated DeltaNet heads, tested so far only on small dense Qwen3.5.

### Cited Findings

**Downloadable**

| What | For | Effect | Format / licence |
|---|---|---|---|
| [AntiLoop-NVFP4](https://huggingface.co/N8Programs/Qwen3.6-35B-A3B-AntiLoop-NVFP4), [BF16](https://huggingface.co/N8Programs/Qwen3.6-35B-A3B-AntiLoop) | Qwen3.6-35B-A3B | loops 72/285 -> 10/285; with presence 1.5: 30 -> 1. GPQA and GSM8K unchanged within noise | merged weights, Apache 2.0 |
| [qwen35-9b-antidoom-qlora](https://huggingface.co/jiguack/qwen35-9b-antidoom-qlora) | Qwen3.5-9B | loops 48.4% -> 26.8% (19.6% for another run); accuracy 55.6% -> 68.0% on 153 problems; re-measured 2026-08-31 | LoRA r=128 and Q4_K_M GGUF, licence "other" |
| Gemma-4 "noloop" (edgerunner-ai on Hugging Face, named in the paper) | Gemma 4 only | 46/384 -> 12/384 loops | edited weights — [arXiv 2606.13705](https://arxiv.org/html/2606.13705) |

- AntiLoop details: SFT on only 178 targets plus a KL term that ties normal prompts to the base model. Limits stated by its author: narrow fine-tune; loops judged by another model (88-95% agreement with 42 hand labels); quality tested in FP8 with runtime LoRA, not at presence 1.5. The card says a separate LoRA adapter exists in the BF16 repo, while that repo describes itself as merged: CONFLICT, check the file list. No GGUF was seen.
- Looped-Qwen4 (status 2026-12-07, experimental) says nothing about repetition loops; it claims about half the thinking tokens for planning and bug fixing at 3 passes, almost none saved in open maths; MTP is off while looping — [card](https://huggingface.co/netprojects/Looped-Qwen4)
- Control vectors found for Qwen were about refusal, not loops, e.g. [msuiche/Qwen3.8-27B-abliterated-cvec](https://huggingface.co/msuiche/Qwen3.8-27B-abliterated-cvec) (search result, page not opened).

**Methods with code**
- **Antidoom / FTPO** (Liquid AI, 2026-07-07): preference training on only the first token of the first repeat. Qwen3.5-4B 22.9% -> 1% loops (greedy); LFM2.5-2.6B 10.2% -> 1.4%. Cost: about 1 h data generation on 8 MI325 plus 1-2 h training on one MI325; LoRA rank 128-256. No weights linked — [blog](https://www.liquid.ai/blog/antidoom), [code](https://github.com/Liquid4All/antidoom)
- Warning: in an independent test an FTPO run reached 0/400 loops with early stopping, but a full-epoch checkpoint degraded six of seven capability scores. The same paper's 100-neuron edit on Qwen3.5-4B cut flagged outputs only from 181 to 104 — [arXiv 2606.13705](https://arxiv.org/html/2606.13705) (v2, 2026-08-24)
- **DPO against degeneration:** rejected examples are the model's own loops; 37-87% fewer loops than after SFT, on 3-7B OCR models — [Dharma-AI](https://huggingface.co/blog/Dharma-AI/text-degeneration-a-production-failure-mode), 2026-05-22
- **Horizon truncation:** shorten the memory of four Gated DeltaNet heads by adding ln(c) to their `A_log` value; four numbers, no training. Qwen3.5-2B: loop share 30.2% -> 14.3%, MATH-500 +16.2 points at c=4096; c=32 gives 55% of the reduction and removed the measured side effects. A rule picks the heads from about 16 of the model's own loops (10 GPU-minutes at 2B, 51 at 9B). Mainly removes SHORT-period loops. LIMITS: with forced termination the gain mostly disappears; at 4B it cost 6.8 points in variable tracking at c=4096; no MoE and no Qwen4 result seen — [arXiv 2612.19633](https://arxiv.org/abs/2612.19633), [code](https://github.com/skethz/beyond-loop-escape)
- Sobering check of such edits: simply turning thinking off recovered 93% of the MATH-500 gain of a published anti-loop weight edit on Qwen3.5-0.8B — [arXiv 2611.38097](https://arxiv.org/abs/2611.38097), 2026-11-26 (passages)
- Negative result: an LLM-designed training-free edit improved the development set, then failed on the test set (68 vs 74 solved) — [arXiv 2611.20419](https://arxiv.org/abs/2611.20419)

**Quantization that keeps loops low**
- **RTAQ:** about 2% of the experts fire right before `</think>`; keep those at 3 bit and the rest near 2 bit. Qwen3.6-35B-A3B averages 85.8% versus 87.9% BF16 at 2.02 bit. Loops still 9.4% on code. Code published; no ready weights seen — [paper](https://arxiv.org/abs/2611.37751), [code](https://github.com/kaist-flexml-lab/RTAQ)
- **On-policy distillation after quantization-aware training:** loops on MATH-500 70% -> 17% (BF16 12%) for Qwen3-0.6B at 2.79 bit; needs training; tested up to 4B — [arXiv 2609.26708](https://arxiv.org/abs/2609.26708), 2026-09-22 (passages)
- **ConciseQuant:** Qwen3.5-9B W4A4, MATH-500 48.2% -> 56.4%, mostly by rescuing truncated answers — [arXiv 2612.24291](https://arxiv.org/abs/2612.24291), 2026-12-15 (passages)
- An alternative Qwen4 IQ3_XXS from a research group exists (GSQ-RCO, 15.54 GB, `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`), but the page found reports no loop or quality test — [contextstudios](https://www.contextstudios.ai/local-ai/witcheer--qwen4-35b-a3b-gsq-rco-iq3xxs-llamacpp-mtp-rtx5090.md)

### Inferences
- AntiLoop is trained for Qwen3.6; its weights or LoRA should not be expected to work on Qwen4.
- RTAQ's idea transfers without its code: log which experts fire just before `</think>` and keep them at higher precision. In an offloading engine that costs little memory.
- Horizon truncation would be a tiny load-time option in the engine, but for a 35B MoE it is an experiment, not a remedy.

### Gaps
- No Qwen4 anti-loop adapter, vector or fine-tune found (searches on 2026-12-29).
- FINDINGS.md of [ETL-EDGE-AI/anti-loop](https://github.com/ETL-EDGE-AI/anti-loop/blob/main/FINDINGS.md) (loop rates by KV precision, 5,361 training pairs) could not be opened. The model card mentions 7.2% loops for adapter + repeat penalty with a q4_0 cache.
- No unlikelihood-training result for Qwen MoE models found.

## 4. Benchmarks and metrics a small project can run

### Takeaway
LoopHard (285 prompts, 6144 tokens each) is ready-made and was built with a Qwen 35B-A3B. A mechanical metric needs no judge model: share of answers hitting the limit whose tail is periodic.

### Cited Findings
- **LoopHard:** 285 prompts, Apache 2.0, thinking on, temp 0.7, top_p 0.95, top_k 20, max 6144 tokens. Published reference: 25.26% for Qwen3.6-35B-A3B NVFP4. Official metric needs a judge (GLM-5.2) — [dataset](https://huggingface.co/datasets/N8Programs/LoopHard)
- **antidoom-mix-v1.0** prompts plus an open detector; also covers low temperature — [blog](https://www.liquid.ai/blog/antidoom)
- **Definitions in use:**

| Source | A run counts as a loop when |
|---|---|
| [Antidoom](https://github.com/Liquid4All/antidoom) [code] | >= 4 repeats, >= 60 characters in total, period <= 1024 characters |
| [2512.12895](https://arxiv.org/abs/2512.12895) | some 30-gram occurs >= 20 times (strict) |
| [2606.02011](https://arxiv.org/abs/2606.02011) | some 20-gram >= 4 times in the last 1024 tokens |
| [2612.11997](https://arxiv.org/abs/2612.11997) | last 2048 tokens match themselves shifted by p <= 1024 at >= 90% of positions |
| [2612.19633](https://arxiv.org/abs/2612.19633) | last 64 tokens already started >= 2 times earlier; checked every 32 tokens |
| [2612.32186](https://arxiv.org/abs/2612.32186) | unique 4-gram ratio < 0.55, or < 0.72 without end token |

- Report cap rate, output length and state precision next to accuracy, as recommended by [arXiv 2611.12127](https://arxiv.org/abs/2611.12127). A short token limit hides loops — [arXiv 2606.02011](https://arxiv.org/abs/2606.02011)

### Inferences
- Upper bound for LoopHard: 285 x 6144 = 1.75 million tokens. At 30-70 tokens/s that is about 7-16 hours per setting, less when answers end early. A fixed subset of 60 prompts is about 1.5-3.4 hours, enough only for large differences.
- Compare settings on the SAME prompts and count pairs that change (McNemar), as the LoopHard author does.
- Count false alarms too: run the detector over normal agent transcripts (tables, JSON, test lists). The published rules wrongly stopped 2 of 360 good replies ([2611.20419](https://arxiv.org/abs/2611.20419)) and at most 2.9% of traces ([2612.11997](https://arxiv.org/abs/2612.11997)).

### Gaps
- No public leaderboard of loop rates by GGUF quantization found.
- The Firecrawl account ran out of credits during this work; its web and developer search were unavailable, so coverage of small GitHub projects is thinner than planned.
