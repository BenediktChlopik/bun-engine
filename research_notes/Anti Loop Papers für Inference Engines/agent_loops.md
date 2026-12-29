# Agent loops: repeated tool calls across turns, and how to detect and break them from the server

Status: 29 December 2026.

How the sources were read:
- Papers: passages and tables pulled from the arXiv HTML through the Firecrawl paper index. Not every paper was read end to end. Papers known only from the abstract are marked "abstract only".
- Agent programs: source code cloned from GitHub on 29 December 2026 and read directly. Links carry the commit. Nothing was run.
- Dates behind papers are the first arXiv version.

Words used here:
- "identical call" = same tool name and same arguments. "no-new-information repeat" = identical call AND identical result.
- "server-only" = possible for a server that sees the chat requests and controls decoding, with no change to the agent program.

## How often do coding agents loop (model size, quantization, context length)?

### Takeaway
Small and mid-size open models loop often (24-34% of SWE-bench runs with more than 10 identical actions in a row for fine-tuned 7B/32B models; 26-57% of runs with at least one no-new-information repeat for Qwen3 8B-32B on a tool benchmark). Frontier models do so rarely (about 2-5% of runs). Family matters more than size, summarising the history roughly doubles the rate for an 8B model, and there is only thin evidence for about 3 bits per weight.

### Cited Findings

**By model size and family**
- SWE-Protégé, SWE-bench Verified, runs with more than 10 identical tool actions in a row: SWE-agent-LM-7B 33.6%, SWE-agent-LM-32B 24.4%, Claude Sonnet 3.7 and 4.5 both 1.8%. The authors' own 7B after supervised training: 31.0% (19.0% above 20 repeats, 8.0% above 40) — [SWE-Protégé, 25 Feb 2026](https://arxiv.org/abs/2602.22124)
- DeLoop, CodeGym (tool-use version of coding tasks), run counts as looping when at least ONE step repeats an earlier call and gets a byte-identical result. Full history: Qwen3-8B 29.0%, Qwen3-14B 33.3%, Qwen3-32B 26.0%, Llama-3.1-8B 44.0%. This is a loose definition: one single repeat is enough — [DeLoop, 14 Oct 2026](https://arxiv.org/abs/2610.19376)
- In the same paper looping runs fail more often than loop-free runs: Qwen3-8B 84.9% vs 67.7%, Qwen3-14B 70.8% vs 47.7%, Gemini 3.1 Pro 47.6% vs 11.7%. This is a correlation, not proof that the loop caused the failure — [DeLoop](https://arxiv.org/abs/2610.19376)
- "Retry, Repeat or Quit": 15 local models from 0.36B to 8B served with Ollama, mostly Q4_K_M, 96 tasks. Exact repeat of a call after a failure where repeating is wrong: 0% to 70% by model, 27.2% pooled. By family: SmolLM2 54%, Gemma 3 40%, Llama 3 38%, Qwen2.5 4%, Qwen3 0%. Size alone is not significant (rho = -0.34, p = 0.21). 87% of these repeats follow calls with invalid arguments — [Retry, Repeat or Quit, 5 Dec 2026](https://arxiv.org/abs/2612.08648)
- Same paper: with thinking switched on, Qwen3 still almost never repeats a failed call (only the 0.6B, 2 of 16 failures). The typical Qwen error there is giving up too early, not looping — [Retry, Repeat or Quit](https://arxiv.org/abs/2612.08648)

**In production with frontier models**
- Wink (Meta), 42,920 real sessions: loops in 5.21% of trajectories. By model: Sonnet 4.5 2.18%, Opus 4.5 3.59%; the newer model looped more. Loop label from an LLM classifier; signs include three or more same or similar calls in a row — [Wink, 19 Feb 2026](https://arxiv.org/abs/2602.17037)
- Issue trackers of 20 coding-agent programs: loop-related reports rose from 34.6 to 88.3 per 10,000 issues between Q1 2025 and Q3 2026. Repeated identical calls are the largest class (1,110 of 2,452), but the authors call that an upper bound because their strict precision for this class is only 0.4 — [Self-Induced Livelock, 17 Dec 2026](https://arxiv.org/abs/2612.29384)

**By context handling**
- Summarising the history at 4,096 tokens raises the loop rate of Qwen3-8B from 29.0% to 57.3%, at 2,048 tokens to 64.7%; Qwen3-14B 33.3% to 42.9%, Qwen3-32B 26.0% to 38.5%. Plain truncation is worst (65.3%) — [DeLoop](https://arxiv.org/abs/2610.19376)
- A second mechanism lies in the agent program: compaction throws away a file, the model reads it again, this triggers the next compaction. With GPT-5-mini 11 of 40 runs looped in the "pi" program and 2 of 40 in opencode below a critical compaction size, none of 120 above it — [Self-Induced Livelock](https://arxiv.org/abs/2612.29384)

**By quantization**
- Closest evidence for about 3 bits: PolAgentBench, llama.cpp GGUF, 67 tool tasks, 25 of them classified by failure type. For the 7B model "tool fixation" jumps to 11 of 20 failures at Q3_K_M, against 0-2 at Q4 to Q8; failing runs cost a median 26,833 tokens at Q3_K_M against 10,793 at Q4_K_M. The 11B sibling (3 of 10) and Llama-PLLuM-8B (1 of 22) do not show this. All three collapse between Q3_K_M and Q2_K — [Quantization Thresholds Replicate, 25 Sep 2026](https://arxiv.org/abs/2609.32042)
- "Flat Score, Amplified Failures", tau2-bench, 16/8/4 bit: 4 bit multiplies errors the model already makes (Gemma-4-31B: invented tool names 649 to 1,646 events) and creates almost no new error types. Qwen-3.6 was not amplified in any of its four cells — [Flat Score, 29 Jul 2026](https://arxiv.org/abs/2607.27275)
- Energy study with llama.cpp and 24B/30B models: on some tasks 4 bit needs clearly more tokens per finished task than 8 bit, among other things through malformed tool calls and re-running tests that had already passed. In long repository sessions 4 bit finished at least as many repairs as 8 bit — [Energy cost of quantized agents, 23 Oct 2026](https://arxiv.org/abs/2610.32417)

**Wasted effort that is not a strict loop**
- 1,200 SWE-bench runs with Claude Code and Mini-SWE-Agent: tests re-run without need in 49.67-83.00% of tasks, but at most 5.39% of task cost — [Cost-Inefficient Behaviors, 25 Sep 2026](https://arxiv.org/abs/2609.30725)

### Inferences
- The project's real case (`read index.html` 15 times) matches the strictest and safest definition: identical call and, if the file did not change, identical result. It is a tool-level loop, not a text-level one, which is why a 48-token copy limit on reasoning missed it.
- At a true loop rate of 2-5% even a small false-alarm rate hurts. Own calculation: a detector that catches every loop and wrongly fires in 1% of healthy runs is right in about 69% of alarms at a 2.2% loop rate and about 85% at 5.2%.

### Gaps
- No study found that measures agent loops for Qwen4-35B-A3B, for a 35B-A3B mixture-of-experts model at about 3 bits, or for loop rate as a direct function of bits per weight.
- The exact definition of "tool fixation" in PolAgentBench was not read.
- No loop rate for Terminal-Bench by model was found in the passages read. "Failure is a Process" (10 Jul 2026, https://arxiv.org/abs/2607.09510) describes repeated fixing of a wrongly diagnosed cause as a common form of failed recovery, but no percentage was found.

## Which detectors and interventions were measured, and which did harm?

### Takeaway
Detecting is the easy part: identical call plus identical result is precise and cheap. Breaking the loop is hard for small models: in the most direct comparison (Qwen3-8B) reminder, blocking, ending the run, higher temperature and repetition penalty all left the loop rate at 47-66%. What moves the next action is changing the context the model sees, and even that mostly saves tokens instead of raising the success rate.

### Cited Findings

**Direct comparison of controls without training: DeLoop, Qwen3-8B, CodeGym, summarised history** ([DeLoop, 14 Oct 2026](https://arxiv.org/abs/2610.19376))

| Control | Loop rate % | Success % | Steps | Tokens per task (k) |
|---|---|---|---|---|
| none | 57.3 | 25.1 | 15.00 | 23.9 |
| block exact duplicate, return the earlier result plus a warning | 46.7 (counts refused calls; 5.7 among executed calls) | 25.3 | 14.71 | 24.9 |
| temperature 0.7 | 63.3 | 29.3 | 16.99 | 18.5 |
| repetition penalty 1.2 | 65.7 | 29.0 | 16.85 | 14.7 |
| self-critique when stuck | 55.3 | 24.3 | 14.62 | 24.1 |
| end the run when stuck | 57.3 | 21.7 | 13.08 | 21.6 |
| reminder when stuck | 58.7 | 23.7 | 14.85 | 23.2 |
| DPO training on the model's own loops | 6.1 | 25.9 | 4.67 | 12.7 |

- With the blocker the model still proposes an already executed call in 71.3% of tasks (69.8% without), so the blocker saves no model compute — [DeLoop](https://arxiv.org/abs/2610.19376)
- Not every repeat is waste: for the untrained model 29.9% of repeated calls returned NEW information. A detector without a result comparison would flag those too — [DeLoop](https://arxiv.org/abs/2610.19376)

**Guard messages and "do not repeat" instructions on small local models**
- "Retry, Repeat or Quit", 15 models: the loop guard intervened in 360 episodes, in 308 the model sent the blocked call again, 311 still ended in a loop. Loop rate 22.5% vs 22.6%, success 38.4% vs 38.1%. A "never repeat" rule in the prompt raised repeats by 3.3 points — [Retry, Repeat or Quit, 5 Dec 2026](https://arxiv.org/abs/2612.08648)
- Same paper, replacing the failed call in the history by a short note without the call text: loops 22.6% to 14.9%, time per episode -32%, success +1.0 (not significant). By model: Qwen3-8B success 75% to 86%, Llama 3.1 8B 67% to 83% although its repeats rose from 21% to 61%, Qwen2.5-3B 69% to 55%. Hiding the ERROR TEXT costs 9.6 points of success — [Retry, Repeat or Quit](https://arxiv.org/abs/2612.08648)

**Ban at the decoder (what an inference server can do best)**
- "Feedback That Backfires", rollouts with a 0.5B model on 24 tasks: making earlier FAILED call strings unreachable while decoding lowers exact repeats from 31% to 8% and looping rollouts from 29% to 12%, with no extra tokens and unchanged success. Replacing the call by a description: 16% repeats, 8% loops. Both together: 7% repeats, 4% loops. Deleting the failed step and retrying from the clean context is worst: 80% repeats, 67% loops (greedy decoding) — [Feedback That Backfires, 24 Aug 2026](https://arxiv.org/abs/2608.23651)

**Changing the context: reset vs partial clean-up**
- "Absorbed in Inertia", four open computer-use agents. Trigger: same screen and same action k times in a row with unchanged screen. Share of next proposals that repeat the action: unmodified 80-88%, activation steering 69-86%, deleting only the later copies and adding a note 61-74%, full reset to task plus current screen 0-4% — [Absorbed in Inertia, 29 Sep 2026](https://arxiv.org/abs/2609.37176)
- Its method R3 (reset, search up to three fresh proposals until the screen changes, then restore the history before the loop and append the new action) lowers repeats by 17-43% over full runs. Task score changes by +0.6, +1.2, -2.5 and -0.9 points, so no clear gain — [Absorbed in Inertia](https://arxiv.org/abs/2609.37176)

**Monitors with a second, stronger model**
- LivePlan: rule-based monitor (repeated cycles in a graph of actions; seven or more steps in the same phase), a stronger model writes the advice. SWE-bench Verified: DeepSeek-V3 38.2 to 49.4%, Gemini-2.5-Flash 37.8 to 48.4%, MiniMax-M2.5 74.2 to 79.2%. With fixed texts instead of a model, on SWE-bench Pro: +1.7 to +5.8 points against +5.5 to +15.2. Oscillating actions are rejected before execution, at most five times in a row — [LivePlan, 7 Aug 2026](https://arxiv.org/abs/2608.06701)
- Cadence (GPT-5.2 watches Gemini-2.5-Flash, SWE-bench Lite, mini-swe-agent): 17.0 to 42.3%; fixed rules with fixed texts only 24.0%, and on the Moatless program 24.0 to 25.7% with 26% fewer solved tasks per token. Rules stayed silent in 35 of 152 failed tasks — [Cadence, 8 Oct 2026](https://arxiv.org/abs/2610.12269)
- ProcPilot edits the history (removes redundant steps chosen by an LLM judge) and restores the workspace: +5.7 to +17.4% relative resolve rate, including Qwen3.6-27B. Replacing the edit by a reminder message drops Devstral from 60.8 to 55.4%. Damage: 7.0-11.6% of tasks solved before are lost on SWE-bench Verified, 2.2-24.1% on Pro — [ProcPilot, 19 Dec 2026](https://arxiv.org/abs/2612.32257)
- Wink: LLM check every five steps, reminder in a system-reminder tag, live A/B test over 15 days: tokens per session -5.3%, failed tool calls -4.2%, human interventions -4.2%. Of the cases that did not recover, 37% ignored the reminder — [Wink, 19 Feb 2026](https://arxiv.org/abs/2602.17037)

**A detector that sits between agent and model (closest to this project)**
- The "governor" from the livelock paper is a proxy that sees only chat requests (chat completions, messages, responses) and forwards them unchanged. Progress = a tool result with a new call id whose never-seen lines make up at least 64 characters and 10% of the text, or a write call with a new tool-and-arguments combination. After K = 3 compaction rounds without progress it answers by itself, with a final message or a non-retryable error — [Self-Induced Livelock, 17 Dec 2026](https://arxiv.org/abs/2612.29384)
- Result: 48 of 48 held-out scripted loops stopped, 48 of 48 controls untouched, 86.8-99.8% fewer tokens on loops. With the real model GPT-5-mini it stopped all ten "pi" runs below the critical size, while six of ten comparable unguarded runs succeeded: a real risk of stopping too early — [Self-Induced Livelock](https://arxiv.org/abs/2612.29384)
- Its limit, stated by the authors: it counts compaction rounds, so loops that never compact are NOT caught — [Self-Induced Livelock](https://arxiv.org/abs/2612.29384)

**Trained monitors and stopping early**
- AgentStop (Brave), local agents with Qwen3-30B-A3B and Qwen3-Coder-30B-A3B: small tree model on the ten lowest token log-probabilities per step plus simple features. 15-20% less wasted energy for under 5% lost success, but only 0.6-0.7 AUC, and no better than chance for Qwen3-1.7B — [AgentStop, 1 May 2026](https://arxiv.org/abs/2605.15206)
- FailFast-RestartSmart (0.6B monitor): 14.6-20.4% fewer tokens at a target of 5% false alarms. Restart with the old code changes offered: Qwen3.6-27B 66.6 to 71.8% (25% false-alarm budget); cold restart only 66.8% — [FailFast, 4 Aug 2026](https://arxiv.org/abs/2608.03222)
- Counter-evidence: across 147,002 runs, early signals within the same task are at chance (AUC about 0.50), and simply continuing beat cold restarts in 216 of 224 settings — [Continue or Restart?, 26 Oct 2026](https://arxiv.org/abs/2610.35971)
- Telemetry monitors on local agents catch looping in 48-100% of cases depending on the corpus, with 16-17% false alarms on healthy runs in one comparison. For loops a retry did not help; the value was ending the run at step 10 instead of 30 — [Real-Time Detection and Repair, 3 Aug 2026](https://arxiv.org/abs/2608.02464)

**Similarity instead of equality**
- Unsupervised cycle detection on 1,575 runs of a stock-market agent: call structure alone F1 0.45 (precision 0.30), semantic similarity above 0.85 alone F1 0.28 (precision 0.16, 267 false positives) — [Unsupervised Cycle Detection, 31 Oct 2025](https://arxiv.org/abs/2511.10650)

### Inferences
- Embedding similarity is the wrong first tool here: many false alarms, extra compute. Hash of name and sorted arguments plus hash of the result needs neither.
- The results fit the project's own trial: a note in the reasoning can stop a replayed loop, but a static note is weak in free runs with small models. The studies where reminders worked used frontier models or a stronger adviser.
- The project's "blocking the copied token" worked on reasoning text. The measured ban acts on the whole failed tool-call string, which is a different and narrower intervention. It has only been measured on a 0.5B model with 24 tasks.
- Expect saved time and tokens, not more solved tasks. No control without training in these studies raised success reliably without a stronger second model.

### Gaps
- No measurement found of a decoder ban on tool calls for a model of 8B or more, or for calls that succeeded (such as `read index.html`) rather than failed.
- No study found that tests a server-only intervention on a real coding benchmark with a local quantized model.
- HiSentinel (30 Sep 2026, https://arxiv.org/abs/2609.39957, trained 0.6B/1.7B sentinels before execution) and AgentLoop (27 Sep 2026, https://arxiv.org/abs/2609.33315): abstract only.

## What do real agent programs do (exact thresholds)?

### Takeaway
Nearly all compare tool name plus arguments exactly and act at 3 to 5 repeats; only OpenHands and Crush also compare the result. In opencode the check looks only at the current assistant message, so by reading the code it should not fire for one repeated call per turn, which is the project's case.

### Cited Findings

| Program (commit date) | Detection rule | Reaction | Source |
|---|---|---|---|
| opencode v1.19.6 (17 Nov 2026) | last 3 parts of the CURRENT assistant message are the same tool with equal JSON input | permission `doom_loop`, default "ask" | [processor.ts](https://github.com/sst/opencode/blob/v1.19.6/packages/opencode/src/session/processor.ts) |
| Gemini CLI (23 Dec 2026) | SHA-256 of name and arguments; a pattern of 1 to 5 calls repeated 5 times in a row. From turn 30 also an LLM check every 5-15 turns, confidence at least 0.9, confirmed by a second model | 1st hit: feedback message and new turn; 2nd hit: stop | [loopDetectionService.ts](https://github.com/google-gemini/gemini-cli/blob/65067659da4db7a7f354379b7aa118b3cf2b749a/packages/core/src/services/loopDetectionService.ts), [client.ts](https://github.com/google-gemini/gemini-cli/blob/65067659da4db7a7f354379b7aa118b3cf2b749a/packages/core/src/core/client.ts) |
| OpenHands SDK (28 Dec 2026) | window of 20 events since the last user message: 4 identical action+result pairs; same action with error; 3 agent messages in a row; A-B-A-B pattern over 6 | error streak of 3: one reminder, one more: stop; other patterns: status STUCK | [stuck_detector.py](https://github.com/OpenHands/software-agent-sdk/blob/de083aaac0ffa744f25bca5ff09adcd10b892a57/openhands-sdk/openhands/sdk/conversation/stuck_detector.py) |
| Cline SDK (16 Dec 2026) | same name and sorted arguments in a row | 3: user message suggesting another approach; 5: stop via the mistake counter | [loop-detection.ts](https://github.com/cline/cline/blob/9989d14323e87ca176c90916100e9437751b9129/sdk/packages/core/src/runtime/safety/loop-detection.ts) |
| Roo Code (15 May 2026) | same name and sorted arguments in a row, class default 3 repeats after the first call | call not executed, user is asked | [ToolRepetitionDetector.ts](https://github.com/RooCodeInc/Roo-Code/blob/b867ec9145750d0ae1ff7f02d35406e9bf2a0b16/src/core/tools/ToolRepetitionDetector.ts) |
| Qwen Code (29 Dec 2026) | same name and sorted arguments, 5 in a row, changeable by environment variable; results can be marked neutral and then reset the count | user is asked (once / session / deny); without a user: denied | [doom-loop-guard.ts](https://github.com/QwenLM/qwen-code/blob/12269b2091bbd3452dc4b6b380239e69692dc4e1/packages/harness/core/src/core/doom-loop-guard.ts) |
| Crush (29 Dec 2026) | SHA-256 over name, input AND result per step; more than 5 equal ones in the last 10 steps, not necessarily in a row | turn stops | [loop_detection.go](https://github.com/charmbracelet/crush/blob/d4da1f66847ea86041d58318459aaac7f3e37bff/internal/agent/loop_detection.go) |
| Goose (24 Dec 2026) | same call in a row above a limit; created without a limit, so off unless set | call denied | [tool_monitor.rs](https://github.com/block/goose/blob/250d77def390b48065d22aa8841e1404361b69d8/crates/goose/src/tool_monitor.rs) |
| OpenDev (paper) | MD5 of name and arguments, 3 or more in the last 20 calls | warning and call skipped; on recurrence ask the user | [OpenDev, 5 Mar 2026](https://arxiv.org/abs/2603.05344) |

- opencode detail: the check loads the parts of `ctx.assistantMessage.id` only ([processor.ts](https://github.com/sst/opencode/blob/v1.19.6/packages/opencode/src/session/processor.ts)), and the run loop creates a new assistant message for every step ([prompt.ts](https://github.com/sst/opencode/blob/v1.19.6/packages/opencode/src/session/prompt.ts)). The documentation describes the trigger without this limit ([permissions.mdx](https://github.com/sst/opencode/blob/0d4c90b8b99a983b9ea9699309ca524640086a3e/services/site/src/docs/v1/content/permissions.mdx)).
- In the current opencode main branch (29 Dec 2026) the `doom_loop` permission still exists in the configuration and the interface, but a text search of `packages/core/src` found no code that triggers it — [opencode main](https://github.com/sst/opencode/tree/0d4c90b8b99a983b9ea9699309ca524640086a3e)
- OpenHands also compares the visible "thought" text of valid actions. A repeat with a differently worded thought does not count — [stuck_detector.py](https://github.com/OpenHands/software-agent-sdk/blob/de083aaac0ffa744f25bca5ff09adcd10b892a57/openhands-sdk/openhands/sdk/conversation/stuck_detector.py)
- Gemini CLI's prompt for the LLM check lists what is NOT a loop: same tool on different files, edits at different places of one file, builds re-run after a change, retries with changed arguments — [loopDetectionService.ts](https://github.com/google-gemini/gemini-cli/blob/65067659da4db7a7f354379b7aa118b3cf2b749a/packages/core/src/services/loopDetectionService.ts)
- Field effect: opencode added its detector on 30 Oct 2025 (v0.15.29). Reports of repeated calls were 2.30 per 1,000 issues before and 2.28 after. Over 46 guards in five programs only 13 had a lower report rate afterwards. The authors note that such counts cannot show how many loops were prevented — [Self-Induced Livelock, 17 Dec 2026](https://arxiv.org/abs/2612.29384)

### Inferences
- The opencode finding is from reading code, not from a run. It would explain why 15 single `read index.html` turns passed without a prompt. Quick test: a fake model that returns the same call each turn.
- If the server ends or blocks something itself, the agent's own guards (3 to 5 repeats) may act in parallel. The server should act at the 3rd or 4th identical pair.

### Gaps
- Claude Code: closed source, thresholds not checked.
- Codex: a text search for "doom", "repeated tool/call" and "loop detect" in codex-rs gave no hit that names such a detector; not proof that none exists.
- Measured false-alarm rates of these built-in detectors were not found for any program.

## What causes agent loops, and does changing the history break them?

### Takeaway
Two causes are measured: the model copies its own earlier actions from the context, and it loses the record of what it did. They pull in opposite directions: deleting the record of a completed call makes the repeat far more likely, while many identical copies in the history also feed it. So keep one record, but not verbatim copies.

### Cited Findings

**Copying itself**
- "Conversational inertia": attention goes along the diagonal to the model's own earlier answers and grows with context length, while attention to user input stays flat. Clearing the history periodically (grow to 12 rounds, cut to 1) gives an average success of 69.2% vs 65.3% for a sliding window of 6 (Qwen3-8B, eight environments). For tasks with reasoning in every step the authors advise keeping about 6 rounds — [Conversational Inertia, 3 Feb 2026](https://arxiv.org/abs/2602.03664)
- For models up to 1.7B a failed call in the history makes the same call MORE likely; 83% of the effect comes from the call text itself. After two identical failures the log-probability rises by another 3.33 nats, after three by 4.03. Quoting the call again inside the error message adds 0.71. The wording of the error hardly matters — [Feedback That Backfires, 24 Aug 2026](https://arxiv.org/abs/2608.23651)
- From 3B upwards the sign flips: a single failure record makes the repeat less likely (Qwen3-8B: +0.38 nats per token corrective gain) — [Retry, Repeat or Quit, 5 Dec 2026](https://arxiv.org/abs/2612.08648)

**Losing the record**
- Qwen3-8B, 300 reconstructed histories: the last completed call is repeated in 3.3% of samples when its record is present and in 48.8% when it is removed. Still, 25.2% of runs repeat a call that stands word for word in the context — [DeLoop, 14 Oct 2026](https://arxiv.org/abs/2610.19376)
- Lists of past actions or explicit warnings inside the summary do not help: 52.0-62.7% loop rate against 57.3% for a plain summary — [DeLoop](https://arxiv.org/abs/2610.19376)

**Knowing is not acting**
- Up to 89% of repeated actions come with reasoning that admits the action is not working — [Absorbed in Inertia, 29 Sep 2026](https://arxiv.org/abs/2609.37176)

**Dropping reasoning between turns**
- DeepSeek-V4-Flash, 80 tasks: deleting ALL earlier reasoning raised the average score from 62.7 to 71.8 with 62.9% fewer tokens. In fixed-state tests of the same paper, however, deleting all reasoning lowered the score from 0.872 to 0.675, while keeping only the newest reasoning kept 0.872. Hiding an error message made the agent run the same command again — [When Can Agents Forget Their Reasoning?, 24 Sep 2026](https://arxiv.org/abs/2609.29875)
- Contrary result: removing all reasoning cut solved tasks from 89.0 to 73.0% on SWE-bench Verified; removing only restated and filler reasoning (41%) kept 89.5% — [How Do AI Agents Waste Your Money?, 4 Nov 2026](https://arxiv.org/abs/2611.07238)

**Related engine-side cause (belongs to another researcher, noted only)**
- Hybrid models that drop old KV entries but keep the recurrent state fall into repetition loops; tested among others on Qwen3.8-27B — [ReSink, 19 Dec 2026](https://arxiv.org/abs/2612.32186)

### Inferences (design for a server that only sees requests)

1. Detector, server-only: from the message history build pairs (tool name + arguments with sorted keys, hash of the result). Count identical pairs since the last call that can change state (edit, write, shell). Fire at 3 identical pairs in a row, or on an A-B pattern repeated three times. No model call, no text similarity.
2. Do not count: a changed result, a write in between, results that look like a temporary outage or a "still running" status. Repeating is correct there, and 29.9% of repeats returned new information in DeLoop.
3. First step: at the start of a tool call, forbid only the exact argument string of the looping call and let the model choose again. Best measured server-only lever for repeats (31% to 8%), but success stayed unchanged and only a 0.5B model was tested. The server should let the call through after a few refusals, as LivePlan does after five, so that it does not hang.
4. Second step: compute this one answer on a shortened view of the history: task, one non-verbatim note ("index.html was read, unchanged, content below"), the content once, and the newest turns. Full reset changed the next action far better (0-4% repeats) than deleting only the copies (61-74%), but that was measured on screen-control agents.
5. Cost of step 4 on these cards: a changed history breaks the prompt cache from the first changed message on. It should therefore run only on an alarm, and only for that request.
6. Last step: end the answer with a clear message to the user. It saves time but cost 3.4 points of success in DeLoop.
7. A static reminder alone is not worth relying on: no effect in DeLoop or in "Retry, Repeat or Quit", weaker than history editing in ProcPilot.
8. For the project's case, firing at the 3rd identical pair would have come 12 calls before the end of the 15.
9. Evaluate first in "log only" mode on stored opencode requests: count alarms, check each by hand, and only then switch on step 3.

### Gaps
- No paper found that varies the wording or format of past turns on purpose to prevent loops in coding agents and measures it; the closest are history clipping and replacing failed calls.
- No measurement found of how much the reset in step 4 costs in prompt processing on consumer cards.
- Whether opencode sends earlier reasoning back to this server was not checked. It matters for the finding on dropped reasoning.
