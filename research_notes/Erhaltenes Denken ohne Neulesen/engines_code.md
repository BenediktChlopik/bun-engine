# Engines and code: a new user message when earlier thinking is dropped

State: 29 December 2026.

How the code was read: from the local checkouts in `third_party/`, always the upstream commit (`git show HEAD:...`), not our patches, unless marked "our patch". The GitHub links below point to those commits and lines. They were built from commit and line number and were not opened in a browser.

| Engine | Commit read | Licence (file read) |
|---|---|---|
| Strata | `464a7bde` (25 Dec 2026) | MIT |
| RustingStrata 1.9.1 | `5090dc56` (27 Dec 2026) | RustingStrata License 1.0: modify and distribute yes; no resale as an engine; changes must be described, same licence |
| llama.cpp | `fb89eb95` (28 Dec 2026) | MIT |

All 18 web calls are used. Two of them failed (Firecrawl: HTTP 402, no credits) and two GitHub issue searches were blocked (see Gaps). `gh` had no valid token.

## 1. Strata and RustingStrata: is there already a fix for `preserve_thinking=false`?

### Takeaway
No finished fix was found in the code of either engine. Both advise or default to keeping the thinking. But Strata has all three parts needed: a pinned checkpoint at a chosen message (`strata_prefix` / `pin=N`), a prefill-only request (`GEN 0 prefill=1`) and `--conversation-cache-rewind-keep`. RustingStrata has a placement function to copy inside its own code base (NemoChonk's `ckpt_points`).

### Cited Findings

**What the template does (why the cache breaks)**
- Qwen4's encoder with `preserve_thinking=false` empties the reasoning of every assistant message before the LAST message of role `user`. Tool results are role `tool` and do not count as a new user message. So nothing changes during a tool loop; one new user message removes the thinking of all steps since the previous user message at once. — [encoding_qwen4.py, `normalize_messages`](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/terminal/tests/data/qwen4/encoding_qwen4.py#L198-L250)
- A stripped turn is still printed with an empty block: `<|im_start|>assistant\n<think></think>Sunny.<|im_end|>`. The first difference is therefore the token right after `<think>` in the FIRST reply after the previous user message. — [golden.json, `history_reasoning_nopreserve`](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/terminal/tests/data/qwen4/golden.json)
- Default is `preserve_thinking = true`. — [qwen4_dialect.py](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/terminal/serve/qwen4_dialect.py#L1-L20)

**Strata: checkpoints**
- Every prompt is split at its last `<|im_start|>` (`turn_at`) and a checkpoint is saved there; also one at the end of the system prompt (`--prompt-cache-root`) and periodic ones. — [generate.cpp L31948 ff.](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/engine/src/program/generate.cpp#L31948-L32020)
- Strata's docs say this turn checkpoint also serves "a client that drops the reply's thinking" (paraphrase otherwise): the checkpoint fits up to the new turn. That holds for a chat with ONE reply per user message. — [BATCHING.md](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/BATCHING.md#L235-L242)
- Retention: 6 checkpoints by default (`int prompt_cache = 6`); the root is never dropped, the others go by least recent use. — [conv_cache.hpp](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/engine/include/strata/program/conv_cache.hpp), [generate.cpp L1400](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/engine/src/program/generate.cpp#L1400)
- `--prompt-cache-spread` (opt-in): drops the checkpoint whose removal leaves the smallest gap, so points thin out geometrically from the end. Community measurement, 2x CMP 50HX, pi coding agent: without it a 210,528-token prompt that matched for 204,349 tokens resumed at 9,525 and read 201,003 tokens again (100 s); with it an 82,593-token chat with a turn about 6 steps back rewritten resumed at 73,610 (10.2 s against 40.0 s). — [DETAILS.md L916, L1894](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/DETAILS.md#L916)
- `STRATA_CACHE_MESSAGE_BOUNDARY=1` (off by default): one more checkpoint at the turn boundary BEFORE the last one, only for prefixes from 8,192 tokens and, in the code called today, a tail of at most 16,384 (the doc still says 1,024). Measured on 2x RTX 3080 20 GB, Qwen3.8-Flash-Next IQ3_S: first edit 17.236 s -> 11.527 s, reused prefix 22,016 -> 32,831 tokens. The authors say this mixes the checkpoint with a larger chunk size and is not a measured gain of this change alone. It looks one boundary back, so it does not find the last user message behind many tool steps. — [MESSAGE_BOUNDARY_CACHE.md](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/MESSAGE_BOUNDARY_CACHE.md), [message_boundary.hpp](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/engine/include/strata/program/message_boundary.hpp)
- **`strata_prefix` / `pin=N`** (per request, opt-in): `{"messages": K}`, `{"message": I, "chars": N}` or `{"tokens": N}`. The prompt is split there, the checkpoint is pinned and never evicted. One pin at a time; needs `--prompt-cache 3` or more; ignored with images. Built for "one document, many questions": on a P100 with a 64K document, questions 2-5 went from 48.6 s to 0.35-0.53 s. — [RESEARCH_RUNS.md](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/RESEARCH_RUNS.md#L24-L45), [server.py `resolve_prefix`](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/terminal/serve/server.py#L7520), [generate.cpp L31995](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/engine/src/program/generate.cpp#L31995)
- `--conversation-cache-rewind-keep N` (opt-in) names our case in its comment (a client that strips the reasoning): if at most N of the newest tokens lie behind the resume point, the chat is not first copied away. That copy took 4.7-5.0 s at 460K tokens. It saves the copy, not the re-read. — [conv_cache.hpp `rewind_keep`](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/engine/include/strata/program/conv_cache.hpp#L98-L115), [DETAILS.md L923](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/DETAILS.md#L923)

**Strata: giving thinking back**
- `_restore_reasoning`: if the client leaves `reasoning_content` out, the server puts back the thinking it wrote itself. It is matched by the answer's text plus the message before it, up to 4,096 answers. The comment puts the cost without it at about 800 tokens or 3-4 s per turn. This helps with `preserve_thinking=true` and inside a tool loop. With `false` the template removes the restored thinking of older turns again. — [server.py L7709](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/terminal/serve/server.py#L7709-L7760)

**Strata: prefill without output, and stopping**
- `generate(..., max_new=0, prefill_only=True)` sends `GEN 0 prefill=1`: read the prompt, write no token. Used only for split serving (`serve/split.py`). — [server.py L3543](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/terminal/serve/server.py#L3512-L3545)
- `BYIELD`: with several slots a long read stops at its next chunk boundary when a waiting prompt is less than half as long; the part read so far is kept and continued (at most twice per request). This is a ready pattern for "a real request arrives during an early prefill". — [BATCHING.md](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/BATCHING.md#L231-L234)

**RustingStrata 1.9.1**
- `--preserve-thinking` is on by default. Its help text names the problem: the template drops the thinking before the last user message, so each new user message changes earlier text and the chat is read again. The only remedy it offers is to keep the thinking. — [main.rs L283-289](https://github.com/RustingStudio/RustingStrata/blob/5090dc56fc3c2c7c2618be8ec08003255ce6c7ca/src/main.rs#L283-L289)
- Checkpoints inside a prompt (`save_branch`) are taken only WITHIN one read, at least 4,096 tokens after the point where that read began (`let mut last = from`). At most 8; the one with the smallest gap goes first. — [prefill.rs L618-627](https://github.com/RustingStudio/RustingStrata/blob/5090dc56fc3c2c7c2618be8ec08003255ce6c7ca/src/gpu_model/prefill.rs#L618-L627), [gpu_model.rs `trim_branches`](https://github.com/RustingStudio/RustingStrata/blob/5090dc56fc3c2c7c2618be8ec08003255ce6c7ca/src/gpu_model.rs#L3853-L3881)
- After reading the history the state is saved at `keep`, which is the end of the history without the assistant header, and kept as THE saved state. — [prefill.rs L629-631](https://github.com/RustingStudio/RustingStrata/blob/5090dc56fc3c2c7c2618be8ec08003255ce6c7ca/src/gpu_model/prefill.rs#L618-L632)
- **For another model the same repository already does it right:** NemoChonk's `ckpt_points` places checkpoints "as llama.cpp places them": at the start of the last user OR tool message, 4 tokens before the end, and at the end. At most 8, minimum spacing 8,192, pieces of at least 64 tokens. Its comment says a client need not send `reasoning_content` back. — [nemochonk/chat.rs L426 ff.](https://github.com/RustingStudio/RustingStrata/blob/5090dc56fc3c2c7c2618be8ec08003255ce6c7ca/src/nemochonk/chat.rs#L426-L445)

**Our patches (local files, not upstream)**
- `STRATA_KEEP_TURNS`: the state from which a prompt starts becomes a checkpoint; `const TURNS: usize = 2`, so only the last two REQUESTS (`third_party/rustingstrata/src/gpu_model.rs`, `keep_turn`).
- `STRATA_DROP_GONE`: reading stops behind the current piece and what was read is kept (`keep_read` in `src/gpu_model/prefill.rs`, `src/gone.rs`).
- `STRATA_KEEP_THINKING`: exact tokens of earlier replies (`src/replies.rs`). No effect on stripped turns, because restoring is tied to `preserve`.

### Inferences
- **Probable cause of the jump back to 16,896 tokens (Strata log of issue #48; from the code, not tested).** Strata saves one checkpoint per request at the last `<|im_start|>` and keeps 6: the first one plus the 5 used last. In a run with more than about 5 tool steps the checkpoint at the last user message is gone. The next user message removes the thinking of the whole run, so the prompt differs right behind that message, and only the pinned first point still fits: 16,896 in that log. Our `chat_options()` in `scripts/launchers/strata.py` explains the same jumps by the program changing old text; dropped thinking has the same effect without any change by the program. The log alone does not separate the two.
- `--prompt-cache-spread`, which `strata run` already sets, shortens the jump but does not guarantee a point at the user message. A pin does.
- **RustingStrata has the same gap for a different reason.** A tool step reads only a small new piece, usually under 4,096 tokens, so `save_branch` does not fire. With our `STRATA_KEEP_TURNS` only the last two requests have a turn checkpoint; after about three tool steps the one at the user message is gone.
- **Smallest fix in RustingStrata:** keep one extra, PINNED checkpoint. When the last message of a request has role `user`, the state saved at `keep` already lies at the end of that user message (`chat` in `src/main.rs` passes the length of the history without the assistant header), so no extra split and no extra forward is needed. Push it as a checkpoint that neither `TURNS` nor `trim_branches` may drop, until the next real user message replaces it. Cost: one more state (about 66 MB). Then only what came after that message is read again (answers, tool calls, tool results; no thinking).
- This limits the re-read but does not remove it. If most of the 25,000-95,000 tokens are tool results of ONE long agent run, they still have to be read once.
- **Full fix: read ahead while idle.** When a reply ends WITHOUT a tool call, the next message is probably from the user, and the stripped history is already fixed. Render the chat plus an empty user message with `preserve=false`, take the common part with a second rendering that has another dummy text, go back to the pinned state and read up to `<|im_start|>user\n`. If a real request arrives, stop behind the piece (`may_stop`/`keep_read` exist) and go on from there. After a reply WITH a tool call do not do it: the next request needs the state with thinking.
- For vanilla Strata a test without engine changes is possible: send `"strata_prefix": {"messages": K}` with K = number of messages up to and including the last user message, in every request of the run. Untested; the pin was made for documents.

### Gaps
- No issue, PR or discussion of either project on this topic could be read. `github.com/Niko1221/strata/issues?q=preserve_thinking` and `github.com/RustingStudio/RustingStrata/issues?q=thinking+cache` were blocked by the permission check. Two web searches brought no hit from either repository. "No fix found" therefore holds for the code at the commits above, not for open PRs and forks.
- The cause of the 16,896 is not confirmed. Test: in a log, compare each jump with the arrival of a new user message, and with `preserve_thinking=true` in a second run.

## 2. llama.cpp / llama-server

### Takeaway
llama.cpp has the best public placement rule to copy: always a checkpoint before the last real user message, told apart from tool results, protected while one request is processed, plus thinning by an 8,192-token spacing. It has no automatic prefill of the stripped next turn, but `n_predict: 0` makes one possible from outside.

### Cited Findings
- **Placement:** the batch is broken at the start of the last user message, always, and at other user messages only if they lie at least `checkpoint_min_step` behind the last checkpoint. Two more points: `4 + n_ubatch` and 4 tokens before the end of the prompt. — [server-context.cpp L4880-4910](https://github.com/ggml-org/llama.cpp/blob/fb89eb95f8936e56d5ca22241a37f5cb1075dadb/tools/server/server-context.cpp#L4880-L4910); the source cites [PR 20288](https://github.com/ggml-org/llama.cpp/pull/20288) for the end points (PR not opened)
- **What counts as a user message:** token patterns per template. For the Qwen family `<|im_start|>user\n<tool_response>` (Qwen3.5) and `<|im_start|>tool\n` (Qwen4) are role TOOL, only a plain `<|im_start|>user` is USER. So a long tool run does not move the point. — [qwen3-coder.cpp L61-69](https://github.com/ggml-org/llama.cpp/blob/fb89eb95f8936e56d5ca22241a37f5cb1075dadb/common/parsers/qwen3-coder.cpp#L61-L69)
- **Retention:** default 32 checkpoints per slot, spacing 8,192. Kept are: those of the current request, the oldest one, those within the last 8,192 tokens, and the newest of each 8,192 span before that. Over the limit the OLDEST goes. — [common.h L689-691](https://github.com/ggml-org/llama.cpp/blob/fb89eb95f8936e56d5ca22241a37f5cb1075dadb/common/common.h#L689-L691), [server-context.cpp L3040-3075](https://github.com/ggml-org/llama.cpp/blob/fb89eb95f8936e56d5ca22241a37f5cb1075dadb/tools/server/server-context.cpp#L3040-L3075)
- **Disk cache:** when a chat is written to disk, it keeps the checkpoints of the last request plus the nearest ones at or before the first and the LAST USER message. The comment gives the reason: tool calls can put the last user message several requests back. — [server-slot-sched.cpp L286 ff.](https://github.com/ggml-org/llama.cpp/blob/fb89eb95f8936e56d5ca22241a37f5cb1075dadb/tools/server/server-slot-sched.cpp#L286-L322), [server README L371](https://github.com/ggml-org/llama.cpp/blob/fb89eb95f8936e56d5ca22241a37f5cb1075dadb/tools/server/README.md?plain=1#L371)
- **Restore:** the newest checkpoint that ends before the first new token is taken; if none fits, reuse is 0 and the log says "forcing full prompt re-processing". — [server-slot-sched.cpp L20 `get_reuse`](https://github.com/ggml-org/llama.cpp/blob/fb89eb95f8936e56d5ca22241a37f5cb1075dadb/tools/server/server-slot-sched.cpp#L20-L66)
- **`--cache-reuse` / shifting:** switched off at start when the memory cannot shift (`llama_memory_can_shift` false), with the warning that this context does not support it. — [server-context.cpp L1561](https://github.com/ggml-org/llama.cpp/blob/fb89eb95f8936e56d5ca22241a37f5cb1075dadb/tools/server/server-context.cpp#L1561)
- **`--reasoning-preserve` is ON by default now**, `--no-reasoning-preserve` goes back. — [arg.cpp L3993](https://github.com/ggml-org/llama.cpp/blob/fb89eb95f8936e56d5ca22241a37f5cb1075dadb/common/arg.cpp#L3993-L4004)
- **Maintainer's position:** in issue 22384 (26 April 2026, Qwen3.5/3.6-27B, closed) ggerganov called the proposed checkpoint patch incorrect, saw nothing to fix in the server and recommended turning `preserve_thinking` on. The reporter had measured 12,146 re-read tokens (about 11 s) against 31 with his patch (RTX 3090), and objected that it also happened with `preserve_thinking=true`. — [issue 22384](https://github.com/ggml-org/llama.cpp/issues/22384)
- Issue 24714 (Qwen3.5-2B, Qwen3.6-35B-A3B; closed as not planned on 27 August 2026): full re-read when text is appended inside the last message; a contributor called it expected. Thinking was off there, so it is a neighbouring case only. — [issue 24714](https://github.com/ggml-org/llama.cpp/issues/24714)
- **Prefill without output exists for clients:** `n_predict: 0` evaluates the prompt into the cache and writes nothing; `id_slot` picks the slot. — [server README L588, L650](https://github.com/ggml-org/llama.cpp/blob/fb89eb95f8936e56d5ca22241a37f5cb1075dadb/tools/server/README.md?plain=1#L588)

### Inferences
- Shifting cannot help a recurrent model: K/V rows belong to positions and can be cut out, while the recurrent state has already mixed the dropped thinking into one state. Only a copy from before it, or reading again, is exact.
- Port to RustingStrata: (1) recognise the real user message by tokens or, simpler, by the role in the request; (2) never drop this checkpoint; (3) also write it to the shelf on the SSD. Points 2 and 3 are where our patches differ from llama.cpp today.
- In llama.cpp the last-user checkpoint can in principle be thinned out in later requests (only same-request, oldest and span-newest are protected). An explicit pin is safer.

### Gaps
- The PR that introduced the break at the last user message was not identified.
- No measured effect of this placement alone was found.
- No server feature for early prefill of the next turn was found by text search in `tools/server`. PRs could not be searched.

## 3. Other engines

### Takeaway
None of the pages opened describes a checkpoint at the user message for dropped thinking or an idle-time prefill. vLLM has an open proposal in which the APPLICATION marks the checkpoint, the same idea as Strata's `pin`. LM Studio uses a dense fixed grid.

### Cited Findings
- **vLLM (Apache-2.0 not checked), open RFC [55697](https://github.com/vllm-project/vllm/issues/55697), PRs [55873](https://github.com/vllm-project/vllm/pull/55873), [55875](https://github.com/vllm-project/vllm/pull/55875), [55876](https://github.com/vllm-project/vllm/pull/55876):** for Qwen3.5-35B-A3B and other GDN/Mamba models. The client puts `<|mamba_checkpoint|>` into the prompt; the server removes the mark, cuts the prefill exactly there and saves the state. Reason given: states are large, one or two per sequence fit, and the engine cannot guess the right place. All three PRs were unmerged on the page. The 1.39x-7.58x are a kernel micro-benchmark on an L40S, not serving. Thinking is not mentioned. — [vLLM forum](https://discuss.vllm.ai/t/rfc-pr-stack-application-directed-prefix-checkpoints-for-hybrid-gdn-mamba-up-to-7-6x-speedup-on-l40s/2949.md) (forum page opened; RFC and PRs not)
- **SGLang, unified radix cache ([PR 21206](https://github.com/sgl-project/sglang/pull/21206), not opened):** the recurrent part keeps one checkpoint at the reusable end of a prefix and copies it before use; the reusable length is the deepest point that all state kinds accept. Sessions can remember this point against eviction ([PR 29173](https://github.com/sgl-project/sglang/pull/29173), not opened; TTFT 2.9-16.6 % lower, DeepSeek-V4-Pro and Qwen3.5-397B-A17B). Where checkpoints are taken and what happens to dropped thinking is not said. — [LMSYS blog, 11 August 2026](https://www.lmsys.org/blog/2026-08-11-unified-radix-cache)
- **LM Studio mlx-engine 1.8.5 (MIT per the page):** cache copies at every 256 tokens, streamed to one scratch file on disk; on a new request the longest stored prefix is loaded and the rest is read. The page's own example is the rewind after a reply, where the assistant message is appended without its reasoning. Measured on an M3 Max with Qwen3.6-27B 4 bit: extra RAM after a 32,876-token prompt 6.47 -> 1.18 GB. No figure for the rewind itself. — [LM Studio blog](https://lmstudio.ai/blog/mlx-engine-agentic-workloads), [PR 326](https://github.com/lmstudio-ai/mlx-engine/pull/326) (PR not opened)
- MLX-LM [issue 975](https://github.com/ml-explore/mlx-lm/issues/975) and oMLX [issue 903](https://github.com/jundot/omlx/issues/903) were opened and are NOT about this topic (stray tokens in the cache; empty answers).

### Inferences
- A 256-token grid does not fit us: 66 MB per state x 256K / 256 = 1,024 points = about 66 GB. One targeted point per user message is about 1,000 times cheaper.
- vLLM's RFC and Strata's `pin` agree: the server or client that renders the chat knows the right place, the engine does not. In RustingStrata both are one program, so no marker is needed.

### Gaps
- Not examined because the web budget was used up: LMCache, Ollama, KoboldCpp, TabbyAPI/ExLlama, vLLM's own Mamba cache, SGLang's snapshot positions. No statement about them.
- No engine was found that drops reasoning tokens from the cache at the end of a request or reads the next turn ahead while idle. One search for the latter brought only papers. This is "not found", not "does not exist".

## 4. Do agents send the thinking back?

### Takeaway
Weakly documented here. Strata's code treats "client drops `reasoning_content`" as the normal case for OpenAI chat clients. No agent's own source was opened.

### Cited Findings
- Strata's authors state that OpenAI chat clients drop `reasoning_content` from the history; that is why the server restores it. — [test_restore_reasoning.py](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/terminal/serve/test_restore_reasoning.py#L1-L9)
- Codex CLI sends its reasoning items back over the Responses API, and Strata's docs advise other clients to do the same so that the cache fits. — [DETAILS.md L1098](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/DETAILS.md#L1098)

### Inferences
- For the problem at hand it hardly matters: with `preserve_thinking=false` the template removes older thinking even if the client sends it back. The client only decides whether the thinking is there DURING the tool loop.

### Gaps
- Claude Code, OpenCode, Cline, Qwen Code, Open WebUI: not verified. Search hits that look relevant but were NOT opened: [OpenCode issue 24122](https://github.com/anomalyco/opencode/issues/24122), [OpenCode issue 40147](https://github.com/anomalyco/opencode/issues/40147), [Open WebUI docs on reasoning models](https://docs.openwebui.com/features/chat-conversations/chat-features/reasoning-models.md), [Zoo-Code issue 1118](https://github.com/Zoo-Code-Org/Zoo-Code/issues/1118), [llama.cpp issue 17430](https://github.com/ggml-org/llama.cpp/issues/17430).
- Qwen's model cards were not opened. That Qwen recommends `preserve_thinking` is known here only second-hand, from ggerganov's comment in issue 22384.
