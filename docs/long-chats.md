# Long chats: thinking, SSD, circles, no end

## Preserved thinking

Qwen4 is made to see its earlier thinking again: `preserve_thinking` is on in its template. The thinking then belongs to every later prompt of the chat, and a good server does not read it anew each time. What the next turn reads of the last reply:

| Your program | RustingStrata 1.9.3 | with our [patch 34](../RUSTING_PATCHES.md) |
|---|---|---|
| sends the thinking back (`reasoning_content`) | nothing, if every token comes out as the model wrote it, else the whole reply | nothing |
| speaks the Messages API, as Claude Code does, and the reply was a tool call with several arguments (an edit, a new file) | **the whole reply:** thinking, text and the new file, because the arguments come back sorted by name and not as the model wrote them | **nothing** |
| leaves the thinking out | the answer. The model no longer sees its thinking | the same; with `--keep-thinking` nothing, and the model sees its thinking |
| leaves it out only from your next message on, or asks for `preserve_thinking: false` | everything since your last message, or more | the same, but [while you read the answer](#dropped-thinking) (patch 44) |

- **What that saves:** 10,000 tokens take about 29 seconds to read on a GTX 1660, 12 on an RTX 2060 and 10 on an RTX 3060, calculated from the [measured speeds](speed.md#pool-speed). Now the next turn only reads your new message.
- **`start rusting` does it by itself.** `bin/bun-engine start rusting --keep-thinking` also gives back thinking that your program leaves out. It fills the window faster, and stops when less than an eighth of it is free.
- **Check:** `bin/bun-engine logs rusting` says for every request `prompt=... tok (... cached)`. Only your new message should be missing in the second number.
- **After a restart** of the server a chat is read once anew, unless it [stays on the SSD](#chats-on-the-ssd).
- **The thinking itself does not get faster by this.** To keep it short: `"reasoning_effort": "low"` in a request, or for all of them `start rusting -- --reasoning-effort low` or `-- --thinking-budget 4096`. Answers to hard questions can get worse.
- Counted with a tiny model on a simulated card, never run on a real one.

<a id="dropped-thinking"></a>**When the thinking leaves the chat: the pause of minutes.** With `preserve_thinking: false` (in Strata a setting of its chat page, which then also counts for other programs), or with a program that does not send
the thinking back, your next message takes the thinking of the whole turn before it out of the chat at once. The cached state still holds it, so everything behind the first of that thinking is read again while you wait:
[2 to 11 minutes](results.md#gtx-1660-server-day) in a user's log of Strata. Two ways out:

- **Keep the thinking.** It is Qwen4's and RustingStrata's default, and then nothing is read again. In Strata: turn `preserve_thinking` on again. It costs room in the window.
- **Let it go without the pause:** `bin/bun-engine start rusting --drop-thinking`. With [patch 44](../RUSTING_PATCHES.md) RustingStrata keeps the state where your message ended (about 66 MB of RAM), and once the answer is
  written and nothing was asked for a second, it already reads the shorter chat. Your next message ends that behind the piece being read (some seconds), and what was read stays. `start rusting` sets this in any case for
  Qwen4 (`STRATA_READ_AHEAD=1`), since a program can leave the thinking out by itself. From a pause that is too short you still gain what was read in it. `bin/bun-engine logs rusting` says `read ahead: ...`.

**What it costs:** the card works while you read the answer, for nothing if you never write again. The model no longer knows its earlier thinking: agents got worse by that in some tests, chats hardly
([papers and code, in German](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/Erhaltenes%20Denken%20ohne%20Neulesen.md)). Never run on a real card. Not with `--rpc` or pictures.

<a id="preserve-per-chat"></a>**On or off for one chat, while it runs.** The [front door](quiet-hours.md) does it, in front of any engine and without a new build of it:

```bash
bin/bun-engine start door            # then point your program at http://127.0.0.1:8092/v1 (Messages API: http://127.0.0.1:8092)
```

| In the chat, as a message of its own or as the first or last line of one | In the terminal | From the next message on |
|---|---|---|
| `#preserve on` | `bin/bun-engine preserve on` | the model goes on seeing its thinking of earlier turns |
| `#preserve off` | `bin/bun-engine preserve off` | with each new message of yours the thinking of the turns before it leaves the chat |
| `#preserve auto` | `bin/bun-engine preserve auto` | what the program or the server wants |
| `#preserve` | `bin/bun-engine preserve` | (says what holds; the terminal lists the latest chats, and `preserve off 3` switches the third one) |

- **The last word counts,** in the chat or in the terminal. The model never sees these lines, and the door answers a message with nothing else in it by itself.
- **For all other chats:** `start door --preserve off` (or `on`) holds where a chat has no setting of its own.
- **It is not the switch for thinking itself.** The model thinks as before, and the turn it is working on always keeps its thinking.
- **A switch costs one pause:** the chat is read again from the first thinking that comes or goes.
- **`on` cannot bring back what your program does not send.** For such programs start the engine with `--keep-thinking`; `#preserve off` then still works over `/v1/chat/completions`. Over the Messages API it does not, because RustingStrata puts
  the thinking back there: with Claude Code leave `--keep-thinking` out.
- **In the terminal a chat is found** by the session number some programs send, else by its first message. Two chats that begin with the same words share what `preserve` sets; a line in the chat always counts for its own chat only. Without a
  number the command takes the latest chat, and that can be a side request of an agent (a title): the answer names the chat.
- Past the door, on port 8080, the lines are ordinary text for the model. So they are in RustingStrata's own chat page.
- Checked with a stand-in for the engine only (`tests/checks/preserve_check.py`), not with RustingStrata itself or a card.

<a id="keep-effort"></a>**One reasoning effort for each chat** (off unless given): `start door --keep-effort`. Qwen4's prompt begins with `Reasoning effort is set to high.` (or `low`, `xhigh`, `off`), so a chat that goes from high to low is read
again from its first token. With the switch the door gives every later request of a chat the effort of its first one (answers can differ). Thinking that a request switches off stays off, and such a request still changes the beginning of the
prompt. Only `/v1/chat/completions`. The door forgets the efforts when it restarts. Checked with a stand-in only.

## Chats on the SSD

After a restart, after another model in the pool, or when the RAM had no room for a chat, RustingStrata 1.9.3 reads the whole chat again. With our [patch 37](../RUSTING_PATCHES.md) it loads what it has read before from the SSD, and reads only what is new:

```bash
bin/bun-engine rusting build                 # once, after the update
bin/bun-engine start rusting --shelf 8       # up to 8 GB in runs/rusting/shelf. check: "shelf   : what was read stays in ..."
export RUSTING_SHELF=8                       # or for every start, also of the pool
```

| Known text | read again on a GTX 1660 | from the SSD |
|---|---:|---:|
| system prompt and tools of a coding agent, 20,000 tokens | 1 to 2 minutes | under 1 s |
| chat of 30,000 tokens | 1.5 to 3 minutes | about 1 s |
| chat of 160,000 tokens | 7 to 17 minutes | 1 to 4 s |

**Calculated, not measured:** 154 to 366 tok/s ([measured by a user](results.md#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december)), a window in 8 bits (10.4 KB a token, half of that in 4 bits) and 66 MB of state, SSDs with 0.5 to 2 GB a second.

- **New text is not read faster by this.** How fast it is read depends on the size of the pieces, on free RAM and on the card; `rusting tune` tries the settings for it and says at the end which part takes the time.
- **A new chat** with the same system prompt starts behind that prompt, also after a restart. If your program writes the time or another changing word at the start of it, everything behind that word is read anew.
- **What is written:** the window in blocks of 1,024 tokens, each once, and the 66 MB of state when 4,096 tokens are new and at the end. If the PC goes off without a stop, up to 4,096 tokens and the last reply are read again.
- **More chats in the same room:** `export STRATA_SHELF_APART=32768` before the start ([patch 65](../RUSTING_PATCHES.md)) keeps the states inside a chat 32,768 tokens apart instead of 16,384, about 14 % less for a chat of 160,000 tokens (calculated). Answers do not change. A chat that you change far back then reads up to 32,768 tokens again, 1.5 to 3.5 minutes on a GTX 1660. **Never run on a real card.**
- **Why the states are not packed:** without losing a bit they get only about a fifth smaller (two states of a tiny random model: 81 % with the bytes sorted and lzma; the difference to the state before gives nothing). Only the top byte of each number packs well. The papers that reach 30 times or more change the numbers ([#114](https://github.com/BenediktChlopik/bun-engine/issues/114)).
- **What packing would give on your chats:** `python3 scripts/tools/shelf_entropy.py` reads the folder and prints how far the window and the states could shrink without losing a bit: numbers only, no text, nothing is changed. It measures up to 128 MB of each per model (`--max-mb`). The window is measured twice, as it is and as the difference to the token before (which loses nothing either), with what zlib and lzma make of a sample and how fast zlib unpacks it. The last lines say "worth building" from 20 % on (our own line, not a measured one; `--worth`) and how fast unpacking has to be for a chat to load sooner from your disk (`--disk`, 500 MB/s by default). It builds nothing; the numbers decide whether packing is worth building ([#114](https://github.com/BenediktChlopik/bun-engine/issues/114), [#127](https://github.com/BenediktChlopik/bun-engine/issues/127)). **Only tried on made-up files.**
- **Room:** what you did not use for longest goes first, and 10 GB of the disk stay free. Another model file, `--kv` or LoRA starts its own shelf. You can delete the folder while the server is stopped.
- **The chats lie there unencrypted,** readable for your user. That is one reason why it is off unless you ask for it.
- **Check:** `bin/bun-engine logs rusting` says `shelf: 29800 of 30100 tokens from the SSD in 0.6 s`.
- Not for chats with pictures, not for one model on two PCs, and `measure` leaves it off. A full `rusting tune` tries it once at the end, in a folder of its own, and says how long a chat took after a restart.
- **The files and the replies' tokens are tested by themselves (17 tests); in the engine it ran on the simulated card only, never on a real one.** First try it with a chat that you can check: ask something about its start after a restart.

## Chats without an end

Two ways, alone or together. **Neither has run with the real model:** the diet was tried with stand-ins for both models, the endless window with a tiny Qwen4 on a simulated card, on one PC and as a cluster. How good the answers are afterwards, and how fast, nobody has measured.

| | [Context diet](#context-diet) (`start diet`) | Endless window (`start rusting --endless`) |
|---|---|---|
| What it does | finds old passages with the embedding model and sends only those | the engine drops from its memory what the model no longer looks at |
| The model sees | the exact words of a few old passages, the latest messages | everything it read, but old details only as far as they were used lately |
| Works with | every engine, the pool, the [cluster](two-pcs.md#qwen4-as-one-model-on-two-pcs) | Qwen4 on RustingStrata, also in the [cluster](two-pcs.md#qwen4-as-one-model-on-two-pcs) |
| Costs | about 1.5 GB of RAM for the embedding model | nothing while the chat fits the window |

### Context diet

```bash
bin/bun-engine download embed                                        # once, 640 MB, on the PC that searches
bin/bun-engine start diet --url http://127.0.0.1:8080/v1             # in front of the model on port 8080
bin/bun-engine start diet --on me@laptop --url http://127.0.0.1:8080/v1   # the same, but embedding model and database are on the laptop
```

Your program then talks to `http://127.0.0.1:8088/v1`. A chat of up to `--budget` tokens (16,384) is not shortened; [what a search found](#vector-context) still goes along. Of a longer one the model gets, in this order:

1. the system prompt and the tools, always whole;
2. **passages of the older chat that fit the question. They always get `--share` per cent of the budget (25)**, filled with the best ones there are;
3. the latest messages word for word. A tool call and its result stay together.

- **It keeps what the engine has read.** What was sent once stays the same, and new messages only follow behind it. When the budget is full, everything is put together anew and read once, about 10,000 tokens.
- **You should not notice that:** from three quarters of the budget on, the next version is put together after an answer and given to the model to read, while you read the answer. Your next message finds it read. If you are faster, the old version answers at once: a model
  that takes one chat at a time stops reading ahead, one that takes several (`cluster --users 2`, `--parallel`) reads on beside your answer. With `cluster --users 1` use `--no-ahead`: two PCs cannot stop in the middle of a prompt. If all places of the model are in use, reading ahead can push another chat out.
- **A question waits one second at most** for its vector. After that, passages are found by their words.
- **What it gains:** a chat of 160,000 tokens fits a window of 32,000, and after a restart, or when the chat was dropped, 16,000 tokens are read instead of 160,000. While the engine still has the chat, it reads only the new message anyway, and the diet gains nothing there.
- **What it costs:** the model does not see the rest. A text in front of the passages says how many messages are missing, so that it asks instead of guessing. A list or a file that is spread over many passages may come back with holes.
- **The database** (`runs/diet/memory.sqlite`, or `--db FILE`) holds vectors and checksums, no text. New passages get their vector while the model answers; one without a vector yet is found by its words. The oldest unused ones go beyond 200,000 vectors, about 400 MB.
- **`--on PC`** needs an SSH key (`ssh me@laptop true` asks for nothing) and this repository there, in `~/bun-engine` or `--on me@laptop:DIR`. The chat goes through SSH, encrypted.
- `/v1/messages` and `/v1/responses` are not shortened; only `/v1/chat/completions` is.
- **[Your own sources](extras.md#your-own-sources)** of your tools go in front of a question, in all three APIs, also in short chats. Without a source nothing of them is added.

<a id="vector-context"></a>
#### What a search found, in every request

Your databases and, with `--memory`, earlier chats go along with **every question, however short the chat is**: the best hits, near or not (by words only, without a vector, one word has to be shared). It is marked as material that was not checked, and what stands in the chat word for word already is not put in again. A database of yours is still only used for programs on this PC. `--only-near` brings back the thresholds (`--source-least` 0.55, `--passage-least` 0.55); a database's own `--least` and a `--source-least` you give hold either way. Agents of the pool keep their thresholds.

**Prompt cache:** without the options below every question keeps what it got, so the engine reads only what is new; with the best hits always going along, a chat grows by up to `--source-tokens` (1,000) a question and is shortened sooner.

**`--vector-share PCT`** (1 to 60, off) sizes the vector area as a part of the model's **context window**. The window is asked from the model's server (`/props`: llama-server and RustingStrata). Where it does not tell (the pool), `--budget` stands in and the log says so; `--context-window N` sets it. Databases, passages of the chat and memory share the area 2:2:1, what is not there leaves its part to the others; `--share`, `--source-tokens` and `--source-window` keep their part as you set it. The passages take the place of `--share` inside the budget (at most 75 per cent of it). Databases and memory then have **one window each on the newest question**, on top of `--budget`, filled anew with every question: the chat does not grow, and the engine reads the last exchange again each time. Whether the window has room for both the budget and the area is not checked.

`bin/bun-engine sources inserted` and the switches of "Context diet" on the web page show what the last request got: pieces and about how many tokens (3.5 characters each), no text. None of this has run with a real model.

**`--recall`** (off; `bin/bun-engine start diet --recall ...`): the model can ask for what was left out. A shortened request gets one more tool, `recall`: `query` searches the left-out messages, `message` (and `part`)
reads one of them. The diet answers the call itself and lets the model go on; your program sees one answer, streamed or not, and nothing of the call. The text comes from the chat that the request brought, so no program reaches another one's.
The idea is that of [Penro Loop](https://github.com/BenediktChlopik/bun-engine/issues/114); no code was taken. **It was run with stand-ins only:** whether Qwen4 calls the tool when it should, and whether its answers get better, nobody has measured.

- **Bounds:** 3 answers in one reply, each at most an eighth of the budget in tokens (at least 1,024), counted as 3 characters a token. A call after that is told "no more", one more ends the reply. `max_tokens` holds for the whole reply.
- **Your tools pass through.** If the model calls one of them and `recall` at once, your program gets its own call and `recall` is dropped; the model asks again later. A tool of yours named `recall` keeps the diet's out.
- **Not offered** with `tool_choice` other than `auto`, `n` above 1, `response_format` other than text, `grammar`, `json_schema` or the old `functions`.
- **What it costs:** the engine reads the found text, and it is gone from the next request, so from the last answer on the engine reads again, possibly from an earlier saved state. The model's server must take tools (llama.cpp: `--jinja`).

#### Shorter tool results, memory, repaired calls, reranking

All off unless their switch is given, as `bin/bun-engine start diet ... SWITCH` or as a [setting of an agent](extras.md#per-agent-on-the-web-page). **Only tried with stand-ins: none of them has run with a real model,** and what they gain or cost nobody has measured.

- **`--trim [N]`**: a tool result longer than N characters (8,000, at least 1,000) is shortened before the model reads it for the first time: repeats and the middle go, lines with errors stay. The same result comes out byte for byte the same
  every time, so the engine keeps what it has read. All three APIs. With `--recall` every OpenAI chat request gets the tool `recall`, and `recall(result=ID)` gets all of a result out of the chat that the program sent; without, the note tells the model to run the tool again.
- **`--memory`**: what fits your question from **earlier chats** goes in front of it, marked as material. **The words of your questions and of the answers are then kept on this PC, NOT ENCRYPTED,** in `runs/diet/chats/chats.sqlite` (only your user may read the file; root, a backup or
  a copy of the disk can too), passwords that you typed into a chat included. Not kept: system prompts, thinking, tool calls and results, pictures. `bin/bun-engine sources chats list | show ID | delete ID | forget`. At most 2,000,000 characters for each person, the oldest go first.
  With keys every person has their own; without keys all programs that reach the server share one. Only for programs on this PC, and off while the server is open to the network (`Q4_HOST`). Found by words only.
- **`--tool-repair`**: the model's tool calls are checked against the tools of the request: wrong types, almost-JSON and calls left in the text are mended; a value that is not there is never made up. Else the model is asked once more, which costs that time. OpenAI chat requests.
  **Not for a request that got the tool `recall`:** with `--recall` alone those are the shortened chats, with `--recall --trim` every one.
- **`--rerank`**: a small model on the CPU (Qwen3-Reranker-0.6B, `bin/bun-engine download rerank`, about 640 MB, needs `llama build`) reads the question with each of the best 16 passages and source pieces that were found and puts the best first. It runs llama-server on port 8094 of this PC
  and stops with the diet. It waits up to 10 s, then the order stays as found. How long it takes on a CPU is not measured; it takes RAM that a 16 GB PC may not have free.

### Endless window

```bash
bin/bun-engine rusting build                              # once: patch 47 is new; in the cluster the other PC gets the build by itself
bin/bun-engine start rusting --endless                    # one PC
bin/bun-engine cluster --rusting me@laptop --endless      # the cluster, typed on the server
```

[Patch 47](../RUSTING_PATCHES.md). Three quarters of Qwen4's layers keep a state of fixed size, which has no end. The others keep something of every token, and that fills the window, but each token only looks at a few blocks of it. When the window is three quarters full, each of these
layers keeps the blocks that were looked at most, lately above all, the system prompt and the latest eighth, and frees the rest, down to half a window.

**It runs beside the chat.** Nothing is summarized, and nothing is read again:

| Step | When | What it costs |
|---|---|---|
| count which blocks were looked at | with every token | one small kernel a layer |
| move kept blocks into places that got free | 512 blocks of one layer behind each token, also while the card waits (for the other PC, or for you) | calculated: about 1 MB a token over PCIe, under 1 ms, for some 300 tokens; a full 256K window |
| switch to the shorter window | once, between two tokens | what was written meanwhile, and one number |

A chat waits only if its window is full before that ends, which takes a quarter of the window in one go without a pause. The times are calculated from the sizes, **nothing is measured.**

- **Not the same as a larger window.** What nothing looked at lately is gone. Together with `start diet --budget N` close to the window, such passages come back as text.
- **Checked on the simulated card:** which blocks stay and that they stay whole, a prompt of two windows, a chat put aside and taken back, and the cluster gives the same bits as two cards in one PC. Its server kept a chat of 1,059 tokens going in a window of 768.
- **Unknown:** whether Qwen4 still answers well at positions beyond the length it was trained for.
- **In the cluster** the laptop decides when a chat is shortened; five numbers go over the network, and nobody waits for an answer. Each PC then moves its own blocks while it waits for the other one, which it does for a part of every token anyway. With `--users 2` a shortened chat still shares its steps with the other one, so both PCs stay busy.
- Not with a separate draft model. A chat with pictures is not squeezed, and a squeezed chat does not go to the [SSD](#chats-on-the-ssd).

### A chat mode for each agent

[Patch 77](../RUSTING_PATCHES.md): one server holds chats of different modes side by side. Off unless a mode is set. **Never run on a real card.**

| `"chat_mode"` of a request | Longer than the window | Kept on the SSD |
|---|---|---|
| `normal` | ends there, as without `--endless` | no |
| `endless` | squeezed, as above | no |
| `daily` | squeezed | yes, if there is a [shelf](#chats-on-the-ssd), **unencrypted** |

- **In the pool:** `bin/bun-engine cluster agent ben-coder --chat-mode daily` (on the page **Settings**: the agent as the profile, sub-tab **Behaviour**; `--without chat_mode` takes it back). The pool puts the mode into the agent's requests. Requests without one get the model's own mode (`cluster chatmode`). The first agent with a mode, and the first with `daily`, start the model anew.
- **The shelf:** for a `daily` agent the pool adds `--shelf 8` if the model has none. That shelf then holds daily chats alone; an engine that was built before patch 77 gets no shelf for it, since it would write every chat there (`bin/bun-engine rusting build`). A shelf that you asked for yourself (`--shelf`, `RUSTING_SHELF`, "All-day mode") also takes the requests that name no mode, as before; not those that name `normal` or `endless`.
- **By hand:** `start rusting --chat-modes normal` (or `cluster --rusting PC --chat-modes normal`), then send `"chat_mode"` in a request. Any other value is refused with status 400.
- The model is loaded as with `--endless`, so not with `--hand-over` or `--stages`, and not with `--dflash`, `--deepseek` or another model than Qwen4. A model of the pool that is typed with one of these gets no modes; its agents' settings say so.
- **Checked on the simulated card only:** which chat is squeezed and which one goes to the shelf.

### Has somebody built this already?

Yes, both halves, and the tricks come from there. No code was taken.

| Work | What it does | Here |
|---|---|---|
| [Practical Online KV Cache Compaction for LLM Agents](https://arxiv.org/abs/2608.00902) | keeps the most attended original pairs in a running agent chat; on a hybrid Qwen3.5-27B 52.0 % solved instead of 52.5 % without, with a fifth of the pairs | the rule of `--endless`. Theirs waits for later queries to choose, ours too; a tenth instead of a fifth hurt there, so ours keeps half a window |
| [Fast KV Compaction via Attention Matching](https://arxiv.org/abs/2602.16284) | fits new values to the kept keys, without training | not used: fitting was not always better in the paper above |
| [REFRAG](https://arxiv.org/abs/2509.01092) | gives a model chunks as vectors and expands the relevant ones to text | the diet expands only; the vectors stay in the database |
| [Cartridges](https://arxiv.org/abs/2506.06266), gist tokens, ICAE, [xRAG](https://arxiv.org/abs/2405.13792) | press a text into a few hundred **learned** vectors | **not built.** It takes training through the whole model, which 6 GB cards cannot do and the engine has no backward pass for. The vectors of an embedding model do not help: the chat model cannot read them without a trained translator. And a fixed prompt is read only once anyway, then it is [kept](#chats-on-the-ssd) |

## Replies that go in circles

A model in 3 bits sometimes does not stop: it writes the same lines until the token limit, or a coding agent reads the same file again and again. RustingStrata 1.9.3 has penalties and a thinking budget, but does not notice
a loop. Our [patch 43](../RUSTING_PATCHES.md) does. The rules come from papers ([report, in German](https://github.com/BenediktChlopik/bun-engine/blob/eafc8b882f62937ba2e917eecf2e8ac778aefc86/reports/Anti%20Loop%20Papers%20f%C3%BCr%20Inference%20Engines.md)); **it is compiled and tested without a model (its rules, and the loop that writes a reply with a scripted model), but it never ran on a card, and no paper measured Qwen4 in IQ3_XXS.**

| What goes in circles | How it is noticed | With `--loop-guard act` |
|---|---|---|
| the thinking repeats itself | one block 4 times back to back over 256 tokens, or 90 % of the last 2,048 tokens as before (also a loop with a counter in it) | the thinking is closed, the answer follows |
| the answer repeats itself | the same over 1,024 tokens, or 95 % of the last 8,192 | the answer ends as at its token limit (`length`) |
| a tool call repeats itself inside, such as a file full of zeros | only word for word, over 4,096 tokens | ends too |
| the agent makes the same call for the same result ([more](#agents-in-circles)) | from the chat that the program sends: 3 times since your last message, without a change in between | that call cannot be ended once more in this reply: the model adds an argument (another part of the file) or does something else. At most 3 times, and such a reply is written without drafts |
| the thinking turns in other words | words of doubt ("wait", "maybe") and how unsure the model is | nothing: no cheap rule is proven. `--thinking-budget` is the brake |

```bash
bin/bun-engine start rusting                        # counts loops, changes no answer (log)
bin/bun-engine logs --day                           # after a day: the lines "circles  :" and "thinking :"
bin/bun-engine start rusting --loop-guard act       # does something about them
bin/bun-engine start rusting --loop-guard redraw    # looping thinking first starts again with another seed; the second loop is closed
```

- **Count first.** If one reply in fifty really loops, a rule that is wrong once in a hundred is wrong at every third alarm. `log` shows on your own chats whether it is right.
- **`redraw` throws the thinking away,** up to all that was written so far, and writes it again. It brought 104 instead of 89 of 130 coding tasks with a model cut down hard ([2611.20419](https://arxiv.org/abs/2611.20419)), at the price of
  time. A program that reads along sees both tries, and its next turn reads that reply again.
- **For one request:** `"loop_guard": "act"` (or the other words of the switch, `false`, or a number: act, and an answer may repeat itself over so many tokens). `timings.loop_guard` in the answer says what was found and done.
- **`--count-term 1`** (`"count_multiplier": 1`): a penalty against loops of short lines, as in lists and JSON, which DRY lets through. Alone it cost next to no accuracy in the paper ([2610.24715](https://arxiv.org/html/2610.24715)); DRY cost a small
  thinking model 14 points in maths. How strong it was there we did not find: 1 is a guess, so it is off.
- **Not noticed:** waiting for something (`sleep`, `status`) is no loop on purpose. A program that shortens old tool results hides its repeats. With Muse and DeepSeek only [an agent's calls](#agents-in-circles) are looked at, not the reply.
- Off: `start rusting --loop-guard off`.

### Thinking that looped is not shown again

Qwen4 copies how its last thinking ended. If that was a loop of short lines ("Let me go. OK. Let me write."), the next one often loops too, because the program and the template send earlier thinking back.
[clothespin](https://github.com/clothespin/qwen4-35b-a3b-looping-fix) found this and added a rule to Qwen's chat template. It is on by itself for Qwen4 since 29 December 2026.

| In earlier thinking | What the model sees |
|---|---|
| a line comes a second time | it once |
| a line comes a third time, or a second line comes again | the thinking up to where the loop began |
| a short line that an earlier reply had already | not again |
| a reply lost a fifth of its thinking this way | that rest, and no thinking of later replies |

- **By its author's figures** (llama.cpp, a 4-bit file, one PC): 0 instead of 5 of 30 replies looped on a recorded chat, and 0 instead of 20 of 20 in the turn after a loop. **Nobody has tried it in 3 bits or in our setup.**
- **It does not stop the first loop,** because it only touches what is sent back. `--loop-guard act` above does that; the two belong together.
- **What it costs:** where a line was left out, the model's last reply is read again in the next turn, usually some hundred tokens. Answers, tool calls and tool results are never touched.
- **RustingStrata** has the rule built in ([patch 52](../RUSTING_PATCHES.md), needs `rusting build`). **llama.cpp** (`start qwen --llama`, `cluster`) takes [the file](../templates/qwen4/README.md). **Strata** has the rule in its model files since 12 December, says the author; we have not looked.
- Not for the FPGA engine and `bantam`. On two PCs it works as on one.
- On the web page: "Thinking that looped" under "Thinking and agents".
- Off: `start qwen --trim-loops off`, on RustingStrata and llama.cpp (there the model file's own template is taken). `--loop-guard off` turns it off on RustingStrata too. With llama.cpp a request can say `"chat_template_kwargs": {"trim_repeated_thinking": false}`.

### The same thought in new words

The guard above sees lines and calls that repeat. Thinking that turns in other words passes it. For that there is a server of its own in front of the model, `thoughts`: it cuts
the thinking of a streamed reply into paragraphs, asks the [embedding model](extras.md#embeddings-for-search-in-your-own-files) (on the processor) what each one means, and
counts paragraphs that come back to an earlier one. The idea is the first step of [sophia-gate-qwen4](https://github.com/juyun-jung/sophia-gate-qwen4); the code is ours.

```bash
bin/bun-engine download embed      # 640 MB, once; needs "llama build"
bin/bun-engine start embed
bin/bun-engine start qwen
bin/bun-engine start thoughts      # your program uses http://127.0.0.1:8093/v1
bin/bun-engine logs thoughts       # for every reply: paragraphs, how many came back, the closest
bin/bun-engine start thoughts --act   # ends such thinking; the engine is asked once more, the thinking closed at once (the chat stays read)
```

- **Count first.** `--similar 0.92` is a guess that was never tried with the real embedding model. Comparing meanings raises false alarms: in
  [a test on agents](https://arxiv.org/abs/2608.10216) it was never right more than 70 % of the time, balanced. Look at the log of your own chats, then set it.
- **Watched** are streamed `/v1/chat/completions` while the reply only thinks. Claude Code's Messages API and replies that are not streamed pass through unwatched.
- **With `--act`** the second try reads the prompt again where the engine did not keep it, and answers after one token of thought.
- Checked with stand-ins for both models, not with a model.

### Layer 39: two heads off, for very long chats

One user of Qwen4 reported that setting two attention heads of the last layer to zero ended thinking that ran away
([discussion 130](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/130), [Strata issue 9003](https://github.com/Niko1221/Strata/issues/9003)): loops began between 187K
and 243K tokens of context before, and none came in 22 turns up to 288K after. **One session; what else it changes nobody has measured;** it did not help the first
reporter against loops of helpers. So it is off until you do it.

```bash
bin/bun-engine stop
bin/bun-engine heads off           # heads 9 and 12 of layer 39, in the file that "start qwen" takes; --model FILE for another
bin/bun-engine start qwen
bin/bun-engine heads               # what the file holds now
bin/bun-engine heads on            # as it was (stop first)
```

- **It changes the model file,** in a few hundred KB, and keeps those bytes in `FILE.heads-backup`. Every engine reads it, without a rebuild. Answers can change everywhere,
  not only in long chats: compare with `bench` or your own tasks before you keep it.
- **`heads on` before you download the model anew,** or the checksum calls the file wrong. Chats saved on the SSD were computed with the other weights.
- Tried on made-up files, and that zero bytes are zero in all 23 tensor types with ggml's own decoders. Not on the real file, not with a model.

<a id="agents-in-circles"></a>
## An agent goes in circles

A coding agent sometimes calls the same tool again and again and gets the same answer each time. That costs minutes on a small card and brings nothing. The server notices it by itself, from the chat that the program
sends. It belongs to the same switch, [`--loop-guard`](#replies-that-go-in-circles) ([patch 43](../RUSTING_PATCHES.md)); `--cycles` and patch 45, which did a part of this until 29 December, are gone.

| What it notices, three times | Example |
|---|---|
| the same calls in a row, one or up to 8 of them, with the same arguments and results that **say the same** | test, read, test, read, test, read; also with another time stamp |
| one call with **exactly** the same result, with only looking around in between. Not after a change, and not while something is waited for | the same file read again between other files |

| `start rusting --loop-guard ...` | What happens |
|---|---|
| `log` (set by itself) | a line in the log (`bin/bun-engine logs rusting`), `cycle` in the reply's timings, a count in `GET /api/stats` and in `logs --day`. **No answer changes** |
| `act` or `redraw` | the call of the second row cannot be ended once more in this reply, so the model adds an argument or does something else |
| `note` | the model is told: a sentence behind the last tool result. In tests with other small models such a hint hardly helped ([2610.19376](https://arxiv.org/abs/2610.19376)) |
| `end` | also: after twice as many rounds the server answers "I stopped here ..." itself, and the agent stops |
| `off` | nobody looks, also not at the replies |

Several with commas: `--loop-guard act,end`. What counts as a circle: `--loop-guard log,rounds=5,similar=0.9` = after 5 rounds, results at least 90 % alike.

- **First structure, then meaning,** as in [the paper on finding such cycles](https://arxiv.org/abs/2511.10650). Its authors labelled 1,575 runs of an agent, 57 of them with cycles. Comparing texts alone found them badly (F1 0.28), the structure of the calls better (0.45), both together best (0.72).
- **Ours is different in two ways:** it looks while the agent runs, not afterwards, and it compares words and pairs of words instead of asking a second model. So it needs no memory on the card, but does not notice when the same thing is said in other words.
- **It can be wrong.** In the paper about four in ten alarms were false (precision 0.62), and for ours nobody has counted. That is why it only reports unless you ask for more.
- Before the two switches became one, tried with a made-up agent and a tiny model on a simulated card: the replies were the same as without while it only reported. Since then only unit tests. Never with a real agent.

## A program hangs up

You close the chat window, or a coding agent gives up after some minutes and asks again. RustingStrata 1.9.3 keeps the lost request in the queue until its turn, and a prompt that is being read is read to its end for nobody. With our [patch 39](../RUSTING_PATCHES.md):

| The lost request | 1.9.3 | now |
|---|---|---|
| waits in the queue | stays until its turn | is out within half a second |
| its prompt is being read, 30,000 tokens on a GTX 1660 | the next chat waits up to 3 minutes | at most one piece: 2,048 tokens, 6 to 13 seconds |
| comes again with the same prompt | reads only what is new | the same: what was read before the hang-up stays |

**Calculated, not measured,** from 154 to 366 tok/s. An RTX 2060 reads up to 4,096 tokens in one piece, about 15 seconds.

- **`start rusting` does it by itself,** once you have run `bin/bun-engine rusting build` after the update. Off: `start rusting --set STRATA_DROP_GONE=0`.
- **A PC that is switched off or loses its network** counts as gone after two minutes. A phone that sleeps longer than that loses its answer.
- **The pool and `serve`** pass a hang-up on, also before the first word of an answer. Before, they kept the connection to the engine open.
- **Check:** `bin/bun-engine logs rusting` says `the client left after 4 s in the queue` or `the client left: 12288 of 30000 prompt tokens read`.
- **Still read to the end:** prompts with pictures, Muse and DeepSeek, one model on two cards or two PCs. Waiting requests leave the queue there too.
- Tried with a tiny model on a simulated card, never on a real one: the other chats get the same answers as if nobody had hung up.
