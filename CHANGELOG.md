# What changed, newest first

One line per change; every single commit is in the [history](https://github.com/BenediktChlopik/bun-engine/commits/main). "Not run" means: not on a real card. After an update of RustingStrata's patches: `rusting build`.

## 2026-12-31

- **[`bin/bun-engine cardtest`](docs/quiet-hours.md#tests-that-need-a-graphics-card):** the open points that need a graphics card, as tests; the night shift runs them after `featuretest`. A game or a server, job or measurement that you start now ends a run of the night shift. Not run with a card.
- **One model over several PCs takes 4 chats at once by itself** instead of 2 (`cluster --rusting`, the pool's cluster model): 3 or 2 where by an estimate the memory does not suffice; a typed number wins. Stand-ins only, not run.
- **[`cluster tune` for 4 chats](docs/pools.md#tune-for-4)**: after `cluster chats 4` (or another number) every try has that many long chats instead of 6, so the settings are chosen for them. Stand-ins only, not run.
- **[Updates are safer, can take ready-made programs, and come by themselves](docs/install.md#updates)** ([#121](https://github.com/BenediktChlopik/bun-engine/issues/121)): `update` builds RustingStrata and llama.cpp beside what runs and switches only when they work; build times go to `runs/build-times.jsonl`; `releases on` (off) takes RustingStrata from a GitHub release; **`autoupdate` is on** while a server or the web page of bun-engine runs (`autoupdate off` ends it): an unused server does not stand in the way and is started again, with the old state if the new one fails; it never takes another engine version. A release is also built when a push to main changes the engine or its patches. Tried with stand-ins only, not on a PC with a card
- **`llama build --rtx20`** (off, [#114](https://github.com/BenediktChlopik/bun-engine/issues/114)): sm_75 code instead of the Pascal code, so an RTX 20 uses its tensor cores; only if no card that may run the build is a GTX 16 or older, which other PCs check before they take it. Answers may differ in rounding. Not compiled, not run on a card
- **The context diet can give left-out text back** (`diet --recall`, off unless given, [#114](https://github.com/BenediktChlopik/bun-engine/issues/114)): a shortened chat gets a tool `recall`; the diet answers its calls from the chat of that request and goes on, streamed or not. Your program's tools pass through. Only `/v1/chat/completions`. Tried with stand-ins only, not run with a model.
- **How much could the chats on the SSD be packed?** `python3 scripts/tools/shelf_entropy.py` measures it on your shelf without losing a bit; it only reads and prints no text ([#114](https://github.com/BenediktChlopik/bun-engine/issues/114)). Tried on made-up files only, packing itself is not built
- **FPGA estimates** ([#114](https://github.com/BenediktChlopik/bun-engine/issues/114)): a "What if?" row with the share of different experts measured on Qwen3.5 (the tables stay), openTPU named for comparison (its authors' figures, not verified), and a corrected figure from 2611.18422 v2. Arithmetic and text only
- **A broken answer goes on in the reply itself** (pool, copy on another PC, cluster; [#114](https://github.com/BenediktChlopik/bun-engine/issues/114)): the model gets what it had written, thoughts included, as its unfinished reply instead of a new message "go on" with thinking off, where its engine can. Tested with stand-ins only, no real engine
- **`strata tune --prompt` on an RTX 20 tries more prompt experts on the CPU** ([#114](https://github.com/BenediktChlopik/bun-engine/issues/114)): `STRATA_PREFILL_CPU_SHARE_MAX=6144` with `_NT=32`, only offered (answers can change a little; `strata check` cannot compare them). `strata tune` likewise offers `--lookup-max-t 16` (longer copied drafts). Stand-ins only, not run
- **Strata: the prompt warms the expert cache on the fused layers too** (patch 11, [#114](https://github.com/BenediktChlopik/bun-engine/issues/114)): `STRATA_PF_FUSED_ROUTES=1`, off without the switch; for an RTX 20, after an idea of strata-relic. Type checked and patched in order, never run on a card.
- **`download UD-IQ3_XXS` and "Set up Qwen4" take a fixed Unsloth revision (from before 28 December) and check size and SHA-256** ([#114](https://github.com/BenediktChlopik/bun-engine/issues/114)); a file of yours that differs is left as it is and named. Stand-ins only, not a real download.
- **`--tool-check` keeps drafting** (patch 67, [#114](https://github.com/BenediktChlopik/bun-engine/issues/114)): until a tool call starts and again behind it, instead of no drafts for the whole reply of a request with tools. Same reply as without drafts on the simulated card; not run
- **Three PCs can work at once** (`cluster --rusting --stages`, patch 66, [#101](https://github.com/BenediktChlopik/bun-engine/issues/101)): a step of the chats, or a piece of a prompt, goes from PC to PC while the others work on others; `cluster tune` tries it. The same answers on stand-ins; never run on real PCs, the gain is calculated.
- **RustingStrata 1.9.3 instead of 1.9.1, with our patches carried over.** It has context checkpoints of its own, which patches 21, 31, 37 and 44 now build on. Tested only with a simulated card (patches 64 and 65 only compiled with `cargo check`, not tested), speed not measured; every PC needs `rusting build` again
- **More chats on the SSD** (patch 65, [#114](https://github.com/BenediktChlopik/bun-engine/issues/114)): with `STRATA_SHELF_APART=32768` the states kept inside a chat are twice as far apart; the same bits, off without the switch. Tested by itself only, never run on a real card
- **[The web page "Voice" manages the whole voice stack](docs/extras.md#voice-settings):** each part with ready or missing, Install as a job, all settings saved (also `voice save`), Start, Stop and Log; NeuTTS Mini 1 is the voice it starts with, Thorsten the way back without a login. New: `--speaker`, `--pause`, `--sensitivity`. Run with stand-ins only, NeuTTS Mini 1 not installed
- **Models with terms on Hugging Face** (the voice NeuTTS Mini 1) can be set up with your own token: `hf login | check | logout`, or on the web page under Models. It is kept where Hugging Face keeps it (0600) and sent only there, only where needed; public files are fetched without it, and a refusal says in plain words what is missing. `get LINK` now fetches such a model too. Run with stand-ins only
- **Start and stop, from the web page and from terminals at once:** one start or stop at a time, so two starts no longer give two engines; a server run in a terminal (`rusting run`, `door`, `pool up`, ...) shows in `status` and on the page and can be stopped there; `stop` also ends what a server left behind; a start that dies at once is an error on the page too; a taken port names the process (it is never touched); no start while the night shift or a tuning has the card. Checked with stand-ins only, not with a real engine or systemd (`tests/checks/start_stop_check.py`)
- `cluster tune` reads from each PC how many experts its card holds and tries the split that follows from it (by speed within that room, and every card equally full); it shows the count for each PC. Run with stand-ins only ([#101](https://github.com/BenediktChlopik/bun-engine/issues/101)).
- **`fieldtest` also asks:** does a chat come back from the SSD after a restart (`--shelf`), and is reading faster without the CPU's help? Stand-ins only
- **`rusting run --tool-check`** (patch 64, off): a tool call has to name a tool of the request and its parameters; no drafting then. Unit test and compile only, never run with a model
- **The start page shows the cluster at work** (#118): every chat that is answered with its own tok/s and how far it has read, and every graphics card of every PC with how busy it is and which model lies on it. `status --json` has this as `chats`. Run with stand-ins and made-up cards only, not on real PCs
- **With `cluster --rusting --hand-over` the writing PC limits `--cache-ram` by its free RAM** ([#101](https://github.com/BenediktChlopik/bun-engine/issues/101)), as one PC alone does; it was 4096 MB. Run with stand-ins only
- **A helper in Docker no longer blocks the next start of `cluster --rusting`** ([#101](https://github.com/BenediktChlopik/bun-engine/issues/101)): the worker an earlier start left in the container is ended. Run with stand-ins only
- **RustingStrata prepares the window search in fewer kernel starts** (patch 63, `STRATA_QSA_INDEX_FUSE=1`, off by default): while writing, each sparse layer's search keys and queries take one launch instead of three, with the same bits. After Strata's switch of the same name. Estimate 0.1 to 0.3 %; kernel checked without a card, speed not measured.
- **The quiet warm-up reads the model in the order of the file** (patch 62, [#101](https://github.com/BenediktChlopik/bun-engine/issues/101)): the most used experts still first. Faster on a hard drive is expected, not measured
- **DeepSeek V4.1 Flash on three PCs** (`cluster --deepseek PC --helper PC2`, patch 61): the helpers compute layers in the middle. A tiny model gives the same bits as one machine; never run on real PCs or with the real model ([#67](https://github.com/BenediktChlopik/bun-engine/issues/67))
- **`cluster tune` tries `--hand-over`** ([#101](https://github.com/BenediktChlopik/bun-engine/issues/101)): kept where faster, with the split for a start on which the RAM is short; the pool picks by the RAM free then. Run with stand-ins only
- **[`cluster --rusting --hand-over`](docs/two-pcs.md#hand-over) only where the writing PC can hold the model** ([#101](https://github.com/BenediktChlopik/bun-engine/issues/101)): else writing goes through all PCs and the start says why; `--hand-over-always` as before. A slow drive is named. Run with stand-ins only
- A PC of the pool can be kept free for short questions (`"spread": {"short": NAME}`); `cluster tune --copies` tries it. Run with stand-ins only ([#101](https://github.com/BenediktChlopik/bun-engine/issues/101)).
- `cluster --rusting --split memory`: layers by the speed of the cards, but none more than its card holds; `cluster tune` tries it. Calculated, never run on real cards ([#101](https://github.com/BenediktChlopik/bun-engine/issues/101)).
- `cluster tune` also tries the CPU threads and the card room for experts of each PC; `cluster --rusting` takes `--threads-on PC=N` and `--margin-on PC=MB` for it. Run with stand-ins only ([#101](https://github.com/BenediktChlopik/bun-engine/issues/101)).
- `cluster tune --copies` (`pool tune`) also runs its work on the fastest PC alone and says how much the others add (not run on real PCs, [#101](https://github.com/BenediktChlopik/bun-engine/issues/101)).
- `cluster tune` and `pool tune` now say what each PC used under the load of a try: card, processor and busiest core, RAM, swap, disks, network. Run with stand-ins only ([#101](https://github.com/BenediktChlopik/bun-engine/issues/101)).
- **llama.cpp d175e9b782 and Strata 0.2.48 (0ad1f3d24c):** the automatic update was blocked by our patches (#104, #105); llama.cpp's 06, 12 and 13 and Strata's 06 are moved by hand. [What is new there and what RustingStrata could take](docs/rusting-research.md#strata-0248). The changed files compile with CUDA; **not run on a card**
- **The pool's log says why a PC got a request** (#101): the expected seconds of each, who already holds the chat, and whose speed is not measured yet ([how it shares](docs/pools.md))
- **A pool started elsewhere** (a systemd service, say) is recognized (#101): the web page does not offer to start it again, and `start pool` says it runs instead of "port 8000 is taken"
- **`cluster tune` says why it leaves a PC out** (#101): the error from there, not SSH's "Connection closed"
- **`--chunk dynamic` no longer ends `cluster --rusting`** (#101): all PCs read pieces of one size, 512
- **[`voice` with other parts, each chosen](docs/extras.md#other-parts-chosen-one-by-one)** (#109): `--stt tinyasr`, `--tts neutts-mini|voxtream3`, `--turn duplexturn`, `--bridge`. Run here: TinyASR (real), the bridge phrases and the page with a stand-in model. NeuTTS Mini 1, VoXtream3 and DuplexTurn: not run with their models
- **[The cluster takes over what `rusting tune` found on each PC](docs/two-pcs.md#tuned-in-the-cluster) (#116):** each card its own kernels and experts settings; drafts and the lent prompt buffer on the PC that writes, with `--users 1`. The start says what is on and what is not; `--tuned off` starts without. **Not measured, not run on real PCs**
- **[Agents' settings are on the page Settings](docs/commands.md#the-dashboard-web-page)** ([#108](https://github.com/BenediktChlopik/bun-engine/issues/108)): sub-tabs Behaviour, Sampling, Limits and Rights for the agent picked as profile; **Edit** on Agents leads there
- **[More settings for agents](docs/pools.md#agents)** ([#108](https://github.com/BenediktChlopik/bun-engine/issues/108)): stop words, JSON answers, language, allowed tools, pictures off, what happens on loops, a time limit per answer and tokens a day. A temperature (or any number) of 0 is now kept. Not tried with a real model
- **"Our switches" in Settings are eight pages** ([#108](https://github.com/BenediktChlopik/bun-engine/issues/108)), one per kind; the search still goes through all of them
- **[A helper of the cluster needs no model files](docs/two-pcs.md#helper-without-files) (#113):** without them it reads its layers once from the PC that has them, through the PC that starts the cluster, with `sshfs` and without an SSH key of its own; nothing is stored there. `--download` goes over to this when the disk there is too full. Not for a helper in Docker. Tried with the real `sshfs` on one PC, **not between real PCs**
- **[The web page shows the cards of every PC](docs/commands.md#the-dashboard-web-page)** ([#108](https://github.com/BenediktChlopik/bun-engine/issues/108)): top right, with the PC's name and memory used; a PC that does not answer or a card held by a game says so. Tried with a stand-in for SSH, not on real PCs
- fix: the nightly release builds again: the feature test has a case for `--trim-loops` and the tuner knows the switch of `--hand-over`.
- **[RustingStrata is the cluster's standard](docs/pools.md#one-model-over-all-pcs-rpc):** with other PCs set up (`cluster pcs`), `cluster run` and `start cluster` start Qwen4 over them like `cluster --rusting`, which now works without naming a PC. llama.cpp: `--llama` (also taken from its own options). Without `cluster pcs` nothing changes but a note. Tried with dry runs and stand-ins, not on real PCs
- **Papers and forks moved into two issues:** [papers](https://github.com/BenediktChlopik/bun-engine/issues/114) and [forks](https://github.com/BenediktChlopik/bun-engine/issues/115). The pages `docs/papers.md` and `docs/forks.md` and the sections about them are gone; logs and measurements stay

## 2026-12-30

- **`pool tune --free-mib PC=MIB`:** a PC whose desktop keeps part of the card (wallpaper, Discord) is no longer left out as "in use" when that much is free. Not tuned with it yet
- **`cluster --rusting --docker USER@PC=CONTAINER:/REPO`:** a helper (or the other PC) whose engine runs only in a Docker container, such as an Unraid host with a GTX 1660, can take part: its worker runs through `docker exec`, and the tunnel ends at the container's address. Remembered in `runs/cluster-docker.json`, so `cluster tune`, the night shift and the systemd unit use it too. Dry-run checked on the 2060; **not run with a real 1660**
- Web page: "Thinking that looped" (under "Thinking and agents") switches clothespin's loop guard v2 off or on, on RustingStrata, llama.cpp and two PCs; the same as `--trim-loops on|off` (on is the default).
- **[`cluster --rusting --hand-over`](docs/two-pcs.md#hand-over):** all PCs read a long prompt at the same time, then the PC with the fastest card writes alone, as fast as by itself (patch 60). Checked on a simulated card, not run on real PCs; `rusting build` on every PC
- **[`later` works with the cluster and runs several tasks at once](docs/quiet-hours.md#tasks-for-later-the-model-works-while-you-do-not):** behind the cluster it did not start ("does not say what it does"). Now it sends as many tasks as the server answers chats, so more PCs compute in quiet times; a real request ends all of them. Tried with the cluster server and a stand-in model, **not with a real model**
- **[Try the voice assistant on the web page](docs/extras.md#talk-with-the-model-voice):** the page **Voice** fetches and starts it, writes down what you say and shows the model's answer as text. Tried with a fake microphone and stand-ins for recognition and model, not with a real voice
- **[`cluster tune` tries to use all three cards](docs/pools.md#tune-one-model):** each helper as the first PC (`cluster --rusting --first`), the layers by speed and memory of the cards (`--split lanes`), 6 and 8 chats besides 3 and 4, a test load of 6 long chats; each try says how fast one chat writes alone and what each card draws in watts. Tried with stand-ins only, **not on real PCs**
- **[Patches 56 to 59](RUSTING_PATCHES.md): the rest of what Strata does for an RTX 30**, all off, `rusting tune` tries them: rows read together outside the experts too (`STRATA_ROWS_DENSE`), a prompt's streams in one kernel start instead of four (`STRATA_PF_HC`), patch 30 for GSQ-RCO files (`STRATA_HC_BF16`), n-gram rows packed to the card (`STRATA_PLE_RAW`). [What was there already and what cannot help a 3060](docs/rusting-research.md#strata-switches). Same answers on the simulated card, **not run**
- **[The night shift tunes the cluster also while Qwen4 runs alone](docs/quiet-hours.md#the-night-shift-tuning-and-tests-while-nobody-asks):** with other PCs set up, `cluster tune` follows the tuning of this PC; a cluster that already runs was tuned before this change. If it does not work, the night goes on with the tests. Tried with stand-ins only, **not on real PCs**
- **[The web page, redone](docs/commands.md#the-dashboard-web-page):** one **Status** card on Start with a bar that shows which card carries which part of the model, smaller and calmer on every page, one button per model on **Cluster** and the rest under **More**. New on the page: **Keep loaded** (`cluster keep`) and removing an API key. A check now holds the page and the command table together. Every button was pressed in Chrome with made-up figures and gave a valid command; **not tried with real cards or a real model**
- **[The page Agents](docs/pools.md#agents):** preserved thinking on or off and a priority connection for each agent, the chat mode (normal, endless, daily) of each Qwen4, and **Connect a program**: an API key to enter or make, and one text to copy with addresses, key and lines for Claude Code, opencode and `curl`. Checked with stand-ins and in Chrome, **not with a real model**
- **[Start all and stop all on the web page's start page](docs/pools.md#the-start-page):** one button each, **One model over several PCs** in the cluster card, and a list of the PCs and graphics cards that hold each model, with their share of the layers. Checked in Chrome with made-up figures, **not with real cards or PCs**
- **The night shift leaves the cluster alone while a helper is away:** with a game on it or no answer from it, the tuning waits instead of stopping the cluster to measure nothing. Tried with stand-ins only, not on real PCs
- **[`cluster tune` works for one model over all PCs](docs/pools.md#tune-one-model):** it said "the model is not there" on every PC without a copy and ended. Now it starts the whole cluster for each try (chats at once, without a helper, pieces of a
  prompt, division of the layers; nothing that changes answers), writes the best into the model's entry of the pool file and goes on in slices with `--minutes`. A game on a helper ends the run without counting that try. Copies: `--copies` or the
  PCs' names, as before. The web page's job stops a running cluster for it and starts it again. Tried with stand-ins only, not on real PCs
- **A second stop no longer leaves the cluster's workers running:** a second SIGTERM while `cluster --rusting` was stopping (or a program that started it being killed, which sends one per thread) cut the stopping short, and engines on the other PCs went on holding their cards
- **[`idletest cluster` watches every PC of the cluster](docs/benchmarking.md#what-stays-unused):** also the PCs of `cluster pcs`, and the report says what each does in a model over several PCs. Tried with stand-ins only, not on real PCs
- **[The night shift works with the cluster](docs/quiet-hours.md#with-one-model-over-several-pcs):** with one model over several PCs, the switch "Tune and test while nobody asks" first runs `idletest` on all of them, then tunes with `cluster tune` while the cluster is stopped; `fieldtest` and `featuretest` only where the model file is. `start door` leads to the cluster. Tried with stand-ins only, not on real PCs
- **The pool is now the [cluster](docs/pools.md#one-model-over-all-pcs-rpc), with one model over all PCs:** `cluster pcs me@laptop me@gaming` divides the layers of Qwen4 among their cards (RPC). `pool` stays as another name. A request waits while the model starts anew. Tried with stand-ins only, not on real PCs
- **A game on a helper no longer ends the cluster:** `cluster --rusting PC --helper PC2` starts anew without that PC, and takes it back when the game is over; a helper that does not answer is left out. Tried with stand-ins only
- **Cluster on the start page:** every PC or card of the pool with its input and output in tok/s, the sum, and **Start cluster**. A pool that was started elsewhere now counts as running instead of "a server that was not started here". A running pool has to be
  started again once. Checked with made-up engines, not with real PCs.
- **[A log for every request of the pool](docs/pools.md#the-log-and-the-speed-of-each-pc):** input, cached and output tokens, both speeds, first word, total time, window, drafts, how it ended. The page shows the engines' own logs in the same words, 1,000 lines instead of 80, and the whole log on a button.
- **[A third PC in the cluster](docs/two-pcs.md#a-third-pc):** `cluster --rusting PC --helper PC2` lets another PC, such as a gaming PC, compute layers in the middle; the web page has "A third PC". Tried with stand-ins only
- **The web page keeps up with the terminal:** a long command typed there (`rusting tune`, `download`, `fieldtest`, ...) shows on the page Tasks, and a file started or stopped, an agent's settings
  and the page JEPA follow without a reload.
- **[Patch 55](RUSTING_PATCHES.md): parked chats in the cluster.** With more chats than places, `cluster --rusting` read a returning chat from its first token. Now each PC keeps its share in RAM. Same answers on the stand-in for the card, not run on two PCs.
- **Settings page with profiles:** with agents, the page has a "Profile" above the usual settings. **Global** is the default and is the page as it always was. Pick an agent and the same page shows the settings of that agent, all of them; until its own are saved ("Save for this agent", "pool agent NAME --start JSON") it has those of Global. Starting Qwen4 stays with Global, and leaving the page returns to it. Each agent of the page Agents has a "Settings" button. Checked on the page in a DOM (jsdom); not in a browser, and an agent's start settings are kept but not used to start anything yet.
- **On by default:** one switch on the web page, "Tune and test while nobody asks" ("nightshift on|off"). In quiet times it tunes until everything is tried, then runs idletest, fieldtest and featuretest, once for each commit; a request ends it and the server starts. Not run
- **[`bun-engine idletest`](docs/benchmarking.md#what-stays-unused):** watches a running model without asking it anything and reports the card power, video memory, CPU, RAM, disk and network that nobody uses; `idletest pool` does it on every PC of the pool and counts how many work at once. Tried with stand-ins only
- On the web page's Tools every server and command says what it is, not only in a tooltip
- The web page's Models also lists Muse, voice, speak, embeddings, DeepSeek and the other models that RustingStrata runs, with Get and Start; "start other FILE.gguf" ("rusting run --other") starts one of those, never tried here
- **[Agents in the pool](docs/pools.md#agents), for several people:** names with instructions, thinking, sampling and limits of their own, each also at an address of its own (`/agents/NAME/v1`), on the one loaded model. A page
  **Agents** in the web interface, `pool agent NAME`, and `pool agents --for anna,ben` for two profiles each. Checked with a made-up model and in Chrome, not with a real one.
- **A release every night** (`.github/workflows/release.yml`, issue #98): at 00:00 German time, if `main` has changed, all checks, then RustingStrata for every CPU with AVX2 as a pre-release `nightly-YYYY-MM-DD`. Not tried on a card. Nothing takes it by itself.
- **The `--lookup` case of `featuretest` leaves your drafts alone:** what it gathers and learns stays in the test's folder. Tried with a stand-in.
- **`rusting_check` passes with `QUANT_NAME` or `Q4_MODELS` set** (#95), as a tuned start exports them.
- **`featuretest` runs on a PC that shares its model in the network** (`Q4_HOST`, #95): `diet` and `door` stopped there for want of keys. Its servers listen on this PC only now.
- **`cli_check` passes on a PC with a graphics card** (#95): it no longer asks this PC for its cards.
- **Tests say what is missing** (#95): without SymPy `math_check` is skipped, without `clang++` the stand-in card names the package; a `clang++-N` is found too.
- **The math tool no longer crashes when its helper process leaves at once** (`BrokenPipeError`); it says that it does not start.
- **`featuretest --only diet` no longer fails on a PC that has the embedding model but no llama.cpp** (#95): it finds passages by their words then and says so. Its check no longer takes this PC's files. Tried with a stand-in.
- **[Patch 54](RUSTING_PATCHES.md): gate, up and SwiGLU of an expert in one kernel start** (`--set STRATA_MOE_SWIGLU=1`, off; `rusting tune` tries it). Same answers on the stand-in for the card, and NVIDIA's compiler takes it for an RTX 3060 and a GTX 16.
  Not run: how fast it is nobody knows. Strata's two-cell attention (`STRATA_ATTN_DAILY`) needs no patch: RustingStrata already reads four cells a step.
- **Checks on every push:** the GitHub Action `checks` runs the quick ones (`python3 tests/run_checks.py --quick`); "Run workflow" runs all of them.
- **One table for the options of `rusting run`** (`scripts/launchers/rusting_table.py`): the parser, `-h`, the README's list of flags and the web page come from it. A new option shows up on the page by itself, and the page asks the launcher what does not go together. Same options, `-h` text and exclusions as before.
- **Newer engines come to main by themselves:** every six hours the job moves our patches onto the newest llama.cpp, Strata, TritFabric and Bantam, tests without CUDA and commits to main; where a patch clashes, main stays and an issue is opened. RustingStrata stays held, as a pull request. llama.cpp and Strata were moved to today's newest, with five patches adapted by hand; not run on a card.
- **[Patch 53](RUSTING_PATCHES.md): IQ3 experts read 2 to 4 rows at once** (`--set STRATA_ROWS_IQ3=1`, off; `rusting tune` tries it). Same answers on the stand-in for the card. Not run: how fast it is on an RTX 3060 nobody knows.
- **One issue for optimising bun-engine:** [#95](https://github.com/BenediktChlopik/bun-engine/issues/95) takes over the open steps of #92, #94, #91 and #83, which are closed. Closed does not mean done.
- **Two more ways against loops,** both off until you ask: [`start thoughts`](docs/long-chats.md#the-same-thought-in-new-words) counts thinking that returns to the same thought in new words (`--act` ends it), by the
  embedding model on the processor; [`heads off`](docs/long-chats.md#layer-39-two-heads-off-for-very-long-chats) zeroes heads 9 and 12 of Qwen4's last layer in the model file, after one user's report. Looped-Qwen4 was here already
  (`rusting run --loops`). Checked with stand-ins and made-up files, not with a model.
- **[Drafts from your own files with RustingStrata](docs/lookup.md#with-rustingstrata):** `rusting run --lookup DIR`, `--lookup-text FILE`, `--lookup-session`, as Strata has them. Tried on a stand-in card with a tiny model; not run on a card.
- **The web page has a tab "Our switches"** (Settings): every switch of our RustingStrata patches without an option of its own, with what it does, what it does by itself and whether it ran on a card. `--lookup` is under Speed.
- **[All `--` flags](README.md) of `bun-engine`** are listed in the README now, per command, folded away.
- **[The web page after CPM-o Desktop](docs/commands.md#the-dashboard-web-page) (#82):** a list of pages at the side (on the phone behind a button), one big button on Start, settings by category with a search, dark by default with a switch for light. Still plain HTML.
  Look and way of use of OpenBMB's app, the code is our own. Checked in Chrome with stand-ins, not with a real card or phone.
- **[An RTX 2060 as a server for agents](docs/results.md#rtx-2060-server-day)** (#48, gredo11dev's logs of today): chats that the engine had most likely dropped cost 39 minutes of reading. `logs --day` counts them now and `rusting tune --users` says how much RAM a
  chat put aside needs. Also there: a tune (38 to 47 tok/s written) and the first `pool tune` on two cards (no proven gain).
- **`door` no longer writes a traceback** when a program hangs up before it got a refusal.
- **[Talk with the model](docs/extras.md#talk-with-the-model-voice):** `start voice` is a page with a microphone, also for the phone (`--lan`); you can interrupt the answer. Hearing (Parakeet) and speaking (Piper, German) run on the processor, so the card stays with the
  chat model ([#92](https://github.com/BenediktChlopik/bun-engine/issues/92)). Tried in a browser with a synthetic voice and a stand-in model; not on a user's PC or with a real microphone.
- **[A second web interface](docs/harness.md): `bin/bun-engine harness`** builds and starts CPM-o Desktop of OpenBMB (Apache 2.0) with our model doing its tasks (#82). No chat yet: it needs a voice model that does not run here (#60). Tried with a stand-in only.
- **Open work from all documents is in issues now:** [#84](https://github.com/BenediktChlopik/bun-engine/issues/84) to [#91](https://github.com/BenediktChlopik/bun-engine/issues/91) are new, #62, #71 and #73 got more points. `docs/agent-tasks.md` is [#85](https://github.com/BenediktChlopik/bun-engine/issues/85).
- **[Where the hardware still has free time](https://github.com/BenediktChlopik/bun-engine/issues/83) is an issue now,** no longer in `docs/speed.md`.
- **The plan is now GitHub issues:** 95 open points in 20 issues, [#81](https://github.com/BenediktChlopik/bun-engine/issues/81) lists them in order; `docs/plan.md` is gone. What was there to look up moved: [measuring on your own PC](docs/fieldtest.md), [JEPA](docs/jepa.md), [which engine `start` takes](docs/commands.md#which-engine-start-takes), [estimates for the new FPGA core](docs/new-fpga-core.md#estimates).
- **[Several chats at once](docs/pools.md#several-chats-at-once)** (#59): each Qwen4 of the pool answers 2 by itself, up to 4 on a card above 8 GB; places open and close by load and RAM, and `pool auto` starts the next model of a name when all are taken. `pool chats`, and a switch
  at the top of the web page. **`--users N` on an RTX 3060 at 256K really answers N now:** the engine had silently made one of them. Simulated and with stand-ins, not on a card.
- **Unsloth has new files of Qwen4 (28 December): `bun-engine get LINK --new` or "Update" on the page takes them.** Before, `get LINK` would have gone on writing at the end of the old file and spoiled it.
- **[What is new in llama.cpp and Strata, and what of it helps RustingStrata](docs/rusting-research.md#new-in-llamacpp-and-strata-what-helps-rustingstrata)** (#56, #57).
- **Four faults of the web page that gredo11dev found:** SC117's abliterated Qwen4 was taken for another kind of model, because Hugging Face names no architecture there; for the same reason its download ended at once. "Set up Qwen4" always fetched UD-IQ3_XXS, whatever was picked. The list
  of models was empty as long as none was here. [How it works now](docs/commands.md#a-model-from-a-hugging-face-link); downloads also work without `aria2c`. Checked with stand-ins, not with a real download.

## 2026-12-29

- **[Models on request](docs/pools.md#models-on-request):** with `pool auto on` a request for a model that does not run waits, and the pool starts it as soon as card and RAM have room, several at the same time if they fit. `pool load NAME --when-free` does it without a request.
  An empty pool is set up this way by `start pool`. Also as a switch on the web page. Checked with stand-ins, not with a card.
- **[`bin/bun-engine featuretest`](docs/fieldtest.md#featuretest):** uses every special feature with the real model (endless chats, diet, SSD, loops, JEPA, mathematics, two PCs and more) and packs all logs into one file. Two hours with `--short`, overnight in full. Tried with a stand-in, not on a card.
- **[The logs of all models in one](docs/commands.md#the-dashboard-web-page), live:** a terminal under the start button of the web page, and `bun-engine logs all -f`. Each model of the pool now writes a log of its own. Checked with stand-ins.
- **[The web page is new](docs/commands.md#the-dashboard-web-page):** Qwen4 on top with one next step, all of its features as switches in plain words, made for the phone. [A model from a Hugging Face link](docs/commands.md#a-model-from-a-hugging-face-link) with
  **Tuning** right beside it (issue #58), [work in the background](docs/commands.md#work-in-the-background) with progress (`job`), and an overview of everything about JEPA (`jepa`). Checked in Chrome with stand-ins, not with a real card or a real download.
- **[Preserved thinking on or off for one chat, while it runs](docs/long-chats.md#preserve-per-chat):** `#preserve on`, `off` or `auto` in the chat, or `bin/bun-engine preserve off`, through the front door (`start door`). No new build of the engine. Checked with a stand-in only.
- **[`pool tune`](docs/pools.md#pool-tune): settings for the whole pool.** Tunes each PC (GTX 1660, RTX 2060, RTX 3060) alone, through SSH and all at the same time, then tries how requests are shared out, how many chats each takes at once and
  whether the slowest one helps, and writes the fastest into the pool file. Tried with three stand-in PCs, not with cards.
- **The pool gives a model only what was tuned on its own card,** and no more CPU threads than its cores. Before, a second card got the settings of the first.
- **The daily GitHub job now follows [RustingStrata's releases](https://github.com/BenediktChlopik/bun-engine/issues/77):** a new one comes as a pull request with our patches moved and the engine built, or as an issue if a patch clashes. For llama.cpp and Strata the job is off.
- **[Qwen4 no longer sees its earlier loops](docs/long-chats.md#thinking-that-looped-is-not-shown-again)** (patch 52, and the template for llama.cpp), after clothespin's loop guard v2.1.0. On by itself; needs `rusting build`. Not run with the real model.
- **Corrected: eight chats do not write 129 tok/s together** on the RTX 2060. `rusting tune` had [added up the speeds of the single chats](docs/results.md#chats-added-up). So the statement that one chat uses only 28 % of that PC was wrong, too. `rusting tune` and `rusting load` now count by the clock; the real total has to be measured again.
- **[Estimates for the cluster's free computing time](https://github.com/BenediktChlopik/bun-engine/issues/66)** in the plan, as a basis for research.
- **[Where the whole cluster is still free](https://github.com/BenediktChlopik/bun-engine/issues/83):** laptop and server were free 28 of 44.8 logged hours; there is no log of the RTX 3060 yet.
- **The repository was put in order.** What it does is the same, with one exception: the old words `build`, `build-fast`, `build-host`, `build-glimmer15`, `tune`, `check`, `board`, `start host` and `model ...` are gone, and whoever types one is told what it is now (`llama build`, `fpga build`, `pool add`, ...).
  `scripts/` has [a folder per theme](scripts/README.md), `bin/bun-engine` is 18 lines with its code in `scripts/cli/`, and `tests/bantam` is `tests/checks`.
  The big files are cut into parts (`rusting.py`, `rusting_tune.py`, `pools.py`), and no function is longer than 80 lines any more (15 were, the longest 245). Checked with the stand-in checks only.
- **[A front door](docs/quiet-hours.md)** (`start door`, port 8092): requests wait while the engine loads, restarts or is tuned, instead of failing.
  **[`later`](docs/quiet-hours.md#tasks-for-later-the-model-works-while-you-do-not) and [`night`](docs/quiet-hours.md#the-night-shift-tuning-while-nobody-asks)** use the hours in which nobody asks: tasks for the model that give way to every real request, and `rusting tune` in slices. Checked with stand-ins, not with an engine.
- **[Quiet times are used in the engine too](docs/quiet-hours.md#quiet-times):** a short message is answered while a long prompt is read (patch 50; before, it was not even looked at), experts are read into the RAM while nobody asks, and `start rusting --smooth` keeps resting chats on the SSD instead of in RAM (patch 51). Not run on a card.
- **`logs --day` also says [when nothing was to do](docs/quiet-hours.md#when-was-nothing-to-do):** 14.4 of 21.6 hours on the GTX 1660's day.
- **The README is a first page now** (13 instead of 475 KB): speeds, the commands for each wish, how to start, and [where things are](README.md#where-things-are). Everything else moved unchanged into [docs/](docs/README.md), one file per subject.
- **[`bin/bun-engine fieldtest`](docs/fieldtest.md#fieldtest):** the measurements that are missing most, with one command and one file to send back. **`rusting tune` now does the same at its end** (`--no-report`: without; `--report`: only that). Checked with stand-ins.
- **`rusting tune` looks at the RAM too:** it counts how often the PC waits for the SSD while a setting is measured; as fast and far less waiting is kept, faster by under 3 % with far more waiting is not ([how](docs/fpga.md#rustingstrata-the-third-engine)).
  Behind the scenes: every standard port is in `scripts/tools/ports.py`, the servers in front of an engine share `scripts/servers/front.py`, and item 0 of the plan is in English now. No port and no default changed.
- **Security review, and what it found is closed or named** ([table](docs/security.md#security)): a web page of another site could reach the engine's owner pages through `rusting ahead` or `diet` (fixed), the servers without a key now turn such pages away,
  a compiled engine is taken only from a PC you named, the GitHub job's actions are pinned. `bun-engine-server` got the same rule from another session. The quality benchmark now runs a model's code in a jail, from that session too. `rusting ahead` moved to port 8091.
- **Tidied up, nothing behaves differently:** `scripts/pool/pools.py` in small parts (its longest function had 224 lines, now 56), compared with the old one on 60,000 configurations, 60,000 requests and 3,000 runs with a changing file, all made up.

**Engine and speed**

- **[RustingStrata is the standard engine](docs/commands.md#which-engine-start-takes)** for `start qwen`, `start muse`, `start share` and the pool; `--llama` and `--engine strata` are the others. [Muse on it](docs/rustingstrata.md#rusting-muse) has never run.
- **[First numbers from an RTX 2060](docs/results.md#rtx-2060-measured)** ([#45](https://github.com/BenediktChlopik/bun-engine/issues/45)): 36 tok/s writing, 275 reading, 416 for a long prompt.
- **[A day of a coding agent](docs/results.md#gtx-1660-server-day)** on the GTX 1660 ([#48](https://github.com/BenediktChlopik/bun-engine/issues/48), [raw logs](logs/2026-12-29/INDEX.md)): 79 % of the time was reading. `logs --day` counts the same for your log.
- **[Where the time goes](docs/speed.md#bottlenecks)** on 6 GB and 16 GB of RAM, in order, and [is the hardware fully used?](https://github.com/BenediktChlopik/bun-engine/issues/83) No.
- **[Where and when resources are still free](https://github.com/BenediktChlopik/bun-engine/issues/83),** from the logs: a coding agent's server had nothing to do for about 14 of 21.6 hours, video memory is full.
- **Less idles:** the CPU helps to read a prompt, and a free second card joins by itself. `rusting load` shows what card and CPU really do (patch 41). Not run.
- **[`rusting tune`](docs/rustingstrata.md) is shorter** (about 75 instead of 110 starts), writes every gain at once, stops with `--minutes N`, and counts only gains above the PC's own noise. New in it: Strata's draft rule (patch 40), DFlash2, `--shelf`, a build for every CPU. Checked with a stand-in.
- **[A model larger than the RAM](RUSTING_PATCHES.md):** the SSD is asked early for the experts a prompt needs, and a title or summary no longer pushes a long chat out of the RAM (patch 49, on by itself). Simulated.
- **An old `start-tuned.sh` says so** at `start`: settings found before newer patches keep old sizes in force. `rusting tune` now warms up before it measures reading, tries one draft that is only checked if it is likely,
  and no longer overwrites the list of experts that your chats taught the engine. In a container its RAM limit counts. Not run on a card.
- **[DFlash2 for Qwen4](docs/rusting-research.md#rusting-dflash)** with `rusting run --dflash`; its window takes 11 MB instead of 0.7 GB (patch 46). Simulated.
- **[Early exit, a router that knows the card, reading while a tool runs](docs/rusting-research.md#early-exit-router-reading-ahead-what-works-without-training)**, each without training. Not run.
- **Strata** reads long prompts piece by piece on a GTX 16 and keeps [better points in a chat](docs/strata.md#strata-chat-cache). Its "reading the prompt" no longer looks like a hang ([#43](https://github.com/BenediktChlopik/bun-engine/issues/43)). Not run.
- **llama.cpp moved to `fb89eb95f8`** ([#42](https://github.com/BenediktChlopik/bun-engine/issues/42)); seven of our 16 patches carried over. Compiled in part, not linked, not run.

**Chats and agents**

- **[Chats without an end](docs/long-chats.md#chats-without-an-end):** `start rusting --endless` (patch 47), and `start diet`, which sends only the passages that fit the question. Simulated and with stand-ins.
- **[No pause of minutes when earlier thinking leaves a chat](docs/long-chats.md#dropped-thinking)** (patch 44), [report in German](<reports/Erhaltenes Denken ohne Neulesen.md>). Simulated.
- **[Replies](docs/long-chats.md#replies-that-go-in-circles) and [agents](docs/long-chats.md#agents-in-circles) that go in circles** are noticed (patch 43, which now holds patch 45 too). By default only counted; `--loop-guard act`, `note` or `end` do something. `--cycles` is gone. [Report in German](<reports/Anti Loop Papers für Inference Engines.md>).
- **[What was read stays on the SSD](docs/long-chats.md#chats-on-the-ssd)** with `--shelf 8` (patch 37): 30,000 tokens back in about a second (calculated).
- **[A program that hangs up leaves the queue](docs/long-chats.md#a-program-hangs-up)**, and its prompt is not read to the end (patch 39). Simulated.
- **[Mathematics that is checked](docs/extras.md#mathematics-that-is-checked):** `bun-engine math`, also as a tool for Qwen4. SymPy calculates, Func-JEPA proposes where SymPy is stuck, SymPy checks. The real Func-JEPA has not run yet.
  `rusting tune` now also asks whether the tool pays on your PC (alone: `rusting tune --math`; tested with made-up replies, not with Qwen4).
- **[What embeddings bring for better answers, and what JEPA does not](docs/extras.md#better-work-from-the-model-what-embeddings-bring-and-what-jepa-does-not).**

**Dashboard**

- **[As a systemd service](docs/commands.md#always-there-the-dashboard-as-a-systemd-service):** `bun-engine web install`, always under the same address, also after a crash or a restart of the PC; `--lan` for the phone, with a QR code. A browser remembers the key.
- **[The page shows what a model does](docs/commands.md#where-the-live-values-come-from):** reading or writing, tok/s, how long still, how full the window is; what runs is on top. `status` says the same in a line.
- **`autostart qwen`:** a model starts with the PC.

**One command line**

- **Every engine has the same words:** `ENGINE build | run | tune | check` for `rusting`, `llama`, `strata` and `fpga`; `glimmer15` has the first two. `fpga build` replaces `build-host`, `llama build` the bare `build`, `glimmer15 build`
  replaces `build-glimmer15`, `fpga plan | pack | tune` the `board` words. The old words still work. New: `help ENGINE`, `start llama`, `start strata`, `fpga check` (tests without a model); `status` shows which engines are built, and
  `update` now builds all of those again, not llama.cpp alone.

**Several PCs and cards**

- **[One chat keeps both PCs busy](docs/two-pcs.md#one-chat-on-two-pcs)** (patch 38): calculated 42 instead of 39 tok/s. **[Pictures on two PCs](docs/two-pcs.md#pictures-on-two-pcs)** (patch 48). Simulated.
- **An RTX 3060 beside the two small cards,** [in one PC](docs/rustingstrata.md#rusting-three-cards) or [in three](docs/two-pcs.md#rusting-three-pcs); the pool gives the faster card more chats. Never run with three.
- **[One build for all PCs](docs/two-pcs.md#one-build-for-all-pcs):** one compiles, the others fetch it through SSH.
- **[`--model abliterated`](docs/two-pcs.md#abliterated)**, 15.5 GB, on one PC or two. **`Q4_HOST=0.0.0.0`** no longer answers 403 in the LAN ([#46](https://github.com/BenediktChlopik/bun-engine/issues/46), checked on the real server).

**Security**

- **Own engine's server:** a web page open in a browser on the same PC could use the model, read the answers and stop `bun-engine-server`. Not any more ([who may use it](docs/server.md#who-may-use-it)): other PCs now need
  `API_KEY`, a page needs `--cors-origin`. After an update: `fpga build`. The request handling was tested, not a run with the real model.
- **Quality benchmark:** `run_quality_bench.py grade` ran the code that a model wrote with all your rights and with network. Now in a `bubblewrap` jail (`sudo apt install bubblewrap`, in `shell.nix` already);
  without it `grade` stops, unless `--no-jail` is given ([more](reports/quality-benchmarks.md#8-reproduce)). Tested with all 164 HumanEval+ tasks.

**Smaller:** `hardware` also names video memory that is taken before a model is loaded, and an IOMMU that translates every copy to the card. With 16 GB of RAM `start rusting` gives chats put aside less than 2 GB
(`--cache-ram`) where the model leaves little, and says so in the line `ram     :`.

**Research and docs**

- **[StepJEPA repaired](research_notes/stepjepa/README.md#29-december-a-fault-found)** (thinking in vectors): 100 / 80 / 42 % right with 1 / 2 / 3 steps instead of 32 / 26 / 29 %, one seed, a tiny model. The comparison is the last step of `rusting tune`.
- **[What JEPA can bring here](docs/jepa.md#what-jepa-can-bring-here-and-what-not-researched-on-29-december-2026)**: nothing for tok/s.
- **The README revised:** a first page with speeds, state and defaults, one table per question, old statements and the banner corrected, the commit lists removed. **[HANDOFF.md](HANDOFF.md)** (German) for whoever goes on here.
- **Research: what else can be made faster** ([report, in German](<reports/Neue Optimierungen für bun engine.md>)): a look through the engine's code, our defaults, the raw logs, other engines and new papers. Most is to be had in our own code. First measure whether the SSD
  is read while a prompt is read (`vmstat 1`), since the largest calculated gain hangs on it.

## 2026-12-28

- **[Qwen4 as one model on two PCs](docs/two-pcs.md#qwen4-as-one-model-on-two-pcs)** (patches 29, 35, 36): each holds half of the layers, both cards read together. Simulated: the same bits as two cards in one PC.
- **[Two PCs behind one address](docs/two-pcs.md#rusting-two-pcs)** and **[a gaming PC that helps while nobody plays](docs/two-pcs.md#the-gaming-pc-helps-while-nobody-plays).** With stand-ins.
- **[Preserved thinking is not read again](docs/long-chats.md#preserved-thinking)** (patch 34). **[Pictures](docs/rustingstrata.md#rusting-vision)** with `download vision`, and a [list of add-ons](docs/rustingstrata.md#rusting-addons). Simulated.
- **[All three cards researched](docs/rusting-research.md#all-three-cards-best-settings-several-users-window)**; `rusting run` starts each with what came out. Four patches from it (30 to 33). Not run.
- **[Several users and faster prompts](docs/rusting-research.md#several-users-at-once-and-faster-prompts-the-switches)** (patches 19 to 24), from ten papers. On the RTX 2060 they brought no clear gain.
- **RustingStrata for 6 GB cards** (patches 12 to 16, set by themselves): 1.9.1 put next to no experts on such a card at 256K; now about 1,700. Nine more switches (03 to 11) from forks and papers.
- **[Middle layers in loops](docs/rustingstrata.md#rusting-loops)** (`--loops`, patch 27) and **[FPGA boards as helpers](docs/rustingstrata.md#rusting-boards)** (`--boards`, patch 25). Simulated.
- **[Two Qwen4 talk with each other](docs/pools.md#two-qwen4-talk-with-each-other)**, in vectors if they like (patch 17). With stand-ins.
- **Correction:** new long prompts are read at 154 tok/s on the GTX 1660, not at 368; writing holds at 33-34.
- **[RUSTING_PATCHES.md](RUSTING_PATCHES.md)**, a simulated card for tests (`tests/standin_cuda`), all of Bantam's engine changes as patches on our llama.cpp, the own engine as a submodule, `benchmarks/` in one place.
- **[JEPA for robots, a prototype](research_notes/jepa_vla/README.md)**: a simulated arm touches the named block in 300 of 300 scenes. Not with real V-JEPA 2 weights.

## 2026-12-27

- **33.4 tok/s on a GTX 1660** in a user's run with 8,192 tokens of the window on the card, the default there since. **RustingStrata is back** as a submodule with patches, first at 1.9.0, then 1.9.1.
- **`rusting tune`, `rusting check`, `strata tune --prompt`:** tuning that can be stopped and goes on, and measures gains twice.
- **[Much less RAM](docs/strata.md#less-ram) with Strata:** the experts stay in the model file. Prompt switches for cards without tensor cores (patch 08 brought no gain on the GTX 1660, 09 has not run).
- **One command line** in place of `scripts/bantam.sh`, seven commands for every day, engines as submodules with patch files and a daily update job. Strata and llama.cpp [link into one program](scripts/tools/link_test.py).
- **All issues so far worked in** ([table](https://github.com/BenediktChlopik/bun-engine/issues/64)); [how others made RustingStrata faster](https://github.com/BenediktChlopik/bun-engine/issues/115) and [what papers add](https://github.com/BenediktChlopik/bun-engine/issues/114).

## 2026-12-26

- **`bun-engine`** with `start`, `stop`, `status`, `logs`, the [web page](docs/commands.md) and a pool that changes models while it runs. **256K on 16 GB of RAM** by reading from the SSD.
- **Muse:** `--fast`, `--kv-host`, `--draft-alpha`, `--lookup`, Muse on Strata, `muse --glimmer15`. **Speech, embeddings, `measure`,** the coding adapter's tools, kernels from Strata forks.
- **Boards:** stop on a fault or above 90 C, a `hardware` command, a [measuring protocol](docs/benchmarking.md).

## 2026-12-23 to 25

- **Start:** a Linux port of TritFabric (23rd). Several GPUs and boards, experts on boards, MTP and DFlash2 drafts, 256K, `dual`, the new FPGA core begun (24th).
- **25th:** Strata as an engine, Muse with ternary files and in 3 bit, several users, hardware pools, tools for a coding LoRA, the name `bun-engine`.
