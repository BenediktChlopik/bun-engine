# Scripts

Everything starts through [`../bin/bun-engine`](../bin/bun-engine) (`help` lists its commands). These are the parts behind it, one folder per theme;
what measures or estimates is in [`../benchmarks`](../benchmarks).

Every name is there once, whichever folder it is in: a script imports another by its plain name (`import ports`). [`script_folders.py`](script_folders.py)
makes that work; a script in a folder starts with the two lines its docstring shows. A new script goes into the folder of its theme.

A big script is cut into parts that lie beside it and carry its name in front (`rusting_options.py`). The script itself stays what is started and
imported: it passes on the names that others take from it. A name that a check replaces in a file stays in that file with everything that calls it.

## Here at the top

What something outside this checkout calls by its path: a git hook in every clone, a systemd unit, the GitHub job, another PC of the pool.
These keep their place.

| Script | Purpose |
|---|---|
| [`engines.py`](engines.py) | the engines of other repositories: fetched, patched and local edits saved as patches, without anyone running it |
| [`update_engine.py`](update_engine.py) | moves an engine to a newer version of its repository and keeps our patches; run by the GitHub job |
| [`binaries.py`](binaries.py) | an engine compiled on one PC, used by all PCs of the pool: what `rusting build`, `build` and the starts do through SSH |
| [`web.py`](web.py) | the web page of `bun-engine`, built from its command table |
| [`web.html`](web.html), [`page/`](page/) | the page itself: its frame, and in `page/` its look (`style.css`) and its code: `base.js`, `live.js` (speed), `brain.js` (the page "Inside"), `qwen4.js`, `cluster.js` (every PC of the pool and its speed), `terminal.js` (the logs of all models), `nav.js` (which page shows), `others.js` (the models beside Qwen4), `voice.js` (the voice assistant: parts, settings, install, start, try it), `more.js` (all other servers and commands), `vectors.js` (the embedding databases), `embeddings.js` (the rest of the page "Embeddings"), `extras.js` (the diet's switches, the memory across chats), `start.js`. `web.py` puts them into one file |
| [`script_folders.py`](script_folders.py) | puts every folder below on the import path, so that the scripts find each other by their plain names |
| [`start_server.sh`](start_server.sh) | starts the original engine (boards + CPU) |
| [`setup_linux_fpga.sh`](setup_linux_fpga.sh) | hands the boards to VFIO |
| [`gpu_driver.sh`](gpu_driver.sh) | checks the NVIDIA driver |
| [`bun-engine-server.service`](bun-engine-server.service) | a systemd unit for the original engine, to copy and adapt |

## cli

The code of [`../bin/bun-engine`](../bin/bun-engine), in the order in which the files build on each other: each one only uses those above it.

| Script | Purpose |
|---|---|
| [`cli_base.py`](cli/cli_base.py) | where things are, the table of servers (`SERVERS`), which of them run, their addresses; lists the files below |
| [`cli_build.py`](cli/cli_build.py) | where llama.cpp and the boards' files are, running a program, building |
| [`cli_run.py`](cli/cli_run.py) | the servers that run in this terminal: `run`, `cluster`, `muse`, `embed`, `worker`, `fpga run` |
| [`cli_fetch.py`](cli/cli_fetch.py) | `download`, and the models that `get` and `status` know |
| [`cli_update.py`](cli/cli_update.py) | `update`: the new state built beside what runs, and code and programs moved only when it works |
| [`cli_engines.py`](cli/cli_engines.py) | the table of engines (`ENGINES`) and the commands made from it: `ENGINE build | run | tune | check`; the words that went |
| [`cli_catalog.py`](cli/cli_catalog.py) | the models beside Qwen4 on the web page's "Models", and what "Tools" says about each server |
| [`cli_qwen4.py`](cli/cli_qwen4.py) | Qwen4's features in plain words, for the web page. A new option of `rusting run` shows up there without a row; a row gives it better words and a place |
| [`cli_qwen4_rules.py`](cli/cli_qwen4_rules.py) | its part: what the page takes from the launcher itself: options without words of their own, and what does not go together |
| [`cli_qwen4_switches.py`](cli/cli_qwen4_switches.py) | its part: what a feature of that table is made of, and its pages "Our switches": every switch of our patches without an option of its own, with what it does |
| [`cli_jepa.py`](cli/cli_jepa.py) | everything about JEPA here: `jepa` and the page's section; reads its chapters from the documents |
| [`cli_judge.py`](cli/cli_judge.py) | Claude Confidence: what `cluster judge` and the web page "Claude" show and set |
| [`cli_remote.py`](cli/cli_remote.py) | Claude Code's own Remote Control (`claude-remote on|off|status`) and the process beside it |
| [`cli_voice.py`](cli/cli_voice.py) | the voice assistant's settings (the page "Voice" and `voice save`), their file, and which parts are on this PC |
| [`cli_table.py`](cli/cli_table.py) | the table of commands (`@command`), the parser, `help --json` for the web page |
| [`cli_start.py`](cli/cli_start.py) | a server in the background, waiting until it answers; the web page's own start |
| [`cli_pool.py`](cli/cli_pool.py) | the pool file, the pool server, what `status` shows of servers, models and cards |
| [`cli_times.py`](cli/cli_times.py) | where the time of a token went on each PC, read from the logs, for the web page |
| [`cli_cards.py`](cli/cli_cards.py) | the graphics cards of the other PCs, asked over SSH in the background, for the web page's header |
| [`cli_cluster.py`](cli/cli_cluster.py) | the pool as a whole for `status` and the page: which PC works, how fast, also if it was started elsewhere |
| [`cli_logs.py`](cli/cli_logs.py) | the output of all models in one: `logs all`, and the terminal on the web page |
| [`cli_jobs.py`](cli/cli_jobs.py) | work in the background: downloads, building, tuning, measuring (`JOBS`) |
| [`cli_idle.py`](cli/cli_idle.py) | may this PC be updated now: which running servers are unused and can be started again |
| [`cli_autoupdate.py`](cli/cli_autoupdate.py) | `autoupdate`: updates by themselves while this PC is unused; unused servers are restarted |
| [`cli_commands.py`](cli/cli_commands.py) | `start`, `stop`, `status`, `autostart`, `hardware`, `logs`, `web` |
| [`cli_agents.py`](cli/cli_agents.py) | `pool agent`, `pool agents` |
| [`cli_pool_commands.py`](cli/cli_pool_commands.py) | `pool` and `pool add | load | use | unload | switch | swap | remote | remove | mode | group | talk`; `swarm` |
| [`cli_embeddings.py`](cli/cli_embeddings.py) | `embeddings`: list, choose, delete, try, measure and tune the embedding and reranker models |
| [`cli_sources.py`](cli/cli_sources.py) | the words of `sources` that the web page runs (page "Embeddings") |
| [`cli_freellm.py`](cli/cli_freellm.py) | `freellm`: free models on the internet ([guide](../docs/freellm.md)) |
| [`cli_checks.py`](cli/cli_checks.py) | `unlock cards | report | measure` |
| [`cli_diet_fields.py`](cli/cli_diet_fields.py) | the switches of `start diet` on the web page's "Tools" |
| [`cli_job_commands.py`](cli/cli_job_commands.py) | `job start | stop | log`, `hf LINK`, `jepa` |
| [`cli_terminal.py`](cli/cli_terminal.py) | the commands that run in this terminal: `rusting`, `llama`, `strata`, `fpga`, `muse`, `download`, `measure`, ... |
| [`cli_short.py`](cli/cli_short.py) | `get`, `bench`, and what `start`, `stop` and `logs` understand in place of a server's name |
| [`cli_help.py`](cli/cli_help.py) | the help texts |
| [`cli_main.py`](cli/cli_main.py) | reads the words and runs the command |

## launchers

Plan, start and tune an engine.

| Script | Purpose |
|---|---|
| [`rusting.py`](launchers/rusting.py) | build, run and check RustingStrata, the standard engine: the words of the command line, and `start()`, which puts the command and its environment together |
| [`rusting_files.py`](launchers/rusting_files.py) | its part: where the engine, its builds and the model files are, the cards of this PC, building |
| [`rusting_options.py`](launchers/rusting_options.py) | its part: the engine's switches, which of them a card and its RAM get |
| [`rusting_table.py`](launchers/rusting_table.py) | its part: the one table of the options of `rusting run`: the parser, `-h`, the README's list of flags and the web page come from it |
| [`rusting_lookup.py`](launchers/rusting_lookup.py) | its part: `--lookup`, drafts from your own files and from earlier replies: which files are read and where the text goes |
| [`rusting_tune.py`](launchers/rusting_tune.py) | `rusting tune` and `rusting check`: the run itself, one group of tries after the other |
| [`rusting_tune_tables.py`](launchers/rusting_tune_tables.py) | its part: what is tried, in tables |
| [`rusting_tune_tries.py`](launchers/rusting_tune_tries.py) | its part: the settings a run starts from, the start files, the class that measures and keeps the best |
| [`rusting_tune_steps.py`](launchers/rusting_tune_steps.py) | its part: single steps, the report to send back, the questions of mathematics |
| [`rusting_cluster.py`](launchers/rusting_cluster.py) | `cluster --rusting` and `cluster --deepseek`: one model on two PCs with RustingStrata, started through SSH from the PC without the model files |
| [`rusting_tuned.py`](launchers/rusting_tuned.py) | which settings of `rusting tune` each PC of `cluster --rusting` takes over, and why not the others |
| [`rusting_cluster_links.py`](launchers/rusting_cluster_links.py) | its part: a port an earlier worker still holds, the engines a cluster ends by name when it stops, `--direct`, and ssh's noise about an API that does not answer yet |
| [`rusting_handover.py`](launchers/rusting_handover.py) | its part: `--hand-over`, the order of the PCs for it, and whether the PC that writes can hold the model at all |
| [`rusting_drive.py`](launchers/rusting_drive.py) | whether a model file lies where reading it is slow (hard drive, NTFS, network share); the cluster says so for each PC |
| [`rusting_stream.py`](launchers/rusting_stream.py) | a helper of `cluster --rusting` without the model's files: reads them over the network from the PC that has them, through the starting PC |
| [`tuneupdate.py`](launchers/tuneupdate.py) | `tuneupdate`: recommended tuning values of this repository, tried here before they count; `back` |
| [`strata.py`](launchers/strata.py) | set up, run and tune Strata |
| [`strata_tune.py`](launchers/strata_tune.py) | `strata tune` and `strata check` |
| [`strata_lookup.py`](launchers/strata_lookup.py) | drafts from project files and earlier requests ([`docs/lookup.md`](../docs/lookup.md)) |
| [`glimmer15.py`](launchers/glimmer15.py) | Muse on the engine of a Strata fork, on one RTX 30 card ([guide](../docs/strata.md#strata-forks-faster-kernels-and-a-second-muse-engine-rtx-3060)) |
| [`cluster.py`](launchers/cluster.py) | plans and starts a Qwen4 quant on several GPUs and the boards (llama.cpp) |
| [`muse.py`](launchers/muse.py) | plans and starts Muse, a dense model (llama.cpp) |
| [`tune.py`](launchers/tune.py) | finds the fastest settings of `cluster` |
| [`ternary.py`](launchers/ternary.py) | check, repair, download and serve ternary GGUF models ([`docs/ternary.md`](../docs/ternary.md)) |
| [`dual.py`](launchers/dual.py) | two independent servers: the GPUs on 8080, the boards on 8081 |
| [`board.py`](launchers/board.py) | `fpga plan | rank | pack | tune | table`: the boards' own server, fitted to this PC |
| [`bantam_layers.py`](launchers/bantam_layers.py) | which layers fit the boards |
| [`draft_layer.py`](launchers/draft_layer.py) | the number of the draft head's layer and the size of its experts |
| [`launchlib.py`](launchers/launchlib.py) | what the planners share: GGUF headers, GPUs, memory estimate, CPU speed |
| [`tries.py`](launchers/tries.py) | what `strata tune` and `rusting tune` share: saved tries, progress, the second look at a gain, the goal |
| [`engine_choice.py`](launchers/engine_choice.py) | which engine `start` takes: the one that measured faster on these cards |
| [`qwen4_files.py`](launchers/qwen4_files.py) | files of Qwen4 that are not Unsloth's quants (`download abliterated`, `--model abliterated`): where they come from, their checksums, the n-gram table beside them |

## servers

What stands in front of an engine or beside it.

| Script | Purpose |
|---|---|
| [`door.py`](servers/door.py) | `door`: one address in front of the engine that holds requests while it loads or restarts, and knows how long nobody has asked ([guide](../docs/quiet-hours.md)) |
| [`preserve.py`](servers/preserve.py) | `preserve`: preserved thinking on or off for one chat, by a line in the chat or by the command; `door.py` applies it ([guide](../docs/long-chats.md#preserve-per-chat)) |
| [`later.py`](servers/later.py) | `later`: tasks for the model that run only while nobody asks, through the front door ([guide](../docs/quiet-hours.md)) |
| [`night.py`](servers/night.py) | `night`: `rusting tune` in slices while nobody asks; stops the server and always brings it back |
| [`thoughts.py`](servers/thoughts.py) | `thoughts`: a server in front of an engine that notices thinking that goes in circles in other words ([guide](../docs/long-chats.md#the-same-thought-in-new-words)) |
| [`diet.py`](servers/diet.py) | a server between a program and its model that shortens long chats to what fits the question, with the embedding model; also with its database on another PC ([guide](../docs/long-chats.md#context-diet)) |
| [`read_ahead.py`](servers/read_ahead.py) | `rusting ahead`: a server in front of the engine that lets it read a tool's result while the tool still runs |
| [`users.py`](servers/users.py) | `serve`: one model for several people at the same time, everybody with the same share of the speed; the keys (`users add`) |
| [`diet_sources.py`](servers/diet_sources.py) | `sources`: your own tools' text, pushed or asked at a local URL, put in front of the question it fits ([guide](../docs/extras.md#your-own-sources)) |
| [`diet_jepa.py`](servers/diet_jepa.py) | `diet --jepa`: a small predictor that orders what the sources found (a heuristic) |
| [`diet_recall.py`](servers/diet_recall.py) | `diet --recall`: the model asks for left-out text, the call is answered inside the server, streamed or not (also `math` of an agent) |
| [`diet_extras.py`](servers/diet_extras.py) | its part: what `--trim`, `--memory` and `--tool-repair` do with a request of the diet |
| [`diet_trim.py`](servers/diet_trim.py) | `diet --trim`: long tool results shortened, the same way every time |
| [`diet_chats.py`](servers/diet_chats.py) | `diet --memory` and `sources chats`: memory across chats, kept unencrypted on this PC ([guide](../docs/long-chats.md#shorter-tool-results-memory-repaired-calls-reranking)) |
| [`tool_repair.py`](servers/tool_repair.py) | `diet --tool-repair`: the model's tool calls checked against the request's tools, mended or asked for once more |
| [`rerank.py`](servers/rerank.py) | `diet --rerank`: a small reranker on the CPU orders what was found |
| [`diet_vectors.py`](servers/diet_vectors.py) | search and the JEPA connector of a source over HTTP, served by the diet ([guide](../docs/vectors.md)) |
| [`sources_more.py`](servers/sources_more.py) | the words of `sources` that treat one as a database: `show`, `put`, `drop`, `search`, `set`, `renew` |
| [`sources_multi.py`](servers/sources_multi.py) | token vectors of a database and its order by MaxSim (`sources set NAME --multi colbert`) |
| [`front.py`](servers/front.py) | what the servers in front of an engine share (`users.py`, `pools.py`, `diet.py`, `read_ahead.py`, `door.py`): who may ask, what goes on, refusals, passing an answer back |
| [`harness.py`](servers/harness.py) | a second web interface, CPM-o Desktop: fetches, compiles and starts it with our model ([guide](../docs/harness.md)) |
| [`share.py`](servers/share.py) | a gaming PC's card for the pool of another PC while nobody plays: the watcher on that PC |
| [`kv_store.py`](servers/kv_store.py) | chats put aside in the video memory and RAM of another PC (`cluster --rusting --kv-store`): frees the card when a game starts and goes on from RAM |
| [`duplex.py`](servers/duplex.py) | `duplex`: OpenAI's Realtime protocol (WebSocket) over the ear, the model and the voice of `voice`, on this PC only ([guide](../docs/extras.md#realtime-voice-for-other-programs-duplex)) |
| [`speak.py`](servers/speak.py) | text to speech with NeuTTS Mini 1 on the CPU, an OpenAI-compatible server on this PC ([guide](../docs/extras.md#speech-text-to-speech)) |
| [`live.py`](servers/live.py) | what an engine does right now: reading, writing, speed, window; for `status` and the web page |
| [`status_helper.py`](servers/status_helper.py) | the web page's process that answers `status --json` |
| [`web_service.py`](servers/web_service.py) | the page as a service of the user (`web install`) |

## pool

Several models behind one address.

| Script | Purpose |
|---|---|
| [`pools.py`](pool/pools.py) | several models behind one address, each on its own GPUs, boards and cores: starting and ending their servers, the words of the command line |
| [`pools_plan.py`](pool/pools_plan.py) | its part: the pool file read and checked against this PC, the command of every model's server |
| [`pools_server.py`](pool/pools_server.py) | its part: the one address in front of the models |
| [`pools_members.py`](pool/pools_members.py) | its part: asking a server on another PC whether it answers, and cutting off requests to one that hangs |
| [`pools_chats.py`](pool/pools_chats.py) | its part: how many chats a Qwen4 answers at once, and how many of these places are open (`pool chats`) |
| [`pools_demand.py`](pool/pools_demand.py) | its part: models that are started when somebody asks for them, or as soon as there is room (`pool auto`) |
| [`pools_split.py`](pool/pools_split.py) | its part: the texts of a large embedding request to an `among`, divided among its servers |
| [`pools_limits.py`](pool/pools_limits.py) | its part: an agent's time limit per answer and its tokens a day |
| [`pools_agents.py`](pool/pools_agents.py) | its part: agents, names that answer with settings of their own, for several people (`pool agent`) |
| [`pools_context.py`](pool/pools_context.py) | its part: "diet", "sources", "jepa", "trim", "recall", "memory", "rerank" and "math" as settings of an agent |
| [`pools_loop.py`](pool/pools_loop.py) | its part: the replies that the pool makes itself, for "recall", "math" and "tool_repair" |
| [`pools_log.py`](pool/pools_log.py) | its part: the log of the requests (tokens, speeds, times) and `/v1/cluster`, what each server does now |
| [`pools_judge.py`](pool/pools_judge.py) | Claude Confidence (`cluster judge`): settings, who may be sent where, excerpt, limits, ledger |
| [`pools_judge_call.py`](pool/pools_judge_call.py) | its part: asks Claude, by your own `claude -p` or by the API |
| [`pools_claude_chat.py`](pool/pools_claude_chat.py) | Claude as a chat model (`claude-abo`, `claude-api`), off unless switched on |
| [`pools_judge_capture.py`](pool/pools_judge_capture.py) | its part: takes the pool's finished answers, automatic samples |
| [`remote.py`](pool/remote.py) | the pool's side of it: requests go to the other PC while its card is free, else to the model here |
| [`pool_tune.py`](pool/pool_tune.py) | `pool tune`: tries settings for several PCs together and keeps what is faster in total (copies: each PC its own model) |
| [`pool_tune_rpc.py`](pool/pool_tune_rpc.py) | its part for one model over all PCs (`cluster pcs`): every try starts the whole cluster |
| [`pool_tune_alone.py`](pool/pool_tune_alone.py) | its part: `cluster tune --compare`, each PC alone against all together |
| [`pool_tune_runs.py`](pool/pool_tune_runs.py) | its part: several runs of each setting, median and spread, warm-up, drift, logs of failed tries |
| [`pool_tune_load.py`](pool/pool_tune_load.py) | its part: the work that every try gives the pool |
| [`pool_tune_bench.py`](pool/pool_tune_bench.py) | `bench --load`: that work against the server or pool that runs |
| [`pool_tune_use.py`](pool/pool_tune_use.py) | its part: what each PC uses under that work (card, processor, RAM, disks, network) |
| [`pool_tune_pc.py`](pool/pool_tune_pc.py) | its part on each PC: what it has, and its engine with its own settings |
| [`talk.py`](pool/talk.py) | `pool talk`: two models of the pool talk with each other, and JEPA listens in between |
| [`swarm.py`](pool/swarm.py) | `swarm`: a router names roles, their models of the pool answer, a judge makes one answer (off until set up) |

## tools

What the others share, and what does a job of its own.

| Script | Purpose |
|---|---|
| [`code_commit.py`](tools/code_commit.py) | which commit the night shift and its tests count as new: documents alone do not |
| [`freellm.py`](tools/freellm.py) | FreeLLM: providers, what is switched on, keys, the build and the run of the proxy, the counts |
| [`file_hash.py`](tools/file_hash.py) | SHA-256 of a large file without keeping it in the page cache |
| [`heads.py`](tools/heads.py) | `heads`: two attention heads of Qwen4's last layer off and on in the model file ([guide](../docs/long-chats.md#layer-39-two-heads-off-for-very-long-chats)) |
| [`telemetry.py`](tools/telemetry.py) | `telemetry`: the two opt-in switches, the preview and the package that you send yourself |
| [`telemetry_send.py`](tools/telemetry_send.py) | its part: `telemetry send`, off, a push of that to a branch of its own on `origin` |
| [`tune_values.py`](tools/tune_values.py) | the file of recommended tuning values: what it may hold, which entry fits, how one is made from packages |
| [`jlens_convert.py`](tools/jlens_convert.py) | a J-Lens saved by torch as one flat file, read without torch ([#120](https://github.com/BenediktChlopik/bun-engine/issues/120)) |
| [`kept_logs.py`](tools/kept_logs.py) | keeps the logs of earlier starts for `logs --day` |
| [`embed_models.py`](tools/embed_models.py) | the catalogue of embedding and reranker models: files, checksums, licenses, servers, the chosen one |
| [`embed_work.py`](tools/embed_work.py) | asking these servers, BM25, measuring and tuning them |
| [`ports.py`](tools/ports.py) | every standard port (engine 8080, embed 8081, speak 8082, voice 8083, duplex 8084, diet 8088, web 8090, ahead 8091, door 8092, thoughts 8093, freellm 8095, share 8100, pool 8000, worker 50052) |
| [`shelf_entropy.py`](tools/shelf_entropy.py) | how much smaller the chats on the SSD (`--shelf`) could get without losing a bit, and whether that is worth building; reads only, prints no text ([guide](../docs/long-chats.md#chats-on-the-ssd)) |
| [`shelf_stats.py`](tools/shelf_stats.py) | one saved chat of the shelf, piece by piece: what zlib and lzma make of it and how much is recurrent state; reads only, prints sizes |
| [`releases.py`](tools/releases.py) | `releases`: RustingStrata from this repository's GitHub release, through `gh` ([updates](../docs/install.md#updates)) |
| [`ram.py`](tools/ram.py) | the RAM of this PC; in a container its limit counts |
| [`hardware.py`](tools/hardware.py) | `hardware`: what limits this PC (PCIe, NUMA, RAM speed, IOMMU, video memory, temperatures, free disk); changes nothing |
| [`hugging_face.py`](tools/hugging_face.py) | a model from a link: what is there, fetching it with checksums (`hf`, `get LINK`) |
| [`hf_login.py`](tools/hf_login.py) | your own token of Hugging Face: where it is kept, who gets it, what to say when it is refused (`hf login`, `hf check`, `hf logout`) |
| [`math_tool.py`](tools/math_tool.py) | mathematics that is checked, for the command line and as a tool of Qwen4 (MCP) ([guide](../docs/extras.md#mathematics-that-is-checked)) |
| [`math_core.py`](tools/math_core.py) | its calculating half: reads formulas, SymPy, the checks; one process per question |
| [`math_jepa.py`](tools/math_jepa.py) | its proposing half: Func-JEPA on the CPU |
| [`lora.py`](tools/lora.py) | data, training, conversion, switching, merging and comparing of a LoRA adapter ([`docs/lora.md`](../docs/lora.md)) |
| [`lora_train.py`](tools/lora_train.py) | the training itself (needs torch, peft, trl) |
| [`trunk4.py`](tools/trunk4.py) | `trunk4`: a copy of the model with the big matrices at 4 bits, to judge the quality |
| [`make_trunk_gguf.py`](tools/make_trunk_gguf.py) | the trunk file for AitherZeal; reads GGUF files for the others |
| [`link_test.py`](tools/link_test.py) | joins the built Strata and llama.cpp, both with CUDA, into one program ([#77](https://github.com/BenediktChlopik/bun-engine/issues/77)) |

Rules: scripts write outputs to `runs/` (git-ignored) and never commit model files; every script records the git
commit and its inputs; nothing downloads weights without a checksum; **no script programs, flashes or reboots the
FPGA** (the board must already run its bitstream).

TritFabric's scripts for Windows (one-click server, build and verification) are in `third_party/tritfabric/scripts`.
