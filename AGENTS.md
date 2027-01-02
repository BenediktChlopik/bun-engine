# bun-engine — project conventions

## Priority: 3-bit first ([ADR 0008](docs/decisions/0008-three-bit-first.md))

- **Main targets:** Qwen4-35B-A3B **UD-IQ3_XXS** and Muse Glimmer 1.5 30B **ternary hybrid (TQ1_0)**. Plan and test new work for these first.
- **Main path:** RustingStrata on NVIDIA GPUs (Qwen4 and Muse), the standard of `start`, `share` and the pool since 29 December 2026 (the owner's decision). `--llama`: llama.cpp; `--engine strata`: Strata (Qwen4). Fourth: our own C++ engine (`fpga`; source: `third_party/tritfabric`). On a user's GTX 1660 (issue #39) Strata writes 33 tok/s
  and reads a new 16K prompt at 154 (goal: 30 and 300; the 368 of issue #31 do not hold for long prompts). 8,192 tokens of the window on the card (`--kv-resident`) are the default on 8 GB or less;
  do not raise that default without a measurement. A day's log of that server (issue #48, 31 GiB of RAM): 79 % of a coding agent's time was reading prompts; those of two pieces or more were read at 146 tok/s, shorter ones at 303, and
  eleven times a chat fell back to its first 16,896 tokens. So `strata run` lets a GTX 16 read piece by piece (`reading()` in `scripts/launchers/strata.py`) and sets Strata's own options that keep a changed chat (`chat_options()`, `--chat-cache plain`:
  without). **Neither has run on a card:** take them back if a measurement says so ([details](docs/results.md#gtx-1660-server-day)). `bin/bun-engine logs --day` counts such a day from a log. FPGA boards are optional helpers. On the GTX 1660, `strata tune --own` tries
  our own switches for it; nothing has been measured there by us.
- **One RTX 3060 alone** (not the target card any more): for speed, Muse as IQ3_XXS with drafting from repeated text and a small DFlash2 model (`muse --fast`,
  [docs/muse.md](docs/muse.md#--fast-drafting-with-a-small-model)). The ternary hybrid stays the default file.
- **Secondary:** the ternary AitherZeal path (`third_party/tritfabric`, ternary bitstream). Keep it building and its tests passing.
- **LoRA adapters** ([docs/lora.md](docs/lora.md)) belong to the 3-bit path. The coding adapter to try is the ready-made
  [DeepSeek-distilled one](https://huggingface.co/banyohavlusu23/Qwen4-35B-A3B-DeepSeek-V4.1-Flash-Coding-Distilled-GGUF) (issue #2); nothing is trained on the FABLE-5 traces. Which data may not be used: in [#139](https://github.com/BenediktChlopik/bun-engine/issues/139) (`research_notes/fable5_lora/README.md`).
- The invariants below were written for the ternary path (ADR 0006) and bind that path only. In particular, "no GPU dependency" does not apply to the 3-bit path.

## Target machine: NixOS, GTX 1660 (sometimes RTX 2060), 16 GB of RAM

- Plan, default and document for this PC (values from issue #5; RAM set to 16 GB on 26 December 2026, cards changed from an RTX 3060 to these on
  27 December 2026, both by the user). Say so where something needs more. Other documents and defaults may still assume the RTX 3060.
  - NixOS 25.05, kernel 7.3.7 ([`shell.nix`](shell.nix)); Ryzen 7 5800X (8C/16T, AVX2)
  - **16 GB RAM** (a hard cap: do not plan for more); mainly a **GTX 1660 6 GB** (sm_75, no tensor cores), sometimes an
    **RTX 2060 6 GB** (sm_75); NVMe SSD with about 60 GB free
  - No FPGA board listed: commands for this PC use `CARDS=0`.
- **The tester's two PCs** (told by the user on 29 December 2026): plan both with **16 GB of RAM**: the laptop with the RTX 2060 (Debian, 15.4 GiB) and the server with the GTX 1660
  (Unraid, Ryzen 5 2600, SATA SSD). The server's figures in the issues (28-32 tok/s, prompts 343-366) were measured with 31 GiB and do not carry over; say so where they are quoted. What
  holds a 16 GB PC down, in order: [details](docs/speed.md#bottlenecks). For these two as one model (`cluster --rusting`) the user also wants SC117's abliterated GSQ-RCO IQ3_XXS
  (`--model abliterated`, 29 December 2026; `scripts/launchers/qwen4_files.py`): it is downloaded on the laptop, which has the room, never on the server.
- **Second PC** (told by the user on 28 December 2026): Linux, **RTX 3060**, used for games. It runs the same Qwen4 only while its card is free (`scripts/servers/share.py`), and games come first:
  nothing may keep that card, its RAM or its CPU while somebody plays. The main PC must always work without it.
- Qwen4 uses the **256K window** and offloads what does not fit in RAM to the SSD, even though it is slower (set by the user on 26 December 2026).
- RTX 30 kernels (`patches/strata` 01-03 and 05) do nothing on these cards.
- One model at a time is the normal case. Qwen4 UD-IQ3_XXS has about 14 GB of expert weights: with 16 GB of RAM they do not all stay in memory, so
  parts are read from the SSD (slower, not measured). Strata warns that it may not load the model.
- **Keep RAM free** (asked for by the user on 27 December 2026): weights are mapped from the model file, not copied; caches have a limit. Defaults:
  `strata run --ram file` (`ram_options` in `scripts/launchers/strata.py`) and `CACHE_ARGS` in `scripts/launchers/launchlib.py`. A new server gets such limits too.
- Outside the scope (they need more): `dual`, 2 MB memory pages and the host-only AitherZeal path (32 GB or more), two models at once (24 GB or
  more and a second GPU).
- Measurements and speed estimates made with 32 GB or more do not carry over.

## Name

- The project is **bun-engine** (until 25 December 2026: TritFabric Linux). Programs, plugin, service and images:
  `bun-engine...`; C++ namespace, include folder and libraries: `bun_engine`; environment variables and CMake options:
  `BUN_ENGINE_...`.
- **TritFabric** now only means the original project by flufy3d: licence, credits, links,
  TritFabric's own README and what was measured there (`reports/m2b`-`m7`, `reports/quality-benchmarks.md`, now in [#140](https://github.com/BenediktChlopik/bun-engine/issues/140);
  `tritfabric.exe` in them is `bun-engine` here).
- `tf_` stays in the names of the hardware design, because the finished bitstream is called `tf_shell`.

## Architecture invariants (ternary path)

- **Inference only.** No training, fine-tuning, distillation, pruning, or QAT.
- **Model of this path:** `AitherZeal-35B-v2-PTQ1_0-MoTE` (Qwen4-35B-A3B ternary MoE),
  specialized end-to-end across host C++20 engine and FPGA 1768 RTL (ADR 0006).
- **Long context:** 64k primary, 128k supported; **full Q8 KV** retained with
  QSA sparse reads (no irreversible eviction or pure sliding window); **f32 GDN
  recurrent state**.
- **Heterogeneous split:** Host owns state, control, GDN, QSA, KV/FA, PLE,
  rebalanced Trunk/`lm_head` slices, and cold MoE experts. FPGA 1768 owns one
  dual-format streaming matrix core (`PTQ1_0` + `Q4_K`/`Q6_K`/`BF16`, `B=1..64`)
  over DDR4-resident weights (ADR 0006 / ADR 0007).
- **No GPU dependency.** Deployment is strictly CPU + FPGA 1768.
- **Image input is host-only and optional** in the `fpga` engine. (RustingStrata has its own: `rusting run --vision`, docs/rustingstrata.md.) The model's vision tower (`mmproj-Qwen4-35B-A3B-*.gguf`) runs on the
  host (`third_party/tritfabric/host/src/vision/`, library `tritfabric_vision`), bit-exact to the oracle's `mtmd`; its embeddings enter the
  trunk as image cells (`Qwen4Engine::forward_image`, 2-D M-RoPE positions in `StateCache::ImageSpan`). A text-only
  run must not load, allocate or execute any of it, and core edits for it stay PGO-neutral (new branches in new
  functions).
- **PCIe carries hidden/partial tensors only.** Never stream weights per token.
- **Default numerics are bit-exact** (`rel L2 = 0` against the `llama.cpp`
  oracle on host; bit-exact to the DSP reference model on FPGA). Opt-in
  `--fast-math` must never become the default.

## Layout

- **Documents:** [README.md](README.md) is the first page only: speeds, what is set by itself, the commands for each wish, the index. Keep it below 20 KB. Everything else has one place in
  [docs/](docs/README.md) (installation, engines, long chats, several PCs, speed, results, ...), and a change goes there, once, not into the README as well. Open work is in the GitHub issues ([#93](https://github.com/BenediktChlopik/bun-engine/issues/93) lists them in order), not in a file. What changed: a line in [CHANGELOG.md](CHANGELOG.md).
  Titles are link targets: rename one only together with its links.
- `docs/architecture.md` — dataflow, 4.5 GiB DDR4 map, PCIe protocol, host/FPGA blocks.
- `docs/decisions/` — active architecture decision records (`0006`, `0007`, `0008`).
- `docs/server.md` — `bun-engine-server` (OpenAI-compatible API in `third_party/tritfabric/host/src/server/`): endpoints, reasoning efforts, image input, prefix cache, tuning.
- Reports, research notes and testers' logs go into GitHub issues, not into files. Earlier ones: [#139](https://github.com/BenediktChlopik/bun-engine/issues/139) (research), [#140](https://github.com/BenediktChlopik/bun-engine/issues/140) (milestone reports `m2b`–`m7`), [#142](https://github.com/BenediktChlopik/bun-engine/issues/142) (handoff, testers' hardware, logs).
- `configs/` — hardware and model manifests.
- `third_party/` — no engine code of ours or others is in this repository: the engines are git submodules, fetched at the recorded commit (below).
  `tritfabric` is bun-engine's own engine: `host/` (C++20, incl. the vision tower and the plugin that gives llama.cpp the boards), `fpga/` (Arria 10
  matrix core RTL, shell, Quartus project, simulations), Xbyak and `stb_image`.
  Not under it: CPM-o Desktop, the second web interface. Its repository has SHA-256 names, which ours cannot hold as a submodule; `scripts/servers/harness.py`
  has its commit and fetches it into `runs/harness`, our changes would be `patches/cpm-o-desktop/` ([guide](docs/harness.md)).
- `benchmarks/` — everything that measures, simulates or estimates, and results of single machines. New tools of this kind go here, not into `scripts/`.
- `scripts/` — what is behind `bin/bun-engine`, one folder per theme: `cli/` (the tool's own code), `launchers/` (plan, start and tune an engine), `servers/` (what
  stands in front of an engine or beside it), `pool/` (several models behind one address), `tools/` (what the others share, and jobs of their own).
  List: [scripts/README.md](scripts/README.md).
  Every name is there once: a script imports another by its plain name, and `scripts/script_folders.py` puts the folders on the import path. At the top of
  `scripts/` is only what something outside this checkout calls by its path (the git hook `engines.py`, the service of `web.py`, the GitHub job
  `update_engine.py`, `binaries.py` on another PC, the shell scripts): those keep their place.
  Size: no function above 80 lines (`tests/checks/size_check.py` fails on one), and a file that passes about 1,000 lines is
  cut into parts beside it that carry its name in front (`rusting_options.py`, `pools_plan.py`); `math_core.py` stays one file, because it runs as a process of
  its own. The file itself stays what is started and imported and passes on the names others take from it
  (`rusting.NAME`). A name that a check replaces in a file (`T.running = ...`) stays in that file with everything that calls it. A long function
  becomes named steps; where they share many values, one small object carries them (`Run` in `rusting.py`, `Search` in `strata_tune.py`).
- `scripts/pool/pools_chats.py` — several chats at once ([guide](docs/pools.md#several-chats-at-once)). What holds: a user's own options win, `chats_fit()` in `rusting_options.py` repeats the engine's rule for slots and has to change with it.
- `scripts/tools/freellm.py`, `third_party/freellm-proxy` — FreeLLM, free models of providers on the internet ([guide](docs/freellm.md), #144). What holds: **off until the user switches a provider on**, one by one, and told that prompts and code go
  there; one key per provider is the normal case, several (with labels, as upstream takes them: `NAME`, `NAME_2`, ...) on the user's word, said plainly that limits hold per account and that only keys they are entitled to belong there; nothing that hides that keys belong together (no proxy, address or mark per key) and nothing that makes accounts; nothing about FreeLLM over `--lan`; 127.0.0.1 only; keys outside the repository, never in a command line, log or answer; never the model by itself, never in an "among" or an agent's `usual`, and no
  program of ours takes an `external` name unasked. A newer proxy or another provider is other people's code or another company that gets your prompts: only on the user's word (`follow = off`). Checks use stand-ins, never a real key.
- `scripts/pool/pools_demand.py` — models on request ([guide](docs/pools.md#models-on-request)), off unless the pool file says `auto`. What holds: a running answer is never cut off for another model, what the user loads or unloads goes
  before what requests started, and a wish without a request (`wanted`) takes no room from anybody. `tests/checks/demand_check.py`.
- `patches/` — changes to the engines, one folder per engine. Code ported from others keeps their licence next to it
  (`patches/llama.cpp/LICENSE-0xVirlx`).
- `scripts/tools/ports.py` — every standard port, in one place. A new server takes a free number there; nothing else writes one as a number (`tests/checks/ports_check.py`).
- `scripts/servers/door.py`, `later.py`, `night.py` — for the time in which nobody asks ([guide](docs/quiet-hours.md)). The door is the only one that knows when somebody last asked: whatever wants to run in quiet times asks
  `door.Quiet` and sends its requests with the header `X-Bun-Engine-Later`, which the door ends when a real one comes. A request is sent a second time only if the engine gave no byte of an answer. `night` has to bring the
  server back on every way out; `tests/checks/night_check.py` kills it in the middle.
- `scripts/servers/thoughts.py`, `scripts/tools/heads.py` — against loops ([guide](docs/long-chats.md#the-same-thought-in-new-words)), both the owner's wish of 30 December 2026 and off until asked. `thoughts` only counts without
  `--act`, and logs numbers, never text. `heads` is the only thing of ours that writes into a model file: only on the command, with its backup, never by itself.
- `bin/bun-engine` — the command line tool: servers in the background, the pool and its models, and the web page (`scripts/web.py`, `web.html`).
  The file itself is 18 lines; its code is in `scripts/cli/`, one file per theme, and each file only uses the ones before it (the list is the docstring of
  `scripts/cli/cli_base.py`). Keep it that way: a helper that two files need goes into the earlier one, never an import backwards.
  Servers, engines and commands are declared once (`SERVERS` in `cli_base.py`, `ENGINES` in `cli_engines.py`, `@command` in `cli_commands.py`,
  `cli_pool_commands.py` and `cli_job_commands.py`, the rows of `cli_terminal.py`). `cli_main.py` reads the six files with commands in the order of the help text and of the buttons. Every engine has the same words (`ENGINE build | run | tune | check`, the owner's wish of 29 December
  2026): a new engine is a row of `ENGINES`, not a word like `build-xyz`. The table feeds the rest; parser, help text and web page are built from that, so a new one needs no change
  to `web.py` or `web.html` (`web=False` keeps a command off the page; `own=True`: the page has a place of its own for it).
  The page (`web.html`, `page/`) puts Qwen4 first, in plain words and for the phone (the owner's wish of 29 December 2026): its settings are the table in `cli_qwen4.py`, its section on JEPA is `cli_jepa.py`, which reads the
  numbers from the documents. A new option of `rusting run` is one row in `scripts/launchers/rusting_table.py`, and what does not go together is refused in `start_refusals()` of
  `rusting.py`: the parser, `-h`, the page and (with `tests/checks/options_check.py --write`) the list of flags in `docs/commands.md` follow. A row in `cli_qwen4.py` is only for better words or another place. What takes longer than a
  few seconds is a job (`JOBS` in `cli_jobs.py`), never a command that the page waits for. The web page only runs the tool's commands and listens on 127.0.0.1 with a
  key; keep it that way. The home network gets in only if the owner asks for it with `web install --lan`, never by default, and the key stays needed.
  `web install` makes it a systemd service of the user (`scripts/servers/web_service.py`).
- `tests/` — Python checks of the launchers and tools (`checks/`, `ternary/`); the C++ tests are in `third_party/tritfabric/host/tests/`.
- `research_notes/` — only the research prototypes that have code and tests (`jepa_vla`, `stepjepa`, `luckyspec`).
- **Security** ([what was found](docs/security.md#security)): a server of ours that stands in front of an engine passes only the API on and says that it forwards, because to the engine it looks like
  the owner at the PC itself; one that asks for no key turns away what is not a program of this PC. All of that is in `scripts/servers/front.py`, once: a new server calls `front.shut()` first in every request, `front.key_name()` for keys and `front.pass_back()` (or sends `front.forwarded()`), and writes none of it again. A program from another PC is run only if the user named that PC (`binaries.trusted`).
  Testers' logs in an issue: mask the addresses of their networks first, and never post or commit keys or the text of chats.
- `models/` and `runs/` are **git-ignored**; never commit checkpoints, secrets,
  build outputs, bitstreams, or logs.

## Engines: submodules plus patches (`scripts/engines.py`)

- One llama.cpp, one Strata, one RustingStrata and TritFabric (and, not an engine, the FreeLLM proxy in `third_party/freellm-proxy`, held still). `third_party/<engine>` records the upstream commit, the only place a version is written; everything of ours is a
  patch in `patches/<engine>/`, applied in name order. Forks go in as patches on these, not as further engines.
- Just edit the files in `third_party/<engine>`. A build or a commit saves the edits to `patches/<engine>/zz-local.patch` by itself (git hook),
  and patches anew after `git pull`. Nobody runs a save command. Before committing, give the change its own numbered patch with a preamble
  that says where it came from and what switches it on.
- **Our code goes into new files; upstream files get only small hooks** (the owner's wish of 2 January 2027). A patch adds its
  functions, types, kernels and tests in files of its own (in Rust a child module with its own `impl` block, in C or C++ a file of its
  own that is included or added to the build). In a file that upstream has, it only adds the few lines that call them (a `mod`, an
  `#include`, a call), ideally one line per place, and does not move, reformat or rename upstream code. Where a change has to alter the
  middle of an upstream function, keep it as small as it can be and say why in the preamble. This holds for every new patch and for
  every patch that is ported to a newer upstream.
- A change that upstream behaviour does not need is off unless a switch names it.
- **RustingStrata is held at 1.9.3 with our patches.** On 31 December 2026 the user gave the word to update it from 1.9.1. **The ported patches were tested only with a simulated card, the speed
  of 1.9.3 on the user's cards is not measured, and every PC needs `rusting build` again.** Before that 1.9.1 was held (the user's wish of 27 December 2026: use 1.9.1 at the speed
  of 1.9.0). 1.9.0 was faster in tests, because 1.9.1, like 1.9.3, keeps
  room on the card for a copy of the recurrent state; patch 02 puts that copy into the RAM (`STRATA_SAVED_HOST=1`, set by `rusting run` below 24 GB of video memory). **That it is as
  fast as 1.9.0 is not measured yet.** 1.9.1 also counted a window in RAM as video memory; 1.9.3 does not, so patch 13
  only still takes the saved states of `--parallel` slots out of that count. 1.9.3 has context checkpoints of its own (`--ctx-checkpoints`, 8 unless set): patches 21, 31, 37 and 44
  build on them and do less, or nothing, with 0. `rusting run` sets the switches of
  12, 15, 16, 30 (its first switch), 31 and 49 (`STRATA_SSD_ASK`, `STRATA_KEEP_LONG`; its `STRATA_RAM_SET` and `STRATA_ADAPT_TOKENS` only by `rusting tune`) below 24 GB, 33 with `--parallel` from 8 GB on, 34 (value 1), 39 and 43 (`STRATA_LOOP_GUARD=log`: replies and agents in circles are only reported; `--loop-guard act|redraw|note|end` changes answers and stays the owner's choice; it holds the former 45, `STRATA_CYCLES`) on every card, 46 (`STRATA_DFLASH_WINDOW=2048`) only with `--dflash`, 47 only with `--endless` (chats longer than the window), 51 (`STRATA_WARM=1`) with Qwen4 and its `STRATA_REST` only with `--smooth` (= `--shelf 8 --endless` and chats that leave the RAM), 19 (`STRATA_QUEUE=1`) with `--parallel`, 52 (`STRATA_TRIM_LOOPS=1`, changes the prompt; the owner asked for it) with Qwen4: its rule has to stay the same as `templates/qwen4`, 37 only with `--shelf GB` (chats on the SSD; not run in the engine yet: first `cargo test the_shelf_gives_a_chat_back` and `tests/standin_cuda/run.py restart`; a full `rusting tune` tries it after a restart and only tells the result), 14 with the window in RAM (`--plain`: none), with one MTP draft and the window in 4 bits (8 GB or less and under 24 GB of RAM) or 8 bits; 01, 03-11, 19-24, 32 and 40 (Strata's draft rule, `--draft-min-p`) are off, for `rusting tune` to try. So is 42 (`--draft-skip`, and `STRATA_ROUTE_NEAR=F,J`, which changes answers and is only told; neither has run in the engine). `rusting ahead` (`scripts/servers/read_ahead.py`) stands in front of the engine and only guesses what it can know: keep it off unless started, on 127.0.0.1, and opening files only inside `--files`. 41 (`STRATA_CPU_STATS=1`, set with Qwen4) adds the CPU's own compute time to `GET /api/stats` (`cpu_secs`, `cpu_prefill_secs`), which `rusting load` prints as "CPU work". 44 (`STRATA_READ_AHEAD=1`, set with Qwen4) reads a chat again in idle time when its earlier thinking leaves it (`--drop-thinking`, or a program that does not send it back); not to be confused with `rusting ahead`, a server that lets the engine read tool results early. A new switch goes into one of the tuner's lists (`scripts/launchers/rusting_tune.py`): the settings of a list share a start, five at once, and are tried alone only if that start differs, so a switch that changes what others do belongs in a `go()` of its own. The tuner counts a gain, and a loss elsewhere, only beyond what two runs of one setting differ by on that PC (`Tries.spread`, issue #48); a change that cannot touch reading passes `WRITES`, so the short prompt's figure does not speak against it. What each does and how it was checked: `RUSTING_PATCHES.md`; keep it up to date. 25 (`--boards N`) hands expert layers to FPGA boards through `libbun-engine-experts.so` (`patches/tritfabric/05`); it changes answers, so `tune` only tells it. 27 (`--loops 2|3`) runs the middle layers several times with an adapter of `download loops`; slower, other answers, so nothing sets it. 28, 29, 35, 36, 38 (one chat, `STRATA_RPC_GUESS`) and 48 (pictures) are for one model on two PCs (`cluster --deepseek`, `cluster --rusting`: the engine's `--rpc` and `rpc-worker`); `rusting run --rpc` sets the switches of 35, and after a change to them the engine's `tests/rpc.rs` runs through `tests/standin_cuda/run.py test`. After a change to a patch run `tests/standin_cuda/run.py` (the CUDA path without a
  card). The engine job (every six hours) offers a newer release as a pull request (`follow = releases` in `.gitmodules`, the owner's wish of 29 December 2026). The hold ends only when the owner merges one. **Every other engine it puts on main by itself** where our patches fit and the tests pass, without CUDA (the owner's wish of 30 December 2026; `follow = off` would stop one): run `git fetch` before you push, and `git revert` such a commit if the card cannot build it.
  **Nothing idles** (the owner's wish of 29 December 2026; [what was found](https://github.com/BenediktChlopik/bun-engine/issues/83)): below 24 GB `rusting run` also sets the engine's own `--prefill-cpu`, so that the CPU computes a part of a
  prompt's experts instead of only copying (`--no-prefill-cpu`: off; answers can differ a little with it, also between two runs, so `rusting check` runs without), and one chat takes every free small card of
  the PC (`free_cards` in `scripts/launchers/rusting_options.py`; `--main N`: one). Neither is measured on a card; `rusting tune` compares both with the old way. One chat still uses only about a third of the PC while it
  writes: do not promise more.
  The tester's figures (GTX 1660, 31 GiB of RAM) are from 1.9.0: UD-IQ3_XXS, 256K, `--kv q8 --kv-host all --chunk 512`, a prompt of 22.5K tokens
  (28-32 tok/s, prompts 343-366; issues #23, #30, #31). Compare at the same settings, and do not update without a measurement on that card and the user's word.
- **One PC compiles, all PCs of the pool use it** (the user's wish of 29 December 2026): `rusting build`, `llama build` and the starts do it by themselves (`scripts/binaries.py`); no command of its own for it. A build has a note beside it with the hash of the recorded
  commit and our patches; another PC takes it only if its own repository gives the same hash, its CPU knows the instructions and the program starts there. A new way to compile RustingStrata
  or llama.cpp has to drop the note first and write it after success.
- RustingStrata has its own licence: every copy keeps `LICENSE-RustingStrata` and the line "Uses RustingStrata by Vasyl Trefilov."
- `third_party/bantam` is the user's own fork, used for its launcher `run.sh` and the model download (the models lie in it: never clean or re-clone it).
  What Bantam changes in the engine is in `patches/llama.cpp/*-bantam-*`.
- TritFabric's code keeps its own names (`tritfabric::`, `TRITFABRIC_*`), so that the patches hold only real changes. The built programs are called
  `bun-engine` and `bun-engine-server`.

## Environment (ternary path, the original project's machine; not the target PC)

- Host: i7-5820K (6C/12T Haswell-E AVX2/FMA/F16C/BMI2), 32 GB DDR4-2133 4-channel.
- Toolchain: LLVM 23.1.7 (`clang-cl`, `lld-link`, `llvm-profdata`), CMake/Ninja, Xbyak v7.46.
- FPGA: Microsoft FPGA 1768 (Arria 10 10AX115), Quartus Prime Pro 25.1, Questa;
  driver and JTAG scripts from `E:\Projects\MS-FPGA1768-Hardware-Lab`.
- Reference oracle: `E:\Projects\llama.cpp` (`flufy3d/llama.cpp`, `feat/qsa-sparse-decode` @ `104431274`).

## Build, test, and commits

- Zero compiler/linker warnings under `clang-cl /W4` (TritFabric's `scripts/verify_tritfabric.ps1 -Mode build`).
- Linux, without model, GPU or board: the Python checks listed in [the plan](tests/README.md#run-them).
- Report `bytes/token`, `tok/s` (3-rep median), peak RAM, FPGA DDR4 bytes, and die temp together.
- One logical change per commit; prefixes: `docs:`, `host:`, `fpga:`, `bench:`, `fix:`, `chore:`.
