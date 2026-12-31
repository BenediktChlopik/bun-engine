# Strata, the third engine

Qwen4 with `start qwen --engine strata`. The standard engine is [RustingStrata](rustingstrata.md).

## Install and tune

Since 29 December 2026 `start qwen` runs on [RustingStrata](rustingstrata.md); Strata is `start qwen --engine strata`.

[Strata](https://github.com/Niko1221/Strata) (MIT) is an engine written for models of this kind. `bin/bun-engine strata` fetches a pinned, unchanged version, lets Strata's own
setup install its ready-made engine and prepare the model, and starts it with settings for small cards. It [runs on a user's GTX 1660](results.md#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december) at 33-34 tok/s, also in chats of 160,000 tokens; other cards are untested. Report errors word for word.

| Item | Need | Check |
|---|---|---|
| GPU | RTX 20 or newer, 6 GB or more. A GTX 16 (1660) works alone ([notes](#a-gtx-1660-computes-the-model), run by a user) or as second card (never run) | `nvidia-smi` lists it |
| Driver | 580 or newer. With an older one the script picks Strata's experimental CUDA 12 engine | `nvidia-smi --query-gpu=driver_version --format=csv,noheader` |
| CUDA toolkit | not needed | - |
| Python | 3.10 or newer with venv; without it Strata's setup calls `sudo apt-get install` by itself, so check first | `python3 -c 'import venv, ensurepip, sys; print(sys.version_info >= (3, 10))'` prints `True` |
| RAM | 16 GB (target), also for the 256K window: experts that do not fit are read from the SSD (offloading), slower, with Strata not measured | `free -g` |
| Disk | SSD with about 50 GB free: 28 GB model, 20 GB prepared files | `df -h .` |

Ask the human before the first two commands: they download about 28 GB and 3 GB.

```bash
bin/bun-engine download UD-IQ3_XXS        # needs aria2 and the submodule
bin/bun-engine strata setup --dry-run     # check: "model   : .../UD-IQ3_XXS (yours, not changed)" and "--gpu N" with N = the fastest card
bin/bun-engine strata setup               # check: the last line starts with "ready"
bin/bun-engine start qwen --engine strata --dry-run       # check: "cards" names the right cards, "window" the wanted size
bin/bun-engine start qwen --engine strata                 # check: "ready   : http://127.0.0.1:8080/v1"; the first start takes a few minutes
```

The server runs in the background: `bin/bun-engine logs qwen` shows its output, `bin/bun-engine stop qwen` ends it. Then:

```bash
bin/bun-engine status                    # check: "qwen   ready"
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hi in five words."}],"max_tokens":32}'     # check: a sensible answer
bin/bun-engine bench --runs 3 --json strata.json     # report the numbers
```

If the answer is nonsense, stop it and start it with `--helpers none` (main card only), then with `--set STRATA_SM75_PERF=0`, and report which of them helps.

**Two people at once:** does `--parallel 2` bring more tok/s in total, or does it only shorten the wait? Send the same two requests to both kinds of
server and compare the lines "in total":

```bash
bin/bun-engine bench --users 2 --json strata-queued.json        # server started as above (or with start-tuned.sh)
bin/bun-engine stop qwen && bin/bun-engine start qwen --engine strata --parallel 2
bin/bun-engine bench --users 2 --json strata-parallel.json
```

**Find the fastest settings** (stop the server first; about an hour, nobody needs to be there). It keeps what makes answers faster, and an exact
switch also when it only reads prompts 10 % faster:

```bash
bin/bun-engine stop qwen                  # tune starts and stops the server itself
bin/bun-engine strata tune                # report the whole output and runs/strata/tune.json
bin/bun-engine strata check               # check: "same answers". Otherwise leave out switches as it says
bin/bun-engine start qwen --engine strata                 # from now on: uses runs/strata/start-tuned.sh
```

`failed` behind a try is normal for settings that do not fit these cards. For both `strata tune` and `rusting tune`:

- Every try loads the model again, because the engines read these settings only when they start. `[7/31, about 80 min left]` shows how far it is.
- **Stopped?** Every result is saved at once (`tune-state.json`). The same command goes on from there; `--fresh` starts over. After an update of
  the engine or with other options it starts over by itself.
- `--quick` tries only what mattered on a user's GTX 1660: drafts, the GTX 16 rows, two switches, the window on the card.
- The first start only fills the file cache and does not count. "As set up" then runs twice, and a gain counts only if it is larger than the
  difference between those two and shows up in a second start as well.
- It warns if swap is in use or the disk is nearly full: both make the numbers jump.
- Stop it with Ctrl-C, or from another shell with `pkill -f "strata[.]py tune"`. Without the brackets `pkill -f` also hits the shell that runs it.

#### An RTX 20: more prompt experts on the CPU

`strata tune --prompt` also tries `STRATA_PREFILL_CPU_SHARE_MAX=6144` with `STRATA_PREFILL_CPU_SHARE_NT=32`: in pieces below 6144 instead of 3072 tokens,
the CPU also takes experts that up to 32 instead of 8 tokens go to. Answers can change a little, so it only **offers** them and prints the `--set` flags to take them.
`strata check` cannot compare them (its repeatable mode computes no prompt expert on the CPU). **Not run on a card by us.**

#### Longer copies (`--lookup-max-t 16`)

Where Strata copies its drafts out of the text so far (a file written again, an agent's edits), Strata's own window holds up to 12 tokens when less than three quarters of the experts are on the card.
`strata tune` also tries 16 (not with `--quick`, `--split`, `--parallel` or DFlash2). Answers can change a little, so it only **offers** it; `strata check` cannot compare it.
Strata's `docs/DETAILS.md` reports 1 to 3 points more than 12 on file rewrites and 3 to 4 % less on some prose; each size also needs about 20 to 35 MiB of video memory.
Only one of the tuner's three test texts copies, so it sees only part of such a gain. **Not run on a card by us.**

#### A GTX 1660 computes the model

6 GB, no tensor cores. Same commands as above. A user [runs it this way](results.md#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december) with 31 GiB of RAM.

- Strata turns its faster prompt path for these cards on by itself: nothing to set.
- `tune` also tries `STRATA_SM75_PERF=0` and `STRATA_Q8_V70=1` (same answers), and offers `STRATA_SELECT_SIMT=1` (answers change a little: add it with `--set` yourself, or tune with `--lossy`).
- `strata tune --lossy` (off by default, also with `--prompt`) also takes what changes answers, where it is faster: `STRATA_SELECT_SIMT=1`, a GTX 16's attention without MMA, `STRATA_ROUTE_PRIOR=1.5` (Strata: it can
  repeat itself and do worse in long agent sessions), `STRATA_ROUTE_TAIL_SKIP=7` (users saw lower quality), `STRATA_GDN_CHUNKED=2`, `STRATA_PREFILL_EQUAL=1`, `STRATA_EMB_REUSE_ACCOUNT=1`, a GTX 16's BF16 ways,
  an RTX 20's prompt experts on the CPU (`--prompt`), `--lookup-max-t 16` and `--kv q4_0`. The result, the start file and every start name what is on. A later tune without `--lossy` takes none of it. Never run on a card.
- Memory is the tight part. `tune` tries the smaller draft layer (0.4 GB less on the card). A monitor on another card frees more.

**All numbers in one report** (with the tuned settings, if there are any): `bin/bun-engine measure qwen` writes `runs/measure/qwen.md`, send this back.
It also measures behind a long prompt, with the window in 4 bits, with all experts copied into RAM and 2 requests at once, and notes the most RAM and swap in use. For an RTX 2060 or
GTX 1660 alone: [each card alone](install.md#each-card-alone-at-256k-tune-and-measure).

**Two cards** can work together in three ways. `tune` tries them all:

| Option | Main card | Second card |
|---|---|---|
| default | the whole model and the most used experts | holds the next experts and computes them |
| `--helpers peer:N` | the same | also computes experts while a prompt is read |
| `--split 12 --pipeline` | layers 12 to 39 and the output | layers 0 to 11 with their experts; starts on the next step while the main card still checks this one |

**Large windows.** The default is 262144 tokens. What costs speed there, and what to change:

| Option | Effect |
|---|---|
| `--ctx 32768` | everything on the card: about as fast in a new chat, a little more room for experts |
| `--kv-resident N` | tokens of the window that stay on the card (32768; 8192 on a card of 8 GB or less, where `tune` also tries 16384 and 4096). `strata-*.log` in `runs/strata/src/terminal` says `OVERFLOW (too few resident cells)` if that is too little |
| `--kv q4_0` | half the space, answers change a little |
| `tune --fill 150000` | tunes behind a longer prompt than the default 70000 tokens; every such try takes several minutes |

#### Less RAM

Strata alone copies all experts into RAM and locks them there. A user [measured](results.md#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december) 22 GiB in use that way,
and 7.7 GiB with RustingStrata, which writes about as fast (28-32 against 32-34 tok/s): it leaves the experts in the model file, and Linux caches them
in RAM that is free. Strata can do the same, so since 27 December `strata run` starts it that way. **Not run on a card yet.**

| What takes RAM | Strata alone | here |
|---|---|---|
| Experts not on the card | about 14 GB, locked | 0 locked. Linux caches them and gives the RAM back when a program needs it |
| Window of 256K (`--kv int8`) | 3.4 GB from the start | grows with the chat up to 3.4 GB, shrinks again with a shorter one |
| Parked chats | 40 % of the free RAM, up to 8 GB | up to 2 GB (about 150,000 tokens), older ones go to the SSD (a quarter of its free space at most) |
| n-gram table (11.5 GB) | locked in RAM if there is room | always read from the SSD |

| Option of `strata run` | For |
|---|---|
| `--ram file` | the default, above |
| `--ram N` | the most used N GiB of experts fixed in RAM, the rest in the file. The engine always leaves 4 GiB free |
| `--ram all` | Strata's own way, for 32 GB of RAM or more. `tune` also tries it and says if it is faster, without taking it |
| `-- --conversation-cache-mib N` | another limit for parked chats. A chat longer than the limit is read again when you come back to it |

- **The price:** Strata's card computes part of the missing experts itself, but only from locked RAM. With `--ram file` the CPU computes all of them, and
  answers can differ in a few words. Compare both with `bin/bun-engine measure qwen`: it measures `--ram all` too and notes the RAM of each.
- **After a start** the first answers are slow until the experts are in Linux's cache.
- **`free -h`:** the cached experts count as `buff/cache`, not as `used`; look at `available`.
- **Muse, `bantam`, `cluster`, `ternary` (llama.cpp):** earlier chats take 1 GB at most instead of llama.cpp's 8 GB, and 8 snapshots of the running chat are kept
  instead of 32. More: `-- --cache-ram 4096 --ctx-checkpoints 32`. [Measured](results.md#3-this-fork-cpu-only) on a CPU.

<a id="strata-chat-cache"></a>
#### Chats that a program changes, and long prompts on a GTX 16

Since 29 December `strata run` sets four things that a user's server log asked for ([a day of an agent](results.md#gtx-1660-server-day)). They are Strata's own options and take no more RAM. **None has run on a card yet.**

| What `strata run` sets | Why | Strata's own way |
|---|---|---|
| `--prompt-cache-spread` | a chat that its program changed some turns back goes on near the change. In the log it went back to its first 16,896 tokens and read up to 95,000 again | `--chat-cache plain` |
| `--prompt-cache-tail`, on one card | another question behind the same long text reads about one piece again, not up to 16,384 tokens | `--chat-cache plain` |
| `--conversation-cache-min-tokens 2048` | titles and summaries that a program asks for by itself take no place among the parked chats | `--chat-cache plain` |
| `STRATA_PREFILL_LAYER_MAJOR=0`, on a GTX 16 only | long prompts are read piece by piece, as short ones are: 303 against 146 tok/s in that log. Rounds differently from Strata's way for long prompts | `--set STRATA_PREFILL_LAYER_MAJOR=1` |

`bin/bun-engine logs --day` shows whether it helps: the share of the time that is reading, and whether a chat still goes "back to" one point.

**More speed from the PC itself:**

- **Monitor on another output:** `strata run` tells how much memory of the main card other programs use. A monitor on the second card or on the CPU's graphics frees it.
- **2 MB memory pages:** `strata run --ram all` prints the command with the right number. Ask the human (sudo). It needs 32 GB of RAM or more and works best right after booting.
- **Do not use** Strata's `STRATA_ROUTE_PRIOR`, `STRATA_ROUTE_TAIL_SKIP` or `STRATA_KVA` without the human's consent: they are faster because they change the answers.

**One board as well:** `CARDS=1 bin/bun-engine dual --strata` ([details](fpga.md#two-servers-gpus-and-boards-side-by-side-dual)).

**Optional: guesses from your project** (for coding; [what it does and gains](lookup.md)). Needs the CUDA toolkit (`nvcc`), CMake and a C++ compiler.
Never run on a real GPU: report errors word for word.

```bash
bin/bun-engine strata lookup build                           # check: the last lines start with "built" and "now"
bin/bun-engine start qwen --engine strata --lookup /path/to/your/project     # check: the engine log says "strata store: workspace ... files"
```

**Optional: the engine compiled here** instead of the ready-made one, from the same pinned source, unchanged. Only needed to change the engine
later ([#77](https://github.com/BenediktChlopik/bun-engine/issues/77)). Needs the CUDA toolkit (`nvcc`), CMake and a C++ compiler; the installed engine stays. It compiles with CUDA 12.8 for the
RTX 3060's generation (40 minutes on 2 CPU cores, less with more). For a GTX 1660 a user built it with CUDA 12.4 and
runs it: 33.4 tok/s, against 32.1 with the ready-made engine; never run on an RTX 3060.

```bash
bin/bun-engine strata build                                  # check: the last lines start with "built" and "now"
bin/bun-engine start qwen --engine strata --own                              # the same settings, our engine (stop a running one first)
bin/bun-engine measure qwen                                  # then also has the line "strata, our build" to compare
```

**Optional: a LoRA adapter** (a small trained add-on, for example for coding; [every step](lora.md)). No adapter comes with this repository, and
nothing of it has run on a GPU. With an `adapter.gguf` for Qwen4:

```bash
bin/bun-engine lora merge adapter.gguf --name coder         # a copy of the model files with the adapter added; needs build
Q4_MODELS=$PWD/models/lora/coder bin/bun-engine strata setup --label coder
bin/bun-engine start qwen --engine strata --label coder                     # without --label: the model as it was
```

**The coding adapter to try** (issue #2), ready-made ([model page](https://huggingface.co/banyohavlusu23/Qwen4-35B-A3B-DeepSeek-V4.1-Flash-Coding-Distilled-GGUF), 77 MB, Apache-2.0
by its card). Its card says: trained on 400 DeepSeek-V4.1-Flash examples, no benchmarks. **Untested here.** Every step, from the download (ask the
human first) to comparing the answers with and without it: [docs/lora.md](lora.md#the-ready-made-coding-adapter-issue-2).

**Remove it:** delete `runs/strata`. Everything is in there: source, engine, settings, prepared model.

## In short

[Strata](https://github.com/Niko1221/Strata) (MIT) is an engine written for this kind of model. This repository fetches a fixed version of it, unchanged, and
starts it with settings for small cards: the faster card computes the model, the slower one holds experts or takes over some layers.

```bash
git clone --recurse-submodules https://github.com/BenediktChlopik/bun-engine && cd bun-engine
bin/bun-engine download UD-IQ3_XXS       # ~28 GB
bin/bun-engine strata setup              # engine and prepared model, ~20 GB more; no CUDA toolkit needed
bin/bun-engine start qwen --engine strata    # 256K window, http://127.0.0.1:8080/v1

bin/bun-engine stop qwen                 # tune needs the card free
bin/bun-engine strata tune               # about an hour: tries cards, drafts and speed switches, keeps what is faster
bin/bun-engine strata check              # do the chosen switches leave the answers unchanged?
bin/bun-engine start qwen --engine strata    # starts with the tuned settings
CARDS=1 bin/bun-engine dual --strata     # or, with qwen stopped: the same with one board as a second server on port 8081
```

Needs driver 580 or newer, 16 GB of RAM (what does not fit is read from the SSD: slower, not measured) and an SSD. Everything is in `runs/strata`; deleting that folder removes it.
Every step with its check: [this guide](#install-and-tune).

## Strata forks: faster kernels and a second Muse engine (RTX 3060)
Taken from forks of [Strata](https://github.com/Niko1221/Strata). Both parts are built here, **neither has run on a card of this project**, and what
they gain on an RTX 3060 is unknown: measure. The RTX 2060 and the GTX 1660 get nothing from them. All of it is optional.

**Qwen4:** three kernels ([Strata patches 01-03](../patches/strata/README.md)) in our own build of Strata, after `strata setup`. In `nix-shell` on NixOS.
```bash
bin/bun-engine strata build             # check: the line starting with "built   :" (compiles for a long time)
bin/bun-engine strata tune --own        # check: lines starting with "fork:", then "best    :"
bin/bun-engine strata check             # check: "same answers"
```
`strata tune` without `--own` measures the installed engine; keep the start file of the faster of the two (`tune` overwrites it). `bin/bun-engine start qwen`
uses that file.

**Muse:** the engine of [alesha-pro/strata](https://github.com/alesha-pro/strata) for RTX 30 cards, on one card. It needs CUDA 13, which NixOS 25.05 does
not have: [`shell-glimmer.nix`](../shell-glimmer.nix) takes it from nixos-26.05 and changes nothing on the system. Ask the human before the download (12.6 GB).
```bash
nix-shell shell-glimmer.nix                         # once, to build (NixOS; elsewhere: CUDA 13, cmake, OpenSSL, Python with jinja2 and tokenizers)
bin/bun-engine glimmer15 build                      # check: the line starting with "built   :"
bin/bun-engine download muse-glimmer15              # check: "checksum ok" twice
exit
bin/bun-engine start muse --glimmer15 --dry-run     # check: "on card" names the number of the RTX 3060
bin/bun-engine start muse --glimmer15               # check: "ready   : http://127.0.0.1:8080/v1"
```
- **Window:** 256K (`--ctx N` for less). Read off its code, it then takes up to about 8 GB of RAM. Its author's run on an **RTX 3090** read 260,656
  tokens in 11,760 MiB of video memory; whether that fits a 3060 that also drives a screen is not tested (`--ctx` smaller helps).
- One request at a time, no draft model, no images, no FPGA boards, and no key: leave the address at 127.0.0.1.

## Muse on Strata, to compare (3-bit or Q4_K)

Nothing to build: Strata's setup downloads a ready-made engine (about 600 MB with CUDA 13, 900 MB with CUDA 12) and Python packages. **Nothing has run on a card**, and the ternary
files do not work here. Ask the human before the downloads. `N` is the 3060's number (`nvidia-smi -L`).

```bash
bin/bun-engine download muse-fast                          # check: "checksum ok" twice
bin/bun-engine strata setup --muse --main N                # check: the last line starts with "ready"
bin/bun-engine start muse --strata --main N                # check: "ready   : http://127.0.0.1:8080/v1"
```

Memory, options and limits: [docs/muse.md](muse.md#muse-on-strata). Compare the two with `bin/bun-engine measure muse`
(row "3-bit in Strata").
