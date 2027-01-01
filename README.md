# bun-engine

![bun-engine: programs, web page, voice and terminal; optional front door, pool, context diet and embeddings; the engines RustingStrata (standard), llama.cpp, Strata and fpga; Qwen4 and Muse; graphics card, RAM, SSD, optional second PC and FPGA boards](docs/media/repo-banner.png)

**Big open models on small graphics cards.** bun-engine runs Qwen4-35B-A3B and Muse Glimmer 30B on an NVIDIA card from 6 GB on, with a window of 256K tokens, behind an OpenAI-compatible API. One command line starts four engines, a web page, a pool for several models, cards and PCs, and a voice page. Linux x86-64 only.

> **State: 1 January 2027. Early, and unevenly tested.** This project has no graphics card of its own: every speed here was measured by a tester or by others, with older versions of the engine. The standard engine as it is now (RustingStrata 1.9.3 with our patches) has not run on a real card. Read [State and limits](#state-and-limits) first.

[What it is](#what-it-is-and-for-whom) · [State and limits](#state-and-limits) · [Hardware](#hardware) · [Quick start](#quick-start) · [Overview](#overview) · [Security and privacy](#security-and-privacy) · [Documentation](#documentation) · [Licence](#licence-and-credits)

## What it is, and for whom

- **For** people who want a 30 to 35B model on their own PC with a 6 to 12 GB NVIDIA card and 16 GB of RAM: for coding agents, chat programs and anything else that speaks the OpenAI API (`/v1/chat/completions`) or the Messages API (`/v1/messages`).
- **What it is:** a launcher and a set of patches, not a new engine. The engines (RustingStrata, llama.cpp, Strata, TritFabric) are git submodules at a recorded commit, and everything of ours in them is a patch in [`patches/`](patches). `bin/bun-engine` plans a start for your card and RAM, builds, starts, tunes and measures.
- **How a 35B model fits:** it has 10,240 small "expert" networks and uses 8 per layer for each token. The card computes every layer and holds the busy experts; the others stay in RAM, and what does not fit there is read from the SSD.
- **Where it comes from:** a fork of TritFabric, an engine for a ternary model on FPGA boards. That path is still built and tested, but it is secondary; the [priority](docs/decisions/0008-three-bit-first.md) is 3-bit models on graphics cards.
- **Not for you** if you need something proven on your hardware, or another system: bun-engine is built and tried on Linux x86-64 with NVIDIA cards only.

<a id="at-a-glance"></a>
## State and limits

**Measured, all by one tester, none repeated by us.** Qwen4-35B-A3B UD-IQ3_XXS, 256K window, tokens per second:

| Date | Hardware | Engine | Writes | Reads a new prompt |
|---|---|---|---:|---:|
| 28 December 2026 | RTX 2060 6 GB (laptop), 15.4 GB RAM, Debian | RustingStrata 1.9.1, patches 01-24, tuned | 36.0; 30.8 behind a long prompt | 275; a prompt of 22,500 tokens at 416 |
| 27 and 28 December 2026 | GTX 1660 6 GB (server), 31 GiB RAM, Ryzen 5 2600, SATA SSD | Strata, our build, tuned | 33-34 in a chat that goes on; 28.3 after a new prompt | 154 (16,000 tokens) |
| the same | the same | RustingStrata 1.9.0, without our patches | 28-32 | 343-366 (22,500 tokens), perhaps partly from the cache |

- **Not measured:** a GTX 1660 with 16 GB of RAM (the PC this project is planned for), RustingStrata 1.9.3 on any card, and what several chats write together (the [129 tok/s for 8 chats](docs/results.md#chats-added-up) are single speeds added up, an upper limit).
- **The goal is 30 writing and 300 reading.** Reached on the RTX 2060 behind a long prompt. On the GTX 1660 writing is reached, reading is not proven.
- **Reading is what you wait for.** When a chat goes on, only what is new is read. Even so, in a coding agent's day on that GTX 1660 (28 December 2026, Strata, 31 GiB of RAM) 88 % of the prompt tokens were known already and [79 % of the time went into reading](docs/results.md#gtx-1660-server-day).
- **Several agents at once need RAM for chats put aside.** On the RTX 2060 as a server (30 December 2026, RustingStrata, `--cache-ram 768`) [11 long reads began from nothing](docs/results.md#rtx-2060-server-day): 39 minutes. The cause is likely, not proven.
- **16 GB of RAM are tight:** about 12 GiB of the model have to stay in RAM beside the card. On the laptop above, 4 to 5 GiB of swap were in use.
- Every figure, with sources: [results](docs/results.md). Other cards, estimates and what holds a PC down: [speed](docs/speed.md).

**How far each part was tried:**

| Part | Tried so far |
|---|---|
| RustingStrata with patches 01-24, `rusting tune`, `rusting check` | on a tester's RTX 2060 |
| Strata: `strata run`, `strata build`, `strata tune --own` | on a tester's GTX 1660, also with chats of 206,523 tokens |
| Later RustingStrata patches: preserved thinking, pictures, loop guard, endless chats, FPGA boards | compiled and tested without a card, most on a simulated one. **No run on a real card is recorded** |
| Pool, cluster, web page, a gaming PC that helps, `serve`, context diet, embeddings, speech, voice, night shift, updates | stand-in servers and tiny models. One `pool tune` ran on two real cards (29 December 2026) and [found nothing that beat the start](docs/results.md#rtx-2060-server-day) by more than two equal runs differ. One Qwen4 divided over three PCs ran at a tester's and [wrote much slower than one card alone](docs/pools.md#three-copies) |
| Muse Glimmer 30B | on llama.cpp by a tester, once and with old settings: [1.3 tok/s at 256K](docs/results.md#12-muse-glimmer-30b-on-an-rtx-3060-25-december) (RTX 3060 12 GB, 24 GB RAM, 25 December 2026). On RustingStrata: **never** |
| FPGA boards with this Linux version | simulated boards only |

The [changelog](CHANGELOG.md) says for each change how it was tried; "not run" there means: not on a real card.

## Hardware

| | Needed |
|---|---|
| System | Linux x86-64, a CPU with AVX2. On NixOS first [these steps](docs/install.md#nixos), then everything inside `nix-shell shell-rusting.nix` |
| Graphics card | NVIDIA with 6 GB or more (GTX 16, RTX 20, RTX 30), driver 580 or newer |
| RAM | 16 GB, tight (above). Our own FPGA engine needs 32 GB |
| Disk | an SSD: Qwen4 28 GB, Muse 11.7 GB, both with the builds about 50 GB |
| To build | RustingStrata: Rust 1.95 and the CUDA toolkit. llama.cpp: CUDA toolkit 12, clang 17 or newer, cmake, ninja. Strata comes ready-made (`strata setup`) |
| Optional | a second card, further PCs, FPGA 1768 boards |

[All requirements, with checks](docs/install.md#requirements) · [what each engine needs](docs/install.md#what-each-engine-needs)

<a id="-start"></a>
## Quick start

```bash
git clone --recurse-submodules URL-OF-THIS-REPOSITORY bun-engine && cd bun-engine
export PATH="$PWD/bin:$PATH"          # once per shell
bun-engine hardware                   # what on this PC slows it down
bun-engine download UD-IQ3_XXS        # about 28 GB, from Hugging Face
bun-engine rusting build              # compiles the engine, several minutes
bun-engine start qwen                 # check: "ready   : http://127.0.0.1:8080/v1"
```

Point your program at that address. `start qwen --dry-run` shows what would be [set by itself](docs/rustingstrata.md#set-by-itself); your own options win, and `--plain` leaves our switches out. Then:

```bash
bun-engine stop && bun-engine rusting tune --quick    # about 18 starts: the fastest settings for this card, "start qwen" uses them
bun-engine rusting check                              # are the answers still the same?
bun-engine start qwen && bun-engine bench             # tok/s
bun-engine status                                     # what runs, and where. Also: logs qwen -f, stop
bun-engine web                                        # the same as a web page
```

Muse as well, one of the two loaded at a time ([step by step](docs/install.md#pool-qwen-muse)):

```bash
bun-engine download muse              # 11.7 GB
bun-engine cluster mode bundled       # both in one pool
bun-engine start pool                 # http://127.0.0.1:8000/v1, "model": "qwen"
bun-engine cluster switch muse        # back: cluster switch qwen
```

- **It does not start?** `logs qwen`, then [troubleshooting](docs/install.md#troubleshooting). A first try: `start qwen --plain`.
- **After an update:** `git pull && git submodule update --init`, then `rusting build`.
- **On llama.cpp instead:** `llama build` once, then `start qwen --llama` or `start muse --llama`. One RTX 3060 alone: [`muse --fast`](docs/muse.md#--fast-drafting-with-a-small-model), untested with our build.
- **Please send back what you measure,** above all from a GTX 1660 with 16 GB of RAM: [`bun-engine fieldtest`](docs/fieldtest.md#fieldtest) writes `runs/fieldtest/REPORT.md` ([how to add a result](docs/results.md#adding-a-result)).
- [Installation step by step](docs/install.md), also written for AI agents · [the commands for each wish](docs/commands.md#pick-your-setup)

## Overview

### Engines

| Engine | Start it with | Runs | Build |
|---|---|---|---|
| [RustingStrata](docs/rustingstrata.md), **the standard**, held at 1.9.3 | `start qwen`, `start muse` | Qwen4, Muse, [DeepSeek V4.1 Flash](docs/rustingstrata.md#deepseek-v41-flash-with-rustingstrata) | `rusting build` |
| [llama.cpp](docs/llama-cpp.md) | `start qwen --llama`, `start muse --llama` | Qwen4, Muse, any GGUF file | `llama build` |
| [Strata](docs/strata.md) | `start qwen --engine strata` | Qwen4, Muse | `strata setup` |
| [`fpga`](docs/fpga.md#fpga-the-fourth-engine), our own in C++ | `start fpga` | the ternary AitherZeal, on FPGA boards or the CPU | `fpga build` |

Every engine has the same words: `ENGINE build | run | tune | check`. Its version is the commit that `third_party/` records (`git ls-files -s third_party`); our changes are the patches of [`patches/`](patches), those for RustingStrata described in [RUSTING_PATCHES.md](RUSTING_PATCHES.md). A change that upstream behaviour does not need is off unless a switch names it. [Which engine `start` takes](docs/commands.md#which-engine-start-takes)

### Web page

`bun-engine web` prints a link to a page on this PC (port 8090): what runs on which card with its tok/s, models and downloads, every setting of Qwen4 in plain words, background tasks, tools, the cluster, agents with keys, embeddings and voice. It only runs the commands of `bin/bun-engine`. `web install` keeps it there as a systemd service of your user, `--lan` opens it to the home network for a phone. Checked in Chrome with stand-ins for engine and cards (30 December 2026), not with a real card, download or phone. [Guide and a screenshot with example data](docs/commands.md#the-dashboard-web-page)

### Command line

Seven commands cover everyday use: `status`, `get`, `start`, `stop`, `logs`, `bench` and `cluster`. `bun-engine help` lists them, `help --all` the older ones that still work, `help COMMAND` one of them. What takes long (downloads, builds, tuning) runs as a job in the background. [Guide](docs/commands.md) · [every flag](#all-flags)

### Cluster: several models, cards and PCs

`cluster` (`pool` is the same word) puts several models behind one address on port 8000: load, unload and switch them, start them on request (`cluster auto on`), give agents names with settings and keys of their own (`cluster agent`). A free second card joins by itself. Over several PCs: one server each behind one name, one Qwen4 with its layers divided over the PCs through SSH (`cluster pcs me@laptop me@gaming`), or a gaming PC that lends its card while nobody plays (`start share` there, `cluster remote` here); `cluster tune` looks for the fastest settings for all of them. One model divided over three PCs has run at a tester's and wrote much slower than any one card alone ([5 to 7 against 15 to 52 tok/s](docs/pools.md#three-copies)); a whole copy on each PC is the other way. [Pool](docs/pools.md) · [several PCs](docs/two-pcs.md)

### Voice

`voice setup`, `download voice` (555 MB), `start voice`: a page with one button; speak, and the running model answers aloud. Hearing and speaking run on the CPU, so the card stays with the chat model. German by default, other languages through `start speak`. Measured only on a cloud CPU with a synthetic voice and a stand-in model; not tried with a real microphone or beside a model that writes. [Voice](docs/extras.md#talk-with-the-model-voice)

### Night shift: tuning and tests while nobody asks

**On until you turn it off** (`nightshift off`), and only while the web page's server runs and Qwen4 stands behind the front door (`start door`): after 30 quiet minutes it stops the server, tunes in slices of 20 minutes, later runs the tests that need a card, and brings the server back when a request comes. Its tuning keeps settings with which **answers can differ** where they are faster (`nightshift lossy off`). Reports stay in `runs/`; nothing is sent. Checked with stand-ins only. [Quiet hours](docs/quiet-hours.md)

### Telemetry: off, and yours to switch on

Nothing is collected or sent by default. `telemetry metrics on` and `telemetry logs on` allow a package of numbers and fixed words (hardware, OS, commit, tuned options, tokens and speeds per request, counts of errors); log lines are written anew from their numbers, not copied. `telemetry show` prints it. It leaves the PC only after `telemetry send on`, as a `git push` to a branch `telemetry/<random>` of `origin`, with the access your checkout has; without write access nothing goes. Whoever can read that repository can read those branches: with a public `origin`, everybody. Tried with a repository on the same PC only. [What goes](docs/install.md#measurements-for-the-project)

### More

[Long chats](docs/long-chats.md) (thinking that is kept, chats on the SSD or longer than the window, replies that go in circles) · [front door and tasks for later](docs/quiet-hours.md) · [embedding databases for your tools and the model](docs/vectors.md), with a JEPA connector that is a ridge heuristic, not a trained JEPA · [embeddings, mathematics, speech](docs/extras.md) · [pictures](docs/rustingstrata.md#rusting-vision) · [coding LoRA](docs/lora.md) · [drafts from your own files](docs/lookup.md) · [several small models instead of one](docs/swarm.md) · [a second web interface](docs/harness.md) · [FPGA boards](docs/fpga.md). Most of these were tried with stand-ins only; each page says so.

## Security and privacy

**On this PC only, unless you open it.** Every server listens on 127.0.0.1: chat 8080, pool 8000, embeddings 8081, speech 8082, voice 8083, context diet 8088, web page 8090, front door 8092, thoughts 8093.

- **The web page needs a key,** the part of its link after `#`. Whoever has the link can start and stop servers, set their options and download models (from huggingface.co only, into the model folders). Do not pass it on.
- **Servers without a key** turn away what does not come from a program of this PC (`Host` and `Origin` are checked). The gates with keys are `serve`, the pool and `share`.
- **What you open yourself is weaker:** with `web install --lan` the key crosses the home network unencrypted. `start voice --lan` is https with a certificate made on this PC, which a browser cannot check. An engine opened with `Q4_HOST=0.0.0.0` has no key and no encryption. The pool talks to other PCs through plain `http` unless you give it an SSH tunnel or `https`.

**What leaves the PC, and what comes in:**

- **Chats:** our own servers pass them to the engine on this PC, or to the PCs you named (pool, cluster, `tunnel`). The context diet's `--memory` (off) keeps the text of chats on this PC, not encrypted.
- **Downloads:** models from Hugging Face, with a checksum; the engines' sources as git submodules; `voice setup` and `speak setup` install Python environments of their own.
- **Updates by themselves are on** (`autoupdate off` stops them). Code from the main branch then runs on your PC with your rights without anybody looking at it first; the checks are all that stands between. It needs `gh` with your login here or on a PC you named, and takes at most one release a day that passed the checks. [How](docs/install.md#updates)
- **Telemetry** is off (above). The night shift sends nothing.
- **Programs from other PCs** (a compiled engine through SSH) are taken only from a PC you named.

**Reviewed:** our own code, by reading it, on 29 December 2026: servers, the commands they start, downloads, keys, the CI job. **Not reviewed:** the inside of the engines, the FPGA code and known faults of the packages used. Nothing was attacked for real. [Findings and what was done](docs/security.md)

<a id="all-flags"></a>
## All flags

<details>
<summary><b>All <code>--</code> flags</b> of <code>bun-engine</code></summary>

Read from the code on 30 December 2026. What a command does: `bun-engine help COMMAND`; more on the flags: `rusting run -h`, `strata run -h`, `bench -h`. Behind `--`, words go to the engine itself.

```text
SERVERS
start NAME   --port N --no-wait --llama --dry-run --engine E --users N --gpu N|all --lora FILE --keys FILE
             --foreground --lend ADDRESS
autostart    --llama
status, hardware, jepa, hf LINK   --json
logs         --follow --lines N --day                  logs all: --follow --lines N --json --from PLACES
web          --port N                                  web install: --port N --lan --dry-run
help         --json --all

MODELS
get          --file BUILD --new --yes --dry-run        download: --verify-only

RUSTINGSTRATA
rusting build      --again --any-cpu --boards
rusting run        --model NAME --main N --cards 0,1|all --split X --ctx N --port N --deepseek
                   --muse --other FILE --plain --boards N --loops 2|3 --vision off|FILE --jlens FILE
                   --mtp N --parallel N --dry-run --fast --bridge --lookup DIR --lookup-text FILE
                   --lookup-session --rpc HOST:PORT --specfit --draft-min-p P --draft-skip A-B
                   --dflash [FILE] --kv q4|q8|f16 --kv-host all|N|none --chunk N|dynamic --spec X
                   --threads N --vram-margin MB --ple-rows X --pin --fast-cpu --prefill-cpu --arena
                   --no-prefill-cpu --keep-thinking --smooth --endless --drop-thinking
                   --loop-guard X --trim-loops X --count-term X --tool-check --shelf GB
                   --tail-skip N --short N --set NAME=VALUE --build any
rusting tune       those of run (not --rpc --muse --deepseek), and --quick --prompt --jepa --math --report
                   --each --fresh --minutes N --tokens N --fill N --far N --goal N --no-jepa --no-math --no-report
rusting check      those of run (not --rpc --muse --deepseek)
rusting load       --port N --fill N --tokens N
rusting calibrate  --model NAME --ctx N --main N --cards X --plain --fast --minutes N --dry-run
rusting ahead      --port N --engine URL --files FOLDER --quiet

LLAMA.CPP, BOARDS, SEVERAL CARDS
llama build        --again --rtx20
cluster, llama run --ctx N --port N --main DEV --rpc HOST:PORT --mtp --dflash --kv f16|q8_0|q4_0 --ub N
                   --vram DEV=MIB --board-layers N --experts X --cpu-share F --cache-cpu-share F --miss-share F
                   --users N --dry-run
llama tune         those of cluster, and --tokens N
cluster --rusting PC    --helper PC --model NAME --ctx N --users N --port N --main N --layers N --split X --kv X --chunk N
                        --endless --repo DIR --dir DIR --copy X --download --yes --dry-run
cluster --deepseek PC   --dir DIR --dry-run
run          --quant Q --ctx N --port N --mtp --dflash --dry-run
dual         --strata --port N --board-port N --board-cores N --dry-run
serve        --users N --ctx N --port N --muse
muse         --ctx N --users N --port N --dflash --fast --strata --glimmer15 --mmproj FILE --draft-alpha A
             --lookup DIR --lookup-text FILE --lookup-session --kv X --kv-host --ub N --main DEV --vram DEV=MIB
             --board-layers N --cpu-rows F --cpu-bw GB/S --plan-compare --dry-run
             --ngram --no-ngram
muse --glimmer15   --ctx N --port N --vram-budget 12G --max-tokens N --dry-run

STRATA
strata setup       --muse --ctx N --main N --kv X --label X --dflash2 --dry-run
strata run         --muse --ctx N --port N --main N --helpers X --experts X --split X --pipeline --parallel N
                   --draft X --dflash2 --small-draft --draft-q4 --vocab X --kv X --kv-resident N --prefill X
                   --chat-cache spread|plain --lookup DIR --lookup-text FILE --lookup-session --own --label X
                   --ram X --set NAME=VALUE --dry-run
strata tune        those of run, and --quick --fresh --prompt --tokens N --fill N --goal N
strata check       those of run
strata lookup      --lookup DIR --lookup-text FILE --tokenizer FILE --drafts X

OUR OWN ENGINE
fpga run               --port N --dry-run
fpga plan|pack|tune    --cpu GB/S --alone --board-cores N --dry-run

POOL (all that change the pool also take --no-wait)
pool mode    --engine rusting --llama
pool group   --gpus 0,1 --vram MiB
pool add     --like NAME --url URL --key KEY --among A,B --engine E --llama --pool P --gpus 0,1 --vram MiB
             --cores N --boards N --model FILE --quant Q --label NAME --off --card 0,1 --board N
pool load    --when-free
pool auto    --idle SECONDS --wait SECONDS
pool agent   --model NAME --kind KIND --user PERSON --about TEXT --system TEXT --system-file FILE --system-place WHERE
             --thinking HOW --thinking-budget N --max-tokens N --temperature X --top-p X --top-k N --min-p X
             --repeat-penalty X --presence-penalty X --frequency-penalty X --seed N --more JSON --fixed --no-tools
             --jlens LAYERS
             --usual --off --without A,B --anew --remove
pool agents  --for A,B --kinds A,B --model NAME
pool keep    --not
pool remote  --key KEY
pool up      --llama
pool tune    --people N --fill N --minutes N --repo DIR --docker USER@PC=CONTAINER:/REPO --copies --no-alone --cluster --not-here --fresh
             --dry-run
pool talk    --task --continue --join --turns N --words N --with A,B --role-a TEXT --role-b TEXT --text
             --mix PERCENT --check --no-jepa

BESIDE THE MODEL
job start    --file BUILD --new --restart
share run    --engine X --gpu X --port N --after X --grace X --load X --dry-run
diet         --on X --url URL --budget X --share X --port N --db X --no-embed --no-ahead --recall --embed-port N --dry-run
door         --port N --engine URL --wait X --preserve X
preserve     --door URL
later        --file X --tokens N --quiet X --stay --door URL
night        --tests --quiet X --minutes N --server X --door URL --dry-run
embed        --gpu N --port N
speak        --port N --language X --voice NAME --threads N --repeat N
voice        --port N --engine URL --model X --stt X --tts X --turn X --bridge --steady-talk --language X --hear X
             --lan --lan-port N --rest MIN --threads N --repeat N --reference FILE --speaker NAME
             --pause SECONDS --sensitivity X
voice save   the same settings, kept (also the web page "Voice")
harness run  --port N --brain URL --model NAME --voice URL --queue --dry-run
math         --json --no-jepa --from X --to X --var X --times N --side + --at X --terms N --digits N
             --x COL --y COL --url URL --key KEY --out FILE

MEASURING AND MORE
bench [URL]  --report --tune --fill N --runs N --users N --with URL2 --german --json FILE
measure      --lookup DIR --only TEXT --fill N --ctx N --list
fieldtest    --short --list --fresh
featuretest  --short --list --fresh --only A,B --soak MINUTES --pc USER@PC
tandem       --ctx N --tokens N --port N
lora         --base X --out X --val X --llama X --url X --with URL2 --scale X --tokens N --json X --one
             --against FILE --model X --name X --lib X
lora train   --rank N --alpha N --epochs N --lr X --batch N --accumulate N --max-length N --targets X
             --seed N --dry-run
trunk4       --in X --out X --bin X --dry-run
```

</details>

<a id="where-things-are"></a><a id="diagrams"></a>
## Documentation

| | |
|---|---|
| **Set up** | [Installation, step by step](docs/install.md) · [commands and the web page](docs/commands.md) · [the commands for each wish](docs/commands.md#pick-your-setup) · [pool: several models](docs/pools.md) · [several PCs](docs/two-pcs.md) |
| **Engines** | [RustingStrata](docs/rustingstrata.md) and [its patches](RUSTING_PATCHES.md) · [llama.cpp](docs/llama-cpp.md) · [Strata](docs/strata.md) · [FPGA boards and our own engine](docs/fpga.md) |
| **Use** | [Long chats](docs/long-chats.md) · [quiet hours](docs/quiet-hours.md) · [Muse](docs/muse.md) · [embeddings, mathematics, speech, voice](docs/extras.md) · [embedding databases](docs/vectors.md) · [coding LoRA](docs/lora.md) · [drafts from your files](docs/lookup.md) · [a second web interface](docs/harness.md) · [questions and answers](docs/faq.md) |
| **Speed** | [Figures, estimates, bottlenecks](docs/speed.md) · [every measured result](docs/results.md) · [how to measure](docs/benchmarking.md) · [measuring on your own PC](docs/fieldtest.md) |
| **How it works** | [The project in diagrams](docs/overview.md): who talks to whom, one request, where the code is, builds, several PCs, releases · [research for small cards](docs/rusting-research.md) |
| **The project** | [What changed](CHANGELOG.md) · [security](docs/security.md) · [rules for contributors and agents](AGENTS.md) · [all documents](docs/README.md) · [tests](tests/README.md). Open work is kept in the issues of this repository |

## Licence and credits

- **bun-engine:** [MIT](LICENSE).
- **The engines keep their own licences** ([list](third_party/README.md)): llama.cpp, Strata, TritFabric and Bantam are MIT; TritFabric brings Xbyak (BSD-3-Clause) and stb_image (MIT or public domain). **RustingStrata has its own licence,** the [RustingStrata License 1.0](patches/rustingstrata/LICENSE-RustingStrata): among other things it may not be sold as such, and every copy keeps the licence and names its author.
- **Code taken from others** keeps its licence next to the patches (`patches/llama.cpp/LICENSE-*`, `patches/strata/LICENSE-*`).
- **Not part of this repository:** the model files, which are downloaded from Hugging Face under their own terms, and the parts of voice (Parakeet, CC-BY-4.0; Piper, GPL-3, installed; its voice Thorsten, CC0). The web page follows the look of CPM-o Desktop (Apache 2.0) with code of our own.

Thanks to [TritFabric](https://github.com/flufy3d/TritFabric) (engine, FPGA design), [Bantam](https://github.com/mohamed-rabee3/bantam) (35B on a 6 GB card), [Strata](https://github.com/Niko1221/Strata), [RustingStrata](https://github.com/RustingStudio/RustingStrata), the Qwen team, [Aitherium](https://github.com/Aitherium/aitherkvcache), Unsloth, llama.cpp and Xbyak.

> Uses RustingStrata by Vasyl Trefilov.

The idea behind Strata patch 07 comes from RustingStrata.
