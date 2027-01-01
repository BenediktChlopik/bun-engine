# ⚡ bun-engine

![bun-engine: programs, web page, voice and terminal; optional front door, pool, context diet and embeddings; the engines RustingStrata (standard), llama.cpp, Strata and fpga; Qwen4 and Muse; graphics card, RAM, SSD, optional second PC and FPGA boards](docs/media/repo-banner.png)

**Qwen4-35B and Muse Glimmer 30B on one small graphics card, with a window of 256K tokens.** One command line for four engines, with an OpenAI-compatible API, a web page and a pool for several models, cards and PCs. Linux x86-64, NVIDIA from 6 GB on.

> **State: 31 December 2026.** Engine: RustingStrata 1.9.3 with our 64 [patches](RUSTING_PATCHES.md), not run on a card yet. Model: Qwen4-35B-A3B in 3 bit (UD-IQ3_XXS). Made for two PCs with **16 GB of RAM** each: a server with a GTX 1660 and a laptop with an RTX 2060,
> 6 GB of video memory each. **All speeds were measured by a user (gredo11dev) or by others; we have no graphics card.**

[At a glance](#at-a-glance) · [Pick your setup](#-pick-your-setup) · [Start](#-start) · [Where things are](#where-things-are) · [Diagrams](#diagrams)

## At a glance

**Measured speed, Qwen4 UD-IQ3_XXS, 256K window, tok/s:**

| Card | RAM | Engine | Writes | Reads a new prompt | 16,000 tokens are read in |
|---|---:|---|---:|---:|---:|
| **RTX 2060** 6 GB (laptop) | **15.4 GB** | RustingStrata 1.9.1, patches 01-24, tuned | **36**, 31 behind a long prompt | **275**, a prompt of 22,500 tokens at **416** | 40 to 60 s |
| the same, 8 chats at once | 15.4 GB | the same | total not known; the chats' own speeds [add up to 129](docs/results.md#chats-added-up) | a short message waits 25 s behind a long prompt | |
| **GTX 1660** 6 GB (server) | 31 GiB | Strata, our build, tuned | **33-34** | **154**; up to 5,600 new tokens at 303 | 1:45 min |
| the same | 31 GiB | RustingStrata 1.9.0, without our patches | 28-32 | 343-366, perhaps partly from the cache | 45 s, if so |
| GTX 1660 | 16 GB | any | **not measured** | **not measured** | |
| RTX 3060 12 GB | 29 GB | RustingStrata 1.6.1 ([others](docs/rusting-research.md#what-others-measured)), 128K | 64-72 | | |

- **Goal: 30 writing, 300 reading.** Reached on the RTX 2060 behind a long prompt. On the GTX 1660 writing is reached, reading is not proven.
- **When a chat goes on, only what is new is read.** In a coding agent's day on the GTX 1660, 88 % of the prompt tokens were known already, and still [79 % of the time went into reading](docs/results.md#gtx-1660-server-day).
- **Several agents at once need RAM for the chats put aside.** On the RTX 2060 with `--cache-ram 768`, [11 chats were likely dropped and read again in full](docs/results.md#rtx-2060-server-day): 39 minutes. `logs --day` counts this now.
- Sources: [RTX 2060](docs/results.md#rtx-2060-measured), [GTX 1660](docs/results.md#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december). More rows and estimates: [speed summary](docs/speed.md#speed-summary-current-estimates).

**How sure is what?**

| Part | Tried so far |
|---|---|
| RustingStrata with patches 01-24, `rusting tune`, `rusting check` | on a user's RTX 2060 |
| Strata: `strata run`, `strata build`, `strata tune --own` | on a user's GTX 1660, also with chats of 206,523 tokens |
| Patches 25-52: preserved thinking, pictures, loops guard, endless chats, two PCs, FPGA boards | compiled and tested without a card, most on a simulated one. **Never on a real card** |
| Pool, web page, gaming PC that helps, `serve`, context diet, embeddings, speech | with stand-in servers and tiny models |
| Muse Glimmer 30B | on llama.cpp by a user, once and with old settings ([1.3 tok/s at 256K](docs/results.md#12-muse-glimmer-30b-on-an-rtx-3060-25-december)). On RustingStrata: **never** |
| FPGA boards with this Linux version | simulated boards only |

**What `start qwen` sets by itself** (`--dry-run` shows it, your own options win, `--plain` leaves our switches out):

| | GTX 1660, 16 GB RAM | RTX 2060, 16 GB RAM | RTX 3060, 24 GB RAM |
|---|---|---|---|
| Window of 256K | in RAM, 4 bits | in RAM, 4 bits | on the card, 8 bits |
| Tokens of a prompt read at once, up to | 2,048 | 4,096 | 4,096 |
| Drafts | 1 (MTP) | 1 (MTP) | 1 (MTP) |
| While a prompt is read | the CPU helps | the CPU helps | the CPU helps |
| Chats put aside | 2 GB of RAM at most | 2 GB at most | 2 GB at most |
| Always | earlier thinking is not read again, a program that hangs up leaves the queue, going in circles is counted | the same | the same |

**Sizes and ports:** Qwen4 28 GB, Muse 11.7 GB, both together with the builds about 50 GB of SSD. Chat on port 8080, pool 8000, embeddings 8081, speech 8082, voice 8083, thoughts 8093, context diet 8088, web page 8090; all on this PC only unless you open them.

## 🧩 Pick your setup

<details open>
<summary><b>What do you want? The commands for it</b></summary>

All run as `bin/bun-engine <command>`.

| You want | Commands | More |
|---|---|---|
| **Qwen4 on one GTX 1660, RTX 2060 or RTX 3060** | `download UD-IQ3_XXS`, `rusting build`, `start qwen`, later `rusting tune` | [guide](docs/install.md#qwen4-on-a-gtx-1660-16-gb-ram-256k-window), [RTX 2060](docs/install.md#with-the-rtx-2060), [engine](docs/rustingstrata.md) |
| **Muse on one RTX 3060** | `llama build`, `download muse-iq3`, `start muse --llama` | [guide](docs/muse.md#one-rtx-3060-alone) |
| Both models, one at a time | `download muse`, `pool mode bundled`, `start pool`, `pool switch muse` | [pool](docs/install.md#pool-qwen-muse) |
| **Two small cards in one PC** | `start qwen`: a free second card joins by itself | [one model on both, or one on each](docs/rustingstrata.md#rusting-two-cards) |
| **Two PCs, two chats at once** | `pool add laptop --url http://...`, `pool add both --among laptop,qwen` | [one address for both](docs/two-pcs.md#rusting-two-pcs) |
| **Several PCs, tuned together** | `cluster tune` (one model over all), or `cluster tune laptop=me@laptop` (copies) | [how](docs/pools.md#pool-tune) |
| **Two PCs, one model** (half of the RAM each) | `cluster --rusting me@laptop` | [how](docs/two-pcs.md#qwen4-as-one-model-on-two-pcs) |
| A gaming PC's RTX 3060 helps while nobody plays | there `start share`, here `pool remote qwen ADDRESS` | [how](docs/two-pcs.md#the-gaming-pc-helps-while-nobody-plays) |
| Several people at once | `start qwen --users 4`, with keys: `serve --users 4` | [switches](docs/rusting-research.md#several-users-at-once-and-faster-prompts-the-switches) |
| A coding agent for a whole day | `start qwen`, then `logs --day` tells where the time went | [thinking that stays](docs/long-chats.md#preserved-thinking), [circles](docs/long-chats.md#replies-that-go-in-circles) |
| Requests that wait while the engine restarts; work for the hours when nobody asks | `start door`, `later "TASK"`, `night`, `nightshift` | [quiet hours](docs/quiet-hours.md) |
| The model's earlier thinking kept or dropped, chat by chat | `start door`, then `#preserve off` in the chat, or `preserve off` | [how](docs/long-chats.md#preserve-per-chat) |
| Chats that survive a restart | `start rusting --shelf 8` | [on the SSD](docs/long-chats.md#chats-on-the-ssd) |
| **A PC used all day:** no long waits, less RAM | `start rusting --smooth --users 2` | [in the engine itself](docs/quiet-hours.md#quiet-times) |
| Chats longer than the window | `start rusting --endless`, or `start diet` in front of a model | [without an end](docs/long-chats.md#chats-without-an-end) |
| Pictures in the chat | `download vision`, then `start qwen` | [how](docs/rustingstrata.md#rusting-vision) |
| Guesses from your own project | `start qwen --lookup /your/project` | [docs](docs/lookup.md) |
| Search in your own files | `download embed`, `start embed` | [embeddings](docs/extras.md#embeddings-for-search-in-your-own-files) |
| Text to speech | `speak setup`, `download neutts`, `start speak` | [speech](docs/extras.md#speech-text-to-speech) |
| Thinking that goes in circles **in new words**; or two heads of the last layer off, for very long chats | `start thoughts`, `heads off` | [circles](docs/long-chats.md#the-same-thought-in-new-words), [heads](docs/long-chats.md#layer-39-two-heads-off-for-very-long-chats) |
| **Talk with the model** by microphone, also from the phone; the card stays free | `voice setup`, `download voice`, `start voice` | [voice](docs/extras.md#talk-with-the-model-voice) |
| Fewer refusals | `start qwen --model abliterated` | [file](docs/two-pcs.md#abliterated) |
| A coding adapter (LoRA) | `lora` | [docs](docs/lora.md) |
| Two Qwen4 work on one task | `pool talk "TOPIC" --task` | [how](docs/pools.md#two-qwen4-talk-with-each-other) |
| FPGA 1768 boards | `rusting build --boards`, `start rusting --boards 1` | [as helpers](docs/rustingstrata.md#rusting-boards), [setup](docs/fpga.md#set-up-the-boards) |

**The four engines:**

| Engine | Start it with | Runs | Needs | Version |
|---|---|---|---|---|
| 1. [RustingStrata](docs/rustingstrata.md), **the standard** | `start qwen`, `start muse` | Qwen4, Muse, [DeepSeek V4.1 Flash](docs/rustingstrata.md#deepseek-v41-flash-with-rustingstrata) | `rusting build` (Rust 1.95, CUDA toolkit) | 1.9.3 + 68 patches |
| 2. llama.cpp | `start qwen --llama`, `start muse --llama`, `cluster`, `bantam`, `ternary` | Qwen4, Muse, any GGUF file | `llama build` (CUDA toolkit, clang) | `fb89eb95f8` + 16 patches |
| 3. Strata | `start qwen --engine strata` | Qwen4, Muse | `strata setup`: ready-made, no toolkit | 0.2.44 + 11 patches in `strata build` |
| 4. [`fpga`](docs/fpga.md#fpga-the-fourth-engine), our own in C++ | `start fpga` | ternary AitherZeal | `fpga build`, 32 GB of RAM | TritFabric + 6 patches |

[Which engine `start` takes](docs/commands.md#which-engine-start-takes) · [every option](docs/install.md#which-setup-fits) · [exact versions](docs/install.md#recorded-versions-29-december-2026)

</details>

## 🏁 Start

<details open>
<summary><b>Install and first commands</b></summary>

**Needs:** x86-64 Linux, NVIDIA driver 580 or newer, Rust 1.95, the CUDA toolkit, an SSD with about 50 GB free, 16 GB of RAM. On NixOS first [these steps](docs/install.md#nixos), and everything inside `nix-shell shell-rusting.nix`.

```bash
git clone --recurse-submodules https://github.com/BenediktChlopik/bun-engine && cd bun-engine
export PATH="$PWD/bin:$PATH"          # once per shell
bun-engine hardware                   # what on this PC slows it down
bun-engine download UD-IQ3_XXS        # ~28 GB
bun-engine rusting build              # the engine, 5 to 7 minutes on a user's PCs
bun-engine start qwen                 # check: "ready   : http://127.0.0.1:8080/v1"
```

Any program that speaks the OpenAI API can use that address; coding agents that speak the Messages API can too. Then:

```bash
bun-engine stop && bun-engine rusting tune --quick    # about 18 starts: finds the fastest settings for this card, "start qwen" uses them
bun-engine rusting check                              # are the answers still the same?
bun-engine start qwen && bun-engine bench             # tok/s
bun-engine status                                     # what runs, and where. Also: logs qwen -f, stop
bun-engine web                                        # all of it as a web page, also for the phone: Qwen4, its settings, tuning, downloads. Always there: web install
```

**Muse as well,** one of the two loaded at a time ([step by step](docs/install.md#pool-qwen-muse)):

```bash
bun-engine download muse              # 11.7 GB
bun-engine cluster mode bundled          # both in one pool
bun-engine start pool                 # http://127.0.0.1:8000/v1, "model": "qwen"
bun-engine cluster switch muse           # changes over; back: pool switch qwen
```

- **16 GB of RAM are tight:** about 12 GiB of the model have to stay in RAM beside the card. What does not fit is read from the SSD again. On the laptop with 15.4 GB, 4 to 5 GiB of swap were in use, and it still wrote 36 tok/s.
  Close other programs; [what else helps](docs/speed.md#bottlenecks).
- **After every update:** `git pull && git submodule update --init`, then `rusting build`. With several PCs [one of them is enough](docs/two-pcs.md#one-build-for-all-pcs).
- **On llama.cpp instead:** `llama build` once, then `start qwen --llama`, `start muse --llama` or `start pool --llama`.
- **It does not start?** `logs qwen`, then [troubleshooting](docs/install.md#troubleshooting). A first try: `start qwen --plain`.

**Please send back what you measure,** above all from a GTX 1660 with 16 GB of RAM: [`bun-engine fieldtest`](docs/fieldtest.md#fieldtest) makes the measurements that are missing most and writes `runs/fieldtest/REPORT.md`, and a full `rusting tune` does it at its end, `bun-engine logs --day` counts a day of real use ([other steps](docs/results.md#adding-a-result)).

**One RTX 3060 alone, the most tok/s for Muse:** 3 bit with a small draft model ([details](docs/muse.md#--fast-drafting-with-a-small-model); untested with our build):

```bash
bun-engine llama build && bun-engine download muse-fast     # 13.5 GB
CARDS=0 bun-engine muse --fast --ctx 16384
```

</details>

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

## Vektoranschlüsse

Embedding databases for your tools and the model: fill and search them on the web page **Embeddings** or over HTTP, with a JEPA connector (a ridge heuristic, not a trained JEPA).
Only tried with stand-ins. [Guide with examples](docs/vectors.md)

```bash
bin/bun-engine sources add code && bin/bun-engine start diet --url http://127.0.0.1:8080/v1
```

## Where things are

| | |
|---|---|
| **Set up** | [Installation, step by step](docs/install.md) · [commands and the web page](docs/commands.md) · [pool: several models](docs/pools.md) · [several PCs](docs/two-pcs.md) |
| **Engines** | [RustingStrata](docs/rustingstrata.md), the standard, and [its patches](RUSTING_PATCHES.md) · [llama.cpp](docs/llama-cpp.md) · [Strata](docs/strata.md) · [FPGA boards and our own engine](docs/fpga.md) |
| **Use** | [Long chats](docs/long-chats.md) · [quiet hours](docs/quiet-hours.md) · [Muse](docs/muse.md) · [embeddings, mathematics, speech](docs/extras.md) · [Vektoranschlüsse](docs/vectors.md) · [coding LoRA](docs/lora.md) · [drafts from your files](docs/lookup.md) · [a second web interface](docs/harness.md) · [questions and answers](docs/faq.md) |
| **Speed** | [Figures, estimates, bottlenecks](docs/speed.md) · [every measured result](docs/results.md) · [how to measure](docs/benchmarking.md) · [testers' hardware and logs](https://github.com/BenediktChlopik/bun-engine/issues/142) |
| **Research** | [Small cards](docs/rusting-research.md) · [forks](https://github.com/BenediktChlopik/bun-engine/issues/115) · [papers](https://github.com/BenediktChlopik/bun-engine/issues/114) · [reports and notes, archived](https://github.com/BenediktChlopik/bun-engine/issues/139) |
| **The project** | [Open work](https://github.com/BenediktChlopik/bun-engine/issues/93) · [what changed](CHANGELOG.md) · [security](docs/security.md) · [rules for contributors and agents](AGENTS.md) · [all documents](docs/README.md) · [tests](tests/README.md) |

## How it works

The model has 10,240 small "expert" networks and uses 8 per layer for each token. The GPU computes everything else; the experts sit on the GPUs,
in RAM or in the FPGAs' memory.

What this fork adds to [TritFabric](https://github.com/flufy3d/TritFabric):

- GPU support for RTX 20, GTX 16 and RTX 30: [RustingStrata](docs/rustingstrata.md), llama.cpp with the changes of [Bantam](https://github.com/BenediktChlopik/bantam), and Strata.
- Chats that stay fast: thinking that is kept, chats on the SSD or without an end, going in circles noticed ([where](docs/rustingstrata.md)).
- One model on two PCs, several PCs behind one address, a gaming PC that helps ([pool](docs/pools.md)).
- 3-bit models on the FPGAs without a new bitstream; the weights change a little
  ([numbers](docs/bantam.md#ud-iq3_xxs-and-other-ordinary-quants)).
- Several boards and GPUs for one model, planned automatically.
- Linux (VFIO), several users (`serve`) and two servers side by side (`dual`), the boards' one fitted to your CPU (`board`).

## Diagrams

The same project from a programmer's side. All of it is Mermaid in this file: edit it where the code changes.

### Who talks to whom

```mermaid
flowchart LR
  app["Your program<br/>or Voice :8083"] --> front["Optional, in front<br/>front door :8092<br/>context diet :8088<br/>pool :8000"]
  front --> engine["Engine :8080<br/>RustingStrata, the standard<br/>llama.cpp, Strata, fpga"]
  app -->|or directly| engine
  page["Web page :8090"] -->|runs| cli["bin/bun-engine"]
  cli -->|starts, stops| front
  cli -->|starts, stops| engine
```

RustingStrata answers `/v1/chat/completions`, `/v1/messages` (Anthropic style), `/v1/models`, `/health`, `/metrics` and, for the owner, `/api/stats`. The other engines have their own lists.

### One request

```mermaid
sequenceDiagram
  participant P as Your program
  participant D as Front door (optional)
  participant E as Engine
  participant G as Card
  participant M as RAM and SSD
  P->>D: chat request
  Note over D: waits while the model loads
  D->>E: request
  E->>M: is the start of this chat known?
  E->>G: read only the new tokens, in pieces
  loop every new token
    G->>G: all layers, busy experts
    M-->>G: the other experts
    E-->>P: token (streamed)
  end
  E->>M: put the chat aside for next time
```

### Where the code is

```mermaid
flowchart TD
  bin["bin/bun-engine"] --> cli["scripts/cli<br/>commands, one table"]
  web["scripts/web.py + page/"] -->|"help --json, runs commands"| bin
  cli --> launch["scripts/launchers<br/>plan, start, tune"]
  cli --> servers["scripts/servers<br/>front door, diet, voice, night"]
  cli --> pool["scripts/pool<br/>several models and PCs"]
  launch & servers & pool --> tools["scripts/tools<br/>ports, hardware, downloads"]
  launch --> third["third_party/<br/>engines as submodules"]
  patches["patches/<br/>everything of ours in an engine"] --> third
  checks["tests/checks"] -. without card or model .-> cli
  bench["benchmarks/"] -. measures .-> third
```

Inside `scripts/cli` each file uses only the ones before it; the order is in [`cli_base.py`](scripts/cli/cli_base.py).

### From source to a running program

```mermaid
flowchart LR
  sub["third_party/engine<br/>recorded upstream commit"] --> copy["copy in runs/<br/>commit + patches"]
  pat["patches/engine/*.patch"] --> copy
  copy -->|cargo or cmake| prog["program<br/>+ note with its hash"]
  prog --> here[runs on this PC]
  prog -->|"SSH, only if the hash matches"| others[other PCs of the pool]
```

Edit files in `third_party/`: a build or a commit saves them to `patches/<engine>/zz-local.patch` by itself.

### One model over several PCs

```mermaid
flowchart LR
  subgraph one["First PC: has the model file"]
    lead["engine: API, its share of the layers"]
  end
  h1["Helper PC<br/>rpc-worker, more layers"]
  h2["Third PC, optional<br/>rpc-worker"]
  kv["KV store, optional<br/>chats put aside"]
  lead <-->|"SSH or trusted LAN"| h1
  lead <--> h2
  lead <--> kv
```

Tried with stand-ins only, not on real PCs.

### Checks, releases and updates

```mermaid
flowchart LR
  push[push to main] --> checks[checks]
  push -->|changes the program| rel
  night["00:00 UTC"] --> rel["release:<br/>checks, build, publish"]
  six[every 6 hours] --> eng[engines: newer version?]
  eng -->|RustingStrata| pr[pull request, you decide]
  eng -->|others, if patches and tests pass| push
  rel --> pc["your PC, while unused:<br/>build beside, try, switch"]
```

## Credits

[flufy3d/TritFabric](https://github.com/flufy3d/TritFabric) (engine, FPGA design), [mohamed-rabee3/bantam](https://github.com/mohamed-rabee3/bantam) (35B on a 6 GB card), [Strata](https://github.com/Niko1221/Strata), the Qwen team,
[Aitherium](https://github.com/Aitherium/aitherkvcache), Unsloth, llama.cpp, Xbyak. [MIT](LICENSE); code taken from others keeps its licence next to the patches, third-party parts keep [their own](third_party/README.md).

> Uses RustingStrata by Vasyl Trefilov.

Earlier commits contain its source under its own license; the idea behind Strata patch 07 comes from there.
