# The cluster: several models, several PCs

`bun-engine cluster` was `bun-engine pool`: every command still works under the old name, and the file stays `runs/pools.json`.

One address for several models, each on its own GPUs, boards and CPU cores. Models are added, loaded, unloaded and swapped while the pool runs.
Each model has an engine: **`rusting`** (Qwen4 and Muse, the standard), `strata`, `cluster` and `muse` (Qwen4 and Muse on llama.cpp: `--llama`), `ternary`, `fpga` or `board`; engines can be mixed in one pool.
One RTX 3060 holds one of the two big models at a time, so add the second one with `--off` and switch. Tried with stand-ins and a tiny model, not
on a card.

```bash
bun-engine cluster add muse --gpus 0 -- --ctx 16384
bun-engine cluster add qwen --gpus 0 --off   # in the list, not loaded
bun-engine start pool                      # http://127.0.0.1:8000/v1, "model": "muse"
bun-engine cluster switch qwen               # unloads muse, loads qwen; the address stays
bun-engine cluster swap qwen muse             # and back: frees the card first, then loads
bun-engine cluster                            # what there is and what is loaded
```

**The engine of Qwen4 in the pool.** A name starting with `qwen` gets RustingStrata by itself (first: `bun-engine rusting build`); any other name needs `--engine rusting`. Options after `--` go
to the engine:

```bash
bun-engine cluster add qwen --gpus 0                               # RustingStrata, with what "rusting tune" found
bun-engine cluster add qwen --gpus 0 --llama                       # llama.cpp (first: build)
bun-engine cluster add qwen --gpus 0 --engine strata               # the ready-made Strata (first: strata setup)
bun-engine cluster add qwen --gpus 0 --engine strata -- --own      # our own build with its patches (first: strata build)
bun-engine cluster add coder --engine rusting --gpus 0             # another name, same engine
bun-engine cluster add muse --gpus 0                               # Muse on RustingStrata; on llama.cpp: --llama; on Strata: -- --strata
bun-engine start pool --llama                                   # only this time: every model that writes text on llama.cpp, the file stays
```

The `add` lines are alternatives for one card, not several models at once. [All differences](#pool-engines). On a GTX 1660, `--own` is what turns on patch 08 of Strata ([#78](https://github.com/BenediktChlopik/bun-engine/issues/78)).
The commands were checked with stand-in servers, **not run with a real engine**.

**Several Qwen4 on one card:** a copy has its own name but shares the loaded model. No second copy of the model; on RustingStrata the names take turns.

```bash
bun-engine cluster add qwen-agent --like qwen   # a second Qwen4 name
bun-engine cluster use qwen qwen-agent          # run exactly these, unload the rest
```

With more cards each can also get its own Qwen4 (`--quant`, `--label`): [how](#several-qwen4-models).

## One model over all PCs (RPC)

```bash
bun-engine cluster pcs me@laptop me@gaming    # the PC with the model files first, then the helpers; run this on the third PC
bun-engine cluster add qwen
bun-engine start cluster
```

A Qwen4 on RustingStrata is then **one model**, its layers divided among the cards of all these PCs ([`cluster --rusting`](two-pcs.md#a-third-pc)). Only the first PC needs the model on its own disk (`bin/bun-engine download UD-IQ3_XXS` there); the PC that runs the cluster and the helpers read their share over SSH, once ([a helper needs `sshfs`; one in Docker needs the files](two-pcs.md#helper-without-files)).
`bun-engine cluster pcs` shows what is set, `cluster pcs off` goes back to each PC for itself.

**This is the cluster's standard.** Once `cluster pcs` names other PCs, `cluster run` and `start cluster` (also while the pool file has no model) start Qwen4 over them with RustingStrata, as `cluster --rusting` does; `cluster --rusting` without a PC
takes the same ones. llama.cpp: `--llama`, or one of its own options (`--mtp`, `--rpc`, `--dflash`, ...), `CLUSTER_MODEL` or `CARDS`. Without `cluster pcs` it is llama.cpp on this PC, and a note says so.

- **A start takes a while** (17 minutes were seen with three PCs after an update, [#101](https://github.com/BenediktChlopik/bun-engine/issues/101)). Until the model is loaded, `GET /health` of the pool says `false` for it and names it under `"loading"`. The engines keep their compiled CUDA kernels (`~/.cache/rusting_strata`, in a Docker container `runs/rusting/cubins` of the repository), so the next start is shorter; after an update they are compiled once again. How much shorter is not measured.
- **One model at a time** runs over all PCs; `cluster switch` changes it. The others (`muse`, `embed`, `--llama`, `--engine strata`) stay on this PC, and so does a model added with `--local`.
- **A game on a helper:** the model starts anew without that PC, and takes it back later. A request waits meanwhile and is computed again, or goes on where it stopped; that takes as long as a start.
- **Copies** (each PC its own whole model: `--url`, `--among`, `cluster remote`, [`cluster tune --copies`](#tune-copies)) work as before. They keep answering when a PC is off; one model over all PCs has to start anew then.
- **Faster settings:** [`cluster tune`](#tune-one-model) tries them on the real PCs.
- **Which card is which in the log:** lines with `[here]` come from the worker on the PC that runs the cluster, `[USER@PC]` from a helper's. Lines without a name are the engine's on the PC with the model files: there `on this machine` means that PC, not the one whose log you read. `bin/bun-engine status` names each PC's card and its share of the layers.

<a id="three-copies"></a>
### Three whole copies instead of one model

Dividing the layers makes every written token cross the network; with three cards it has so far been much slower at writing than any one of them alone ([#101](https://github.com/BenediktChlopik/bun-engine/issues/101): 5 to 7 against 15 to 52 tok/s). The other way: each PC runs the whole model and the pool gives each chat to one of them.
**Which is faster for your work is for you to measure** ([`cluster tune --compare`](#tune-compare) says what each card does alone). Each PC then needs the model's files on its own disk (`bin/bun-engine download UD-IQ3_XXS`, about 28 GB) and `rusting build`.

```bash
# the two other PCs (trusted LAN only: no key; with a key, and giving way to games: "start share", two-pcs.md)
Q4_HOST=192.168.1.20 bin/bun-engine start rusting          # each with its own address

# this PC
bin/bun-engine stop                                        # ends the one model over all PCs
bin/bun-engine cluster pcs off                               # every model on its own PC again; the file keeps its models
bin/bun-engine cluster add qwen --no-wait                    # if it is not there yet
bin/bun-engine cluster add laptop --url http://192.168.1.20:8080 --no-wait
bin/bun-engine cluster add gaming --url http://192.168.1.30:8080 --no-wait
bin/bun-engine cluster add all --among gaming,laptop,qwen --no-wait       # the fastest first
bin/bun-engine start pool                                  # "model": "all"
```

- With `"model": "all"` a chat goes to the PC where it will be done first by the pool's estimate, which counts what that PC has already read of the chat: a next turn is not read again elsewhere. This holds for chats the running pool has seen under this name; a request that names one PC (`"model": "laptop"`) is not counted.
- A request to `/v1/embeddings` with 64 texts or more is divided among the names of the `among`, in parts of 32; one that fails gives its part to the others. All of them have to run the same embedding model (`cluster add embeds --among embed,laptop-embed`). Tried with stand-ins only.
- One chat writes as fast as its card alone; several chats use several cards. A long prompt is read by one card, not by all of them: reading on all and writing on one is `--hand-over` of [one model](two-pcs.md#hand-over), not of copies.
- **Back to one model:** `cluster remove all`, then `cluster remove laptop` and `cluster remove gaming`, then `cluster pcs me@laptop me@gaming` again. What `cluster tune` had found for it holds again.
- More: [one server on each PC](two-pcs.md#rusting-three-pcs), [`cluster tune --copies`](#tune-copies) for how many chats each takes. The commands that write the pool file were tried here; the servers were not started.

Tried with stand-ins only, **not on real PCs**. The engine itself with two helpers and Qwen4 is untested.

## Hardware pools: several models
`bin/bun-engine start pool` (it runs [`scripts/pool/pools.py`](../scripts/pool/pools.py)) starts one model server per pool and one address in front of them
(default port 8000). The `model` field of a request is the pool's name. First build and download what each engine needs, as in its own section.

```bash
bin/bun-engine cluster example > runs/pools.json       # then edit
bin/bun-engine cluster plan                            # check: every pool with its GPU, boards and cores, no "pools:" error
bin/bun-engine start pool                           # check: "ready   : NAME" for every model
```

<a id="pool-engines"></a>**Which engine:** Qwen4 and Muse run on RustingStrata if you name no other one. llama.cpp is a switch, Strata an engine you name. Nothing of this changes a file you already have.

| | RustingStrata (standard) | llama.cpp | Strata |
|---|---|---|---|
| first | `rusting build` | `llama build` | `strata setup` |
| one model | `pool add qwen` | `pool add qwen --llama` | `pool add qwen --engine strata` |
| the whole file, with Muse | `pool mode bundled` or `per-card` | the same with `--llama` | edit `"engine"` in `runs/pools.json` |
| only this time | | `start pool --llama` | |
| settings | those of `rusting tune`, by themselves | `--mtp --ctx 262144`, as `start qwen --llama` | plain `strata run`: put those of `strata tune` into `args` and `env` |
| can share a card (`--vram`) | no | yes | no |

- `start pool --llama` leaves out options that only the other engine knows, and says which. The window (`--ctx`) and the quant stay.
- **Muse** runs on RustingStrata too, with [limits](rustingstrata.md#rusting-muse). `pool add muse --llama`, or an option that only llama.cpp's Muse has (`--vram`, `--boards`, `-- --fast`), puts it on llama.cpp.
- **Speed:** [the table](speed.md#pool-speed).
- Tried with stand-in servers, not on a card.

### The start page

The web page opens with the card **Status**. **Start all** starts the cluster if a model of the pool loads with it or on request, else Qwen4. **Stop all** asks once and stops every server started from here; the web page stays,
background jobs keep running, and a cluster started somewhere else is stopped there. Below the buttons, each loaded model says on which graphics cards it lies: on this PC the memory it holds there (from `nvidia-smi`), for one model over
several PCs one bar, divided as the layers are. **One model over several PCs** there sets the PCs of `bin/bun-engine cluster pcs`.

Checked in Chrome with made-up figures; **not with real cards.** Where `nvidia-smi` cannot name the program that holds a card's memory (for one, an engine inside a container seen from outside), the card is not listed.

### Several Qwen4 models
There are two ways. Both work with `bin/bun-engine` and with its web page.

**Copies (fits one card).** One model is loaded and answers under several names; no second model is loaded, and the names share its speed. On RustingStrata they share
its [places](#several-chats-at-once), and nothing restarts. With `strata`, `cluster` and `muse` each copy counts as one more parallel user: adding or removing one restarts that server,
and with `cluster` and `muse` they also share the window equally.

```bash
bin/bun-engine cluster add qwen
bin/bun-engine cluster add qwen-agent --like qwen
bin/bun-engine cluster add qwen-chat --like qwen
bin/bun-engine start pool
```

**Separate models (one card each, or `--llama` with `--vram`).** Each is its own process with its own files, chosen with `--quant`
or `--label` (Strata only, after `strata setup --label NAME`). Two `strata` models of the same file share its experts in
Linux's cache; `cluster` and `strata` with `--ram all` keep about 14 GB each, far more than 16 GB. Not tried on real cards.

```bash
bin/bun-engine cluster add qwen --gpus 0
bin/bun-engine cluster add qwen-own --gpus 1 --label mine
bin/bun-engine cluster use qwen qwen-own     # run exactly these, unload all others
```

| Setting | Meaning |
|---|---|
| `engine` | `rusting` (Muse: with `--muse` in `args`), `strata`, `cluster` (Qwen4 on llama.cpp), `muse` (Muse on llama.cpp), `ternary`, `fpga` (boards, or the CPU), `embed` or `speak` |
| `gpus` | card numbers of `nvidia-smi`, or the name of an entry in `gpu_pools` |
| `vram` | MiB per card (`cluster`, `muse`). Two pools may share a card only if both set it and the sum fits the card |
| `boards`, `cores` | how many FPGA boards and physical CPU cores |
| `args`, `model`, `env` | further options of the engine; the GGUF (`muse`) or repo (`ternary`); environment |
| `off` | `true`: in the file, but not loaded; it takes no card, board or core |
| `wanted`, `keep` | `true`: with `off`, started as soon as there is room; never makes room for another model ([models on request](#models-on-request)) |
| `remote` | address of another PC that runs the same model while its card is free (written by `pool remote`) |
| `chats` | how many chats a Qwen4 on RustingStrata answers at once, 1 to 8 ([how](#several-chats-at-once)); beside `"pools"`: for all of them |
| `like` | name of another model: this one is a copy that shares its server (see above) |

Beside `"pools"`: `"spread": {"rule": "left", "chats": {"laptop": 2}}` says how the names behind an `among` share the requests (written by [`pool tune`](#pool-tune)). `usual` counts running replies, `left` what each still has to do. `"short": "laptop"` keeps that PC free for short questions (up to about 1,200 tokens with everything): they go there while it does nothing else, longer requests only if no other PC takes them.

<a id="why-one-pc"></a>**Why did one PC get everything?** A chat stays where its earlier messages were read, so one chat after the other goes to the same copy; requests that run at the same time are spread. Speeds are measured from streamed answers only. With nothing measured, all count as equally fast and the order of the list decides (so programs that do not stream always reach the first PC first, while it is free). A PC that is not measured yet counts as fast as the fastest measured one and goes first when they are equal, for up to 3 requests that show nothing (too short, or not streamed). The log says it for each request: `chosen from 3 (expected: qwen4-2060 21 s (has 98 % of the chat), qwen4-1660 61 s (speed not measured), …)`, and for a PC that the request could not go to why not: `not asked: qwen4-1660 (does not answer (ConnectionRefusedError))`, `(is still loading)`, `(not loaded)`, `(its engine does not run)`, for a [helping PC](two-pcs.md) `qwen (other PC) (its card is needed there)`. These seconds are the pool's estimate, not a measurement.

On 30 December 2026 a name for three PCs sent everything to one ([#101](https://github.com/BenediktChlopik/bun-engine/issues/101)). Read from the code, two things could do that and are changed: a measured fast PC got every chat that came alone while the others were never measured, and a PC whose engine answered `/health` with 503 `degraded` (its last request had failed) was not asked again. **Which it was on those PCs is not known;** the log of a next day says it.

- A shared card computes the two models in turns. Leave a few hundred MiB free for CUDA itself.
- Every model is its own process, so a crash stops only that pool.
- Not tested: real GPUs, boards and models. Check: `python3 tests/checks/pools_check.py` and `cli_check.py` (stand-in servers).

### Several chats at once

**Each Qwen4 on RustingStrata answers 2 chats at once by itself, up to 4 on a card above 8 GB** (since 30 December 2026, [#59](https://github.com/BenediktChlopik/bun-engine/issues/59)). The pool has the places of all its models together: three with 2 each
answer six chats, and four when one of them is gone. A server on another PC counts with what it says itself; `start share` also takes 2 or up to 4.

```bash
bin/bun-engine cluster chats            # what holds, and how many are at work
bin/bun-engine cluster chats auto       # as above. On the web page: the switch "Several chats at once" on Start
bin/bun-engine cluster chats 1          # one after the other, the most speed for a single chat
bin/bun-engine cluster chats 6 qwen     # a number (1 to 8) for one model
```

| | What happens |
|---|---|
| **By load** | 2 places of a model are open at first. A third chat opens 4, a fifth 6 (if the model has so many). After 2 minutes with fewer chats they close again |
| **By RAM** | places only open while the PC has RAM for the windows of the new chats and 1 GB beside them. Else the chat waits for a free place; a streamed one gets a comment line every 10 seconds |
| **By models** | a name for several models (`among`) with all places taken, and [`pool auto on`](#models-on-request): the next model of that name starts, if a card is free for it. It takes none away from others |
| **Everything taken** | the engine's own queue: short messages go first |

- **Where the windows lie.** In the RAM, where each grows with its chat and can go to the SSD (`--shelf`); the card keeps only a search index and the state of each chat, and the experts have the rest. Dividing a window between card and RAM (`--kv-host N`), as #59 asked,
  was tried on the simulated card: it leaves room for fewer chats and fewer experts than the RAM alone.

  | 12 GB card, 256K for each chat | Chats that fit | Experts on the card, of 10,496 |
  |---|---:|---:|
  | windows on the card (the rule until now) | **1**, also with `--users 4` | 4,237 |
  | half of each window on the card, half in RAM | 2 | 3,913 |
  | windows in RAM | 2 / 4 / 6 | 5,986 / 5,362 / 4,655 |

  Simulated with the real model's shapes, no card. **`start rusting --users N` follows the same rule now:** before, an RTX 3060 at 256K answered one chat at a time whatever N was, because the engine lowers it to what fits without a word. The start now says so.
- **On 6 GB** 3 chats fit at most. 2 places leave 1,367 instead of 1,681 experts on the card, so **a chat that is alone probably gets a little slower.** How much is not measured. `pool chats 1` turns it back.
- **More than 4 at once gain nothing in total** on an RTX 3060 ([figures](rusting-research.md#several-users-at-once-and-faster-prompts-the-switches)); they only wait less. So 6 is for whoever asks for it.
- **Your own options win:** `--parallel N` in `args`. Options that only one chat can use (`--specfit`, `--bridge`, `--dflash`), Muse, and the vectors of `pool talk` stay with one chat. Of what `rusting tune` found for one chat, the drafts are changed, the rest stays.
- <a id="places-elsewhere"></a>**A server on another PC (`"url"`)** is given as many chats at once as its `/health` names: `share` says it, and a pool there for each of its models (since 2 January 2027, [#153](https://github.com/BenediktChlopik/bun-engine/issues/153);
  that PC needs this version too). A server that names none is given **one**, so a second chat waits until the first is written: then set `"chats": 2` in its entry of `runs/pools.json`. Here a chat that is read and one that is written each take a place
  and do not wait for each other; inside one engine, how much reading one slows writing the other is not measured.
- **Changing the number starts a model again,** and its chats are read anew once.
- Checked with stand-ins (`python3 tests/checks/chats_check.py`) and on the simulated card, **never on a real one.**

### Too many at once: 429 and rate-limit headers

Each model answers only so many chats at once (its **places**, above). Beyond that requests wait — on the engine's own queue (short ones first), and where the PC is short of RAM for another window, at the address. With many users at once that queue can grow without end, so the front server keeps an upper bound and refuses over it instead of letting everything pile up:

- **The cap is its places plus a queue.** A model takes `places + queue` requests at once; one more gets **HTTP 429** with a short `Retry-After`, so a client backs off instead of waiting forever. `queue` is how many waiting requests are allowed beyond the places. The default is the model's places again (so twice its places in all); `0` turns the 429 off and keeps the old behaviour (they wait).
- **A short burst is allowed on top.** While a burst lasts the cap rises by `burst` more and settles back after `POOLS_BURST_CALM` seconds (30) with no further need for it. The default `burst` is the places again. It lets a spike through; it does **not** make one card faster (more than four at once gain nothing in total), it only softens bursts.
- **Agents count in the same budget.** A request to an agent profile counts against its model's cap like any other; an agent with `priority` is never refused.
- **A server on another PC is never refused here:** it looks after its own places.
- **Every answer carries** `x-ratelimit-limit-requests` and `x-ratelimit-remaining-requests` for its model, so a program can slow down before it is refused.

Set it per model or for the whole pool in `runs/pools.json` (`"queue"` and `"burst"`, whole numbers 0 to 64), or in the environment of the pool start (`POOLS_QUEUE`, `POOLS_BURST`, `POOLS_BURST_CALM`); the pool file wins, then the environment, then the default. Only tried with stand-ins, never on a real card.

### Add, load, unload and swap models while the pool runs
With [`bin/bun-engine`](commands.md#bun-engine-start-stop-status-and-a-web-page), which edits `runs/pools.json`, checks it and tells the running pool server.
On one RTX 3060 one of the two big models fits at a time:

```bash
bin/bun-engine cluster group main --gpus 0                     # optional: a name for a group of cards
bin/bun-engine cluster add muse --pool main -- --ctx 16384    # check: "added   : model muse"
bin/bun-engine cluster add qwen --pool main --off             # in the file, not loaded
bin/bun-engine start pool                                   # check: "ready   : muse"
bin/bun-engine cluster switch qwen                            # check: "unloaded: muse" and "ready   : qwen"
bin/bun-engine cluster                                         # card pools, models and what is loaded
```

| Command | What it does |
|---|---|
| `pool add NAME [--engine E \| --llama] [--pool P \| --gpus 0,1] [--vram MiB] [--cores N] [--boards N] [--model FILE] [--off] [-- options]` | adds a model and loads it. `--engine` can be left out for the names `muse` and `qwen`, the card on a PC with one card |
| `pool load NAME...` / `unload NAME...` / `remove NAME` | the other models keep running |
| `pool load NAME --when-free`, `pool auto on\|off [--idle S] [--wait S]`, `pool keep NAME` | started when there is room, or when somebody asks ([how](#models-on-request)) |
| `pool agent NAME [...]`, `pool agents [--for anna,ben]` | names with settings of their own, for several people ([how](#agents)) |
| `pool chats auto\|N [NAME]` | how many chats each Qwen4 answers at once ([how](#several-chats-at-once)) |
| `pool switch NAME` | loads NAME and unloads the models on its cards |
| `pool group NAME --gpus 0 [--vram MiB]` / `pool ungroup NAME` | the named groups of cards (`gpu_pools`) |
| `pool remote NAME URL [--key KEY]` / `pool remote NAME off` | another PC answers first while its card is free ([how](two-pcs.md#the-gaming-pc-helps-while-nobody-plays)) |
| `pool talk TOPIC` | two models of the pool talk with each other, JEPA listens in between ([how](#two-qwen4-talk-with-each-other)) |
| `pool swap OLD NEW` | unloads OLD, then loads NEW; a `muse` or `qwen...` not in the file yet takes OLD's cards |
| `pool reload` | takes over a `runs/pools.json` edited by hand |
| `pool mode per-card\|bundled [--engine rusting] [--llama]` | writes the pool for this PC: one card per model, or all cards for one model; with `--engine rusting` [only Qwen4, on every card](rustingstrata.md#rusting-two-cards); with `--llama` Qwen4 on llama.cpp ([below](strata.md#strata-forks-faster-kernels-and-a-second-muse-engine-rtx-3060)) |

- Cores are split equally unless a model has `--cores`. Loading a model can then take cores from a running one, which is restarted (the command
  says so). Unloading restarts nothing: a model keeps its cores until it is restarted (`pool unload`, then `pool load`).
- A request for a model that is not loaded gets HTTP 503, unless the pool [starts models on request](#models-on-request). Requests to a model that you unload are cut off.
- A model on RustingStrata without options of its own starts with what `rusting tune` found; one on Strata does not use `strata tune` by itself ([table](#pool-engines)).

<a id="v1-models"></a>
### What `/v1/models` lists

Every name that a request can use: models, agents and names for several models. Beside OpenAI's `id`, `object` and `owned_by` each line says what stands behind the name; programs pass over these fields.

| `kind` | It is | Also |
|---|---|---|
| `model` | a model on this PC | |
| `copy` | a second name of a model (`--like`) | `of`: that model |
| `remote` | a server on another PC (`--url`) | |
| `group` | a name for several (`--among`): one of them answers | `among`: their names |
| `agent` | [settings in front of a model](#agents) | `model`: that model |

`text`: `false` for a model that writes none (`embed`, `speak`).
`state`: `ready`, `loading` (it runs, the model is not loaded yet) or `on request` ([`cluster auto`](#models-on-request): a request starts it).
A model that is switched off is listed only with `cluster auto on`, and not once its start has failed (no room, it ended while loading), until the pool file changes or it starts after all.
An entry that you do not use any more stays in the pool file until you take it out: `bin/bun-engine cluster remove NAME`.

### Agents

An agent is a name at the pool's address that answers with settings of its own: instructions, thinking, sampling, limits. It shares the loaded model, so it takes no card and hardly any RAM, and
changing it restarts nothing. Several people each get their own. On the web page: **Agents** adds and removes them. Their settings are on the page **Settings**. The **Profile** picks one of three things: **Engine start (shared)**, how Qwen4 starts, for the whole model; **Defaults for agents** (`cluster defaults`); or one agent. The last two have the sub-tabs Behaviour, Sampling, Limits, Rights, Context and JEPA & J-Space. A button takes over, once, what a request can carry of Qwen4's settings (thinking, its budget, earlier thinking, loops): into the defaults from what this browser has picked, into an agent from what was kept with it (`--start`, which does nothing by itself and stays in the pool file). It never writes over a setting that is there. Or:

```bash
bin/bun-engine cluster agents --for anna,ben          # two profiles for each: anna-chat, anna-coder, ben-chat, ben-coder
bin/bun-engine cluster agent ben-coder --system "You write Rust." --thinking high --temperature 0.4 --fixed
bin/bun-engine cluster agent translate --kind translator   # one for everybody. Kinds: chat, coder, translator
bin/bun-engine cluster agents                         # all of them, with their addresses
```

A program reaches an agent in two ways:

| | Base URL | Model |
|---|---|---|
| **an address of its own,** as if it were a server of its own | `http://127.0.0.1:8000/agents/ben-coder/v1` | anything: what the program names is ignored |
| by its name | `http://127.0.0.1:8000/v1` | `ben-coder` |

- **Whose settings count?** The program's, where it sets something; the agent's fill in the rest. Many programs always send a temperature: `--fixed` ("These settings win") makes the agent's count.
- **Instructions** go in front of the program's own system prompt; `--system-place instead` drops the program's, `missing` uses them only where there is none. `/v1/completions` is plain text and gets none.
- **What an agent may do:** `--stop` (stop words, one per line), `--format json`, `--language German`, `--loop off|log|act|note|end` (when thinking or tool calls go in circles), `--allowed-tools read,grep` (the other tools of the program are left out), `--images off`.
  Form and loops: OpenAI chat requests only; `--loop`: Qwen4 on RustingStrata. Chat mode per agent: `--chat-mode`, [below](#agents).
- **Request fields:** `--thinking medium`, `--penalty-last-n` (how far back the penalties look), `--logit-bias '{"1234": -100}'`, `--grammar` (GBNF; a grammar or a bias switches the engine's guessing ahead off), `--parallel-tool-calls off` (an engine that does not know it, RustingStrata for one, passes over it). Not run with a real model.
- **What is found, per agent** (as the switches of `start diet`, and unset an agent behaves as before): `--only-near off` (the best hits go along, near or not; unset: only what is near enough), `--passage-share`, `--passage-least`,
  `--source-tokens`, `--source-least`, `--source-share`, `--source-hits`, `--source-rerank off` (each at most, per database, as a connection of `sources access-set` has it), `--vector-share` with `--context-window` (the cluster does not ask the model for its window: without it the budget stands in), `--no-embed` (words only). Only tried with stand-ins.
- **Memory of its own:** `--memory --memory-own` keeps and finds that agent's chats apart from the person's other chats (unset: one memory for each person). `sources chats list` names the agent.
- **FreeLLM route:** for an agent whose model is the FreeLLM entry, `--route coding` or `--route PROVIDER/MODEL` asks the proxy as `freellm:ROUTE` would, whatever the program adds to the name. Only providers that you switched on answer; a route is never a default and nothing picks it by itself. Not run with a real provider.
- <a id="engine-switches-of-an-agent"></a>**Switches of the engine for one agent** (off unless set, sent with each of its requests, so nothing restarts): `--think-temperature` and `--answer-temperature`, `--count-multiplier 1` (against loops of short lines), `--dry-multiplier`, `--dry-base`, `--dry-allowed-length` (DRY), `--loop redraw` (a looping thought starts again another way). **They change answers, and none was measured here.** Qwen4 on RustingStrata, OpenAI chat requests: a model of the pool on another engine does not get them; over the Messages API (Claude Code) the engine drops them, and also `--loop`, the repeat, presence and frequency penalties and the seed.
  **Not per agent,** because one server loads the model once for all: Fast mode (`--fast`), the precision of the chat memory (`--kv`), how words are guessed ahead (`--bridge`, `--specfit`, `--draft-min-p`, `--dflash`, `--lookup`), `--loops`, the window (`--ctx`) and the `STRATA_*` switches. They are set for the model (page **Settings**, profile Engine start; `cluster add NAME -- ...`). A second model of the pool with other options needs the memory for a second server.
- **Limits:** `--max-seconds 600` cuts an answer off after that time. `--day-tokens 200000`: tokens read and written a day, for each person; the answer that crosses it is finished, the next one is refused until midnight.
- **To tell people apart they need keys:** `bin/bun-engine users add anna`, the same for ben, then start the pool again. With keys Anna neither sees nor uses Ben's agents. Without keys every program on this PC can use all of them.
- **`--usual`:** everything Ben asks with his key gets this agent's settings, also when his program asks for `qwen`. A model of the pool that he names stays that model.
- **At the same time:** each Qwen4 answers 2 or more [chats at once](#several-chats-at-once), so two people do not wait for each other, but they share the speed.
- **Preserve thinking:** `--preserve on|off`; without it the program decides. `off` takes the thinking of earlier turns out of the request, which saves window. `on` asks the template to keep it, but cannot bring back what a program does not
  send ([preserved thinking](long-chats.md)).
- **Priority connection:** `--priority`. While every place of the model is taken, the others wait at the pool's address and this agent gets the next free place. A running answer is never cut off. Meanwhile short requests of the others no longer
  overtake at the engine. With keys, give such an agent a `--user`, else everybody may use it.
- **Chat mode:** `bin/bun-engine cluster chatmode endless qwen` (`normal`, `endless`, `daily`) holds for the model and all its agents that name none, and the model starts anew. One agent's own: `cluster agent ben-coder --chat-mode daily` ([how](long-chats.md#a-chat-mode-for-each-agent)). `daily` of a model is "All-day mode" (`--smooth`):
  endless, and chats are kept on the SSD, unencrypted. It is not there for one model over several PCs. Qwen4 on RustingStrata only. `--trim-loops off` on the same command shows the model earlier looped thinking again (`on`: hidden, the usual).
- **Diet, sources and JEPA per agent:** `--diet`, `--sources code,libraries`, `--jepa`, off unless set ([what they do](extras.md#per-agent-on-the-web-page)). Only tried with stand-ins.
- **A window for the sources:** `--source-window 25` keeps a quarter of `--diet-budget` for the sources, filled anew with every question ([how](vectors.md#window)). Never run with a real model.
- **J-Space per agent:** `--jlens "20,30 top 5"`, off unless set: a J-Lens reads the replies and the log says in numbers what it saw ([what it needs](rustingstrata.md#rusting-jlens)). Never run with a real model or lens.
- **Also per agent, off unless set:** `--trim`, `--recall`, `--memory` (chats kept on this PC, not encrypted), `--rerank`, `--math`, `--tool-repair` ([what they do](extras.md#per-agent-on-the-web-page)). Only tried with stand-ins.
- **Connect a program:** `bin/bun-engine cluster connect ben-coder` prints the addresses, the key and lines to copy for Claude Code, opencode, the OpenAI variables and `curl`, and the `ssh` line to use it [from another network](vectors.md#from-home). `bin/bun-engine cluster key ben` saves a key (made for you, or the
  one you write after the name), `--remove` takes it away. On the page **Agents**: the button **Connect** of an agent, **Chat mode** above the list.
- **Other settings:** `--model`, `--thinking-budget`, `--max-tokens`, `--top-p`, `--top-k`, `--min-p`, the penalties, `--seed`, `--no-tools`, `--more '{"dry_multiplier": 0.5}'` for any other field of a request, `--off`,
  `--without temperature,fixed` to take settings back, `--remove`. All of it is under `"agents"` in the pool file.
- <a id="agent-defaults"></a>**Defaults for all agents:** `bin/bun-engine cluster defaults --diet --thinking low` (`"agent_defaults"` in the pool file; without options it shows them) gives every agent these settings. What an agent says itself wins, and
  `cluster agent NAME --disable diet,sources` switches off what the defaults have on; `--without` takes the agent's own setting away, so the default counts again. `--model`, `--user`, `--usual` and `--off` are never defaults. How the settings go together is checked for each agent with the defaults in it.
  An agent whose model is FreeLLM (the internet) gets no `--sources` and no `--memory` from the defaults, only if it says so itself; the same when `--usual` meets a request that names FreeLLM.
- **Voice:** "Use for Voice" of an agent on the page **Settings** saves its address and name for the voice assistant (`voice save --engine URL --model NAME`). One agent answers all that is said; there is no voice per agent.
- An agent is settings, not a program that acts by itself: tools are still run by the program that you use.
- Checked with a made-up model behind the pool's own code (`python3 tests/checks/agents_check.py`) and the page in Chrome; **not run with a real model, nor with Claude Code or opencode against it.**

<a id="subagents"></a>
### Sub-agents for another program (MCP)

A program such as Claude Code or opencode can hand tasks to sub-agents on your own model, in place of another sub-agent server:

```bash
bin/bun-engine subagents      # prints the lines for your program
claude mcp add subagents -- /path/to/bun-engine/bin/bun-engine subagents mcp
```

| Tool | What it does |
|---|---|
| `Agent` | starts a sub-agent (`prompt`, `subagent_type`: a model or an agent profile, `run_in_background`); several run at once, 4 at most |
| `SendMessage` | asks a finished sub-agent more |
| `TaskOutput` | the answer of one in the background (`block` waits) |
| `TaskStop` | stops one |

- **Sub-agents have no tools of their own:** they read no files and run no commands. The calling program puts what they need into the task.
- The cluster has to run (`start pool`). It is a server on stdin and stdout: no port is opened. From another network: `ssh USER@SERVER /path/bin/bun-engine subagents mcp` as the command (SSH key, no password prompt).
- A person's agent profiles are offered only with `--user NAME`. Sub-agents are forgotten when the program ends the server.
- **Never run with a real model or a real program.**

### The log, and the speed of each PC

`bin/bun-engine logs pool`, the log on the web page and `runs/cli/pool.log` have two lines for every request, one when it goes to a server and one when its answer ends:

```
2026-12-30 15:45:12 #17 qwen4-2060: POST /v1/chat/completions, model qwen4-all, stream, 12 messages, 48 KB; chosen from 3
2026-12-30 15:45:38 #17 qwen4-2060: done: input 36,981 tok (12,000 cached, 24,981 read) at 354.4 tok/s | output 847 tok at 37.5 tok/s | first word 70.5 s, 93.1 s in total | window 37,828 | finish stop
```

(An example, not a measurement.) Further, where it applies: drafts taken, how long the request waited, how many others were at work there, whose key it was, and why an answer stopped (the client left, the server broke off, HTTP code).
Tokens and speeds are the engine's own; for an engine that names none they come from the clock, or are left out. **No text of a chat is written.** The engines' own logs are shown in the same words by `logs all` and the page; their files stay as they are.

<a id="live-lines"></a>**While chats are answered** ([#153](https://github.com/BenediktChlopik/bun-engine/issues/153)): while the pool that `start pool` started runs, `bin/bun-engine logs` (as `logs pool` and `logs all`) ends with lines tagged `live`, and with `-f`
they come again every 5 s as long as something changes: how many chats are answered on how many servers, the speed of all together, how many wait for a place, per server its card, its places and (for one model over several PCs) the
number of PCs named in the pool file, per chat what it does, its tokens and its tok/s, and for a server that is away why. A chat's reading speed is shown only while it is the one chat that reads on its server (the engine does not say which chat is which),
and an answer that is not streamed has a speed only while it is its server's only chat. These lines are in no file. Made with made-up figures; not run beside a real engine.

`GET http://127.0.0.1:8000/v1/cluster` gives what each server does right now, its card, its last speeds and its sums; `?log=0` gives the last 3,000 lines of the log. With [keys](#agents) it asks for one, and says "somebody else" for other people's
requests. The addresses of the other PCs are not in it.

<a id="times"></a>**Where the time of each PC goes** is in the same answer, as `"times"` of each entry of `"devices"` (and in `status --json`; `null` before its first request), counted since the pool started:

| Field | |
|---|---|
| `answers` | complete answers |
| `wait_s`, `read_s`, `write_s` | their seconds added up: waiting for a place, until the first word, after it. Chats at once count each for itself. An answer in one piece has no first word: from the engine's speeds, else not counted |
| `total_s` | their seconds at that server |
| `busy_s`, `busy_share` | seconds with at least one request, and their part of the time since the pool started: what is left of 1 is the reserve |
| `longest` | `wait`, `read` or `write`: where most of the time went. This is what the pool sees, not which part of the PC is the limit (card, CPU, RAM, SSD, network: [`bench --load`](#bench-load), `idletest`) |

The web page and `bin/bun-engine status` read this, so they also know a pool that was started somewhere else. A pool that has run since before this version has to be started again once.

Checked with made-up engines in one process (`python3 tests/checks/cluster_log_check.py`) and the page in Chrome with made-up figures; **not with real PCs.**

### Where a request waits

<a id="waits"></a>A check of every pause on a request's way through the pool ([#153](https://github.com/BenediktChlopik/bun-engine/issues/153), 2 January 2027). Read from the code, **nothing of it timed on real PCs**. None of the short sleeps
slows an answer that is on its way: they are the beat at which a waiting request looks again.

**A PC that hangs** (switched on, connections open, no answer). A server on another PC (`"url"`) is left out at its first `/health` that gets no answer within 5 s. A request that it had already taken waited up to an hour; now it is cut off
when `/health` has given nothing **and** the request has received nothing for 60 s (`POOLS_GONE`), goes to another server of the name, or ends with the reason. A PC whose `/health` still answers while its engine is stuck is not noticed. Nor cut off is a request whose tool calls the pool answers itself (an agent's context tools or tool repair): it still waits up to an hour.
**One model over several PCs cannot compute without each of them.** Its start goes on without a PC that is gone (if the rest can hold the model) and takes as long as a start; a request waits for that at most 900 s altogether
(`POOLS_BACK_WAIT`; before 2 January 2027: up to twice that) and is then told so. A helper that SSH reaches but that computes nothing is the engine's to notice: it waits 120 s while computing and 600 s while loading (`STRATA_RPC_TIMEOUT`).
Where PCs are often gone, [copies](#three-copies) keep answering; one model over them does not.

| Where | Pause | Needed? |
|---|---|---|
| waiting for a place, or for a model that is loaded | looks every 0.2 s | yes; costs at most 0.2 s, could be a signal instead of a look |
| waiting for a model over several PCs | every 1 s, at most 900 s | the wait yes (a start takes minutes); the limit is a guess |
| comment line to a streamed request that waits | every 10 s (`POOLS_BEAT`) | yes: else the program gives up; it is no output, so a program may still call it stale |
| "is the model ready?" (`pools.py`) | every 0.3 s (1 s without `bun-engine`) | yes |
| other PCs' `/health` (`"url"`) | every 5 s after the last round, 5 s timeout, one PC after the other | yes; with several PCs gone a round takes 5 s for each: asking at once would help |
| connection to another PC | 5 s, then 1 h for the answer | yes: a long prompt sends nothing while it is read; the hang is caught above |
| `"remote"` PC (`share`) | `/health` every 1 s, 3 s timeout; cut after 3 failures; 5 s to connect | yes |
| watching the client while the engine reads | 1 s (returns at once when the engine sends) | yes |
| provider on the internet with `Retry-After` | what it names, at most the entry's `"wait"` (0 unless set) | yes, off unless set |
| models on request | at most 600 s; 60 s before a failed start is tried again; a model makes room after 60 s without a question, never within 3 s | yes; the 60 s after a failed start can be what "wait a minute, then it works" is, if the pool starts models on request |
| places for chats | close after 120 s with fewer chats | yes; delays nobody |
| a helper that was left out | looked at every 30 s, taken back after 120 s free and while nobody asks | yes: else the model would start anew again and again |
| `door` (quiet hours) | every 0.25 s until the engine is ready | yes |

Not on a request's way: `READY_WAIT` (1800 s, how long `start` waits), `PAUSE` of `talk` (2 s, its own retry) and of `cluster tune` (10 s between two tries).

### Models on request

A request for a model that does not run waits, and the pool starts that model as soon as there is room, beside the others if they all fit.

```bash
bin/bun-engine cluster auto on               # also puts every model that is on this PC into the pool, not loaded
bin/bun-engine start pool                 # nothing is loaded yet; an empty pool is set up this way by itself
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"model": "muse", "messages": [{"role": "user", "content": "Hello"}]}'
bin/bun-engine cluster                       # what runs, what waits, and why
bin/bun-engine cluster auto off              # refused at once again (HTTP 503)
```

On the web page: **Cluster**, the switch **Start models on request**. What waits stands there and on Start, with the reason.

| What counts as room | |
|---|---|
| cards and boards | as in the pool file: two models share a card only if both have a `vram`. So Qwen4 on the RTX 2060 and Muse on the GTX 1660 run at the same time |
| other programs | 1 GB or more of the card in use by something else (a game, a server started without the pool): it waits until that is over |
| RAM | an estimate: what of the model files does not fit the cards, and 1 GB for each model. With 16 GB Qwen4 and Muse do not run at once, with 32 GB they do. One model alone always may |
| CPU cores | if a running model has all of them, the new one shares some. Nobody is restarted for it |

- **Is a model in the way?** It makes room once nobody has asked for it for 60 seconds (`pool auto on --idle N`). If somebody waits longer than that, 3 quiet seconds are enough. **A running answer is never cut off.**
- **The waiting request** gets a comment line every 10 seconds if it is streamed, so that the program does not give up. After 600 seconds (`--wait N`) it is refused with the reason. A program that hangs up is taken off the list.
- **`pool keep NAME`:** this model never makes room for another one (`--not`: it may again).
- **Without a request:** `pool load NAME --when-free` starts a model as soon as there is room. It takes none away from others, and comes back after it had to make room. `pool unload NAME` takes it off the list.
- **A model that does not start** is not tried again for a minute, and whoever waits is told why.
- `pool load`, `unload` and `switch` go before what requests have started. The pool file keeps what you set; what requests started is forgotten when the pool stops.
- **Changing models costs time:** each start reads the model anew, and the chats of the model that left are read again (`--shelf` keeps those of Qwen4 on the SSD).
- **Names without a server of their own:** a copy (`--like`) starts its model. For an `among` nothing is started while one of them has a free [place](#several-chats-at-once).
- Checked with stand-ins for the engines and for `nvidia-smi` (`python3 tests/checks/demand_check.py`), **not with a card or a model.** The RAM figures are estimates.

### Muse ternary on one RTX 3060 12 GB (the main path for Muse)

The ternary files fit the 3060 whole, with no layer in system RAM, if enough of its memory is free: about 11,150 MiB for the hybrid and
8,500 MiB for the pure file (planned at 16K, not measured on a card). A desktop on the same card can leave too little for the hybrid: run the
PC without one, or take the pure file.

- **Hybrid** (default, 11.7 GB): estimated 22-23 tok/s on the 3060 alone, 16K, no draft. **Nothing measured.**
- **Pure ternary** (8.8 GB): estimated ~34 tok/s, same conditions. **Nothing measured.**

1. Find the 3060's number: `nvidia-smi -L` (call it `N` below), and its free memory: `nvidia-smi --query-gpu=memory.free --format=csv`.
2. Build, download and run:
```bash
bin/bun-engine llama build                               # needs the CUDA toolkit; check: no error at the end
unset MUSE_MODEL                                              # if it is still set, muse would run that file
bin/bun-engine download muse                                  # hybrid, 11.7 GB; ask the human first. check: "checksum ok"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N CARDS=0 bin/bun-engine start muse --llama --ctx 16384 --dry-run   # check: "CPU     : feed-forward weights of 0 layers"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N CARDS=0 bin/bun-engine start muse --llama --ctx 16384
```

For the pure file, run `bin/bun-engine download muse-ternary` and set `MUSE_MODEL` to `models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-TQ1_0.gguf`
before the last command. The ternary kernels in CUDA have not been measured on these cards.

**Measure it** (nothing of this has been measured on a card yet). Stop the server first (`bin/bun-engine stop muse`); every setting loads the model again:

```bash
CUDA_VISIBLE_DEVICES=N CARDS=0 bin/bun-engine measure muse --list      # the settings, and which download a missing one needs
CUDA_VISIBLE_DEVICES=N CARDS=0 bin/bun-engine measure muse             # report: runs/measure/muse.md, send this back
```

It runs the hybrid at 16K, 64K, 128K, 256K and 256K with the KV cache in RAM (`--kv-host`), from 64K on also behind a long prompt, and keeps three
sample answers. With the files of `download muse-fast` and `download muse-iq3` it measures those too. A setting that does not start is noted in the
report and the next one still runs. `--lookup /your/project` adds drafts from your files, `--only 256K` runs a part.

The ternary files answer worse than Q4_K: perplexity 9.25 for the hybrid and 16.93 for the pure file, against 6.3 for Q4_K (the authors'
WikiText-2 numbers, [docs/muse.md](muse.md#the-model-files)).

The server runs in the background: `bin/bun-engine status`, `logs muse`, `stop muse` ([commands](commands.md#bun-engine-start-stop-status-and-a-web-page)).

### Second option on one RTX 3060 12 GB: Muse Glimmer Q4_K

The Q4_K file is 15.7 GB and the card has 12 GB of video memory, so some layers stay in system RAM and every token is slower.
The estimate is 4-7 tok/s at 16K, and it is probably too high ([docs/muse.md](muse.md#with-an-rtx-3060-12-gb)). **Nothing measured.**
Needs about 24 GB RAM (more than the 16 GB target PC has) and the CUDA toolkit. Ask the human before the download (15.7 GB).

1. Find the 3060's number: `nvidia-smi -L` (call it `N` below).
2. Build and download:
```bash
bin/bun-engine llama build                   # check: no error at the end
bin/bun-engine download muse-q4k                  # check: "checksum ok"
export MUSE_MODEL=$PWD/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
```
3. Check the memory plan before the first run. `--dry-run` shows what goes on the card and the video memory per part (the `VRAM    :`
   line). `--plan-compare` lists, per KV cache type and buffer size, how many layers stay off the card:
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N CARDS=0 bin/bun-engine start muse --llama --ctx 16384 --dry-run
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N CARDS=0 bin/bun-engine start muse --llama --ctx 16384 --plan-compare
```
4. Run:
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N CARDS=0 bin/bun-engine start muse --llama --ctx 16384
```

- `muse` picks the KV cache type and buffers to fit. `--kv q4_0` is the default; 256K is possible only if the plan says it fits.
- **Slower than the 3-bit file on the same card.** The 3-bit file fits the card whole and is the faster choice by estimate
  ([3-bit on one 3060](#rtx-3060-12-gb-qwen4-and-muse)). Use Q4_K when quality matters more than speed.
- Boards do not help a single 3060 setup on this path unless you add them as described under [Muse Glimmer 1.5 30B](llama-cpp.md#muse-glimmer-15-30b).
- `unset MUSE_MODEL` before going back to the ternary files.

## One card per model, or all cards for one

**One card per model, or all cards for one.** `pool mode` reads the cards of this PC and writes `runs/pools.json` (the old one stays as `.bak`).

| Command | What it sets up |
|---|---|
| `bin/bun-engine cluster mode per-card` | two models at once: Muse on the 3060, Qwen4 on the next card. The engine above for Muse: `pool remove muse`, then `pool add muse --gpus N -- --glimmer15 --ctx 65536` |
| `bin/bun-engine cluster mode bundled` | every card for one model; `bin/bun-engine cluster switch muse` or `qwen` changes over |

```bash
bin/bun-engine cluster mode bundled        # check: "mode    : bundled"
bin/bun-engine start pool               # check: "ready   : qwen"
```
**On 16 GB of RAM use `bundled`.** `per-card` loads two models and wants 24 GB or more: expect swapping or a failed start.

## RTX 3060 12 GB: Qwen4 and Muse
The 3060 is **added** to the RTX 2060 and the GTX 1660: Qwen4 runs on the 2060, Muse on the 3060 and the 1660. No board needed. Not tested on real cards.
Needs Rust 1.95, the CUDA toolkit and three PCIe slots. Ask the human before the downloads (about 28 GB and 11.7 GB).

1. Find the card numbers. [`configs/pools-rtx3060.json`](../configs/pools-rtx3060.json) assumes `0` = 2060, `1` = 1660, `2` = 3060. If your list differs,
   change `gpus` in the file.
```bash
nvidia-smi -L                                     # check: three cards, one of them "RTX 3060"
```
2. Prepare both models:
```bash
bin/bun-engine download UD-IQ3_XXS
bin/bun-engine rusting build                 # NixOS: in "nix-shell shell-rusting.nix". Check: "built   :"
bin/bun-engine download muse
```
3. Check, then start. The file gives each model 3 physical CPU cores (a CPU with 6 or more); lower `cores` on a smaller one.
```bash
bin/bun-engine cluster plan configs/pools-rtx3060.json       # check: "qwen ... GPU 0" and "muse ... GPU 2,1", no "pools:" error
mkdir -p runs && cp -i configs/pools-rtx3060.json runs/pools.json   # ask the human before replacing an existing one
bin/bun-engine start pool                                 # check: "ready   : qwen" and "ready   : muse"
```

- **With less than 24 GB RAM, or with the 3060 as the only card, run one model alone,** as below.
- **Muse alone:** `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 CARDS=0 bin/bun-engine start muse --llama --ctx 16384` (`2,1` adds the 1660).
- **Qwen4 alone:** `bin/bun-engine strata setup` picks the fastest card (the 3060) if `--main` is left out. Estimated 54-77 tok/s, 67-96 for code. An owner with 16 GB of RAM measured 121-125 in short chats with a smaller file ([table](rusting-research.md#what-others-measured)).
- **3060 instead of the 2060, or as the only card:** skip the pools. Use the two "alone" lines with the number from `nvidia-smi -L`.
- Muse speed on llama.cpp (`--llama`), estimated: about 22-23 tok/s on the 3060 alone, 25 with a second card ([table](muse.md#with-an-rtx-3060-12-gb)).
- **Most tok/s for Muse on the 3060 alone:** a 3-bit file with a small draft model ([details](muse.md#--fast-drafting-with-a-small-model)). Ask the human
  before the download (13.5 GB). On NixOS run the commands inside `nix-shell`. With more cards than the 3060, put
  `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N` in front of the command (N: its number in `nvidia-smi -L`).
```bash
bin/bun-engine llama build                                    # check: no error at the end
bin/bun-engine download muse-fast                                  # check: "checksum ok" twice
CARDS=0 bin/bun-engine start muse --fast --ctx 16384 --dry-run     # check: "CPU     : feed-forward weights of 0 layers", "draft   :"
CARDS=0 bin/bun-engine start muse --fast --ctx 16384
```

## Two models on two cards: Qwen4 on the RTX 2060, Muse on the GTX 1660
No board needed. Not tested on real cards. Needs Rust 1.95 and the CUDA toolkit. Ask the human before the downloads (about 28 GB and 11.7 GB).

1. Find the card numbers. In the steps below the 2060 is `0` and the 1660 is `1`; swap them if your list differs.
```bash
nvidia-smi -L                                     # check: one line per card, with number and name
```
2. Prepare Qwen4 (RustingStrata, on the 2060):
```bash
bin/bun-engine download UD-IQ3_XXS
bin/bun-engine rusting build                      # NixOS: in "nix-shell shell-rusting.nix". Check: "built   :"
```
3. Prepare Muse (RustingStrata, on the 1660; its [limits](rustingstrata.md#rusting-muse)):
```bash
bin/bun-engine download muse
bin/bun-engine start muse --main 1 --ctx 8192 --dry-run      # check: "card    :" names the GTX 1660, no error
```
4. Write `runs/pools.json` (`cores`: physical CPU cores per model; these are for a CPU with 6, adjust to yours):
```bash
mkdir -p runs
cat > runs/pools.json <<'JSON'
{"port": 8000,
 "gpu_pools": {"big": {"gpus": [0]}, "small": {"gpus": [1]}},
 "pools": {
  "qwen": {"engine": "rusting", "gpus": "big", "cores": 4},
  "muse": {"engine": "rusting", "gpus": "small", "cores": 2, "args": ["--muse", "--ctx", "8192"]}}}
JSON
```
5. Check, then start:
```bash
bin/bun-engine cluster plan        # check: "qwen ... GPU 0" and "muse ... GPU 1", no "pools:" error
bin/bun-engine start pool       # check: "ready   : qwen" and "ready   : muse"
```
6. One request per model:
```bash
for m in qwen muse; do
  curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"'$m'","messages":[{"role":"user","content":"Say hi in five words."}],"max_tokens":32}'; echo
done                            # check: a sensible answer from each
```

- Muse (11.7 GB) does not fit the 1660's 6 GB: most of it runs on the CPU from RAM, so expect it to be much slower than on the card alone.
- **With less than 24 GB RAM do not run both at once:** start one pool only (delete the other one from `runs/pools.json`).
- Both models need their RAM at the same time and share the CPU's memory bandwidth. Check `free -h` while both run; heavy swapping means too little RAM.
- `bin/bun-engine stop pool` stops both.

<a id="pool-tune"></a>
## Tune the whole pool

`rusting tune` finds the best settings for one model alone on one PC. `cluster tune` does it for several PCs that work together, such as a server with a GTX 1660, a laptop with an RTX 2060 and a gaming PC with an RTX 3060.
It tunes what the pool file has: [one model over all PCs](#tune-one-model), or [copies](#tune-copies), each PC with its own model. **Both were tried with stand-in PCs only.** What they bring is not measured.

<a id="tune-one-model"></a>
### One model over all PCs

With [`cluster pcs`](#one-model-over-all-pcs-rpc) set, only the first PC has the model, and `cluster tune` needs no names:

```bash
bin/bun-engine stop                        # on the PC that runs the cluster; on the others no model server
bin/bun-engine cluster tune --dry-run      # check: the three PCs, and what would be tried
bin/bun-engine cluster tune                # several hours (not measured); "--minutes 30": a part of it, the next call goes on
bin/bun-engine start cluster
```

Every try starts the model on all PCs as the pool would, gives it long chats (6, or one more than there are PCs if that is more; with a number of chats typed by hand, so many) and short questions in between, and stops it. **No PC is left out** ([below](#tune-keep-all)). Tried, one after the other, is only what changes
neither the answers nor the window of a chat:

| It tries | Because |
|---|---|
| with three PCs, first of all: 6 chats, layers 28,33,39, three stages | the fastest so far on an RTX 2060, a GTX 1660 and an RTX 3060 ([#129](https://github.com/BenediktChlopik/bun-engine/issues/129)) |
| three stages (`--stages`), also with `STRATA_RPC_STAGES=2` (patch 73), with at least 3 chats | every PC computes chats of its own, so none waits |
| the layers by speed and memory of the cards (`--split lanes`) | only the first PC computes while the others do; by speed alone it gets fewer layers than it has time for |
| the layers by speed, none more than its card holds (`--split memory`) | experts that do not fit on a card are computed by the CPU, which is slower, while another card has room |
| each helper as the first PC (`--first`) | the fastest card with the most memory gains the most in that place |
| 1, 2, 3, 5, 6 and 8 chats at once (by itself: 4) | one chat alone drafts; more keep all cards busy, and each takes room from the experts |
| pieces of 1024, 2048 or 256 tokens of a prompt (by itself: 512) | larger ones read faster and need more room on the cards |
| the layers by how many experts each card was seen to hold: by speed as far as they fit, and every card equally full | the engines say it as they load; `--split memory` only calculates it from the size of the card |
| three stages again, if they were not kept at the start; then 4, 6 and 8 chats and the layers again | what is kept meanwhile can change what they bring |
| 8 % of the layers moved from one PC to another | the network and the real cards are in no formula |
| each PC with all its logical CPUs, and with one less than half of them (by itself: one thread for each physical core) | the CPU computes the experts that do not fit on the card |
| each PC with 256 instead of 512 MB of its card kept free | more experts stay on the card; if a long prompt then does not fit, the try fails and nothing is kept |
| with one chat at a time: no drafts, up to 1, 2 or 3 MTP drafts, drafts from the text alone with up to 3 or 6 | with more chats the engine does not draft over several PCs, so nothing is tried then |

- <a id="tune-keep-all"></a>**Every PC stays** ([#134](https://github.com/BenediktChlopik/bun-engine/issues/134)): `cluster tune`, also at night, never tries to leave a PC or its card out. An earlier result that left one out is taken out of the pool file before anything is measured, and the pool does not use it. `--keep-all` (the former switch for this) is still taken and changes nothing.
  `--allow-drop` (web page: "Also measure without a PC") also measures the PCs together without each helper, and for copies without the slowest PC. That is only said (`advice  :`, `best.json`): a result that leaves a PC out never goes into `pools.json`. With `--hand-over` (tried too) all PCs hold layers and read long prompts, but one writes alone.
  For copies, a PC that an earlier tune took out of `among` stays out; put it back by hand.
- <a id="tune-compare"></a>**Is one card alone faster?** `bin/bun-engine cluster tune --compare` (off by default) also runs the whole model on each PC that has the model's files, by itself, with what its `rusting tune` found and the same work, with 1 chat at once and with the cluster's number.
  At the end the line `advice  :` says which way is the fastest, also if that leaves PCs out, and what [copies](#three-copies) would write at most (the figures alone added up, not measured together). A PC without the files is not measured alone (`note    :` says so). With `--allow-drop` and three PCs or more it also tries the PC with the files and this one without any helper;
  two helpers without this PC, or a helper without the model files' PC, cannot run from here and are not tried. About 6 starts a PC more (not measured). The pool file keeps the best of the PCs together; switching to one PC or to copies is your step. **Never run on real PCs.**
- <a id="tune-for-4"></a>**For 4 chats at once:** the model is started for 4 without any setting (3 or 2 where by an estimate the memory does not suffice: the log says `chats   :`). `bin/bun-engine cluster chats 4` before `cluster tune` also gives every try exactly 4 chats at work.
  Each chat takes room on the cards from the experts (calculated for a 256K window: about 0.4 GB a chat, all cards together), so one chat alone may get slower. **Not measured.**
- **Each try also says** how fast one chat writes alone, with and without drafting, and how many watts each PC's card drew under the load. Watts, not the 100 % of `nvidia-smi`, show which card waits. Neither is part of the verdict. The same try says for each PC how busy the card, the processor and its busiest core were, the card's clock (mean and lowest), temperature and power state (`P0` is full speed), how much RAM and swap were in use, and how many MB/s went to or from the disks and the network: this shows what holds a PC back (`pool tune` says it too). The other PCs need no repository for it, only the SSH login.
- **What counts** ([#135](https://github.com/BenediktChlopik/bun-engine/issues/135): the same try wrote 7.0 and then 18.6 tok/s): every setting is measured 3 times, each after a new start and a short request that warms it up, with the same prompts (with `--shelf` or `--smooth` new ones, or the later run would find the earlier one's chats). The log says the median and the lowest and highest of the three.
  A setting is kept only if for the time of an answer or for the tok/s all its runs are better than all runs of the best so far, the medians differ by 4 % or more, and by the medians nothing gets notably worse. Every 5 tries and at the end the start is measured once more (`again   :`), to show whether the PCs have drifted.
  `POOL_TUNE_RUNS=5` takes 5 runs. **Whether two equal runs of the whole tuning now end with the same result has not been tried on real PCs.**
- **What counts, and a second run:** as for [copies](#tune-copies).
- **The result** goes into the model's entry of `runs/pools.json` as `"over_pcs"` (the file before: `.bak`) and holds while `cluster pcs` names the same PCs. Undo: remove `"over_pcs"`. What you typed yourself (`"chats"`, `--split`,
  `--first`, `--chunk`, `--threads`, `--vram-margin` in `"args"`) is not tried and wins.
- **A game on a helper** (or one that does not answer): that try is no measurement, and the run ends with a message. The same command goes on once all PCs are free.
- **The web page's** "Tune several PCs together" stops a running cluster for it and starts it again.
- A setting that does not start is tried once more in the next run, then no more. Its log is kept (`runs/pool-tune/rpc-failed-*.log`, the newest 10); the failure line names it. `--fresh` forgets everything measured.
- `runs/pool-tune/best.json` says the best so far, and `"finished": true` once everything is tried. The last start's output: `runs/pool-tune/rpc.log`.

<a id="bench-load"></a>
### Pool mode against the cluster, with the same work

`bin/bun-engine bench --load` sends the work of a `cluster tune` try (6 long chats, 4 short questions in between) to what runs, twice, and says the same three figures: how long an answer takes, tok/s of the long chats together, and how long a short question waits. It changes nothing.

```bash
bin/bun-engine start cluster                          # one model over all PCs
bin/bun-engine bench --load
bin/bun-engine stop                                   # then the pool file with one model per card
bin/bun-engine start pool
bin/bun-engine bench --load                           # goes to "all"; another name for all of them: --model NAME
```

`--people N` (6) and `--fill N` (6000 tokens) have to be the same both times. `cluster tune` with a number of chats typed by hand, or with more than three helpers, uses another number of chats (its `--dry-run` says which): give that as `--people`. `--runs N` (2). **Tried with a stand-in server only.**

<a id="tune-copies"></a>
### Copies, each PC with its own model

With `cluster pcs` set, add `--copies` or name the PCs.

```bash
# once: each PC has this version of the repository, "rusting build" and the model, and lets this one in (check: "ssh me@laptop true" asks for nothing)
bin/bun-engine stop                                                         # on every PC: the cards have to be free
bin/bun-engine cluster tune laptop=me@laptop gaming=me@gaming --dry-run        # check: a line for each PC with its card, none "LEFT OUT"
bin/bun-engine cluster tune laptop=me@laptop gaming=me@gaming                  # about two hours; later only: cluster tune
bin/bun-engine start pool                                                   # and the other PCs' servers, as it says at the end
```

The names are those of the pool file ([`pool add laptop --url ...`](two-pcs.md#rusting-three-pcs)); this PC takes part by itself.
`--dry-run` starts nothing and needs no stop: a PC whose card is busy (often by the running pool or cluster) is named with what holds it, and the tune itself would leave it out. Every `LEFT OUT` line gives its reason.

1. **Each PC alone,** all at the same time: `rusting tune --quick`, but only where nothing was tuned yet or patches are newer.
2. **All together.** Every try gives the pool the same work: long chats, one more than there are PCs, and short questions in between. Meanwhile it changes one thing after the other:

| It tries | Because |
|---|---|
| requests by what each PC still has to do | the usual rule counts a long prompt that a PC is reading as one ordinary reply |
| 2, then 4 chats at once, for each PC by itself | a card with room gains from it, a full one only gets slower |
| with `--allow-drop`: the pool without its slowest PC | a chat that lands there may take longer than waiting for a fast one; only said, not written |
| its slowest PC kept free for short questions (`"short"` in `"spread"`) | a short question waits behind long prompts otherwise; kept also if only that wait halves and the rest is not notably worse |
| with `--cluster`: this PC and another as [one model](two-pcs.md#qwen4-as-one-model-on-two-pcs) | nobody has measured which way two PCs help more |

In the end the same work runs on the fastest PC alone, and it says how much more all together write and how much sooner an answer is complete (one more try; nothing is changed by it).

- **What counts:** the time until an answer is complete, and the tok/s of all long chats together, by the clock. One of them has to get better by more than two equal runs differ (4 % at least), the other one and the wait of a short question must
  not get notably worse, and a second run has to say the same.
- **What it does not change:** the answers' quality. For a single chat on one PC nothing is gained beyond `rusting tune`.
- **The result** goes into `runs/pools.json` as `"spread"` (the file before: `.bak`). How many chats another PC takes is set there: it prints the command. Undo: copy the `.bak` back.
- **Ctrl-C** ends the engines on all PCs; the same command goes on from there. `--minutes 60` stops by itself.
- **Do not play on the gaming PC meanwhile.** With its card in use at the start it is left out; a server that dies in the middle fails that try only.
- Other PCs are reached through SSH alone, no port is opened. They keep no list of experts from the test texts.

## Two Qwen4 talk with each other

```bash
bun-engine rusting build                      # once; and the model: bun-engine download UD-IQ3_XXS
bun-engine get embed                          # once, for JEPA (640 MB)
bun-engine cluster talk "Tea or coffee for the office?"
bun-engine cluster talk --task "Write a bash script that backs up my home folder"   # one works, the other reviews, a result in the end
bun-engine cluster talk --continue "And what about cocoa?"                          # the last one goes on, with a word from you
```

An empty pool is set up by itself: one loaded Qwen4 on [RustingStrata](rustingstrata.md) with two names, `qwen` and `qwen2`, and `embed` on one CPU core.
The first one brings ideas, the second one examines them (`--role-a`, `--role-b`), and the first one writes the outcome. `--turns 8`, `--words 120`, `--with A,B`.
`--join`: you can say something after each message. **Ctrl-C** brings them to an end with an outcome, a second one stops at once. Everything is saved in `runs/talk/`.

**Messages travel as vectors, not as text** ([patch 17](../patches/rustingstrata/README.md) for RustingStrata). The engine gives one vector per token and takes them back in place of
token embeddings. A vector is half what was said and half the model's prediction of its own next input vector: JEPA's principle, predict the vector and not the word. You see
the text all the same. `--mix 0` to `100` sets the share of the prediction, `--text` sends text instead.

**They are checked before the first talk,** by themselves and once for each model (some minutes; again with `pool talk --check`): one model repeats word for word what the
other sent, and answers questions that only the message answers, also with a wrong message to see that it really reads. Not understood: first without prediction, then as text.

- **Expect no better answers.** In a [benchmark of December 2026](https://arxiv.org/abs/2612.03355) no way of passing latents came up to text. An older paper with vectors much like
  these ([CIPHER](https://arxiv.org/abs/2310.06272)) found 0.5 to 5 % more in debates.
- **It costs speed:** replies as vectors are written without MTP drafts, and each message is about 1 MB. Not with `--parallel`.
- **Only between copies of the same model.** Strata, Muse or an engine without the patch get text, and the talk says so.

**A second, small JEPA listens in between.** (Looked into again on 29 December: many replies fit a message, so the next one is hard to predict, and a [JEPA for text fell to chance level](https://arxiv.org/abs/2607.23531).
We found no work where one beats simple rules at spotting repetition. It stays as it is and is not extended.) Each whole message also becomes one latent (a vector from `embed`). A predictor guesses the latent of the next message, not its words:

- **Before a message:** if the expected answer was given already, the model is told to say something else, before it spends tokens on it.
- **After a message:** `[jepa: new, 55 % like an earlier one, 70 % as expected]`. Two messages without news get a push, one more ends the talk.
- **It learns from your talks** (`runs/talk/`, on this PC only) at every start, without a GPU. It speaks up after five talks, and only if it beats simple guesses on talks
  it did not learn from. Until then only repetition counts.

Two cards, a Qwen4 on each: `pool add qwen --card 0`, then `pool add qwen2 --card 1`. They take turns, so this is not faster.
**Tried with stand-ins only,** not with a real Qwen4 or `embed`. The patch is compiled, and its own code passes its tests, but **the engine never ran with it**; when a message counts as a repetition (0.9) is a guess.

The list is `runs/pools.json`; `bin/bun-engine cluster up` runs the same file in the foreground. With two cards both can be loaded:

```json
{"gpu_pools": {"big": {"gpus": [0]}, "small": {"gpus": [1]}},
 "pools": {
  "qwen": {"engine": "rusting", "gpus": "big"},
  "muse": {"engine": "rusting", "gpus": "small", "args": ["--muse"]}}}
```

[All settings and commands](#hardware-pools-several-models)

## Claude Confidence

Claude looks now and then at what the local models of the cluster answer and gives a verdict (issue #138). **Off unless switched on**; the local answer is not changed and does not wait.
On the web page: the page **Claude**. In a terminal: `bin/bun-engine cluster judge on`, then `cluster judge` (overview), `cluster judge check`, `preview` (what would be sent, without sending), `answer`, `show`, `off`.
**Only tried with stand-ins: no call to Claude, by either way, was ever made.**

Two ways, and only you switch between them (`cluster judge route abo|api`); nothing falls back from one to the other:

| | `abo` (usual): your subscription | `api`: your API key |
|---|---|---|
| How | the official `claude -p`, which you log in yourself; no tools, MCP servers or settings | the Messages API; key in `ANTHROPIC_API_KEY` or `runs/judge/api-key` (`chmod 600`) |
| Whose requests | only yours (below) | everybody's who uses the pool, **also other people's**: you need the right to pass their text on (Anthropic's Commercial Terms) |
| Automatic checks | none | off unless `cluster judge auto on`: every 50th answer |
| Limits | 20 calls a day; 1 % of a usage window a day (below) | 20 calls a day; 1 $ a month (`cluster judge set usd_month X`) |

**More occasions and exceptions** (both empty unless set). `cluster judge also length,tool,loop` (or a part; `off`): with automatic checks on, an answer is
checked besides every Nth one when it was cut at its length limit (`length`), holds a tool call that cannot be run (`tool`: arguments that are no JSON object,
or a tool that the request did not offer) or ends in the same text over and over (`loop`, a plain rule, not the engine's loop guard). Each such check counts
for the limits and is paid. `cluster judge skip NAME,NAME` (`off`): answers of these agents are never looked at: not kept, not for the button, not sent. A removed agent is taken off this list; on the page it is a tick of the agent.
One agent's own occasions and frequency: `cluster agent NAME --judge-also length,loop --judge-every 10` (unset: the settings here; `0`: none by number; counted for that agent alone; only with automatic checks, API way).

Check: `claude-haiku-5-5`, at most 150 tokens of reply. "Claude's answer" (a button on a check): `claude-sonnet-5-6`. Models and their list prices (dollars per million tokens in / out,
read on 2027-01-01): `claude-haiku-5-5` 0.10 / 0.50 (prompts over 100,000 tokens: 0.50 / 2.50), `claude-sonnet-5-6` 2 / 10, `claude-opus-5-6` 4 / 20, `claude-fable-5-2` 8 / 40. Choose with
`cluster judge set check_model M` (API only; the subscription's checks stay on Haiku), `set answer_model M`, `set chat_model M`, or on the page. The larger models think before they answer, which
is paid as output: their check may use up to 1,000 tokens. A model without a known price is never asked.
Tokens per day and month can be limited too (`set day_tokens N`, `set month_tokens N`; no limit unless set). Dollars are computed from the list prices of 2027-01-01,
for global routing (which each API request asks for), not read from a bill.

**Who "you" are, for the subscription.** At the pool's address, a request counts as yours only if it brought the pool key that you named (`cluster judge owner NAME`) and a program on this PC sent it
(connection, forwarding addresses, no proxy header, Host all local). **Without pool keys nothing there goes to the subscription**: a tunnel (`ssh -L`) or a reverse proxy looks like a program on this PC.
So first `bin/bun-engine users add NAME`, `cluster judge owner NAME`, restart the cluster and give your programs that key. Anything unclear is not sent. The web page's chat and `cluster claude-chat`
need no pool key: they are guarded by the web page's key and your login.

`claude -p` reads the file behind an `@path` in its text, also without tools. This is switched off and every `@` is replaced before the text goes to the CLI, so a tool result cannot make it send a file.

**The 1 %.** `claude -p /usage` shows whole percents of the whole account, so what one check takes cannot be measured reliably. Hence no automatic checks on the subscription. The usage is read before and
after each call; once a window was seen to move by 1 % during the day's calls, no further call is made, and if it cannot be read, nothing is sent. Other use of your account in those seconds counts too.
This is a coarse guard, not a guarantee. With usage credits switched on in your account, use over the limit can cost money.

**What is sent and kept.** The last question of the user, the tool calls and results since, and the answer; no system prompt, history or thinking; cut to about 2,000 tokens; known patterns of keys, passwords and
addresses are masked, which does not protect surely. The pool keeps the last 10 answers for the button, and each sent text with what came back, in `runs/judge/` (0600); older than 7 days is deleted when the pool or
the command next runs. The book of tokens (`ledger.jsonl`) holds no text of a chat. The verdict judges the excerpt only, and is no training data for the local models.

## Claude as a chat model

Two more model names, each **off unless switched on** (`cluster judge chat abo on`, `cluster judge chat api on`, or the page **Claude**): `claude-abo` (your own `claude -p`) and `claude-api` (your API key).
Choose one by name at the pool's `/v1/chat/completions`, as `"model"`, or chat on the page. Only such a request goes to Claude: nothing ever falls back to it, and not from one way to the other. No tools
(a request with `"tools"` is refused), text only, and a streamed reply comes in one piece once Claude is done. The chat needs a running cluster at its address; the page's chat does not.

- `claude-abo` answers you alone, by the same rule as the checks (your pool key, from a program on this PC; not there without pool keys). `/v1/models` names it only to you.
- `claude-api` can be chosen by everybody who may use your pool, at your cost: `cluster judge set chat_usd_month 1` (1 $ usual).
- By the API each model also has a name of its own: `claude-api-haiku-5-5`, `claude-api-sonnet-5-6`, `claude-api-opus-5-6`, `claude-api-fable-5-2`. So whoever may use `claude-api` may also
  choose the dearest one; the chat's monthly limit holds for all of them together. With a very small `max_tokens`, a model that thinks may answer nothing.
- Both: 50 calls a day (`set chat_per_day N`), model `claude-sonnet-5-6` (`set chat_model claude-haiku-5-5`). Tokens are shown apart; chats count neither for the checks' limits nor for their 1 %.
  They use your subscription as usual, and a chat at the same time as a check makes that 1 % guard stop sooner. No text of a chat is kept.

## Claude Code's Remote Control

To reach a Claude Code session on this PC from claude.ai/code or the Claude app: the official [Remote Control](https://code.claude.com/docs/en/remote-control), nothing of our own (no tunnel, no open port).
It needs a claude.ai login (Pro, Max, Team or Enterprise; no API key). The first time, run `claude remote-control` once in the folder yourself and answer its questions. Then the page **Claude** or
`bin/bun-engine claude-remote on [FOLDER]`, `status`, `off`. Off unless started, never at boot. The link is only shown on the web page (behind its key).
A connected device can have Claude change files and run commands on this PC; Claude asks first, on that device. Its sessions use your subscription as any other, outside the 1 % above.
**Not run: no real Remote Control session was started.**
