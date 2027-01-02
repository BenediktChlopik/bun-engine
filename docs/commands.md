# Commands and the web page

Seven commands cover everyday use; `MODEL` is `qwen`, `muse`, `embed`, `speak`, `voice`, `aitherzeal` or a GGUF file. The older commands still work
(`bin/bun-engine help --all`). The engines behind them have run on users' cards, the web page and the pool only with stand-ins.

```bash
bin/bun-engine                  # status: what runs, what is installed, what limits this PC
bin/bun-engine get muse         # download and prepare; asks first. Without a model: the list
bin/bun-engine start muse       # without a model: the web page
bin/bun-engine stop             # everything, or: stop muse
bin/bun-engine logs muse -f
bin/bun-engine bench muse       # tok/s; --report: all measuring steps; --tune (qwen, cluster); --check (qwen): same answers?
bin/bun-engine cluster             # several models: what is loaded; add, load, unload, swap, remove, plan, mode
```

Everything runs through one tool, `bin/bun-engine`. The dashboard is its web page: it shows what runs and starts and stops it. Building,
downloading, tuning and measuring stay in the terminal.

Two chat models together (`start qwen muse`) answer on port 8080, as one alone does: a pool file that had the port 8000 is changed to 8080 then
(`"port"` in it), so point programs that used 8000 there. `start pool` alone leaves the port as it is.

| Older words | Short |
|---|---|
| `strata`, `muse`, `run`, `cluster`, `ternary`, `embed`, `speak`, `fpga`, `web` | `start MODEL`; without a model the web page |
| `users`, `worker` | `start MODEL --keys FILE`, `start --lend ADDRESS` |
| `download` | `get MODEL` for the models of its list; other files: `download NAME` |
| `hardware` | `status` |
| `measure`, `ENGINE tune`, `rusting check` | `bench MODEL --report`, `--tune`, `--check` |
| `lora on` | `start qwen --lora FILE` |

Two things are not yet as short as planned ([#108](https://github.com/BenediktChlopik/bun-engine/issues/108)):

- The web page is on port 8090 (`start` without a model), the models answer on 8080.
- `--fast` is not the same for both: `start muse --fast` takes a smaller 3-bit file with a draft model (`get muse-fast`), `start qwen --fast` keeps the file and
  has RustingStrata take a smaller KV cache (`--kv q4`) and more drafts; answers can differ slightly (`rusting run --fast`, not measured).

## Command line guide

```bash
export PATH="$PWD/bin:$PATH"      # once per shell, in this folder (NixOS: inside nix-shell)
bun-engine help                   # every command
bun-engine help strata            # more about one
```

A server runs either **in this terminal** (`bun-engine muse ...`, Ctrl-C ends it) or **in the background**:

```bash
bun-engine start qwen             # returns when it answers
bun-engine status                 # what runs, and where
bun-engine logs qwen -f           # its output
bun-engine stop                   # everything; or: stop qwen
```

**Qwen4 on the GTX 1660:**

```bash
bun-engine hardware               # what on this PC slows it down; also asks the running embedding servers
bun-engine download UD-IQ3_XXS    # ~28 GB
bun-engine rusting build          # needs Rust 1.95 and the CUDA toolkit
bun-engine rusting tune --quick   # tries settings, keeps the fastest
bun-engine start qwen             # http://127.0.0.1:8080/v1
bun-engine bench                  # tok/s of the running server
```

| Server (`start NAME`) | Port | What it is | Needs first |
|---|---:|---|---|
| `qwen` | 8080 | Qwen4 on RustingStrata | `download UD-IQ3_XXS`, `rusting build` |
| `muse` | 8080 | Muse Glimmer on RustingStrata; `--llama`: on llama.cpp | `rusting build` (`--llama`: `llama build`), `download muse` |
| `share` | | this PC's card for another PC, while nobody plays ([how](two-pcs.md#the-gaming-pc-helps-while-nobody-plays)) | `rusting build`, the model file |
| `bantam` | 8080 | llama.cpp (Bantam) with FPGA boards: `--quant UD-IQ3_XXS` | `llama build` (CUDA), `download` |
| `cluster` | 8080 | one model on several GPUs and boards | `llama build`, `download` |
| `ternary MODEL` | 8080 | a ternary GGUF | `ternary build`, `ternary download ORG/REPO` |
| `fpga` | 8080 | bun-engine's own engine, on FPGA boards or the CPU ([the fourth engine](fpga.md#fpga-the-fourth-engine)) | `fpga build`, its model |
| `embed` | 8081 | embeddings | `llama build`, `download embed` |
| `speak` | 8082 | text to speech | `speak setup`, `download neutts` |
| `voice` | 8083 | [talk with the model](extras.md#talk-with-the-model-voice) by microphone; hears and speaks on the processor | `voice setup`, `download voice`, a model that runs |
| `duplex` | 8084 | [realtime voice for other programs](extras.md#realtime-voice-for-other-programs-duplex): OpenAI's Realtime protocol over WebSocket, on this PC only | `voice setup`, `download voice`, a model that runs |
| `embed-bge-m3`, `embed-gemma`, `embed-gemma2`, `embed-qwen4b`, `embed-qwen8b`, `embed-colbert`, `rerank` | 8096 to 8102, 8094 | [further embedding models and the reranker](extras.md#other-models-and-rerankers) | `llama build`, `download NAME` |
| `diet` | 8088 | long chats, shortened, in front of a running model ([how](long-chats.md#context-diet)); [your own sources](extras.md#your-own-sources): `sources add NAME` | `llama build`, `download embed`, a model that runs |
| `ahead` | 8091 | `rusting ahead`: reads tool results early, in front of a running RustingStrata | a model that runs |
| `thoughts` | 8093 | notices [the same thought in new words](long-chats.md#the-same-thought-in-new-words), in front of a running model | `start embed`, a model that runs |
| `door` | 8092 | requests wait while the engine behind it loads or restarts ([how](quiet-hours.md)); [preserved thinking per chat](long-chats.md#preserve-per-chat) | nothing; the engine may come later |
| `freellm` | 8095 | free models of providers on the internet ([what leaves the PC](freellm.md)) | `freellm build`, `freellm on PROVIDER`, `freellm key PROVIDER` |
| `pool` | 8000 | several models behind one address | `pool add NAME` |

Servers on port 8080 run one at a time, or give the next one `--port N`.

| To do this | Commands |
|---|---|
| See a plan without starting | `start NAME --dry-run` for `muse`, `qwen`, `bantam`, `cluster`, `fpga` |
| Fetch models | `download NAME` (`help download` lists the names) |
| Engines: `rusting`, `llama`, `strata`, `fpga`, `glimmer15` | all with the same words: `ENGINE build`, `run`, `tune`, `check` (`glimmer15`: the first two). `help ENGINE` lists the others. `build ENGINE` works too |
| Tune | `rusting tune` (`--quick`, `--minutes N`, `--prompt`), `pool tune` (several PCs together), `rusting check`, `strata tune`, `llama tune`, `fpga tune` (a board). `--lossy` (off by default; not `fpga tune`): [also settings with which answers can differ](rustingstrata.md#tune-lossy) |
| Measure | `bench [URL]`, `measure rusting\|qwen\|muse`, `idletest [cluster]` (what of the hardware stays idle), `cardtest` (the open points that need a card, [at night](quiet-hours.md#tests-that-need-a-graphics-card)), `switchbench` ([is a switch that was never measured faster](benchmarking.md#switches-never-measured)), `quality` ([do the answers get worse with a switch](benchmarking.md#quality-with-and-without-a-switch)), `rusting load` (how busy card and CPU are), `logs --day` (where a day went), `cpu-speed` |
| Several PCs as one | `cluster pcs me@laptop` once, then `start cluster` (RustingStrata, the standard); `cluster --rusting me@laptop`, `cluster --deepseek me@laptop` (`--helper PC`: a third one); llama.cpp: `--llama` |
| Long chats | `start rusting --shelf 8`, `--endless`, `--keep-thinking`, `--drop-thinking`, `--loop-guard act,note`; `start diet`; for one chat while it runs `preserve on\|off\|auto [N]` |
| Several models | `pool`, `pool add\|load\|unload\|use\|switch\|swap\|remove`, `pool mode\|group\|ungroup\|reload\|example\|plan\|up`, `swarm` ([guide](swarm.md), off until set up) |
| Share with others | `serve --users N`, `users add\|remove\|list`, `worker ADDRESS` |
| FPGA boards | `fpga plan\|rank\|pack\|tune\|table`, `dual`; behind llama.cpp `split-model`, `pack`, `llama check`, `layers` |
| Extras | `lora`, `trunk4`, `update` |

Settings come from the shell, for example `CARDS=0` (no FPGA board) or `Q4_HOST`: `bun-engine help run` lists them.

**Coming from `scripts/bantam.sh`?** It is gone. Put `bin/bun-engine` in its place; the commands kept their names, only `model` is now
`split-model`. Old `start-tuned.sh` files are updated at the next run.

<a id="pick-your-setup"></a>
## Pick your setup: the commands for each wish

All run as `bin/bun-engine <command>`.

| You want | Commands | More |
|---|---|---|
| **Qwen4 on one GTX 1660, RTX 2060 or RTX 3060** | `download UD-IQ3_XXS`, `rusting build`, `start qwen`, later `rusting tune` | [guide](install.md#qwen4-on-a-gtx-1660-16-gb-ram-256k-window), [RTX 2060](install.md#with-the-rtx-2060), [engine](rustingstrata.md) |
| **Muse on one RTX 3060** | `llama build`, `download muse-iq3`, `start muse --llama` | [guide](muse.md#one-rtx-3060-alone) |
| Both models, one at a time | `download muse`, `pool mode bundled`, `start pool`, `pool switch muse` | [pool](install.md#pool-qwen-muse) |
| **Two small cards in one PC** | `start qwen`: a free second card joins by itself | [one model on both, or one on each](rustingstrata.md#rusting-two-cards) |
| **Two PCs, two chats at once** | `pool add laptop --url http://...`, `pool add both --among laptop,qwen` | [one address for both](two-pcs.md#rusting-two-pcs) |
| **Several PCs, tuned together** | `cluster tune` (one model over all), or `cluster tune laptop=me@laptop` (copies) | [how](pools.md#pool-tune) |
| **Two PCs, one model** (half of the RAM each) | `cluster --rusting me@laptop` | [how](two-pcs.md#qwen4-as-one-model-on-two-pcs) |
| A gaming PC's RTX 3060 helps while nobody plays | there `start share`, here `pool remote qwen ADDRESS` | [how](two-pcs.md#the-gaming-pc-helps-while-nobody-plays) |
| Several people at once | `start qwen --users 4`, with keys: `serve --users 4` | [switches](rusting-research.md#several-users-at-once-and-faster-prompts-the-switches) |
| A coding agent for a whole day | `start qwen`, then `logs --day` tells where the time went | [thinking that stays](long-chats.md#preserved-thinking), [circles](long-chats.md#replies-that-go-in-circles) |
| Requests that wait while the engine restarts; work for the hours when nobody asks | `start door`, `later "TASK"`, `night`, `nightshift` | [quiet hours](quiet-hours.md) |
| The model's earlier thinking kept or dropped, chat by chat | `start door`, then `#preserve off` in the chat, or `preserve off` | [how](long-chats.md#preserve-per-chat) |
| Chats that survive a restart | `start rusting --shelf 8` | [on the SSD](long-chats.md#chats-on-the-ssd) |
| **A PC used all day:** no long waits, less RAM | `start rusting --smooth --users 2` | [in the engine itself](quiet-hours.md#quiet-times) |
| Chats longer than the window | `start rusting --endless`, or `start diet` in front of a model | [without an end](long-chats.md#chats-without-an-end) |
| Pictures in the chat | `download vision`, then `start qwen` | [how](rustingstrata.md#rusting-vision) |
| Guesses from your own project | `start qwen --lookup /your/project` | [docs](lookup.md) |
| Search in your own files | `download embed`, `start embed` | [embeddings](extras.md#embeddings-for-search-in-your-own-files) |
| Text to speech | `speak setup`, `download neutts`, `start speak` | [speech](extras.md#speech-text-to-speech) |
| Thinking that goes in circles **in new words**; or two heads of the last layer off, for very long chats | `start thoughts`, `heads off` | [circles](long-chats.md#the-same-thought-in-new-words), [heads](long-chats.md#layer-39-two-heads-off-for-very-long-chats) |
| **Talk with the model** by microphone, also from the phone; the card stays free | `voice setup`, `download voice`, `start voice` | [voice](extras.md#talk-with-the-model-voice) |
| Fewer refusals | `start qwen --model abliterated` | [file](two-pcs.md#abliterated) |
| A program that speaks OpenAI's Realtime protocol | `voice setup`, `download voice`, `start duplex` | [duplex](extras.md#realtime-voice-for-other-programs-duplex) |
| A coding adapter (LoRA) | `lora` | [docs](lora.md) |
| Two Qwen4 work on one task | `pool talk "TOPIC" --task` | [how](pools.md#two-qwen4-talk-with-each-other) |
| FPGA 1768 boards | `rusting build --boards`, `start rusting --boards 1` | [as helpers](rustingstrata.md#rusting-boards), [setup](fpga.md#set-up-the-boards) |

What `start qwen` sets by itself: [RustingStrata](rustingstrata.md#set-by-itself).

## Which engine `start` takes

**`start qwen` and `start muse` run on RustingStrata,** `--llama` puts them on llama.cpp, `--engine strata` puts Qwen4 on Strata. An option that RustingStrata does not know means the engine
this model had before: `--helpers` or `--kv q4_0` Strata, `start muse --fast`, `--dflash`, `--glimmer15`, `--users 2` or `CARDS=4` llama.cpp's launcher; `start` says so.

`bench qwen --report` notes the fastest engine for these cards in `runs/engines.json`, and `start qwen` names it if it is another one
([`scripts/launchers/engine_choice.py`](../scripts/launchers/engine_choice.py)). It compares only what gives the same model and window: Strata, our own Strata build,
llama.cpp, llama.cpp with tandem.cpp's changes, and RustingStrata (once `rusting build` has run). For `start muse --fast`: llama.cpp or Strata on the same 3-bit file.

- What counts is one turn of an agent, 4,000 tokens read and 500 written, because an engine that writes fast but reads slowly keeps you waiting too.
- `start muse --fast` still takes the faster one of its two engines by itself.
- `start qwen --engine rusting|strata|strata-own|llama.cpp|tandem` decides by hand.
- The pool always uses the engine its file names, RustingStrata for a new model; `start pool --llama` is the exception for one start.

## The dashboard (web page)

```bash
bun-engine web                    # prints the link: http://127.0.0.1:8090/#...
bun-engine stop web
bun-engine web install            # always there, under the same address
```

![The page on a phone, four views of it: Qwen4 writes at 29 tok/s; the list of pages; the settings for speed, with drafts from your own project; the tab "Our switches", now one page per kind](media/web-ui.png)

*Example data: a stand-in for the engine and made-up cards, not a real run. The numbers are invented.*

Look and way of use follow [CPM-o Desktop](https://github.com/OpenBMB/CPM-o-Desktop) of OpenBMB (Apache 2.0): a list of pages at the side, one page at a time, a big button for the next step. The colors are those of its "ocean" scheme,
dark unless **Light colors** at the foot of the list is switched on (each browser remembers it); the code is our own, plain HTML with a little script and no framework. On a wide screen the list stays at the left, on a phone it opens with the button at the top. The name of each page is in the address
(`#/settings`), so **Back** works. At the top: the name of the page and how full each card is, of this PC and of every other PC that is set up (`cluster pcs`, or the running cluster's), with its name; those are asked over SSH every 20 s in the background (every 5 s while a chat is answered), and a PC that does not answer or a card that a game holds says so. At the foot of the list: whether Qwen4 is off, loading or ready.

- **Start,** the card **Status:** **Start all** and **Stop all**, and below them every loaded model: on which PCs and graphics cards it lies (over several: one bar, divided as the layers are), and **input and output in tok/s** (now, else of its last answer),
  how full its window is and how many requests it had. While the [cluster](pools.md) runs, its address stands there to copy, also when it was not started from this page or runs on another PC and is reached through a tunnel on port 8000
  ([what is asked](pools.md#the-log-and-the-speed-of-each-pc)). The switch **Several chats at once**, and **One model over several PCs** (`cluster pcs`). Starting does not switch on the other PCs or their engines: one that does not answer shows as "away".
- **Start,** the card **Chats right now:** how many chats are answered and on how many cards of how many PCs how many models lie; below, one line per chat with its model, whether it is read, written or answered in one piece, **its own tok/s**, how far it has read and for how long it runs.
  Through the cluster's server (**Start all**) each chat is counted there; neither its text nor who asked is kept. An answer in one piece shows the server nothing until it is done: it has a speed and reading progress only while it is its model's only chat, from what the engine says. Without it (`cluster run` alone) there is what the engine tells: RustingStrata says for each chat how far it has read, but writes one figure for all of them; with patch 72 (`rusting build`) it also counts each chat's own, else two chats that write at once show **tok/s together**. Strata and Muse get one line for all their chats if they tell no more.
- **Start,** the card **Graphics cards:** one box per card of every PC: computing, waiting (for its turn), free, used by another program or not reachable; how busy it computes, how full it is, which models lie on it with their share of the layers, and what that model does in tok/s.
  A model over several cards answers each chat with all of them together, so its speed is the model's and not a card's; which card computes right now shows in its percent.
- **Start,** the card **Qwen4 on this PC** (not there while Qwen4 runs in the cluster): what it does right now and always one next step: **Set up**, **Start**, **Stop**, or **Restart with the changes**. The bars are the speed of the last two minutes,
  reading blue and writing green; reading is some ten times as fast, so their height counts powers of ten. **Start options** says what will start and opens model, chats at once, thinking and pictures.
- **Logs of all models,** also on Start: opens a terminal that collects the logs of every model and shows new lines within a second or two, each with the name and color of its model. In the terminal: `bun-engine logs all -f`.
  No log says when a line was written, so what was there already comes model by model; from then on the lines come in the order in which they appear. A log older than a day is left out.
  The line that ends an answer is green and says input, output, both speeds and the times; **Only finished answers** shows just those, **Whole log** goes back to the first line (up to 8 MB of each log; before, the last 1,000 lines).
- **Models:** the Qwen4 files on this PC and those it can fetch. **Other models:** Muse, MiniCPM-o (text), voice, speak, embeddings and DeepSeek with Get and Start, and the other models that RustingStrata runs with their repositories (**Show files**); a fetched one starts with Start (`start other FILE.gguf`). None of these other models was run here. **[Hugging Face link](#a-model-from-a-hugging-face-link):** paste one, see the files with their size, fetch one. **Make Qwen4 faster (tuning)** below it: what to tune, for how long, and start.
  If Qwen4 runs, it stops meanwhile and starts again afterwards.
- **Settings:** every feature of Qwen4 in plain words, by purpose: speed, long chats, thinking and agents, pictures, several people, cards and PCs, engine, and under **Our switches** one page per kind (room on the card, reading, writing, CPU, RAM and SSD, chats, second PC, changed answers, always on): every switch of our RustingStrata patches without an option of its own, with what it does, what the start sets by itself and whether it ran on a card. Or search all pages by a word. What does not go together cannot be picked, and the page
  says why. **What will run** shows the command for the terminal; **Check without starting** shows the plan.
- **Tasks:** downloads, building, tuning and measuring show how far they are and how long they still take; also on Start, and the list shows how many run. They go on when you close the page ([below](#work-in-the-background)).
- **Tools:** beside Qwen4 the front door, the switch **Tune and test while nobody asks** ([on by default](quiet-hours.md)), the context diet, embeddings, the mathematics tool and measuring; further down Muse and the other servers, and the hardware report, each with a line that says what it is.
- **Cluster:** several models behind one address. Each has **Load** or **Unload**; **More** has switch to it, keep it loaded and remove. **Start models on request** ([how](pools.md#models-on-request)): what waits for room, and why, then stands there.
- **Agents:** names with settings of their own at the cluster's address, for one or several people: add, switch off, remove; **Edit** opens the page **Settings** with the agent as the profile, where it has the sub-tabs Behaviour, Sampling, Limits, Rights, Context and JEPA & J-Space; what Qwen4 starts with is the profile **Engine start (shared)**, what every agent gets **Defaults for agents**. **Connect** gives one text to copy for a program, **API keys** saves, makes and removes keys ([how](pools.md#agents)).
- **FreeLLM:** the [free models of providers on the internet](freellm.md): switch each provider on, save, check or remove its key, start the proxy. Only
  when the page is opened on this PC.
- **JEPA:** everything about it here: what uses it, how far each part was tried, what is there on this PC, buttons to run it, and the chapters of these documents with the numbers, the open points and the papers.
  In the terminal: `bun-engine jepa`.

Also good to know:

- **All your devices show the same settings:** those with which Qwen4 was started last.
- **Updates with the tool:** the page is built from the tables of `bun-engine`. After `git pull` the running web server and an open page follow by themselves.
- **This PC only,** unless you install it with `--lan`. From another one: `ssh -L 8090:127.0.0.1:8090 USER@THIS-PC` there, then the same link.
- The part after `#` is the key: whoever has the link can start and stop servers, set their options and download models. Do not pass it on. A browser that opened the link once remembers the key; then `http://127.0.0.1:8090` is enough.
- **Checked** on 30 December 2026 in Chrome at the size of a phone and of a PC, dark and light, with stand-ins for the engine, the tuner and the cards. **Not checked:** a real card, a real download, a real phone.

### A model from a Hugging Face link

```bash
bun-engine hf https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF              # what is there, how big, what is here already
bun-engine get https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF --file UD-IQ2_S
bun-engine start qwen --model UD-IQ2_S                                       # for other owners: --model FILE, as "get" says at its end
bun-engine rusting tune --quick --model UD-IQ2_S
```

- **The link** may be the model's page, a folder or a file of it, or just `OWNER/REPO`. Only huggingface.co is asked. Without `--file` it takes UD-IQ3_XXS where there is one.
- **The n-gram table is fetched once:** 11.5 GB that nearly all builds of Qwen4 share. If it is here already, it is linked; if a repository does not have it, it comes from Unsloth.
- **Every file is checked** against the SHA-256 of Hugging Face; one with a wrong checksum is put aside as `FILE.wrong`. A stopped download goes on where it was. With `aria2c` it uses 16 connections, without it one.
- **Unsloth's Qwen4 files are kept at one revision** (`252c8a4e`, from before Unsloth replaced them on 28 December 2026). `bun-engine download UD-IQ3_XXS` (also `UD-IQ2_XXS`,
  `IQ2_S`, `IQ2_M`, `Q2_K_XL`, `IQ3_S`, `Q3_K_XL`, `IQ4_XS`, `Q4_K_XL`) and the page's setup take it and check size and SHA-256. A file that is here and differs is not
  overwritten: `download` says so and stops. A link without a revision (`get unsloth/Qwen4-35B-A3B-GGUF`, or a list from a link on the page) takes the newest instead. Whether
  our engines load the newer files is not checked, and two PCs that compute one model need the same one.
- **The maker has a newer version of a file that is here?** Then the page shows **Update**. In the terminal: `bun-engine get LINK --file BUILD --new`. The old file stays until the new one is complete and checked; without `--new` it stays altogether. Unsloth did this
  with its Qwen4 files on 28 December 2026: `bin/bun-engine get unsloth/Qwen4-35B-A3B-GGUF --file UD-IQ3_XXS --new` (17.3 GB; the n-gram table is the same).
- **Is it a Qwen4?** Hugging Face does not say it for every repository (not for SC117's, for example). Then the first 64 KB of the file tell, and if they cannot be read, its name.
- **What is picked is what is fetched and started.** The page's list shows the models on this PC, also those in the other folders where `start` looks, and below them those it can fetch. If only one model is here, that one is started.
- **Other models than Qwen4** can be fetched, but this page does not start them; `bun-engine start FILE.gguf` tries them on llama.cpp. A repository that wants you to accept terms first is fetched with [your own token](#hugging-face-login).

### Hugging Face login

Public files need none, and that is every model here but one: the voice [NeuTTS Mini 1](extras.md#speech-text-to-speech) is "gated", its owner wants terms accepted.

1. Open the model's page on huggingface.co, log in with your own account and accept the terms.
2. Make a token with **read** access at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens). A "fine-grained" one also needs "Read access to contents of all public gated repos you can access".
3. Save it: on the web page under **Models**, **Hugging Face login** (on the PC itself), or in a terminal:

```bash
bun-engine hf login                              # asks for the token and does not show it; checked before it is saved
bun-engine hf check neuphonic/neutts-mini-1      # is it accepted, and can this model be fetched
bun-engine hf logout                             # removes it from this PC (to end it for good: revoke it on huggingface.co)
```

- **Where it is:** where Hugging Face's own programs look (`~/.cache/huggingface/token`, or what `HF_HOME` / `HF_TOKEN_PATH` say), readable for your user only. One saved with `hf auth login` counts, too; the variable `HF_TOKEN` goes before the file, but the web page as a service does not see it.
- **Who gets it:** bun-engine asks without it first and sends it only to huggingface.co, only where that refuses without. Not to another server it redirects to, not to `HF_ENDPOINT`, never in an address, a command line or a log. Hugging Face's own library, which fetches the voices, reads the same file by itself.
- **From the home network** (`web install --lan`) the page does not take a token: the connection is not encrypted.
- **Tried with a stand-in for Hugging Face only**, not with an account on the real site.

### Work in the background

```bash
bun-engine job                                      # what runs, how far it is
bun-engine job start tune --restart -- --quick      # stops Qwen4, tunes, starts it again
bun-engine job stop work                            # what is done so far stays; the same job goes on from there
```

`job start` knows `setup` (model and engine), `download NAME-or-LINK`, `build`, `tune`, `pooltune`, `check`, `bench`, `load`, `math`, `formula`, `night`, `later`, and for JEPA `talk`, `talkcheck`, `mathbench`, `jepasteps`, `arm`.
One job at a time in each lane (`download`, `work`, `talk`, `night`, `later`), so a download and the tuner can run together. While a job needs the card, no model starts. Output: `job log LANE`.

### Always there: the dashboard as a systemd service

```bash
bin/bun-engine web install              # this PC only: http://127.0.0.1:8090
bin/bun-engine web install --lan        # also for the phone: http://THIS-PC:8090, with a QR code of the link
bin/bun-engine web                      # the link again
bin/bun-engine web uninstall
```

No root needed: it is a service of your user (`~/.config/systemd/user/bun-engine-web.service`; `web install --dry-run` shows it). Port and key stay the same.

- **It comes back by itself** after a crash and when you log in. Already when the PC starts: `sudo loginctl enable-linger $USER`; the command tries it and says if it is still missing.
- **The models are independent of it.** What you start from the page keeps running when the page restarts or crashes. A plain `stop` ends the models and leaves the page; `stop web` ends the page until the next start.
- **It starts models with the settings of the shell in which you installed it** (`PATH`, `CARDS`, `CUDA_PATH`, ...). Changed something, or updated Python or CUDA? Run `web install` again, with `--lan` if you had it.
- **A model that starts with the PC, too:**

  ```bash
  bin/bun-engine autostart qwen              # or on the page: Start with the PC. With options: autostart qwen --ctx 131072
  bin/bun-engine autostart off qwen
  ```

  It starts once after every start of the PC, not when only the page restarts, and a model you stopped stays stopped. If the PC goes down while the model loads, it is left out the next time, so that a crash cannot
  repeat itself forever; the page says so.
- **NixOS:** run it inside `nix-shell shell-rusting.nix`; the packages of that shell are then kept from the garbage collection. For the start without a login put this into `configuration.nix`,
  because otherwise a rebuild takes it away again if your `system.stateVersion` is [older than 25.11](https://code.ornl.gov/nix/nixpkgs/-/commit/7e0a5a65f4c64acfd6507e7110e6dc6c48232fc0):

  ```nix
  users.users.YOU.linger = true;
  networking.firewall.allowedTCPPorts = [ 8090 ];   # only with --lan
  ```

- **`--lan`:** only private addresses and a VPN such as Tailscale get in, and only with the key. But the connection is **not encrypted**: use it in your own network only. Other firewalls:
  `sudo ufw allow from 192.168.0.0/16 to any port 8090 proto tcp`. So that the address stays the same, let your router always give this PC the same one.
- **Checked** on 29 December 2026 with a real systemd 255 (Ubuntu, a user of its own, a stand-in as the model): crash, restart, update, another port, uninstall; the page in Chrome at the size of a phone. **Not checked:** NixOS, a restart of the PC (only imitated), a real phone.

### Where the live values come from

`status` and the page ask the engine itself, without changing anything in it. A server with keys tells nothing.

| Engine | Reading | Writing | Window |
|---|---|---|---|
| RustingStrata | tok/s, how much, how long still | tok/s | yes |
| Strata | only that it reads | tok/s | yes |
| llama.cpp | how much | tok/s | yes |

**Chat by chat:** the cluster's server counts the pieces of every streamed answer (about one token each) over the last 10 s, so it knows each chat's writing speed with every engine; an answer in one piece, or from a PC the server only passes it on to, has no speed.
The engines' own `/slots` add how far each chat has read (RustingStrata, llama.cpp) and, llama.cpp only, what each has written. Tried with stand-ins only, not on a real card or several PCs.

**"about" and "up to":** RustingStrata does not say how much of a prompt its cache already holds. If a chat goes on, the page takes the last one as known and says "about". In a test it said 90 where 122 tokens were new.
Read from the real RustingStrata (a tiny model, simulated card) and the real llama.cpp (a tiny model, CPU); Strata only with a stand-in.

[More about it](#bun-engine-start-stop-status-and-a-web-page)

### Statistics

The page **Statistics** and `bin/bun-engine stats` show every figure that the running servers give: RustingStrata `/api/stats`, `/metrics`, `/slots`, `/props`; llama.cpp `/slots`, `/props`, `/metrics` (only if it was started with `--metrics`); Strata `/status`, `/v1/status`; the pool `/v1/cluster`; the front door `/door`; and the numbers the tool keeps (graphics cards, context diet, Claude calls, embedding measurements). The page asks every 5 s while it is open and draws curves of what it saw since then.
No chat text and no key is shown: a new number shows by itself, a new text field only with its name. The page sends no key to a server, so one that wants a key says so and gives no figures. Tried with a stand-in only, not with a running engine.

## bun-engine: start, stop, status and a web page
[`bin/bun-engine`](../bin/bun-engine) is the one command line of the repo. `start` runs a server of the sections above in the background; build and
download first, as described there. It took over from `scripts/bantam.sh`, which is gone: the commands have the same names (only `model` is now
`split-model`), and `bun-engine help NAME` explains one. Tried with stand-ins only (`python3 tests/checks/cli_check.py`), and the background
servers also with llama-server and a tiny model on the CPU; not with a card or a real model file.
On NixOS run it inside `nix-shell`.

```bash
export PATH="$PWD/bin:$PATH"          # once per shell, in the repo
bun-engine start muse --ctx 16384     # check: "ready   : http://127.0.0.1:8080/v1"
bun-engine status                     # check: "muse   ready"
bun-engine logs muse -f               # the server's output; Ctrl-C ends only the watching
bun-engine stop                       # check: "muse   stopped"
```

| Command | What it does |
|---|---|
| `start muse\|qwen\|rusting\|deepseek\|minicpm-o\|other FILE\|bantam\|cluster\|ternary\|fpga\|embed\|speak\|voice\|duplex [options]` | starts and returns when the server answers; options as for `rusting run --muse`, `rusting run` (both names), `run`, `cluster`, `ternary run`, `fpga`, `embed`, `speak`, `voice` (`--lan`), `duplex`. `qwen` and `muse`: `--llama` takes llama.cpp, `--engine NAME` [another one](commands.md#which-engine-start-takes). `--port N`; `--no-wait` returns at once; `--dry-run` only prints the plan. `qwen` uses `runs/rusting/start-tuned.sh` of `rusting tune` if it is there and was tuned on this card; not with `--plain` |
| `start pool [--llama]` | all loaded models behind one address, port 8000 ([below](pools.md#hardware-pools-several-models)). `--llama`: this time Qwen4 on llama.cpp |
| `stop [NAME]` | ends the server and everything it started; without a name all of them, the web page too unless it is a service |
| `status [--json]` | state (`loading`, `ready`, `stopped`), address, process, running time, video memory |
| `logs [NAME] [-f] [-n N]` | the server's output, also after it ended |
| `logs all [-f] [-n N]` | the output of all models in one, with the name before each line. Each model of the pool has a log of its own (`runs/cli/pool-NAME.log`); `logs pool` shows them together |
| `get MODEL`, `get LINK [--file BUILD]`, `hf LINK` | fetch a model, also [from a Hugging Face link](#a-model-from-a-hugging-face-link); `hf`: only show what is there |
| `hf login`, `hf check`, `hf logout` | [your token of Hugging Face](#hugging-face-login), for models with terms |
| `job`, `job start KIND`, `job stop LANE`, `job log LANE` | [work in the background](#work-in-the-background): downloads, building, tuning, measuring |
| `jepa` | everything about JEPA here, and what is there on this PC |
| `web [--port N]` | the web page, port 8090 |
| `web install [--port N] [--lan]`, `web uninstall` | the web page as a [systemd service](#always-there-the-dashboard-as-a-systemd-service): always there; `--lan`: for the phone, too |
| `autostart NAME [options]`, `autostart off NAME` | this server starts with the PC; needs `web install` |
| `help [NAME]`, `help --json` | all commands, or more about one; `--json` is what the web page is built from |
| `strata`, `muse`, `run`, `cluster`, `download`, `build...`, `bench`, `measure`, ... | run in this terminal; `help` lists them all |

`muse` and `qwen` both use port 8080: run one of them, or give the second `--port`. State, logs and the web page's key are in `runs/cli/`.
Nothing starts by itself after a reboot, except the web page after [`web install`](#always-there-the-dashboard-as-a-systemd-service) and what you gave [`autostart`](#always-there-the-dashboard-as-a-systemd-service).

**Web page.** `bun-engine web` prints a link like `http://127.0.0.1:8090/#...`. [What it shows](#the-dashboard-web-page); its buttons run the commands of this tool. The part after `#` is the key: whoever has the link can start and stop servers and set their options, so do not pass it on.
The page listens on this PC only; from another one, run `ssh -L 8090:127.0.0.1:8090 USER@THIS-PC` there and open the same link (or `bin/bun-engine tunnel USER@THIS-PC`, which also carries the model, embeddings and [databases](vectors.md#from-home)). Servers started from
the page get the environment (`CARDS`, `Q4_HOST`, ...) of the shell that ran `bun-engine web`.

**Updates.** The page has no list of commands of its own: its servers, buttons and forms come from the tables in `scripts/cli/` (Qwen4's settings: `cli_qwen4.py`, JEPA: `cli_jepa.py`). A new option of `rusting run` shows up by itself ("More options"), and what does not go together is asked of the launcher. After an update
(`git pull`) the running web server takes over the new table, restarts itself in place if `scripts/web.py` changed, and an open page loads itself
again; the link stays the same. A web server started before 26 December 2026 cannot do that yet: `bun-engine stop web`, then `bun-engine web`, once.
A running pool server keeps its old code until it is stopped and started.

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
                   --no-prefill-cpu --keep-thinking --smooth --endless --chat-modes --drop-thinking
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
