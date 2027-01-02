"""bin/bun-engine: the help texts: the short list, "help --all", and more about single commands ("help COMMAND")."""

import json

from cli_base import die, say, SERVERS
from cli_engines import engine_usage, engine_word, ENGINE_WORDS, ENGINES, words_of
from cli_table import arg, cluster_alias, command, COMMANDS, opt, table, usage

ABOUT = "bun-engine: the command line of this repository: servers in the background, the pool, building, fetching and measuring."
NOTES = """Qwen4 and Muse run on RustingStrata; --llama puts them on llama.cpp (start, cluster add, cluster mode, start pool), --engine strata Qwen4 on Strata.
A request to the pool (port 8000) picks a model with "model". --engine can be left out for a model named muse or qwen... (qwen, qwen2, qwen-code). Several Qwen4 models run side by side, each with its own card; --quant and --label pick its files.
A model has to be there already (bun-engine download ..., "bun-engine rusting build"). State and logs are in runs/cli/.
CARDS, Q4_HOST, CUDA_VISIBLE_DEVICES and other variables of the shell count: "bun-engine help run" lists them."""

# "bun-engine help COMMAND"
MORE = {
    "llama": """build: the one llama.cpp (third_party/llama.cpp with patches/llama.cpp) into runs/llama.cpp, and the plugin for the boards.
Needs the CUDA toolkit; -DGGML_CUDA=OFF for a PC without one. Further words are cmake options. Both machines of --rpc need it.
Your own edits in third_party/llama.cpp are built and saved as a patch by themselves.
tune [cluster options]: starts the model with one setting after another, measures, keeps the fastest (expert placement, --mtp, CPU share, NUMA, --ub,
with / without --rpc).""",
    "split-model": """Splits the AitherZeal GGUF (MODEL) into the trunk file for Bantam: ~16 GB more disk space.""",
    "pack": """Experts-only DDR4 images for CARDS boards, into IMAGES.""",
    "run": """bun-engine run [bantam options]   same options as Bantam's run.sh: --ctx N --port P --dry-run -- llama args
bun-engine run --quant UD-IQ3_XXS [bantam options]   that model: experts on the boards as far as they fit, the other layers'
    experts in Bantam's GPU cache; no split-model / pack step
bun-engine run --quant UD-IQ3_XXS --mtp   also draft with the model's MTP head (speculative decoding), its experts on the boards
    too; MTP_N = drafted tokens per step (default 1)
bun-engine run --quant UD-IQ3_XXS --dflash   draft with a DFlash2 model; planned by "cluster" (--ctx default 16384)""",
    "download": """bun-engine download [QUANT]   ordinary Unsloth quant for Bantam (default UD-IQ3_XXS, ~28 GB with the n-gram table)
abliterated      Qwen4 that refuses less (by SC117, Apache 2.0): the GSQ-RCO IQ3_XXS file, 15.5 GB, checksum checked, and the n-gram table
                 (11.5 GB) unless one is on this PC already. abliterated-iq3s: 16.6 GB, abliterated-iq2s: 13.4 GB (2 bits).
                 Then "start rusting --model abliterated"; on two PCs "cluster --rusting OTHER_PC --model abliterated --download",
                 which fetches it on the other PC. Never run here
gsq-rco          the same kind of file with the weights unchanged, by ISTA-DASLab (Apache 2.0): GSQ-RCO IQ3_XXS, 15.5 GB, at a fixed revision,
                 used like "abliterated" ("--model gsq-rco"). Never run here
dflash2          a small draft model for "rusting run --dflash" and "cluster --dflash" (instead of --mtp)
vision           pictures for "start rusting": Qwen4's image reader (614 MB, checksum checked)
loops            two small adapters (47 MB, MIT) for "start rusting --loops 2" and "--loops 3"
embed            the embedding model of "embed"
NAME             a further embedding model or reranker, as "bun-engine embeddings" lists them (bge-m3, qwen3-4b, colbert, ...): license named,
                 checksum checked
rerank           a small reranker for "diet --rerank" and agents with "rerank" (about 640 MB, on the CPU)
deepseek         DeepSeek V4.1 Flash for "rusting run --deepseek": 214 GB, checksums checked
flash-next-iq2xs, flash-next-iq3xxs      Qwen3.8-Flash-Next GSQ-RCO (68 / 76 GB, FLASH_NEXT_DIR=/folder for another disk), checksums checked;
                 then "start other NAME". Never run here
minicpm-o        MiniCPM-o 5.5, text only, for "start minicpm-o": 21.2 GB, checksum checked, ask first. Never run here
voice                                   the ear and the German voice of "voice" (555 MB)
neutts, neutts-clone, neutts-japanese   the model of "speak" (terms to accept on Hugging Face), cloning, Japanese
muse, muse-dflash    Muse Glimmer 1.5 30B, ternary hybrid (11.7 GB) / its draft model (1.9 GB)
muse-ternary, muse-q4k    all-ternary (8.8 GB, much lower quality) / Q4_K for the boards (15.7 GB)
muse-iq3         IQ3_XXS (11.1 GB, checksum checked), fits one 12 GB card whole; use it with MUSE_MODEL=...
                 (a file you already have: download muse-iq3 --verify-only [FILE])
muse-glimmer15   for "glimmer15 build" and "muse --glimmer15"
muse-fast        for the most tok/s on one 12 GB card: a smaller IQ3_XXS (12.6 GB) and a small DFlash2 draft model (0.9 GB),
                 checksums checked; then "muse --fast" (docs/muse.md)""",
    "layers": """bun-engine layers [QUANT]   which of its expert layers go to the CARDS boards""",
    "cluster run": """bun-engine cluster run [--users N] [--dry-run]    the standard once "cluster pcs" names other PCs: Qwen4 over them with RustingStrata
    ("start cluster" does the same while the pool file has no model)
bun-engine cluster --rusting [USER@]OTHER_PC [--users N] [--dry-run]    the same with a PC named here: each computes a part of the layers,
    with two chats or more (by itself 4) both at the same time. The model is on the other PC, everything goes through SSH
bun-engine cluster run --llama [--rpc HOST:PORT] [--ctx N] [--mtp] [--dflash] [--dry-run]   llama.cpp: several GPUs + the boards for one model,
    e.g. RTX 2060 + GTX 1660 + 1 FPGA; QUANT_NAME picks the quant (default UD-IQ3_XXS), CLUSTER_MODEL another file. Also what runs without "cluster pcs"
bun-engine cluster --deepseek [USER@]OTHER_PC [--dir DIR] [--dry-run]   DeepSeek V4.1 Flash the same way ("bun-engine cluster --rusting --help")""",
    "worker": """On the second machine: lend its GPU. No login, no encryption: trusted LAN only. ADDRESS is this machine's LAN address,
PORT 50052. Needs "build".""",
    "bench": """bun-engine bench [URL] [--fill N] [--runs N] [--german] [--json FILE]   tok/s of the running server; --fill: after a prompt
    of about N tokens
bun-engine bench URL --users N     N requests at once: speed of each one and in total
bun-engine bench URL --with URL2   each server alone, then both at once: how much they slow each other down
bun-engine bench --load [--model NAME]   the work of "cluster tune" to the running pool or server, and its three figures (docs/pools.md)""",
    "fpga": """build -DBUN_ENGINE_CUDA=ON: with an NVIDIA card in its pool (docs/gpu-pool.md). run needs the AitherZeal model and 32 GB of RAM (docs/server.md).
Setting up a board, in this order: plan, rank (optional), pack, tune (scripts/launchers/board.py -h).""",
    "glimmer15": """First "nix-shell shell-glimmer.nix" (CUDA 13), then build, "download muse-glimmer15" and "start muse --glimmer15" (docs/muse.md).""",
    "strata": """Qwen4 on it: "start qwen --engine strata" or "start strata"; the slower cards hold experts (bun-engine strata -h, docs/strata.md).
lookup: drafts from project files and earlier requests (docs/lookup.md)""",
    "rusting": """load takes a minute or two, while a server runs. calibrate is not needed for tune.
run --fast, --bridge, --specfit: more drafts, not measured; "measure rusting" compares them;
run --loops 2: every token twice through the middle layers, shorter thinking for less tok/s; "download loops" first;
run --cards all: one model on every card, as "start rusting --gpu all"; one on each: "cluster mode per-card --engine rusting"
(bun-engine rusting -h: every option)""",
    "embed": """bun-engine embed [--gpu N] [--port 8081]   embeddings (OpenAI /v1/embeddings) from a small model, on the CPU by default
("download embed" first; llama-server options go behind "--"; EMBED_MODEL = another file)
--model NAME     another model of "bun-engine embeddings", or a .gguf file of yours in models/embed, models/rerank, models/multivector
--engine st --gpu N: Sentence Transformers in place of llama.cpp (first: embed --engine st --setup [--flash]); qwen3-0.6b and qwen3-4b
--threads N, --batch N, --parallel N   as "embeddings tune" keeps them by itself (with --gpu N: what it kept for that card)""",
    "voice": """bun-engine voice setup | measure | save, start voice [--engine URL] [--voice auto|thorsten|neutts|neutts-mini] [--language de] [--lan] [--rest MINUTES]
"voice save --tts neutts-mini ..." (or the web page "Voice") keeps settings; they are the standard from then on.
talk with the model that runs: a page with the microphone at http://127.0.0.1:8083. Hearing (Parakeet) and speaking (Thorsten, or the voices of "speak") run on
the CPU and take nothing of the card. --lan: for the phone, too, over https. First: "voice setup", "download voice" (bun-engine voice -h)""",
    "duplex": """bun-engine start duplex [--engine URL] [--port 8084] [--pause SECONDS] [--language de] [--tts ...]; stop duplex, logs duplex
a WebSocket at ws://127.0.0.1:8084/v1/realtime in the protocol of OpenAI's Realtime API, for programs that speak it; talking over the answer ends it.
It hears and speaks with the parts of "voice" on the CPU (first: "voice setup", "download voice"), and the running model writes. This PC only, off until
started (bun-engine duplex -h; docs/extras.md)""",
    "speak": """bun-engine speak setup | measure, speak [--port 8082] [--language de] [--voice NAME]   text to speech (NeuTTS Mini 1) on
the CPU, OpenAI /v1/audio/speech on this PC only (bun-engine speak -h; first: "speak setup", "download neutts")""",
    "math": """bun-engine math setup | integrate | derive | solve | ode | limit | series | sum | simplify | check | value | formula | connect
mathematics that is checked: SymPy calculates, Func-JEPA proposes where SymPy is stuck, SymPy checks the proposal; on the CPU, for you and as a
tool for Qwen4 ("math connect"; bun-engine math -h; docs/extras.md)""",
    "diet": """bun-engine diet [--on [USER@]PC[:DIR]] [--url http://127.0.0.1:8000/v1] [--budget 16384] [--share 25] [--port 8088]
What a search found goes along with every question, also in short chats (--only-near: only what is near enough); --vector-share PCT sizes all of it as a
part of the model's context window ("bun-engine sources inserted": how much the last request got).
A server between a program and its model: of a chat longer than --budget tokens the model gets the latest messages, and older passages that the
embedding model finds, which always fill --share per cent. --on: embedding model and database on that PC. --recall: the model can ask for text that was
left out, and the diet answers it itself. Each off unless asked for: --trim [N] shortens long tool results, --memory keeps your chats on this PC (NOT
ENCRYPTED) and puts what fits in front of a question, --tool-repair mends tool calls, --rerank orders what was found (bun-engine diet -h; docs/long-chats.md)""",
    "sources": """bun-engine sources add NAME [--url http://127.0.0.1:PORT/search [--least X]] | list | on NAME | off NAME | key NAME | remove NAME | forget
bun-engine sources chats list | show ID | delete ID | forget: the chats that "--memory" keeps on this PC, not encrypted
bun-engine sources show NAME [--doc D] | put NAME FILE... | drop NAME --doc D | search NAME WORDS | set NAME --hits N --least X --tokens N --vectors int8|binary|full | renew NAME
A database of embeddings for your tools: also the web page "Embeddings", and search and JEPA over HTTP (docs/vectors.md).
Your own tools' text. A tool pushes it to the running diet (POST /v1/sources/NAME with the key that "add" prints), or it is asked at its URL.
What fits a question goes in front of it: "bun-engine start diet --url http://127.0.0.1:8080/v1", and your program talks to port 8088. Also
"cluster talk" (docs/extras.md#your-own-sources)""",
    "thoughts": """bun-engine thoughts [--port 8093] [--engine http://127.0.0.1:8080] [--act] [--similar 0.92] [--times 4] [--window 25]
Thinking that comes back to the same thought in new words. In front of a model that runs, with "start embed" for the meanings. Without --act it only
counts (GET /thoughts, logs thoughts); with it such thinking ends and the answer is asked for, the thinking closed at once (bun-engine thoughts -h)""",
    "heads": """bun-engine heads [status|off|on] [--model FILE] [--layer N] [--heads 9,12]
Heads 9 and 12 of Qwen4's last layer set to zero in the model file, which one user reported to end runaway thinking above 187K tokens (one session, not
measured). The old bytes are kept beside the file; "heads on" puts them back. Stop the engine first (bun-engine heads -h)""",
    "door": """bun-engine door [--port 8092] [--engine http://127.0.0.1:8080] [--wait 300] [--keep-effort]
A server in front of the engine. While the engine loads, restarts or is being tuned, a request waits there instead of failing, --wait seconds at most.
"start door" leads to the cluster's port (8000) by itself while the cluster runs, or is set up with "cluster pcs" and nothing else runs on 8080.
GET /door says how long nobody has asked for anything; "later" and "night" go by it. --keep-effort (off): a chat keeps its first reasoning effort,
so that the engine does not read it again (bun-engine door -h; docs/quiet-hours.md)""",
    "preserve": """bun-engine preserve | preserve on|off|auto [N]
Does the model go on seeing its thinking of earlier turns? For one chat, from its next message on. The same in the chat itself: a line "#preserve off".
Needs the front door ("start door"), with your program behind it (bun-engine preserve -h; docs/long-chats.md)""",
    "later": """bun-engine later "TASK" [--file F] | list | show N | drop N | run [--quiet 120] [--stay] [--at-once N] [--model NAME]
Tasks for the model that run only after --quiet seconds in which nobody asked, and end at once when somebody does. Needs the front door ("start door").
Only text is written: no commands, no changed files (bun-engine later -h; docs/quiet-hours.md)""",
    "night": """bun-engine night [--tests] [--quiet 30] [--minutes 20] [--no-lossy] [--dry-run] [-- options of "rusting tune"]
After --quiet minutes in which nobody asked: stops the server, tunes for --minutes, starts it again with the same options. With --tests, when everything is
tried: idletest, fieldtest, featuretest and cardtest. A request at the front door ("start door") ends it at once and waits there for the server.
With the cluster and a model over several PCs: "idletest cluster" first, then "cluster tune" in slices; fieldtest, featuretest and cardtest only if the model
file is on this PC (bun-engine night -h; docs/quiet-hours.md)
ANSWERS CAN DIFFER: the tuning runs with "--lossy", which also takes settings that change answers, where faster. --no-lossy: without them.""",
    "nightshift": """bun-engine nightshift [on | off | auto | lossy on | lossy off]   the switch for "night --tests" by itself: on until you say off. While it is on, the web page's server starts
it when Qwen4 or the cluster runs behind the front door, once for each commit; "auto" is what the page asks every minute (docs/quiet-hours.md)
ANSWERS CAN DIFFER: its tuning also takes settings that change answers, where faster. "nightshift lossy off": without them.""",
    "trunk4": """bun-engine trunk4 [--dry-run]   the model with the big matrices outside the experts at 4 bits, to judge the quality on
the GPUs before step 8 of the new FPGA core (issue #61) is built on it (bun-engine trunk4 -h)""",
    "ternary": """bun-engine ternary list | check | build | download | run   ternary GGUF models from Hugging Face (docs/ternary.md)""",
    "muse": """bun-engine muse [--ctx N] [--users N] [--dflash] [--fast] [--draft-alpha A] [--lookup DIR] [--mmproj FILE] [--dry-run]
Muse Glimmer 1.5 30B, a dense model without experts, so the boards take whole feed-forward layers that do not fit the GPUs
(docs/muse.md; needs build; MUSE_MODEL = another file). --strata: with Strata's Muse engine instead, after
"strata setup --muse". --glimmer15: the Muse engine of a Strata fork (scripts/launchers/glimmer15.py).""",
    "serve": """bun-engine serve --users N [cluster options]   several people at the same time, everybody with the same share of the speed
(--muse: Muse Glimmer instead of Qwen4, with muse options)""",
    "users": """bun-engine users add NAME | remove NAME | list   the keys for "serve" (scripts/servers/users.py)""",
    "fieldtest": """bun-engine fieldtest [--short] [--list] [--fresh] [-- options of "rusting run"]   measures RustingStrata on this card: as it starts, beside
Strata if that is set up, how busy the PC is, then "rusting tune --quick" and the tuned engine. About two hours, --short half an hour; it can be stopped and
goes on. Writes runs/fieldtest/REPORT.md to send back. Sends and downloads nothing (benchmarks/fieldtest.py)""",
    "cardtest": """bun-engine cardtest [--list] [--only ID,ID] [--fresh] [--pc me@laptop] [-- options of "rusting run"]   the open points that need a graphics card,
as tests with a time limit each: passed, failed, measured or skipped with the reason. Goes on where it stopped, repeats nothing before an update. Writes
runs/cardtest/REPORT.md on this PC only; downloads and builds nothing (benchmarks/cardtest.py)""",
    "idletest": """bun-engine idletest [cluster [--not-here] [[USER@]PC ...]] [--minutes N] [--every S] [--url URL]   what of the hardware nobody uses while the
model runs: card power, video memory, CPU, RAM, SSD, network; only watches, sends no request. cluster (or pool): every PC of it, the others through SSH,
also the PCs over which one model is split ("cluster pcs").
Writes runs/idletest/REPORT.md or REPORT-pool.md (benchmarks/idletest.py)""",
    "featuretest": """bun-engine featuretest [--short] [--list] [--only NAME,NAME] [--soak MINUTES] [--pc me@laptop] [--fresh] [-- options of "rusting run"]
Uses every special feature with the real model and looks whether it works: endless chats, the context diet, chats on the SSD, loops, several people, the front
door, reading ahead, mathematics, JEPA, other ways to draft, two PCs, an hour of mixed work. Six to twelve hours, --short about two; it can be stopped and goes
on. Writes runs/featuretest/REPORT.md and featuretest-logs.tar.gz to send back. Sends and downloads nothing (benchmarks/featuretest.py)""",
    "measure": """bun-engine measure muse | qwen | rusting [--lookup DIR] [--list]   all measuring steps in one go, report in
runs/measure/""",
    "lora": """bun-engine lora prepare | train | convert | check | fit | merge | on | off | compare   a LoRA adapter for Qwen4: train it on
a large GPU, switch it on a llama-server, or work it into a copy of the model for Strata (docs/lora.md)""",
    "share": """bun-engine share run | status | pause [MINUTES] | resume | play COMMAND | unit   on a PC that is also used for games: the model runs
only while the card is free, and ends as soon as a game wants it (scripts/servers/share.py; bun-engine share -h). In the background: "start share".
On the PC with the pool: bun-engine cluster remote qwen http://ADDRESS:8100""",
    "pool up": """Several models at once, each on its own GPUs, boards and cores, in this terminal (scripts/pool/pools.py);
"start pool" does the same in the background. --llama: this time on llama.cpp, the file stays as it is.""",
    "pool add": """Qwen4 and Muse run on RustingStrata ("bun-engine rusting build" first), Qwen4 with what "rusting tune" found if you give no options of
your own. --llama: on llama.cpp ("bun-engine llama build" first), which can share a card with another model (--vram). --engine strata: Qwen4 on Strata.
Muse on RustingStrata: one answer at a time, without temperature, shown when it is complete, and slower the longer the chat gets, because the CPU
computes its attention. An option that only llama.cpp's Muse has (--vram, --boards, -- --fast, ...) puts it there.""",
    "dual": """bun-engine dual [cluster options]   two independent servers: the GPUs on port 8080, CARDS boards with AitherZeal on 8081;
for two requests at a time, one chat does not get faster (scripts/launchers/dual.py)""",
    "cpu-speed": """GB/s of Q4_K weights that the CPU works through: how much of the boards' work it can share.""",
    "update": """"git pull", then "ENGINE build" for every engine that is built on this PC, or for those you name. RustingStrata and llama.cpp are built beside
what runs, and code and programs move only if every one of those builds works and starts (a PC with changes of its own: in place, as before).
It asks nothing. Another version of an engine is taken only with --new-engine, else it changes nothing and ends with 3.
A GitHub job offers new versions of RustingStrata as a pull request (scripts/update_engine.py).""",
    "autoupdate": """bun-engine autoupdate [on | off | auto | run | watch]   updates that come by themselves: off until you say on. The web page's server, or a
small process beside every server started here, looks once an hour and, at most once a day, takes the newest release that passed the checks, if nothing is in
use: no request, job, game or load on the card. Unused servers are started again afterwards. Never another version of an engine (docs/install.md)""",
    "releases": """bun-engine releases [on | off]   RustingStrata from this repository's GitHub release instead of compiling it: off unless you say on. It needs "gh" with
your login on one PC, which hands the program to your others through SSH; bun-engine keeps no token (docs/install.md)""",
}
ENVIRONMENT = """Variables: MODEL (AitherZeal GGUF), CARDS (boards; default: all bound to vfio-pci, 0 = experts on the CPU), HOTNESS,
CPU_EXPERTS (AitherZeal, one board: at least so many of the 8 experts per layer on the CPU, default 4), CPU_SHARE (UD quants: how much
of the expert rows the CPU may take when the boards are full, default 0.5; 0 = none), CPU_BW (GB/s of the CPU on Q4_K rows; default:
measured at the start; 0 = the CPU takes only what the boards cannot hold), IMAGES, THREADS (CPU threads of the expert path),
Q4_BIN, Q4_MODELS, Q4_HOST, Q4_DISPLAY_MIB."""

SHORT = """  bun-engine status               what runs, what is installed, what limits this PC (also plain "bun-engine")
  bun-engine get [MODEL]          download and prepare; asks first. Without MODEL: the list. Also: get LINK of Hugging Face ("hf LINK" shows what is there)
  bun-engine start [MODEL...]     the API of each model; without MODEL: the web page
  bun-engine stop [MODEL...]      without MODEL: everything
  bun-engine web install          the web page always there, also after a restart of the PC; --lan: for the phone, too
  bun-engine autostart MODEL      this model starts with the PC, too; "autostart off MODEL": no longer
  bun-engine logs [MODEL] [-f]    its output; "logs all": all models in one
  bun-engine job                  work in the background: job start setup | download | build | tune | ..., job stop, job log
  bun-engine bench [MODEL]        tok/s; --report: all measuring steps; --tune: keep the fastest settings; --check: same answers?
  bun-engine ENGINE build         compile an engine: rusting (the standard), llama, strata, fpga, glimmer15; also run, tune, check ("help rusting")
  bun-engine cluster ...          which models run where: add, load, unload, swap, remove, plan, mode ("help cluster"; "pool" is the same)
  bun-engine cluster pcs me@laptop me@gaming   one Qwen4 over several PCs, its layers divided (RPC); the first has the model files
  bun-engine cluster auto on          a request for a model that does not run starts it, as soon as there is room
  bun-engine cluster agent NAME [--model M] [--user PERSON] [--system TEXT] ...   a name with settings of its own; cluster agents --for anna,ben: two for each
  bun-engine cluster chats auto|N     how many chats each Qwen4 of the pool answers at once (auto: 2, up to 4 on a card above 8 GB; one model over PCs: 4)
  bun-engine cluster remote qwen URL another PC's card answers first while nobody plays there (there: bun-engine start share)
  bun-engine cluster tune         the fastest settings for the one model over all PCs; copies: cluster tune NAME=USER@PC ...
  bun-engine cluster tune --lossy   also settings with which answers can differ (also: "rusting tune --lossy"); the result says which
  bun-engine cluster talk TOPIC      two Qwen4 talk with each other, JEPA listens in between
  bun-engine swarm TASK              several small models instead of one: router, workers, judge (off until the pool file has "swarm"; docs/swarm.md)
  bun-engine jepa                 everything about JEPA here
  bun-engine jepa bench           do the sources that JEPA orders give better hits? Made-up sources, against a running server
  bun-engine jspace               J-Space (the J-Lens): what is there; also jspace convert LENS.pt, jspace read TEXT
  bun-engine freellm              free models on the internet, off until you switch a provider on; WHAT IS ASKED THERE LEAVES THIS PC (docs/freellm.md)

MODEL: qwen, muse, deepseek, minicpm-o, embed, embed-bge-m3 and the other embed-... servers, rerank, speak, voice, duplex, aitherzeal or a GGUF file.
start: --ctx N, --port N, --fast (muse: a smaller 3-bit file with drafting; qwen: smaller KV cache and more drafts, answers can differ), --gpu N,
--users N, --keys FILE, --lora FILE (qwen), --engine NAME, --foreground, --dry-run,
the engine's own behind "--". Without --engine it is the one that was faster in "bench MODEL --report".
"bun-engine help --all": the older commands, which still work."""


def help_text(full=True):
    lines = [ABOUT, ""]
    if not full:
        return "\n".join(lines + [SHORT])
    for c in COMMANDS:
        if c["extra"] != "all":
            lines += ["  " + usage(c), "      " + c["help"]]
    lines += ["", "Servers:"] + ["  %-7s port %d  %s" % (n, s["port"], s["help"]) for n, s in SERVERS.items()]
    lines += ["", "Engines, all with the same words (\"bun-engine build ENGINE\" is the same as \"bun-engine ENGINE build\"):"] + ["  %-16s %s" % (n, words_of(n)) for n in ENGINES]
    lines += ["", "In this terminal; what follows goes on as it is (\"bun-engine help COMMAND\" says more):"]
    lines += ["  %-16s %s" % (" ".join(c["words"]), c["help"]) for c in COMMANDS if c["extra"] == "all" and c["words"][0] not in ENGINES]
    return "\n".join(lines + ["", NOTES])


@command("help", "this text; help COMMAND: more about one (--json: the commands as the web page reads them)",
         args=[arg("COMMAND", required=False, many=True)], options=[opt("json", label="as JSON"), opt("all", label="every command")], web=False)
def show_help(names, got, extra):
    if "json" in got:
        return say(json.dumps(table()))
    if not names:
        return say(help_text("all" in got))
    words = cluster_alias(["pool" if n == "pools" else engine_word(n) or n for n in names])
    if words[0] in ENGINE_WORDS and words[1:] and engine_word(words[1]):
        words = [engine_word(words[1])]
    elif words[0] in ENGINES:
        words = words[:1]  # "help rusting build": the word is in the list
    found = [c for c in COMMANDS if c["words"][:len(words)] == words]
    if not found:
        die("no such command: %s" % " ".join(names))
    for c in found:
        more = MORE.get(" ".join(c["words"]))
        if c["words"][0] in ENGINES:
            say("\n".join([engine_usage(c["words"][0])] + (["", more] if more else [])))
            continue
        say("\n".join([usage(c), "    " + c["help"]] + (["", more] if more else [])))
    if found[0]["extra"] == "all":
        say("\n" + ENVIRONMENT)
