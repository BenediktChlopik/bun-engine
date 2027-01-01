"""bin/bun-engine: Qwen4's features in plain words, for the web page. "help --json" hands this table out, and the page is drawn from it. It holds
the words of the page; what "rusting run" takes is in scripts/launchers/rusting_table.py. A new option there shows up on the page by itself (tab
"More options"), and what does not go together is asked of the launcher (cli_qwen4_rules.py). A row here gives an option better words and a place.
tests/checks/qwen4_page_check.py compares the two: every option named here has to exist.

A feature is a list of choices, a switch or a value (the pages "Our switches" and these building blocks: cli_qwen4_switches.py):
  id, label, help    what the page shows. The help says what it is good for, and what it costs
  choices            [{"id", "label", "words", "help", "no", "needs"}]; the first one is the usual setting, without words
  words              of a switch: what it adds to "start qwen"
  flag, unit, hint, form   of a value: its option, and what is allowed (a regular expression)
  after              its words are for the engine itself and go behind "--"
  no                 of the tuner's settings only: ids that it does not go together with. Of the others the launcher says it (cli_qwen4_rules.py)
  needs              one of EXTRAS that has to be there
  every              also for Qwen4 on another engine (Strata, llama.cpp); the others are for RustingStrata only
  llama              also for Qwen4 on llama.cpp
  pc                 also for Qwen4 on two PCs
  tune               the tuner gets it too
  rare               behind "More"
  sets               its words are "--set NAME=VALUE": with a second PC they go behind "--", to "rusting run" there
  prefix             of a value: what stands before it in the word, "NAME=" """

import os

import ports
from cli_base import ROOT, RUSTING, qwen4_files
from cli_build import dflash_file, env
from cli_diet_fields import DIET_FIELDS
from cli_qwen4_rules import page_groups
from cli_qwen4_switches import choice, OURS_PAGES, pick, switch, value


SPEED = [
    pick("drafts", "Guess words ahead", "The engine guesses the next words and checks them, which is faster than writing one by one. The answers stay the same.",
         choice("", "Automatic", "One word ahead on cards below 24 GB."),
         choice("text", "From repeated text", "Longer guesses where the answer repeats the chat, as when it edits code. Not measured yet.", ["--bridge"]),
         choice("sure", "Up to three, while it is sure", "Guesses on only while the last guess was at least 50 % likely. In Strata this took an RTX 3060 from 61 to 71-86 tok/s; not measured here.", ["--draft-min-p", "0.5"]),
         choice("pays", "Up to four, while it pays off", "Works out in each step how many guesses are worth checking. Not measured yet.", ["--specfit"]),
         choice("dflash", "With a small second model", "DFlash2 guesses up to seven words at once. Made for one chat on one card; it needs room there.", ["--dflash"], needs="dflash2"),
         choice("skip", "By Qwen4 itself, with fewer layers", "Leaves out layers 20 to 35 while it guesses. Never run on a card.", ["--draft-skip", "20-35"]),
         choice("none", "Off", "For comparing.", ["--mtp", "0"])),
    value("lookup", "Guess from your project", "Also guesses words from the text files of a folder and from earlier replies. The text stays unencrypted on this PC. 1 MB at most, about 150 MB of RAM. Never run on a card.",
          "--lookup", r"[^\s].{0,300}", "~/code/my-project"),
    value("lookuptext", "Guess from these files", "The same from files you name, such as logs of earlier runs.", "--lookup-text", r"[^\s].{0,300}", "~/notes.txt", rare=True),
    switch("lookupsession", "Guess from earlier replies", "What replies taught it, kept on this PC.", "--lookup-session"),
    switch("fast", "Fast mode", "Smaller memory for the chat, and guesses from repeated text. Answers can differ slightly. Not measured yet.", "--fast"),
    switch("gpureads", "Only the card reads prompts", "Usually the processor helps, so that it does not idle. Without its help the same question gives the same answer again.", "--no-prefill-cpu", rare=True),
    switch("anybuild", "Use the build for every processor", "On one PC (i5-10400) it wrote 22 % faster than the build made for that processor. Needs: rusting build --any-cpu.", "--build", "any", needs="anybuild", rare=True),
]
LONG = [
    pick("window", "Window", "How much text a chat can hold. A long window lies in the RAM and fills up only as the chat grows.",
         choice("", "256K tokens", "The largest one, and the usual setting."),
         *(choice(str(n), "%dK tokens" % (n // 1024), "", ["--ctx", str(n)]) for n in (131072, 65536, 32768)), every=True, pc=True, tune=True),
    switch("smooth", "All-day mode", "For a PC that runs all day: chats are kept on the SSD (8 GB, unencrypted), may grow longer than the window, and leave the RAM after ten minutes without a question.", "--smooth"),
    value("shelf", "Keep chats on the SSD", "After a restart an old chat goes on without being read again. The files are unencrypted and readable for your user only.", "--shelf", r"\d{1,3}(\.\d+)?", "8", "GB"),
    switch("endless", "Chats longer than the window", "When the window is three quarters full, the least used words are dropped. The model no longer knows them.", "--endless", pc=True),
    pick("kv", "Precision of the chat memory", "Fewer bits take less room.",
         choice("", "Automatic", "8 bits; 4 bits on a small card with less than 24 GB of RAM."),
         *(choice(x, label, "", ["--kv", x]) for x, label in (("q4", "4 bits"), ("q8", "8 bits"), ("f16", "16 bits"))), pc=True, rare=True),
    pick("kvhost", "Place of the chat memory", "On the card it is faster, but leaves less room for the model.",
         choice("", "Automatic", "In the RAM on cards of 8 GB or less."), choice("all", "In the RAM", "", ["--kv-host", "all"]), choice("none", "On the card", "", ["--kv-host", "none"]), rare=True),
]
THINKING = [
    pick("effort", "How long it thinks", "Holds for every question that does not ask for something else. Less thinking is the surest way to a quicker answer.",
         choice("", "As the program asks"), choice("none", "Not at all", "", ["--reasoning-effort", "none"]), choice("low", "Short", "", ["--reasoning-effort", "low"]),
         choice("medium", "Medium", "", ["--reasoning-effort", "medium"]), choice("high", "Long", "", ["--reasoning-effort", "high"]), after=True),
    value("budget", "Stop thinking after", "Closes the thinking after so many tokens, and the answer begins.", "--thinking-budget", r"\d{2,6}", "4000", "tokens", after=True),
    pick("guard", "When it goes round in circles", "Watches for replies that repeat themselves and for agents that make the same call again and again.",
         choice("", "Only write it to the log", "Changes no answer."), choice("act", "Stop it", "Closes thinking that repeats itself, ends the answer, refuses a call that brought the same result three times.", ["--loop-guard", "act"]),
         choice("redraw", "Start the thought again", "Looping thinking first starts again another way.", ["--loop-guard", "redraw"]),
         choice("note", "Stop it and tell the model", "The model also reads that its calls go in circles.", ["--loop-guard", "act,note"]),
         choice("end", "Stop it, and end endless agents", "After twice as many rounds the server answers itself.", ["--loop-guard", "act,note,end"]), choice("off", "Do not look", "", ["--loop-guard", "off"])),
    pick("trim", "Thinking that looped", "Earlier thinking that went in circles is left out when the model reads the chat again, so that the next thought does not loop as well (loop guard v2 of clothespin). Answers change. Not measured here. On llama.cpp it is a chat template.",
         choice("", "Hide it"), choice("off", "Show it as it was", "", ["--trim-loops", "off"]), pc=True, llama=True),
    pick("earlier", "Earlier thinking in a chat", "Whether the model sees again what it thought before. For one chat only: write #preserve on or #preserve off in it (needs the front door, below).",
         choice("", "As the program sends it"), choice("keep", "Always keep it", "Qwen4 is made for that. It takes room in the window.", ["--keep-thinking"]),
         choice("drop", "Drop it", "Saves window. The model no longer knows it.", ["--drop-thinking"])),
    pick("loops", "Think in more rounds", "Looped-Qwen4 sends every word several times through the middle layers. Others measured 24 % (2) and 40 % (3) less speed on an RTX 4070 Ti.",
         choice("", "Off"), choice("2", "2 rounds", "", ["--loops", "2"], needs="loops"), choice("3", "3 rounds", "", ["--loops", "3"], needs="loops")),
    value("countterm", "Against loops of short lines", "A penalty from 0 to 5; 1 is a guess.", "--count-term", r"[0-5](\.\d+)?", "1", rare=True),
]
PICTURES = [
    pick("vision", "Pictures in the chat", "Send screenshots and photos along with a question. The reader is loaded only while a picture is read.",
         choice("", "On, once the reader is here", needs="vision"), choice("off", "Off", "", ["--vision", "off"])),
]
PEOPLE = [
    pick("users", "Chats at the same time", "They share the speed, and nobody waits for the end of another answer. Each chat has the whole window, so long chats need more RAM. With a second PC \"One\" leaves the cluster's own number, 4.",
         choice("", "One"), *(choice(n, n, "", ["--users", n]) for n in ("2", "4", "8")), pc=True, every=True),
]
CARDS = [
    pick("cards", "Graphics cards", "Several cards share one model, each with a part of its layers.", choice("", "Automatic", "Free cards join by themselves."), source="cards", tune=True),
    value("split", "Share of each card", "In percent, in the order of the cards. Only with several cards.", "--split", r"\d{1,3}(,\d{1,3})+", "40,60", "%", rare=True, pc=True, wants="cards:many"),
    value("pc", "A second PC", "Both PCs share the model. The other one has the model files and is reached through SSH without a password.", "--rusting", r"([\w.-]+@)?[\w.-]+", "me@laptop", server="cluster", pc=True),
    value("thirdpc", "A third PC", "Computes layers in the middle, for example a gaming PC. It needs this repository; without the model's files it reads its share over the network (sshfs). While a game runs there the cluster starts without it. Never run on real PCs.",
          "--helper", r"([\w.-]+@)?[\w.-]+", "me@gaming", server="cluster", pc=True, wants="pc"),
    switch("handover", "Read together, write on the second PC", "All PCs read a long prompt at the same time, then the second PC writes alone, as fast as by itself. Put the fastest card there. Where its card and free RAM cannot hold the model, this is left off and the start says why. A game on it stops answers.",
           "--hand-over", server="cluster", pc=True, wants="pc"),
    pick("boards", "FPGA boards", "Boards compute expert layers in place of the processor. Answers change a little.",
         choice("", "None"), *(choice(n, n, "", ["--boards", n]) for n in ("1", "2", "3", "4")), rare=True),
]
ENGINE = [
    pick("engine", "Engine", "What runs Qwen4.", choice("", "RustingStrata", "The standard. All of the settings on this page are made for it."), choice("strata", "Strata", "", ["--engine", "strata"]),
         choice("llama", "llama.cpp", "", ["--engine", "llama.cpp"]), every=True),
    switch("plain", "Without our changes", "If it does not start otherwise, or to compare.", "--plain"),
    pick("chunk", "Tokens of a prompt read at once", "Larger pieces read faster and need more room on the card. The tuner finds the best one.",
         choice("", "Automatic"), *(choice(n, "growing" if n == "dynamic" else n, "", ["--chunk", n]) for n in ("512", "1024", "2048", "4096", "dynamic")), rare=True),
    pick("ple", "n-gram table", "A part of Qwen4, 11.5 GB, that is looked up for every word.", choice("", "Automatic"), choice("disk", "On the SSD", "", ["--ple-rows", "disk"]), choice("ram", "In the RAM", "", ["--ple-rows", "ram"]), rare=True),
    value("threads", "Processor threads", "The tuner finds the best number.", "--threads", r"\d{1,3}", "6", rare=True),
    value("margin", "Room to leave on the card", "For other programs.", "--vram-margin", r"\d{1,5}", "300", "MB", rare=True),
    value("short", "Read word by word below", "Shorter prompts are not read in pieces.", "--short", r"\d{1,5}", "32", "tokens", rare=True),
    value("tailskip", "Leave out unimportant experts", "Those that every token ranks at this place or lower. Answers change a little.", "--tail-skip", r"\d{1,2}", "6", rare=True),
    switch("pin", "Tie threads to processor cores", "", "--pin", rare=True),
    switch("fastcpu", "Faster processor kernels", "They round more. Answers can change.", "--fast-cpu", rare=True),
]
GROUPS = [{"id": "speed", "label": "Speed", "items": SPEED}, {"id": "long", "label": "Long chats", "items": LONG}, {"id": "thinking", "label": "Thinking and agents", "items": THINKING},
          {"id": "pictures", "label": "Pictures", "items": PICTURES}, {"id": "people", "label": "Several people", "items": PEOPLE}, {"id": "cards", "label": "Cards and PCs", "items": CARDS},
          {"id": "engine", "label": "Engine", "items": ENGINE}, *OURS_PAGES]
# The tuner's own settings: their words go to "rusting tune", with those of the features above that say "tune"
TUNE = [
    pick("what", "What to tune", "", choice("", "Everything", "About 75 starts on a 6 GB card, several hours. An RTX 2060 took 2.4 minutes for each."),
         choice("quick", "Only what mattered most", "About 18 starts, around an hour.", ["--quick"]),
         choice("prompt", "Only reading prompts", "Looks for faster reading, on top of the settings found so far.", ["--prompt"]),
         choice("report", "Only the report", "Measures what a report to the project needs, about 40 minutes.", ["--report"], ["each", "fresh", "far", "minutes", "chats"]),
         choice("math", "Only the questions in mathematics", "Does the mathematics tool pay off? Up to 40 minutes.", ["--math"], ["each", "fresh", "far", "minutes", "chats", "fill"])),
    value("minutes", "Stop after", "It goes on from there the next time.", "--minutes", r"\d{1,4}", "60", "minutes"),
    switch("fresh", "Start over", "Forgets what was measured before.", "--fresh"),
    value("chats", "Tune for several chats", "How many at the same time.", "--parallel", r"[2-9]", "4", rare=True),
    switch("each", "Every setting alone", "More exact, and about half as many starts more.", "--each", rare=True),
    value("fill", "Length of the test prompt", "0: without one.", "--fill", r"\d{1,6}", "22500", "tokens", rare=True),
    value("far", "Length of the very long test prompt", "0: without one.", "--far", r"\d{1,6}", "120000", "tokens", rare=True),
    switch("nomath", "Without the questions in mathematics", "", "--no-math", rare=True),
    switch("nojepa", "Without the last comparison", "Thinking in vectors, on the processor. It takes hours and changes no setting.", "--no-jepa", rare=True),
    switch("lossy", "Also settings with which answers can differ", "Answers can differ: settings that change what the model writes are taken, too, where faster. The result and every start say which. Off unless you switch it on.", "--lossy"),
]
# What a feature needs beside the model: how "download" (or a job) names it, its size, and the file that shows that it is here
EXTRAS = {
    "vision": {"label": "the picture reader", "bytes": 614e6, "job": ["download", "vision"], "files": lambda: [ROOT + "/models/vision/mmproj-Qwen4-35B-A3B-Q8_0.gguf"]},
    "dflash2": {"label": "the DFlash2 model", "bytes": 431124544, "job": ["download", "dflash2"], "files": lambda: [env("DFLASH_MODEL") or dflash_file()]},
    "loops": {"label": "the two adapters", "bytes": 47e6, "job": ["download", "loops"], "files": lambda: [ROOT + "/models/loops/%s/loop_adapter_mlx.safetensors" % n for n in "23"]},
    "anybuild": {"label": "that build (about 5 minutes)", "bytes": 0, "job": ["build"], "extra": "--any-cpu", "files": lambda: [RUSTING + "/target-any/release/rustingstrata"]},
    "rerank": {"label": "the reranker", "bytes": 640e6, "job": ["download", "rerank"], "files": lambda: [env("RERANK_MODEL") or ROOT + "/models/rerank/qwen3-reranker-0.6b-q8_0.gguf"]},
    "embed": {"label": "the embedding model", "bytes": 640e6, "job": ["download", "embed"], "files": lambda: [env("EMBED_MODEL") or ROOT + "/models/embed/Qwen3-Embedding-0.6B-Q8_0.gguf"]},
    "math": {"label": "the mathematics tool", "bytes": 483e6, "job": ["math"], "files": lambda: [ROOT + "/runs/math/venv/bin/python"]},
}
# Programs beside Qwen4: servers of SERVERS, or jobs that run until they are stopped
BESIDE = [
    {"server": "door", "label": "Front door", "help": "One address that is always there. Questions wait while Qwen4 loads or is tuned. Point your programs at it: http://127.0.0.1:%d/v1" % ports.DOOR},
    {"switch": "nightshift", "label": "Tune and test while nobody asks", "help": "On unless you turn it off. Needs the front door. After 30 quiet minutes it stops Qwen4 and tunes, 20 minutes at a time, until everything is tried; with other PCs set up (cluster pcs) then all of them together (cluster tune). Then idletest watches the hardware, and fieldtest, featuretest and cardtest (the open points that need a graphics card) run, for many hours. A request ends what runs and Qwen4 starts. Once for each update. With the cluster (one model over several PCs): the front door has to be started while the cluster runs or is set up; idletest watches every PC first; fieldtest, featuretest and cardtest only where the model file is. Answers can differ: the tuning also takes settings that change them, where faster; the switch below leaves them out."},
    {"switch": "nightshift_lossy", "words": ["nightshift", "lossy"], "label": "Night tuning: answers can differ", "help": "On unless you turn it off. The tuning at night also takes settings with which answers can differ, where faster. Off: only settings that keep the answers."},
    {"switch": "autoupdate", "label": "Update by itself", "help": "On unless you turn it off. While nothing here is in use (no request, job or game), it takes the newest release that passed the checks, builds it beside what is there and switches only if that works; unused servers are started again. At most once a day. Another engine version waits for you: bin/bun-engine update."},
    {"switch": "tuneupdate", "label": "Take recommended tuning values", "help": "Off unless you turn it on. At most once a day, while nothing here runs and no model holds the card, it fetches the values file of this repository. Values for this card, RAM, model and engine are tried first and taken only if the answers stay the same and it is faster; your own options still win. Back: bin/bun-engine tuneupdate back. Never run on a card."},
    {"switch": "telemetry metrics", "label": "Measurements for the project", "help": "Off unless you turn it on. Numbers and fixed words about this PC and its requests may go into a package that you write (bin/bun-engine telemetry export) and send yourself; no chats, names, addresses or paths. Sent by itself only with the switch \"Send it by itself\". Look first: More, \"Show what a package would hold\"."},
    {"switch": "telemetry logs", "label": "Log lines for the project", "help": "Off unless you turn it on, apart from the measurements. The package then also holds the log lines that are known, each written anew from its numbers; all others are left out. Sent by itself only with the switch \"Send it by itself\"."},
    {"switch": "telemetry send", "label": "Send it by itself", "help": "Off unless you turn it on. What the two switches above allow is then pushed with this checkout's own git access to a branch of its own on \"origin\" (telemetry/ and a random number), as soon as there is something new, at most once a minute; whoever can read that repository can read it. Without write access nothing is sent, and a note says so. Look first: More, \"Show what is sent next\"."},
    {"switch": "releases", "label": "Ready-made programs from GitHub", "help": "Off unless you turn it on. RustingStrata then comes from this repository's release instead of being compiled. It needs the program gh with your login on this PC; other PCs get it from here. Built for any x86-64 CPU with AVX2, not for yours."},
    {"job": "pooltune", "label": "Tune several PCs together", "help": "Finds the fastest settings for all PCs of the cluster together; a running cluster stops for it and starts again. With one model over all PCs (cluster pcs) nothing else is needed. Copies need their names once, in a terminal: bun-engine cluster tune NAME=USER@PC. \"Keep every PC\": none is left out, also where that would be faster (cluster tune --keep-all).", "once": True, "restart": True, "lossy": True,
     "also": {"label": "Keep every PC", "extra": "--keep-all"}},
    {"job": "stratatune", "label": "Tune Strata", "help": "Finds the fastest settings of the engine Strata for these cards (first: strata build). Takes hours. A running Qwen4 stops for it and starts again.", "once": True, "restart": True, "lossy": True},
    {"job": "llamatune", "label": "Tune llama.cpp", "help": "Finds the fastest settings of llama.cpp for this card (first: llama build). A running Qwen4 stops for it and starts again.", "once": True, "restart": True, "lossy": True},
    {"job": "unlock", "label": "GPU unlock: what could it bring?", "help": "Measures how much of reading a prompt an unlock of the tensor cores could speed up at most (RTX 20 or 3060, issue #125). Only reads and measures, nothing on the card is changed. Needs the engine and the model. A running Qwen4 stops for it and starts again. Never run on a card.", "once": True, "restart": True, "shows": ["unlock cards", "unlock report"]},
    {"server": "diet", "label": "Context diet", "help": "Shortens long chats to the parts that fit the question, in front of a model that runs. Works better with the embedding model. Its switches are set before the start.", "fields": DIET_FIELDS},
    {"server": "embed", "label": "Embeddings", "help": "Finds text by its meaning, for the context diet and your own programs.", "needs": "embed"},
    {"job": "math", "label": "Mathematics tool", "help": "Calculates and checks; Qwen4 can call it. 483 MB. How a program reaches it: bun-engine math connect", "needs": "math", "once": True},
    {"job": "bench", "label": "Measure the speed", "help": "A few questions to the running Qwen4.", "once": True},
    {"job": "load", "label": "How busy is this PC?", "help": "Card, processor, RAM and SSD while Qwen4 reads and writes. One to two minutes.", "once": True},
    {"job": "check", "label": "Check the tuned settings", "help": "Do they leave the answers unchanged? Three texts, up to four starts.", "once": True},
]


def qwen4_table():
    """what "help --json" says about Qwen4"""
    from hugging_face import offers, UNSLOTH, USUAL
    from cli_catalog import catalog
    return {"others": catalog(), "groups": page_groups(GROUPS), "tune": TUNE, "extras": {k: {"label": e["label"], "bytes": e["bytes"], "job": e["job"], "extra": e.get("extra", "")} for k, e in EXTRAS.items()},
            "beside": BESIDE, "servers": ["qwen", "rusting", "cluster"], "repo": UNSLOTH, "build": USUAL, "offers": offers()}


def tuned():
    """what the tuner found so far, as the head of its start file says it; "" without one"""
    try:
        with open(RUSTING + "/start-tuned.sh") as f:
            line = f.read().splitlines()[1]
        return line.partition("rusting tune: ")[2].partition("   (patches")[0]
    except (OSError, IndexError):
        return ""


def qwen4_info():
    """what "status --json" says about it: is the engine built, which files are here, what was tuned"""
    import cli_catalog
    import hugging_face
    import rusting
    models, own = hugging_face.here(), env("RUSTING_MODEL")
    usual = own or env("QUANT_NAME", hugging_face.USUAL)  # what "start qwen" takes without --model
    first = rusting.model()
    at = lambda m: os.path.realpath(m["model"]) if m["model"].endswith(".gguf") else ""
    same = next((m for m in models if at(m) == os.path.realpath(first)), None)
    if same:  # "start" finds it there by itself
        same["model"] = usual
    elif os.path.isfile(first) and usual not in [m["model"] for m in models]:
        models.append({"name": os.path.basename(first)[:-5] if own else usual, "model": usual, "bytes": os.path.getsize(first), "from": os.path.dirname(first), "whole": qwen4_files().whole(first),
                       "qwen4": True, "link": "", "file": ""})
    built = bool(env("RUSTING_BIN")) or os.path.isfile(RUSTING + "/target/release/rustingstrata")
    return {"engine": built, "models": models, "usual": usual, "table": bool(hugging_face.table_here()), "tuned": tuned(),
            "extras": {k: all(os.path.isfile(f) for f in e["files"]()) for k, e in EXTRAS.items()}, "free": hugging_face.free(ROOT), "others": cli_catalog.here(), "short": cli_catalog.short()}
