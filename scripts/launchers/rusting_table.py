"""RustingStrata, the options of "rusting run": ONE table. From it come the parser, "rusting -h", the list of flags in docs/commands.md and the web page.

A new option is one row here:  row("what -h says about it", opt("--name N", type=int))
It is then taken on the command line, stands in -h and in docs/commands.md (python3 tests/checks/options_check.py --write) and shows on the web page by
itself, in the tab "More options". Better words and another place for it there: an entry in scripts/cli/cli_qwen4.py. What must not go together is
refused in start_refusals() of rusting.py, and the web page asks that function: nothing is listed twice.

opt(form, ..., and what argparse takes):
  calibrate  "rusting calibrate" takes it too       only="run"  not for "tune" and "check"
  qwen       for Qwen4 only: refused with --muse     engine      handed to the engine under this name, with its value
  switch     handed to the engine as it is           off         why it is not a setting of its own on the web page
  hidden     in no help and not in the README"""

import argparse
import re

import ports


class Where(argparse.Action):
    """--main N or --cards 0,1: the one given last counts, so that they can follow the options of start-tuned.sh"""
    def __call__(self, parser, a, value, option=None):
        a.main, a.cards = (value, None) if self.dest == "main" else (None, value)
        if a.cards is None and getattr(a, "split", None):
            a.split = None


def loop_guard(text):
    """checks --loop-guard here: the engine takes a setting that it does not know as log"""
    words = [w.strip() for w in text.split(",")]
    numbers = {"rounds": r"[2-9]|[1-9]\d+", "similar": r"0?\.\d+|0", "tokens": r"\d+"}
    if words != ["off"] and not all(w in ("log", "act", "redraw", "note", "end") or re.fullmatch(numbers.get(w.partition("=")[0], "-"), w.partition("=")[2]) for w in words):
        raise argparse.ArgumentTypeError('"%s": off, or words with commas: log, act, redraw, note, end, rounds=N (2 or more), similar=0.X, tokens=N' % text)
    return ",".join(words)


def opt(form, calibrate=False, only=None, qwen=False, engine=None, switch=False, off="", hidden=False, **arg):
    return {"flag": form.split()[0], "form": form, "calibrate": calibrate, "only": only, "qwen": qwen, "engine": engine, "switch": switch, "off": off,
            "hidden": hidden, "arg": arg}


def row(text, *opts):
    return {"text": text, "opts": opts}


# in the order of "rusting -h"
ROWS = [
    row(None,
        opt("--model NAME", calibrate=True, off="the pick of the model", metavar="NAME")),
    row("""       --main N      the card, as nvidia-smi counts (default: the first GTX 16, else the first card)
""",
        opt("--main N", calibrate=True, off="the pick of the cards", type=int, action=Where)),
    row("""       --cards 0,1   one model on several cards, its layers divided ("all": every card, the GTX 16 first; the last one also computes
                     the output and the drafts). More experts are in video memory; the cards work one after the other
                     Without --main and --cards a second card joins by itself, so that it does not idle: 4 GB or more, below 24 GB, and
                     no program holds 1 GB of it (a game, another model). For one chat; not with --parallel, --plain, --boards, --loops,
                     --rpc or in the pool. Never run on two real cards
""",
        opt("--cards 0,1|all", calibrate=True, off="the pick of the cards", action=Where)),
    row("""       --split 40,60   with --cards: the share of the layers in percent (default: by the free memory)
""",
        opt("--split X", qwen=True, engine="--split")),
    row("""       --ctx N       window in tokens (262144)     --port N      (8080; address: Q4_HOST)
                     From 65536 on (all chats of --parallel together), what fits the card is set by itself and printed; yours wins:
                       8 GB or less   the window in RAM (--kv-host all), with less than 24 GB of RAM in 4 bits (--kv q4), else in 8
                       below 24 GB    the window on the card in 8 bits (--kv q8) instead of the engine's 16; from token 65536 on a prompt
                                      only loads the cells it has picked (STRATA_CUDA_QSA_GATHER, +22 % at 128K on an RTX 3060)
                       both           1 MTP draft, prompts in pieces of up to 4096 tokens (GTX 16: 2048) that borrow the experts' room, and
                                      the memory switches of our patches (printed as "env"); below 24 GB of RAM up to 2 GB for chats put aside,
                                      less where the model leaves no room for them (the line "ram" then says so)
""",
        opt("--ctx N", calibrate=True, type=int, default=262144),
        opt("--port N", off="the page starts it at its own port", type=int, default=ports.ENGINE)),
    row("""       --deepseek    DeepSeek V4.1 Flash (1214) instead of Qwen4: first "bin/bun-engine download deepseek" (214 GB; DEEPSEEK_DIR=/folder
                     for another disk, DEEPSEEK_MODEL=/path for the first file of another build). Every card is used (--main N: one). Greedy decoding only, and none of
                     the switches below that are about Qwen4. Never run with the real model
                     On two PCs: "bin/bun-engine cluster --deepseek [USER@]OTHER_PC"
""",
        opt("--deepseek", only="run", off="another model", action="store_true")),
    row("""       --muse        Muse Glimmer 1.5 30B instead of Qwen4 (first "bin/bun-engine download muse", 11.7 GB; MUSE_MODEL = another file). Every card is
                     used, the largest first (--main N: one); what does not fit is computed by the CPU. The window lies in RAM without compression
                     (about 27 KB a token) and its attention is computed by the CPU: slower the longer the chat. Without --ctx it is 65536 tokens
                     below 24 GB of RAM, else 262144. One request at a time, no temperature, and an answer appears when it is complete. None
                     of the options for Qwen4 below. Never run with the real model. On llama.cpp: "bin/bun-engine start muse --llama"
""",
        opt("--muse", only="run", off="another model", action="store_true")),
    row("""       --other FILE  a .gguf of another model that the engine runs (Gemma 4, GigaChat 4, Qwen3.6 and more: the page's Models, or
                     third_party/rustingstrata/docs/MODELS.md), fetched with "bin/bun-engine get LINK". Without --ctx 8192 tokens. None of
                     the options for Qwen4 below. Never run here
                     FILE may be flash-next-iq2xs or flash-next-iq3xxs: Qwen3.8-Flash-Next after "bin/bun-engine download NAME"
""",
        opt("--other FILE", only="run", off="another model", metavar="FILE")),
    row("""       --plain       none of our switches, and --chunk 512 as in 1.9.0: if it does not start otherwise, or to compare
""",
        opt("--plain", calibrate=True, action="store_true")),
    row("""       --boards N    N FPGA 1768 boards compute whole expert layers in place of the CPU (patch 25): one board holds 10 of the 40. First
                     "rusting build --boards"; the boards' setup is in docs/fpga.md. They round the experts once more, so
                     answers change a little. Which layers: --set STRATA_BOARD_LAYERS=0,1,2. BUN_ENGINE_FPGA="--fpga-mock" simulates them
""",
        opt("--boards N", qwen=True, type=int, choices=range(1, 5), metavar="N")),
    row("""       --loops N     every token goes 2 or 3 times through the middle layers (Looped-Qwen4, patch 27; first "bin/bun-engine download loops",
                     47 MB). Its makers saw shorter thinking in planning and bug fixing and no better answers; others measured 24 % (2)
                     and 40 % (3) less tok/s on an RTX 4070 Ti. The window takes up to 40 % (2) or 80 % (3) more RAM. Changes the answers
""",
        opt("--loops 2|3", qwen=True, type=int, choices=(2, 3))),
    row("""       --vision X    pictures in the chat: by itself once "bin/bun-engine download vision" (614 MB) is done; off, or another mmproj file. The file
                     is only opened while a picture is read. A chat with a picture writes without MTP drafts. Smaller pictures, fewer
                     tokens: --set STRATA_IMAGE_MAX_TOKENS=1024 (4096; a 1920x1080 screenshot takes about 2000)
""",
        opt("--vision off|FILE", qwen=True, metavar="off|FILE")),
    row("""       --jlens FILE    J-Lens (patches 68, 69): a request with "jlens": {"layers": [20]} also gets the likeliest tokens at those layers
                     for its reply. FILE is a lens in our format (BEJLENS1). One chat on one card. That reply is slow (computed on the CPU) and
                     is written without drafts. Never run with a real model or lens; whether a lens fitted elsewhere fits this engine is not verified
""",
        opt("--jlens FILE", qwen=True, only="run", metavar="FILE")),
    row("""       --mtp N       draft N tokens a step (1 below 24 GB of video memory, else the engine decides; 0: none)
""",
        opt("--mtp N", qwen=True, type=int)),
    row("""       --parallel N  chats answered at once, each with the whole window; their RAM grows with their length. MTP drafts then only help
                     while a single chat writes: set by itself between 8 and 24 GB, elsewhere with --mtp 1 (patch 33)
""",
        opt("--parallel N", off="Chats at the same time, as --users", type=int)),
    row("""       --dry-run     only show the command
""",
        opt("--dry-run", calibrate=True, off="the page shows the command", action="store_true")),
    row("""       --fast        smaller KV cache (--kv q4), 1 MTP draft and drafts from the context (--spec-type ngram-mod), up to 8
                     tokens long (STRATA_SNAP_DRAFTS=8, costs some VRAM); what you give yourself wins. Answers can differ
                     slightly, and nobody has measured it here.
""",
        opt("--fast", qwen=True, calibrate=True, action="store_true")),
    row("""       --bridge      DraftBridge: longer drafts where the answer repeats text of the prompt or itself (edits, code). Sets
                     STRATA_DRAFTBRIDGE=1, --spec-type ngram-mod and, without --mtp, 1 MTP draft. Not measured.
""",
        opt("--bridge", qwen=True, action="store_true")),
    row("""       --lookup DIR[:DIR]   drafts also from the text files of these folders (your project), beside the draft head: what git tracks there, the
                     newest first, 1 MB at most, nothing that looks like a key or a password. --lookup-text FILE[:FILE]: these texts.
                     Both also draft from earlier replies; --lookup-session: from those alone. Up to 8 tokens a step. For one chat; not
                     with --bridge, --dflash, --draft-skip, --parallel or --rpc. The text lies unencrypted in runs/rusting/lookup.
                     Never run on a card
""",
        opt("--lookup DIR", qwen=True, only="run", metavar="DIR[:DIR]"),
        opt("--lookup-text FILE", qwen=True, only="run", metavar="FILE[:FILE]"),
        opt("--lookup-session", qwen=True, only="run", action="store_true")),
    row("""       --rpc HOST:PORT   the first layers are computed by another PC, where the engine runs as "rpc-worker" with the same model and
                     the same --kv. A prompt is read in pieces of one size then (--chunk, 512), and while this PC computes one, the
                     other PC computes the next. A turn reads the last reply again, a chat that was put aside all of it, and with
                     --parallel no chat drafts. --split 40,60: the other PC's share of the layers first. Not with pictures, --boards,
                     --loops, --fast, --bridge or --specfit. Never run on two PCs
""",
        opt("--rpc HOST:PORT", only="run", off="A second PC, through cluster", metavar="HOST:PORT")),
    row("""       --specfit     SpecFit, chain form: each step checks only as many drafts as are likely to pay off. Sets STRATA_SPECFIT=1,
                     STRATA_MTP_ADAPT=0 (else the engine's own rule mostly allows one) and, without --mtp, 4 MTP drafts. Not measured.
""",
        opt("--specfit", qwen=True, action="store_true")),
    row("""       --draft-min-p P   Strata's rule for drafts: another one only while the draft layer gave the one before at least the probability P (0.5 is
                     Strata's value). Sets STRATA_DRAFT_MIN_P=P (patch 40) and, without --mtp, 3 MTP drafts. In Strata 3 drafts took an RTX 3060
                     from 61 to 71-86 tok/s; not measured here. "rusting tune" tries 0.5, 0.8 and 0.3 and keeps what is faster
""",
        opt("--draft-min-p P", qwen=True, type=float, metavar="P")),
    row("""       --draft-skip A-B   drafts by the model itself that leave out its layers A to B (counted from 0; "20-35" keeps the first 20 and the last 4
                     of Qwen4's 40) and take only experts on the card; the check after them runs every layer, so the answers stay. Instead of
                     the draft head: sets STRATA_DRAFT_SKIP=A-B (patch 42), STRATA_CACHE_DRAFT=2 unless you set it, and no --mtp. The form of an
                     early exit that needs no training (SWIFT, CLaSp); those papers measured 1.3 to 1.7 times on Llama. Never run on a card:
                     "rusting tune" tries three ranges and keeps one only where it writes faster than the draft head
""",
        opt("--draft-skip A-B", qwen=True, metavar="A-B")),
    row("""       --dflash [FILE]   drafts by DFlash2, a small model of its own (first "bin/bun-engine download dflash2", 431 MB), in place of the MTP layer: up to 7
                     tokens at once. How many follows its hits (STRATA_DFLASH_GATE=1): one more after a draft that was all right, one less
                     after one that was all wrong, a pause when even one is wrong; --mtp N: at most N. It keeps the last 2,048 tokens
                     (STRATA_DFLASH_WINDOW=2048, patch 46), which is as far as it looks back. Elsewhere, with the whole model on the
                     card, it wrote code 1.5 times as fast as MTP and prose as fast; with experts on the CPU it was slower on an RTX 3060.
                     So "rusting tune" tries it once the file is there. For one chat on one card. Never run here
""",
        opt("--dflash [FILE]", qwen=True, nargs="?", const="usual", metavar="FILE")),
    row("""       --kv X (q8 | q4 | f16)   --kv-host X (all | N | none)   --chunk N (tokens of a prompt read at once, or dynamic)   --threads N
""",
        opt("--kv q4|q8|f16", qwen=True, engine="--kv"),
        opt("--kv-host all|N|none", qwen=True, engine="--kv-host"),
        opt("--chunk N|dynamic", qwen=True, engine="--chunk"),
        opt("--spec X", qwen=True, engine="--spec-type", off="set by the drafts that are picked"),
        opt("--threads N", engine="--threads", type=int)),
    row("""       --vram-margin MB   --spec X[:N] (ngram-mod, ...; N: at most so many at once)   --ple-rows X (auto | ram | disk)   --pin   --fast-cpu   --prefill-cpu   --arena
                     the engine's own options of these names (--spec: --spec-type), here so that they need no "--"
""",
        opt("--vram-margin MB", engine="--vram-margin", type=int),
        opt("--ple-rows X", qwen=True, engine="--ple-rows"),
        opt("--pin", switch=True, action="store_true"),
        opt("--fast-cpu", switch=True, action="store_true"),
        opt("--prefill-cpu", switch=True, off="set by itself; its opposite is on the page", action="store_true"),
        opt("--arena", switch=True, off="for benchmarks: the model has to fit the RAM", action="store_true")),
    row("""       --no-prefill-cpu   while a prompt is read, the CPU only copies. Without this option it computes a part of the experts that are
                     not on the card (the engine's --prefill-cpu, set by itself below 24 GB of video memory, not with --plain, --boards
                     or --rpc), so that it does not idle. It rounds differently from the card: answers can differ a little, also
                     between two runs. Not measured on a card by us
""",
        opt("--no-prefill-cpu", action="store_true")),
    row("""       --keep-thinking   the model sees its earlier thinking again also when your program leaves it out (Qwen4 is made for that); it takes room in
                     the window. Without this option only what your program sends back counts, and is not read again (patch 34)
""",
        opt("--keep-thinking", qwen=True, action="store_true")),
    row("""       --smooth        for a PC that is used all day: --shelf 8, --endless, and ten minutes after the last request the chats leave the RAM for the
                     SSD (patch 51; other seconds: --set STRATA_REST=N). The first message after that waits for the SSD, 1 to 4 s (calculated).
                     The chats lie there unencrypted. Not in the cluster and not with --plain. Never run on a real card
""",
        opt("--smooth", qwen=True, action="store_true")),
    row("""       --endless       a chat may grow longer than its window: at three quarters each attention layer keeps what was looked at most and gives the rest back,
                     beside the chat (patch 47, STRATA_ENDLESS=1). Words that nothing looked at lately are lost to the model; "bun-engine diet" finds
                     such passages again. Also with several cards and with --rpc ("cluster --rusting PC --endless"), not with --deepseek. Never run
""",
        opt("--endless", qwen=True, action="store_true")),
    row("""       --chat-modes M  a request may name the mode of its chat, "chat_mode": normal (ends when the window is full), endless or daily (endless and
                     on the shelf) (patch 77, STRATA_CHAT_MODES=M). M: the mode of one that names none. The model is loaded as with --endless. A named
                     normal or endless chat is not written to --shelf. The pool sets it for a model whose agents have a mode. Not with --dflash or
                     --deepseek. Never run on a card
""",
        opt("--chat-modes", qwen=True, choices=("normal", "endless", "daily"))),
    row("""       --drop-thinking   the opposite, to save the window: with your next message the thinking of earlier turns leaves the chat (the engine's
                     --preserve-thinking false). The model no longer knows it. What must be read again for that is read while you read the
                     answer (STRATA_READ_AHEAD=1, patch 44; set in any case, since a program can do the same. --set STRATA_READ_AHEAD=0: not)
""",
        opt("--drop-thinking", qwen=True, action="store_true")),
    row("""       --loop-guard X  replies and agents that go round in circles (patch 43). Words with commas, such as act,note:
                     log (what "run" sets): only a line in the log and a count; no answer changes
                     act: thinking that repeats itself is closed, an answer ends, a tool call that brought the same result three times is refused
                     redraw: as act, but thinking that loops first starts again with another seed
                     note: the model is told, behind the last tool result, that its calls go in circles
                     end: also, after twice as many rounds the server answers itself, without a call, so the agent stops
                     off: nobody looks, and earlier thinking that looped is shown to the model again as it was (patch 52 leaves it out, on by
                     itself with Qwen4; only that off: --set STRATA_TRIM_LOOPS=0). What counts as a circle: rounds=3,similar=0.83. A request can ask for its own with "loop_guard". Never
                     run on a card
""",
        opt("--loop-guard X", type=loop_guard, metavar="X")),
    row("""       --trim-loops X  on (what "run" sets with Qwen4): earlier thinking that went in circles is not shown to the model again (patch 52, the
                     rule of templates/qwen4, clothespin's loop guard v2.1.0). off: it is shown as it was. llama.cpp knows the option too
""",
        opt("--trim-loops X", qwen=True, choices=("on", "off"))),
    row("""       --count-term X  a penalty against loops of short lines, which DRY lets through (patch 43; X = 1 is a guess, 0 to 5, off by default)
""",
        opt("--count-term X", qwen=True, type=float, metavar="X")),
    row("""       --tool-check    a tool call has to name a tool of the request and that tool's parameters (patch 64, STRATA_TOOL_CHECK=1). The program's
                     other text is not touched; values are not checked and no parameter is forced. Inside a call nothing is drafted, the rest of
                     the reply is drafted as without the option (patch 67). Never run with a real model
""",
        opt("--tool-check", qwen=True, action="store_true")),
    row("""       --shelf GB      what was read of a chat stays on the SSD (runs/rusting/shelf, up to so many GB): after a restart, another model in between
                     or when the RAM had no room for the chat, only new text is read (patch 37). The chats lie there unencrypted, readable for
                     your user only. RUSTING_SHELF=GB: always; --shelf 0: not this time. 10 GB of the disk stay free
""",
        opt("--shelf GB", qwen=True, type=float, metavar="GB")),
    row("""       --tail-skip N   leaves out CPU experts that every token ranks at N or lower (answers change a little)
""",
        opt("--tail-skip N", qwen=True, engine="--tail-skip", type=int)),
    row("""       --short N       prompts below N tokens go word by word (32)
""",
        opt("--short N", qwen=True, engine="--short", type=int)),
    row("""       --set NAME=VALUE   a setting of the engine (environment). The switches of our patches go this way too:
                     patches/rustingstrata/README.md lists them, and "rusting tune" tries every one
""",
        opt("--set NAME=VALUE", off="Settings, Our switches", action="append", default=[], metavar="NAME=VALUE")),
    row("""       --build any   the second build of "rusting build --any-cpu" instead of the usual one; if it is older than the source, the usual one runs
""",
        opt("--build any", choices=("any",))),
    row(None,
        opt("--cycles X", off="gone", hidden=True, help=argparse.SUPPRESS)),
]
OPTIONS = [o for r in ROWS for o in r["opts"]]
QWEN_ONLY = tuple(o["flag"] for o in OPTIONS if o["qwen"])
VALUES = {o["flag"]: o["engine"] for o in OPTIONS if o["engine"]}  # our option: the engine's, where it takes a value
SWITCHES = tuple(o["flag"] for o in OPTIONS if o["switch"])  # ... and those that are only on or off


def run_parser(what):
    """the options of "rusting run"; "tune" and "check" take them too, "calibrate" a few"""
    ap = argparse.ArgumentParser(prog="bin/bun-engine rusting " + what, allow_abbrev=False)
    for o in OPTIONS:
        if what == "calibrate" and not o["calibrate"] or o["only"] and o["only"] != what:
            continue
        ap.add_argument(o["flag"], **o["arg"])
    if what == "calibrate":
        ap.add_argument("--minutes", type=int, default=30)
    return ap


def help_text():
    """the part of "rusting -h" about the options of "run" """
    return "".join(r["text"] for r in ROWS if r["text"])


def readme_lines(width=100, indent=19):
    """the entry "rusting run" of the list of all flags in docs/commands.md"""
    lines, line = [], "rusting run".ljust(indent)
    for o in OPTIONS:
        if o["hidden"]:
            continue
        if len(line) + len(o["form"]) > width and line.strip():
            lines.append(line.rstrip())
            line = " " * indent
        line += o["form"] + " "
    return "\n".join(lines + [line.rstrip()])
