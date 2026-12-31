#!/usr/bin/env python3
"""bin/bun-engine strata setup | run | tune | check      Qwen4-35B-A3B on the GPU engine Strata (MIT, github.com/Niko1221/Strata)

setup   once: fetch the pinned Strata, let its own setup install the engine and prepare the model (about 20 GB beside the download)
        Takes the files of "bin/bun-engine download" if they are there.      --ctx N   --dflash2 (its second kind of draft model as well)
        --label NAME   set up the files of Q4_MODELS as your own model beside the official one, which stays
run     server on http://127.0.0.1:8080/v1. The fastest card computes the model, every other card holds experts for it.
        --ctx N        window in tokens (262144)            --port N       (8080; address: Q4_HOST)
        --main N       card, as nvidia-smi counts           --helpers X    all | none | 1 | 1,2 | peer:1
        --experts N    on the first helper card (auto: as many as fit; fewer leave more to the CPU)
        --split N      instead: the helper card computes the first N of the 40 layers with their experts, the main card the rest
        --pipeline     with --split: the helper starts the next step while the main card still checks this one
        --draft X      mtp:N (mtp:3) | dflash2 | off        --vocab X      words that drafts may use: latin | en | cjk | full
        --label NAME   your own model files, set up with "setup --label NAME" (a fine-tune, or "lora merge": docs/lora.md)
        --small-draft  the draft layer out of the model file (0.4 GB less on the card)      --draft-q4   its word table in 4 bits
        --kv X         int8 | q4_0 | fp16                   --kv-resident N   tokens of the window that stay on the card (32768; 8192 with 8 GB or less)
        --prefill N    tokens of a prompt read at once (default: what the setup chose; auto: the engine decides)
                       A GTX 16 reads long prompts piece by piece too (issue #48). Strata's own way on a small card, layer by layer from two
                       pieces on: --set STRATA_PREFILL_LAYER_MAJOR=1
        --parallel N   requests at the same time            --set NAME=VALUE  a setting of the engine (environment)
        --ram X        where the experts wait that are not on the card: file (usual: in the model file, which Linux caches in the RAM that
                       is free and gives up when a program needs it) | N (the most used N GiB fixed in RAM, the rest in the file) |
                       all (all fixed in RAM, about 14 GB more: for 32 GB of RAM). With file and N the RAM copy of the window grows
                       with the chat, and parked chats take 2 GiB at most
        --chat-cache X spread (usual): a chat that your program changed some turns back goes on near the change, not behind the system prompt;
                       another question behind the same long text reads only its end again; requests under 2048 tokens are not parked.
                       plain: as Strata does by itself (issue #48)
        --lookup DIR[:DIR]  drafts also from earlier requests and the files of these folders   (first: strata build)
        --lookup-text FILE[:FILE]  and from these texts          --lookup-session   from earlier requests only
        --own          the engine of "strata build" instead of the installed one (with the fork kernels of patches/strata)
        --dry-run      only write the config                options behind "--" go to the engine unchanged
        --muse         Muse Glimmer 30B instead of Qwen4, on one card (setup and run): the 3-bit file of "download muse-fast", or with
                       MUSE_MODEL the Q4_K file of "download muse-q4k". Takes --ctx (16384), --port, --main, --kv (auto | fp16 | q8_0 |
                       q5_0 | q4_1 | nvfp4 | q4_0), --parallel, --draft off, --set, --dry-run. Strata cannot read the ternary files
tune    [run options] [--tokens N] [--fill N]   try cards, drafts and speed switches one after the other, keep what is faster,
        write runs/strata/start-tuned.sh. With a window of 64K or more also behind a long prompt (--fill, 70000 tokens, less if the window is smaller; 0 = never)
        Exact switches are also kept when only prompts get 10 % faster. A GTX 16 as main card gets a few tries of its own.
        On a card of 8 GB or less also with 16384 or 4096 tokens of the window on the card instead of 8192 (less there: more room for experts),
        and with the other way of reading long prompts (layer by layer, or piece by piece).
        --quick: only the tries that mattered on a GTX 1660 (issue #30). Every gain is measured a second time before it counts.
        A stopped run (Ctrl-C) goes on with the same command; --fresh starts over.
        --lossy (also with --prompt): also the settings with which answers can differ, and the faster ones are kept: route prior and tail skip, delta-net
        in chunks, equal prompt pieces, the reused buffer, --kv q4_0, a GTX 16's window search and attention without MMA. The result, the start file and
        every start say which are on; a later tune without --lossy takes none of them.
        One card alone: --main N --helpers none      With --own on an RTX 30 it also tries the fork kernels.
tune --prompt [run options] [--goal 300] [--fill 8000]   the same for reading prompts: measures long prompts it has not seen, shows where the time goes,
        tries what may read faster on this card until it reaches the goal (tok/s) and adds it to runs/strata/start-tuned.sh. Run "strata build" first on a
        GTX 16: half of the tries need that engine. What it keeps can round differently, so an answer may differ in places
check   [run options]   do the speed switches of start-tuned.sh leave the answers unchanged? (three texts in the repeatable mode)
build   [-- cmake options]  compile third_party/strata with patches/strata (fork kernels, draft store), beside the installed engine
        (runs/strata/own; CUDA toolkit needed)
lookup  replay          what drafts from outside the request would save on your sessions (docs/lookup.md)
"""
import argparse
import glob
import json
import os
import re
import shlex
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import ports  # noqa: E402  every standard port, in one place (scripts/tools/ports.py)

import engines  # noqa: E402
import ram  # noqa: E402
from launchlib import SPEED, find_qwen, model_places  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STATE = os.environ.get("STRATA_DIR") or ROOT + "/runs/strata"
SRC = STATE + "/src"
PIN = None  # the version is the commit of third_party/strata (scripts/engines.py); the tests name their own stand-in here
PATCHED = True  # patches/strata on it; off for the tests' stand-in
LONG = 65536  # from this window on the engine keeps old context in RAM
MUSE_DIR = ROOT + "/models/muse-glimmer-1.5"
# the Muse files of this repository that Strata's own setup knows, by file name: (its name for the file, the command that fetches it)
MUSE_FILES = {"Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf": ("GSQ-RCO-IQ3_XXS", "download muse-fast"),
              "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf": ("INT4-Q4_K", "download muse-q4k")}
MUSE_KV = ("auto", "fp16", "q8_0", "q5_0", "q4_1", "nvfp4", "q4_0")
QWEN_KV = ("int8", "q4_0", "fp16")  # k8v4: less than half the speed once old context is in RAM
QWEN_ONLY = ("helpers", "experts", "vocab", "small_draft", "draft_q4", "kv_resident", "split", "pipeline", "tokens", "fill", "quick", "fresh", "dflash2",
             "lookup", "lookup_text", "lookup_session", "own", "label", "ram", "prefill", "prompt", "chat_cache")  # options that --muse does not take
EXPERTS_GIB = 14  # UD-IQ3_XXS, all of them
DOWNLOAD_GB = 28  # both files of UD-IQ3_XXS
SMALL_CARD = 8192  # MiB: an RTX 2060 or GTX 1660 has 6144
CHATS_MIB = 2048  # parked chats in RAM, about 150,000 tokens with --kv int8. Strata alone takes 40 % of the free RAM, up to 8 GiB
SIDE = 2048  # tokens: a shorter request (a title, a summary that a program asks for itself) is not parked, so it cannot push a long chat out
KV_BYTES = {"int8": 1056, "q4_0": 576, "fp16": 2112}  # per token and layer (13 of them), terminal/strata_control/vram_fit.py
# engine, settings and data stay in our folder, also next to another Strata on this PC
ENV = dict(os.environ, XDG_CONFIG_HOME=STATE + "/config", XDG_DATA_HOME=STATE + "/share")

# Switches that change how the engine computes, not what: its documentation calls each of them exact (same bits). It turns them on by itself for
# the card generations before and after RTX 20 / GTX 16, where they were measured; on these cards nobody has, so "tune" does.
SWITCHES = [("experts: decoded in one go", {"STRATA_EXP_MODE": "8"}),
            ("experts: inputs in shared memory", {"STRATA_EXPDEC": "1"}),
            ("experts: gate and up in one kernel", {"STRATA_GU_SWIGLU": "1"}),
            ("layers: independent work side by side", {"STRATA_SIDE_MIXER": "2"}),
            ("layers: fewer launches", {"STRATA_LFUSE": "1", "STRATA_QFUSE": "1"}),
            ("tables: inputs loaded once", {"STRATA_B6_MMVQ_ROWS": "1"}),
            ("tables: unrolled loops", {"STRATA_SMALL_UNR": "3"}),
            ("attention: two cells per step", {"STRATA_ATTN_DAILY": "1"}),
            ("attention: queries in registers", {"STRATA_QSA_ROWS": "1"}),
            ("GPU: priorities in the graph", {"STRATA_GRAPH_PRIO": "1"}),
            ("cache: new experts one step later", {"STRATA_ADAPT_LAG": "2"}),
            ("drafts: length follows their cost", {"STRATA_SPEC_COST": "1"}),
            ("CPU: 3-bit rows with AVX2", {"STRATA_CPU_IQ_ALL_EXACT1": "1"}),
            ("CPU: read likely experts ahead", {"STRATA_L3_PF": "1"})]
LONG_SWITCHES = [("long window: queries in registers", {"STRATA_QSA_ROWS": "1"}),
                 ("long window: search on many units", {"STRATA_SELECT_LONG": "1"})]
# A GTX 16 has no tensor cores. Strata turns its faster prompt path on by itself there, but its Turing kernels were measured on cards with tensor
# cores, and it leaves some others off (engine/include/strata/core/sm75_series.hpp, docs/OLDER_GPUS.md). "tune" tries these when a GTX 16 computes.
GTX16_SWITCHES = [("GTX 16: without the newer Turing kernels", {"STRATA_SM75_PERF": "0"}),
                  ("GTX 16: draft checks unrolled", {"STRATA_Q8_V70": "1"})]
GTX16_OFFERS = [("GTX 16: window search (SELECT_SIMT=1)", {"STRATA_SELECT_SIMT": "1"}),  # sums in another order: offered, never taken
                # Strata's prompt attention uses tensor-core instructions, which a GTX 16 has not: the kernels of the answers, in FP32
                ("GTX 16: attention without MMA, FP32", {"STRATA_PROMPT_ATTN_OLD": "1"})]
# The same in fp16, our patch (patches/strata/07): only the engine of "strata build" has it, a user's GTX 1660 read no faster with it (issue #39).
OWN_GTX16_OFFERS = [("GTX 16: attention without MMA, fp16", {"STRATA_PA_F16": "1"})]
# "tune --lossy" only: these change the answers (Strata's docs/DETAILS.md and terminal/strata_control/speed_switches.py say so of each). With it the
# GTX 16's offers above are taken too where they are faster. (label, switches, what gets faster: writing "gen" or reading "prompt")
LOSSY_SWITCHES = [("experts on the card preferred (route prior)", {"STRATA_ROUTE_PRIOR": "1.5"}, "gen"),
                  ("weak experts outside the card left out (route tail skip)", {"STRATA_ROUTE_TAIL_SKIP": "7"}, "gen"),
                  ("delta-net in chunks", {"STRATA_GDN_CHUNKED": "2"}, "prompt"),
                  ("prompts: pieces of equal size", {"STRATA_PREFILL_EQUAL": "1"}, "prompt"),
                  ("prompts: the reused buffer counted, bigger pieces", {"STRATA_EMB_REUSE_ACCOUNT": "1"}, "prompt")]
LOSSY_GTX16 = [("GTX 16: BF16 matrices through FP16", {"STRATA_BF16_TC": "1"}, "prompt"),
               ("GTX 16: BF16 matrices through FP32", {"STRATA_BF16_F32": "1"}, "prompt")]  # the second: the engine of "strata build" only
# "tune --prompt" on a GTX 16: (label, switches, needs the engine of "strata build"?). Strata keeps the hyper-connections as BF16 and has a fast way for them on GTX 10
# (FP32) and RTX 20 (FP16, tensor cores), but leaves a GTX 16 on cuBLAS's plain BF16 call. These change the rounding, except the tile sizes and SM75_PERF.
PROMPT_GTX16 = [("BF16 matrices through FP32", {"STRATA_BF16_F32": "1"}, True),
                ("BF16 matrices through FP16", {"STRATA_BF16_F32": None, "STRATA_BF16_TC": "1"}, False),
                ("attention: the kernels of the answers", {"STRATA_PROMPT_ATTN_OLD": "1"}, False),
                ("attention: fp16 on the CUDA cores", {"STRATA_PROMPT_ATTN_OLD": None, "STRATA_PA_F16": "1"}, True),
                ("window search (SELECT_SIMT=1)", {"STRATA_SELECT_SIMT": "1"}, False),
                ("delta-net in chunks", {"STRATA_GDN_CHUNKED": "2"}, False),
                ("experts: tiles of 48 rows", {"STRATA_I8_TM": "3"}, False),
                ("experts: tiles of 32 rows", {"STRATA_I8_TM": "2"}, False),
                ("without the newer Turing kernels", {"STRATA_SM75_PERF": "0"}, False)]
# "tune --prompt" on an RTX 20: Strata has two switches for these cards' prompts that its own table of defaults leaves out (nv_defaults.cpp): in
# pieces below 6144 instead of 3072 tokens, the CPU also takes experts of up to 32 instead of 8 tokens. The CPU rounds differently: offered, never taken
PROMPT_RTX20_OFFERS = [("RTX 20: more prompt experts on the CPU", {"STRATA_PREFILL_CPU_SHARE_MAX": "6144", "STRATA_PREFILL_CPU_SHARE_NT": "32"})]
# Strata's prompt lookup, the drafts copied out of the text so far: 16 tokens a window is the most its help names. Its own default is 12 where less
# than 3/4 of the experts are on the card (generate.cpp, "E9 wide-lookup fallback"). Another window is another batch for the check: offered, never taken
LOOKUP_OFFER = ("drafts: copies of up to 16 tokens", ["--lookup-max-t", "16"])
PROMPT_CHUNKS = (2048, 4096, 8192)  # tokens read at once: bigger means the experts are loaded less often, and less video memory for them
# Kernels out of Strata forks (patches/strata): only the engine of "strata build" has them, and only when named. Their authors call them exact
# and measured them on an RTX 3090; nobody has on the smaller RTX 30 cards, so "tune --own" tries them there.
FORK_SWITCHES = [("fork: prompt experts on tensor cores", {"STRATA_I8_MMA": "1"}),
                 ("fork: draft check in 32 columns", {"STRATA_HC_Q8_UP32": "1"}),
                 ("fork: table rows read together", {"STRATA_Q8_HOIST": "1"})]
# Our own patch (patches/strata/06): drafts also from the text of the chat, on any card. Only the engine of "strata build" has it,
# and nobody has run it on a card yet, so "tune --own" tries it.
OWN_SWITCHES = [("drafts: from the text too (DraftBridge)", {"STRATA_DRAFTBRIDGE": "1"})]


def say(*a):
    print(*a, flush=True)


def die(text):
    raise SystemExit("strata: " + text)


def cards():
    """[(number as nvidia-smi counts, name, MiB, MiB in use)], the fastest first"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    except OSError:
        return []
    rows = (re.split(r"\s*,\s*", x.strip()) for x in r.stdout.splitlines())
    found = [(int(p[0]), p[1], int(float(p[2])), int(float(p[3]))) for p in rows if len(p) == 4 and p[0].isdigit()]
    speed = lambda c: next((s for k, s in SPEED if k in c[1].lower()), 0)
    return sorted(found, key=lambda c: ("rtx" not in c[1].lower(), -speed(c), -c[2], c[0]))


def gtx16(name):
    return "GTX 16" in name.upper() and "RTX" not in name.upper()


def rtx20(name):
    """a GeForce RTX 2060 to 2080 (not the RTX 2050, which is an RTX 30 chip, nor the RTX 2000 Ada)"""
    return re.search(r"RTX 20[678]0", name.upper()) is not None


def ram_gib():
    return ram.total()


def quant():
    return os.environ.get("QUANT_NAME", "UD-IQ3_XXS")


def base_config(label=""):
    """the run config that Strata's own setup wrote for this model; label: for the person's own files of that name"""
    for path in sorted(glob.glob(SRC + "/terminal/strata-*.json")):
        name = os.path.basename(path).lower()
        if name.startswith("strata-glimmer-"):  # Muse has its own, see muse_base
            continue
        if name.endswith("-custom-%s.json" % label) if label else quant().lower() in name and "-custom-" not in name:
            cfg = json.load(open(path))
            if isinstance(cfg.get("args"), list) and cfg.get("exe"):
                return cfg
    die("%s is not set up yet: %s" % (label or quant(), "Q4_MODELS=FOLDER bin/bun-engine strata setup --label " + label if label else "bin/bun-engine strata setup"))


def muse_file():
    """(the Muse file that Strata is to run, Strata's name for it): MUSE_MODEL, else the 3-bit file of "download muse-fast" """
    path = os.environ.get("MUSE_MODEL") or MUSE_DIR + "/" + next(iter(MUSE_FILES))
    known = MUSE_FILES.get(os.path.basename(path))
    if not known:
        die("Strata has no setup for %s%s. It runs %s; the ternary files run with bin/bun-engine muse"
            % (os.path.basename(path), " (MUSE_MODEL)" if os.environ.get("MUSE_MODEL") else "",
               " or ".join('the file of "%s"' % fetched for _, fetched in MUSE_FILES.values())))
    return path, known[0]


def muse_base(build):
    """the run config that Strata's own setup wrote for this Muse file"""
    path = SRC + "/terminal/strata-glimmer-%s.json" % build.lower()
    if os.path.isfile(path):
        cfg = json.load(open(path))
        if isinstance(cfg.get("args"), list) and cfg.get("exe"):
            return cfg
    die("Muse %s is not set up for Strata yet: bin/bun-engine strata setup --muse" % build)


def with_options(args, change):
    """engine arguments with other values: {"--x": "1"}, {"--flag": True}, {"--x": None} takes it out"""
    out, skip = [], False
    for a in map(str, args):
        if a.startswith("--"):
            skip = a in change
        if not skip:
            out.append(a)
    for k, v in change.items():
        out += [] if v is None or v is False else [k] if v is True else [k, str(v)]
    return out


def option(args, name, default=None):
    args = list(map(str, args))
    return args[args.index(name) + 1] if name in args[:-1] else default


def options(muse=False):
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--muse", action="store_true")
    ap.add_argument("--ctx", type=int, default=16384 if muse else 262144)  # Muse: the window of bin/bun-engine muse
    ap.add_argument("--port", type=int, default=ports.ENGINE)
    ap.add_argument("--main", type=int)
    ap.add_argument("--helpers", default="all")
    ap.add_argument("--experts", default="auto")
    ap.add_argument("--draft", default="" if muse else "mtp:3")
    ap.add_argument("--vocab", default="latin", choices=("latin", "en", "cjk", "fr", "cyrillic", "arabic", "full"))
    ap.add_argument("--small-draft", action="store_true")
    ap.add_argument("--draft-q4", action="store_true")
    ap.add_argument("--kv", default="" if muse else "int8")  # Muse: "" leaves what Strata's setup chose for the card
    ap.add_argument("--kv-resident", type=int)  # default: resident()
    ap.add_argument("--prefill", default="")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--split", default="")
    ap.add_argument("--pipeline", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--fill", type=int, default=70000)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--prompt", action="store_true")
    ap.add_argument("--goal", type=float, default=300)
    ap.add_argument("--dflash2", action="store_true")
    ap.add_argument("--lookup", default="")
    ap.add_argument("--lookup-text", default="")
    ap.add_argument("--lookup-session", action="store_true")
    ap.add_argument("--own", action="store_true")
    ap.add_argument("--label", default="")
    ap.add_argument("--ram", default="file")
    ap.add_argument("--chat-cache", default="spread", choices=("spread", "plain"))
    return ap


def parse(argv):
    argv, extra = (argv[:argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    a = options("--muse" in argv).parse_args(argv)
    a.extra = extra
    if a.label and not (re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", a.label) and len(a.label) <= 40):
        die("--label: up to 40 of a-z, 0-9 and single dashes")
    if any("=" not in x for x in a.set):
        die("--set wants NAME=VALUE")
    if a.muse:
        plain = vars(options(True).parse_args([]))
        wrong = [k for k in QWEN_ONLY if vars(a)[k] != plain[k]]
        if wrong:
            die("--%s does not go with --muse (Strata's Muse engine)" % wrong[0].replace("_", "-"))
        if a.draft not in ("", "off"):
            die("--muse: the only choice for --draft is off")
        if a.kv and a.kv not in MUSE_KV:
            die("--muse: --kv wants " + " | ".join(MUSE_KV))
        return a
    if a.kv not in QWEN_KV:
        die("--kv wants " + " | ".join(QWEN_KV))
    if not re.fullmatch(r"mtp(:[1-8])?|dflash2|off", a.draft):
        die("--draft wants mtp:N, dflash2 or off")
    if a.ram not in ("file", "all") and not (re.fullmatch(r"\d+(\.\d+)?", a.ram) and float(a.ram) > 0):
        die("--ram wants file, all or a number of GiB")
    if a.prefill not in ("", "auto") and not a.prefill.isdigit():
        die("--prefill wants a number of tokens or auto")
    if a.experts != "auto" and not a.experts.isdigit():
        die("--experts wants a number or auto")
    if a.split and not (a.split.isdigit() and 2 <= int(a.split) <= 38):
        die("--split wants a number of layers, 2 to 38")
    if a.pipeline and (not a.split or a.draft in ("off", "dflash2")):
        die("--pipeline goes with --split and --draft mtp:N")
    return a


def helpers(a, gpus):
    """(main card, further cards, peer?)"""
    numbers = [g[0] for g in gpus]
    main = a.main if a.main is not None else numbers[0]
    text, peer = a.helpers, a.helpers.startswith("peer:")
    rest = [n for n in numbers if n != main]
    if peer or text not in ("all", "none"):
        rest = [int(x) for x in text.split(":")[-1].split(",") if x.strip().isdigit()]
        if not rest or main in rest or any(n not in numbers for n in rest):
            die("--helpers %s: this PC has the cards %s, the main one is %d" % (text, ", ".join(map(str, numbers)), main))
    elif text == "none":
        rest = []
    if main not in numbers:
        die("--main %d: this PC has the cards %s" % (main, ", ".join(map(str, numbers))))
    return main, rest[:1] if peer else rest[:3], peer


def resident(a, gpus, main):
    """tokens of a long window that stay on the card. Strata's own setup keeps 8192 on a 6 GB card, and gredo11dev's GTX 1660 was fastest that way in
    writing and in reading a short prompt (issue #31: 33.4 and 368 tok/s, against 23.5 and 218 with 16384; a new 16K prompt: 154, #39). A larger card has room: a report on an RTX 4070 had
    77 % hits with 4096 and 99 % with 32768"""
    if a.kv_resident is not None:
        return a.kv_resident
    return 8192 if next((g[2] for g in gpus if g[0] == main), 0) <= SMALL_CARD else 32768


def reading(name):
    """environment for reading prompts on the card that computes. On one small card Strata reads a prompt of two pieces or more layer by layer (its small-card
    rule, measured on RTX 50 cards: engine/include/strata/core/sm120_series.hpp). A user's GTX 1660 read every such prompt at 146-152 tok/s, and the shorter
    ones, which go piece by piece, at 300-340 (issue #48: 46 and 33 requests of one server log). So a GTX 16 goes on piece by piece. Read from logs and
    source, the switch itself has not been run; "tune" tries the other way, and a value of your own (--set, or exported) wins"""
    return {"STRATA_PREFILL_LAYER_MAJOR": "0"} if gtx16(name) and "STRATA_PREFILL_LAYER_MAJOR" not in os.environ else {}


def other_reading(name):
    """what "tune" tries against reading(): (label, environment). It needs a prompt of two pieces or more to show"""
    if gtx16(name):
        return "long prompts layer by layer (Strata's way on a small card)", {"STRATA_PREFILL_LAYER_MAJOR": "1"}
    return "long prompts piece by piece (as on a GTX 16)", {"STRATA_PREFILL_LAYER_MAJOR": "0"}


def knows(exe, option):
    """does this engine take the option? An engine of "strata build" is asked, as Strata's server asks its own; the installed one is the recorded release, which does"""
    try:
        with open(exe, "rb") as f:
            return option.encode() in f.read()
    except OSError:
        return True


def chat_options(a, exe):
    """engine options that keep more of a chat when its program changes what it sent before; none with --chat-cache plain. Options behind "--" win.
    From the server log of a user's GTX 1660 (issue #48), where reading a chat again takes minutes. Strata's own options, off there unless asked; not run by us.
    --prompt-cache-spread: eleven times in 4.8 hours a chat of 41,000 to 130,000 tokens came back with only its first 16,896 tokens known, a third of all
        the reading. Strata keeps 6 points to go on from, the first one and the 5 used last. A program that changes something further back than those 5
        (cuts old tool output, replaces a turn that it interrupted) is left with the first one. Spread back from the end, the same 6 take the same RAM, and
        a change N tokens back reads about N again (docs/DETAILS.md there).
    --prompt-cache-tail: one more point near the end of a long prompt. Another question behind the same text read its last 9,400 tokens again there, 64 s
        each time. On one card only (docs/PROMPT_CACHE_TAIL.md there); it is the first point to go when the 6 are full.
    --conversation-cache-min-tokens: requests of some hundred tokens ran between the turns (titles, summaries). They take none of the places for parked chats"""
    if a.chat_cache == "plain":
        return {}
    change = {"--prompt-cache-spread": True, "--conversation-cache-min-tokens": SIDE}
    if not a.split and not a.helpers.startswith("peer:"):
        change["--prompt-cache-tail"] = True
    return {k: v for k, v in change.items() if k not in a.extra and knows(exe, k)}


def ram_options(a):
    """(engine options, environment) that leave the RAM to other programs; nothing with --ram all. Options behind "--" win"""
    if a.ram == "all":  # Strata's own way: a page-locked copy of all experts, the whole window locked from the start
        return {}, {}
    change = {"--mmap-experts": True} if a.ram == "file" else {"--resident-budget-gib": a.ram}
    # the n-gram table (11.5 GB) stays on the SSD: with much free RAM Strata would lock it there
    change.update({"--ple-io": "direct", "--conversation-cache-mib": CHATS_MIB})
    env = {"STRATA_KV_HOST_LAZY": "1", "STRATA_KV_HOST_SHRINK": "1"} if a.ctx >= LONG else {}  # below it the window is on the card alone
    return {k: v for k, v in change.items() if k not in a.extra}, env


def configure(base, a, gpus):
    """Strata's run config for this PC, out of the one its setup wrote"""
    cfg, env = json.loads(json.dumps(base)), dict(base.get("env") or {})
    main, rest, peer = helpers(a, gpus)
    cfg.pop("gpu_roles", None)
    cfg.update(gpu=[main], gpus_asked=True, open_browser=False)
    kept = resident(a, gpus, main)
    change = {"--max-context": a.ctx, "--kv": a.kv, "--kv-resident": kept if a.ctx >= LONG and 0 < kept < a.ctx else None}
    if a.prefill:
        change["--prefill"] = a.prefill
    if a.split:  # the last card in the list also has the output, the draft layer and the check of its guesses
        if not rest:
            die("--split needs a second card")
        cfg.update(gpu=[rest[0], main], gpu_order="as_given", layer_split=a.split)
        change["--pipeline-windows"] = 2 if a.pipeline else None
    elif peer:  # this card also computes experts for the prompt
        cfg.update(gpu=[main] + rest, gpu_order="as_given")
        change["--peer-device"] = 1
    elif rest:
        # one card in "gpu", all of them visible: two entries in "gpu" would split the layers
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(map(str, [main] + rest)))
        for i in range(len(rest)):
            change["--expert-cache-device%d" % (i + 1)] = a.experts if i == 0 else "auto"
        change["--remote-expert-opt"] = True
    if os.environ.get("THREADS", "").isdigit():  # "dual" gives the other server its own cores
        change["--pool-workers"] = max(1, int(os.environ["THREADS"]) - 1)  # the engine's main thread computes too
    options, settings = ram_options(a)
    change.update(options)
    env.update(settings)
    env.update(reading(next((g[1] for g in gpus if g[0] == main), "")))
    cfg.pop("qwen4_draft_vocab", None)
    if a.draft == "off":
        cfg.update(mtp=False, drafting="off")
    elif a.draft == "dflash2":
        cfg.update(drafting="dflash2")
    else:
        cfg.update(qwen4_mtp_mode="on", qwen4_mtp_spec=int((a.draft + ":3").split(":")[1]))
        if a.small_draft:
            small = small_draft_dir(base)
            if not os.path.exists(small + "/dense.bin"):
                die("no small draft layer in %s: run bin/bun-engine strata setup again" % small)
            cfg["qwen4_mtp"] = small
        elif not cfg.get("qwen4_mtp"):
            die("the setup made no draft layer; run it again, or use --draft off")
        if a.draft_q4:
            cfg["qwen4_mtp_q4"] = "all"
    if a.vocab != "full" and a.draft != "off":
        # Without a subset every draft reads the whole word table (0.4 GB): about 2 ms on an RTX 2060
        if a.draft == "dflash2":
            change["--mtp-draft-vocab"] = SRC + "/terminal/data/draft_vocab%s.bin" % ("" if a.vocab == "cjk" else "_" + a.vocab)
        else:
            cfg["qwen4_draft_vocab"] = a.vocab
    lookup = a.lookup or a.lookup_text or a.lookup_session
    if a.own or lookup:  # the fork kernels and the draft store are in one engine, built from the patched source
        cfg["exe"] = STATE + "/own/build/strata"
        if not os.path.isfile(cfg["exe"]) and not a.dry_run:
            die("%s needs the engine of: bin/bun-engine strata build" % ("--own" if a.own else "--lookup"))
    if lookup:
        import strata_lookup
        env.update(strata_lookup.store_env(a, cfg.get("tokenizer")))
    change.update(chat_options(a, cfg.get("exe") or ""))
    env.update(x.split("=", 1) for x in a.set)
    if env:
        cfg["env"] = env
    cfg["args"] = with_options(base["args"], change) + a.extra
    return cfg


def small_draft_dir(base):
    return os.path.join(os.path.dirname(base.get("qwen4_mtp") or option(base["args"], "--native", STATE + "/x")), "mtp-rt-small")


def muse_card(a, gpus):
    """--main, else the card of CUDA_VISIBLE_DEVICES (how llama.cpp's muse and the pool name it), else the fastest"""
    main, seen = a.main, os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    if main is None:  # without PCI_BUS_ID the number is not nvidia-smi's
        main = int(seen) if seen.isdigit() and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" else gpus[0][0]
    if main not in [g[0] for g in gpus]:
        die("card %d: this PC has the cards %s" % (main, ", ".join(str(g[0]) for g in gpus)))
    return main


def configure_muse(base, a, gpus):
    """Strata's run config for Muse on one card, out of the one its setup wrote"""
    cfg, env = json.loads(json.dumps(base)), dict(base.get("env") or {})
    main = muse_card(a, gpus)
    cfg.pop("gpu_roles", None)
    cfg.update(gpu=[main], gpus_asked=True, open_browser=False)
    change = {"--ctx": a.ctx, "--parallel": a.parallel}
    if a.kv:
        change["--kv"] = a.kv
    if a.draft == "off":
        change["--draft"] = None
        cfg.pop("glimmer_draft", None)
    env.update(x.split("=", 1) for x in a.set)
    if env:
        cfg["env"] = env
    cfg["args"] = with_options(base["args"], change) + a.extra
    return cfg


def python():
    exe = SRC + "/terminal/.venv/bin/python"
    return exe if os.path.exists(exe) else die("no Python environment: bin/bun-engine strata setup")


def server(a, cfg, path):
    """command of Strata's server for a config, which is written to `path`"""
    with open(path, "w") as f:
        json.dump(cfg, f, indent=1)
    cmd = [python(), SRC + "/terminal/serve/server.py", "--engine", "strata", "--config", path, "--port", str(a.port), "--host", os.environ.get("Q4_HOST", "127.0.0.1")]
    return cmd + (["--parallel", str(a.parallel)] if a.parallel > 1 else [])


def instance_files(cfg, name):
    """where the run config goes. Several servers of the pool share one setup: each has its own config and its own engine log (name: the model)"""
    if not name:
        return STATE + "/run.json"
    if cfg.get("log"):
        stem, ext = os.path.splitext(cfg["log"])
        cfg["log"] = "%s-%s%s" % (stem, name, ext)
    return "%s/run-%s.json" % (STATE, name)


def ram_text(a):
    if a.ram == "all":
        return "all experts are copied into RAM and stay there (--ram all), about %d GB" % EXPERTS_GIB
    where = "the experts stay in the model file; Linux keeps them in RAM that nobody else needs" if a.ram == "file" else \
            "%s GiB of the experts are fixed in RAM, the rest stays in the model file" % a.ram
    window = a.ctx * 13 * KV_BYTES[a.kv] / 2**30 if a.ctx >= LONG else 0
    return where + ". On top: %sparked chats up to %d GiB" % ("the window, growing with the chat to %.1f GiB; " % window if window else "", CHATS_MIB // 1024)


def large_pages(cfg):
    """hint on 2 MB pages: the engine takes them for its copy of the experts if enough of them are reserved"""
    model, need = option(cfg["args"], "--native"), 0
    try:  # after the first start the engine's log tells the number
        need = int(re.findall(r"needed (\d+) 2 MiB pages", open(cfg.get("log") or "", errors="replace").read())[-1])
    except (OSError, IndexError):
        if model and os.path.exists(model):
            need = os.path.getsize(model) // 2**21  # the whole file, a little more than its experts
    free = int((re.search(r"HugePages_Free:\s+(\d+)", open("/proc/meminfo").read()) or [0, 0])[1])
    if need and free < need and ram_gib() > need / 512 + 12:
        say("faster  : reserve 2 MB pages for the experts, best right after booting: sudo sysctl vm.nr_hugepages=%d   (0 gives them back)" % need)


def start(a, cfg, path):
    """writes the run config and becomes Strata's server (--dry-run: only writes and tells)"""
    cmd = server(a, cfg, path)
    if os.environ.get("BUN_ENGINE_LOSSY"):  # set by a start file of "tune --lossy"
        say("answers : can differ from the usual ones, by these settings of a tuning with --lossy: %s" % os.environ["BUN_ENGINE_LOSSY"])
    say("engine  : %s\nconfig  : %s\ncommand : %s" % (cfg["exe"], path, shlex.join(cmd)))
    if a.dry_run:
        return
    os.chdir(SRC + "/terminal")
    os.execve(cmd[0], cmd, ENV)


def run_muse(a, gpus):
    cfg = configure_muse(muse_base(muse_file()[1]), a, gpus)
    card = next(g for g in gpus if g[0] == cfg["gpu"][0])
    say("cards   : %d (%s, %.0f GB) computes Muse" % (card[0], card[1], card[2] / 1024))
    if card[3] > 250:
        say("faster  : other programs use %d MiB of card %d. A monitor on another card or on the CPU's graphics frees it" % (card[3], card[0]))
    say("model   : %s" % option(cfg["args"], "--model"))
    say("window  : %d tokens%s" % (a.ctx, ", %d requests at a time" % a.parallel if a.parallel > 1 else ""))
    os.makedirs(STATE, exist_ok=True)
    name = os.environ.get("STRATA_INSTANCE", "")
    start(a, cfg, instance_files(cfg, name) if name else STATE + "/run-muse.json")


def run(argv):
    a = parse(argv)
    gpus = cards()
    if not gpus:
        die("nvidia-smi finds no card")
    if a.muse:
        return run_muse(a, gpus)
    base = base_config(a.label)
    cfg = configure(base, a, gpus)
    main, rest, peer = helpers(a, gpus)
    name = dict((g[0], "%d (%s, %.0f GB)" % (g[0], g[1], g[2] / 1024)) for g in gpus)
    if a.split:
        say("cards   : %s computes layers 0 to %d, %s the other %d and the output" % (name[rest[0]], int(a.split) - 1, name[main], 40 - int(a.split)))
    else:
        say("cards   : %s computes the model%s" % (name[main], "; %s %s" % (", ".join(name[r] for r in rest), "computes experts, also for prompts" if peer else "holds experts for it") if rest else ""))
    used = next(g[3] for g in gpus if g[0] == main)
    if used > 250:
        say("faster  : other programs use %d MiB of card %d, room for %d experts. A monitor on another card or on the CPU's graphics frees it" % (used, main, int(used / 1.32)))
    if a.label:
        say("model   : your own files \"%s\"" % a.label)
    say("window  : %d tokens%s" % (a.ctx, ", %s of them on the card, older ones in RAM" % option(cfg["args"], "--kv-resident") if option(cfg["args"], "--kv-resident") else ""))
    if cfg.get("env", {}).get("STRATA_PREFILL_LAYER_MAJOR") == "0" and "STRATA_PREFILL_LAYER_MAJOR=0" not in a.set:
        say("prompts : read piece by piece, long ones too (a GTX 16; Strata's own way, layer by layer from two pieces on: --set STRATA_PREFILL_LAYER_MAJOR=1)")
    if "--prompt-cache-spread" in cfg["args"] and "--prompt-cache-spread" not in a.extra:
        say("chats   : the points to go on from are spread over a chat%s; requests under %d tokens are not parked (Strata's own way: --chat-cache plain)"
            % (", one more near the end of a long prompt" if "--prompt-cache-tail" in cfg["args"] else "", SIDE))
    say("ram     : " + ram_text(a))
    if ram_gib() < 24:
        say("warning : %.0f GB of RAM; the experts take %d GB, what does not fit is read from the SSD (offloading, slower)" % (ram_gib(), EXPERTS_GIB))
    if a.ram == "all":  # only this copy can be in large pages
        large_pages(cfg)
    if cfg.get("env", {}).get("STRATA_STORE") == "1":
        say("lookup  : drafts also from earlier requests%s; every client of this server shares that memory" % "".join(" and " + p for p in (a.lookup, a.lookup_text) if p))
    os.makedirs(STATE, exist_ok=True)
    start(a, cfg, instance_files(cfg, os.environ.get("STRATA_INSTANCE", "")))


def fetch():
    """runs/strata/src: the commit of third_party/strata with patches/strata (your edits in third_party/strata included)"""
    if PIN is None:
        engines.ready("strata")
    engines.checkout("strata", SRC, commit=PIN, url=os.environ.get("STRATA_URL"), clean="engine", patched=PATCHED)


def release_tag():
    """the release of Strata that carries the recorded commit, "" when there is none or it cannot be asked"""
    commit = PIN or engines.pin("strata")
    kept = STATE + "/release-" + commit
    if os.path.exists(kept):
        return open(kept).read()
    url = os.environ.get("STRATA_URL") or engines.setting("strata", "url")
    r = subprocess.run(["git", "ls-remote", "--tags", url], capture_output=True, text=True)
    tags = [ref[len("refs/tags/"):].removesuffix("^{}") for sha, _, ref in (line.partition("\t") for line in r.stdout.splitlines()) if sha == commit]
    if not tags:
        return ""
    os.makedirs(STATE, exist_ok=True)
    with open(kept, "w") as f:
        f.write(tags[-1])
    return tags[-1]


def pinned_engine():
    """(environment, extra options) for Strata's setup. Left alone, its setup takes the newest ready-made engine, so a new release
    of Strata would change what runs here: it gets the addresses of the recorded release only, or compiles the recorded source.
    STRATA_PREBUILT_URL and STRATA_UPDATE_FEED, when set, are yours and stay."""
    tag = release_tag()
    if not tag:
        if os.environ.get("STRATA_PREBUILT_URL"):
            return ENV, []
        say("note    : the recorded Strata commit has no release (or GitHub cannot be asked), so the engine is compiled from it")
        return ENV, ["--build"]
    base = "https://github.com/Niko1221/Strata/releases/download/%s/" % tag
    env = dict(ENV)
    env.setdefault("STRATA_PREBUILT_URL", base)
    env.setdefault("STRATA_UPDATE_FEED", base + "strata-feed.json")
    say("engine  : Strata release %s (the recorded version)" % tag)
    return env, []


def model_files():
    """folder with both files of the model from "bin/bun-engine download", or None"""
    folder = (os.environ.get("Q4_MODELS") or ROOT + "/third_party/bantam/models/unsloth") + "/" + quant()
    return folder if all(glob.glob("%s/*-0000%d-of-00002.gguf" % (folder, i)) for i in (1, 2)) else find_qwen(quant())


def before_download(dry_run):
    """no model files were found: say what is about to happen, before 28 GB fill the disk"""
    say("model   : no complete %s found, so Strata downloads it (about %d GB). Looked in: %s" % (quant(), DOWNLOAD_GB, ", ".join(model_places()) or "-"))
    say("          Is it somewhere else? Then stop here and use:  Q4_MODELS=/folder bin/bun-engine strata setup      (the folder that holds %s/)" % quant())
    os.makedirs(STATE, exist_ok=True)
    free = shutil.disk_usage(STATE).free / 1e9
    if free < DOWNLOAD_GB and quant() == "UD-IQ3_XXS" and not dry_run:
        die("%.0f GB are free on the disk of %s, the download needs %d and the setup about 20 more" % (free, STATE, DOWNLOAD_GB))


def cuda_choice():
    """the further setup option for an older driver"""
    driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.split(".")[0]
    if driver.strip().isdigit() and int(driver) < 580:
        say("note    : driver %s is too old for the engine's CUDA 13 build, so the CUDA 12 one is used; better: update the driver to 580 or newer" % driver)
        return ["--cuda", "12"]
    return []


def setup_muse(a, gpus):
    path, build = muse_file()
    if not os.path.isfile(path):
        die("model not found: %s (bin/bun-engine %s)" % (path, MUSE_FILES[os.path.basename(path)][1]))
    fetch()
    cmd = ["sh", SRC + "/setup.sh", "--family", "glimmer", "--model", build, "--context", str(a.ctx), "--vision", "no", "--gpu", str(muse_card(a, gpus)),
           "--data-dir", STATE + "/data", "--gguf-dir", os.path.dirname(os.path.abspath(path)), "--yes", "--no-start"]
    env, more = pinned_engine()
    cmd += (["--kv", a.kv] if a.kv else []) + cuda_choice() + more
    say("model   : %s (yours, not changed)" % path)
    say("command : " + shlex.join(cmd))
    if a.dry_run:
        return
    if subprocess.run(cmd, cwd=SRC, env=env).returncode:
        die("Strata's setup stopped, see above")
    muse_base(build)  # the run config must be there
    say("ready   : bin/bun-engine strata run --muse")


def setup(argv):
    a = parse(argv)
    gpus = cards()
    if not gpus:
        die("nvidia-smi finds no card")
    if a.muse:
        return setup_muse(a, gpus)
    fetch()
    main = a.main if a.main is not None else gpus[0][0]
    cmd = ["sh", SRC + "/setup.sh", "--family", "qwen4-35b-a3b", "--model", quant(), "--context", str(a.ctx), "--kv", a.kv, "--vision", "no", "--mtp", "on",
           "--gpu", str(main), "--data-dir", STATE + "/data", "--yes", "--no-start"]
    cmd += cuda_choice()
    folder = model_files()
    if a.label and not (folder and os.environ.get("Q4_MODELS")):  # files that were only found are not "your own model"
        die("--label is for your own model files: set Q4_MODELS to the folder that holds %s with both files" % quant())
    if folder:
        say("model   : %s (yours, not changed)" % folder)
        cmd += ["--gguf-dir", folder]
    else:
        before_download(a.dry_run)
    if a.label:  # its own settings file and prepared data: the official model is left alone
        cmd += ["--custom-label", a.label]
    env, more = pinned_engine()
    cmd += more
    say("command : " + shlex.join(cmd))
    if a.dry_run:
        return
    if subprocess.run(cmd, cwd=SRC, env=env).returncode:
        die("Strata's setup stopped, see above")
    base = base_config(a.label)
    shard = (glob.glob((folder or "") + "/*-00001-of-00002.gguf") if folder else glob.glob(STATE + "/data/models/*/*%s-00001-of-00002.gguf" % quant()))
    small = small_draft_dir(base)
    if shard and not os.path.exists(small + "/dense.bin"):
        say("making a second, smaller draft layer from the model file")
        if subprocess.run([python(), SRC + "/terminal/tools/qwen4_mtp_rt.py", "--gguf", shard[0], "--out", small, "--experts", "native"], cwd=SRC + "/terminal", env=ENV).returncode:
            shutil.rmtree(small, ignore_errors=True)
            say("note    : that did not work, so there is no --small-draft; everything else does")
    if a.dflash2:
        cfg = STATE + "/dflash2.json"
        json.dump(dict(base, drafting="dflash2"), open(cfg, "w"))
        if subprocess.run([python(), SRC + "/terminal/strata.py", "drafting", "fetch", "--config", cfg, "--mode", "dflash2"], cwd=SRC + "/terminal", env=env).returncode:
            say("note    : no DFlash2 draft model, see above; everything else works")
    label = " --label " + a.label if a.label else ""
    say("ready   : bin/bun-engine strata run%s        (then: bin/bun-engine strata tune%s)" % (label, label))


if __name__ == "__main__":
    what, rest = (sys.argv[1:2] or [""])[0], sys.argv[2:]
    sys.modules["strata"] = sys.modules["__main__"]
    if what not in ("setup", "run") and "--muse" in rest:
        die("--muse goes with setup and run only")
    if what in ("setup", "run"):
        {"setup": setup, "run": run}[what](rest)
    elif what in ("tune", "check"):
        import strata_tune
        getattr(strata_tune, what)(rest)
    elif what in ("build", "lookup"):  # "lookup build" is "build"
        import strata_lookup
        (strata_lookup.build if what == "build" else strata_lookup.main)(rest)
    else:
        raise SystemExit(__doc__)
