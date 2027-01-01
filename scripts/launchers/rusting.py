#!/usr/bin/env python3
"""Qwen4-35B-A3B and Muse on RustingStrata (third_party/rustingstrata, by Vasyl Trefilov), the standard engine, for the GTX 1660, RTX 2060 and RTX 3060.

usage: bin/bun-engine rusting build --boards            only the library for --boards (clang 17 or newer, cmake, ninja; on NixOS: nix-shell)
       bin/bun-engine rusting build                     compile it with patches/rustingstrata (Rust 1.95 or newer; on NixOS: nix-shell shell-rusting.nix)
                                                        If another PC of the pool has this version, it is taken from there (--again: compiled all the same)
       bin/bun-engine rusting build --any-cpu           a second build beside it, for every CPU with AVX2 instead of this PC's own (about 5 minutes). On
                                                        another PC (i5-10400) that one wrote 22 % faster; "rusting tune" compares the two
       bin/bun-engine rusting run [options] [-- engine options]
@OPTIONS@       bin/bun-engine rusting tune [run options] [--tokens N] [--fill N] [--minutes N] [--each] [--lossy]
                     on a card of 8 GB or less with a long window and 24 GB of RAM or more it starts from --chunk 512, the best measured on a
                     GTX 1660 with 31 GiB of RAM (issue #23); with less RAM from the bigger pieces that "rusting run" sets by itself
                     as "strata tune": tries drafts, prompt pieces, room for experts, CPU threads and switches, keeps what is faster and writes
                     runs/rusting/start-tuned.sh, which "start rusting" uses; also behind a long prompt (--fill, 22500 tokens; 0 = never).
                     With cards that joined by themselves it first tries each one alone, and later prompts without the CPU's help.
                     What changes the answers is only told, not taken, without --lossy (below). With FPGA boards in the PC it also tries --boards, and says that answers
                     can get worse with them. Counts reading and writing together, measures every gain twice and says whether 30 / 300 tok/s are reached.
                     RAM: it counts how often the PC waits for the SSD while a setting is measured (what was not in the RAM). A setting that is as
                     fast and waits far less is kept; one that is faster by under 3 % and waits far more is not. Power and heat are not measured.
                     A gain, and a loss elsewhere, count only beyond what two runs of one setting differ by on this PC; another way to draft is
                     judged by writing alone. Below 24 GB of RAM the model file in huge pages is not tried (issue #48).
                     Goes through every setting of the engine and of our patches that can matter on this card. Settings that mostly change nothing
                     share a start, five at once, and are tried alone only if that start differs: about 75 starts on a 6 GB card, where one
                     by one would be about 110 (--each). An RTX 2060 took 2.4 minutes a start (issue #45).
                     Every gain is written to start-tuned.sh at once: a run that is stopped (Ctrl-C) or out of time (--minutes N) leaves its best
                     so far, and the same command goes on from there; --fresh starts over. --quick: only what mattered on a GTX 1660, about 18 starts.
                     At the end it says which part of reading a prompt takes the time, and tries --shelf after a restart in a folder of its own.
                     Once the settings for one chat are written it goes on for those who need more, and Ctrl-C there loses nothing: behind a very long
                     prompt (--far, 120000; 0 = never), where the search of the window counts, and with 2, 4 and 8 chats at once (or --parallel N):
                     total speed, how long a short message waits while a long prompt is read, a second question about the same text; writes
                     runs/rusting/start-tuned-users.sh ("start rusting --users N")
                     Every run ends with a report to send back, runs/fieldtest/REPORT.md: this PC, a day of its server from the log, the result. Without
                     --quick or --minutes it first measures what a report needs besides (about 40 minutes): the engine as it starts by itself, Strata on
                     the same prompt if it is set up, how busy card, CPU and SSD are, whether the answers stay, the tuned engine. --no-report: without
                     Then it asks Qwen4 twelve mathematical questions alone, with thinking and with "bun-engine math" as a tool, and says whether the tool
                     pays here (up to about 40 minutes). Needs "math setup", else it is left out; also with --no-math, --quick or --minutes
                     The very last step is no setting: it compares thinking in vectors (StepJEPA) with written thinking on a tiny model of its own, on the
                     CPU, for hours. Needs Python with torch and transformers, else it is left out; also with --no-jepa, --quick or --minutes
       bin/bun-engine rusting tune --lossy [...]   also the settings with which answers can differ, and the faster ones are kept: weak experts left out, experts
                     on the card preferred, --tail-skip 6, --boards, the kernels that round differently, experts on the CPU for short messages (--short
                     128), CUDA BLAS, --prefill-cpu, --kv q4, the window search in half floats; also with --quick and --prompt. Off by default. The result, the
                     start files, every start and "status" say which are on. A later tune without --lossy takes none of them ("check" leaves them out too);
                     "night" does this unless "nightshift lossy off". A setting that only takes RAM (--arena, --kv q8) stays your choice
       bin/bun-engine rusting tune --report        only that report, with all of its measurements; goes on where it stopped
       bin/bun-engine rusting tune --math          only the questions, with the settings of start-tuned.sh; goes on where it stopped
       bin/bun-engine rusting tune --jepa          only that last step; goes on where it stopped
       bin/bun-engine rusting tune --prompt [--goal N] [--fill N] [--minutes N]
                     only what reads unseen prompts (8000 tokens) faster, on top of start-tuned.sh (--lossy: as above); shows which kernels and which parts of a
                     prompt take the time
       bin/bun-engine rusting check [run options]
                     do the settings of start-tuned.sh leave the answers unchanged? (three texts, up to four starts)
       bin/bun-engine rusting ahead [--port 8091] [--engine http://127.0.0.1:8080] [--files FOLDER]... [--quiet]
                     a small server in front of the running engine: while a tool of a coding agent runs, the engine already reads the result
                     where it can be known (a file inside FOLDER, a tool that answers the same when asked the same). Point the program at port
                     8091. Stops guessing by itself when guesses are wrong, and GET /ahead says what it brought. Never run against the engine,
                     only against a stand-in: scripts/servers/read_ahead.py
       bin/bun-engine rusting load [--port N] [--fill N] [--tokens N]
                     how busy this PC is while a server that runs already reads a prompt and writes: card, CPU, RAM, SSD, the experts on the
                     card, and one chat against several at once ("start qwen --users 4"). A minute or two (benchmarks/load.py)
       bin/bun-engine rusting calibrate [--main N] [--ctx N] [--minutes N (30, 0 = no limit)] [--dry-run] [-- calibrate options]
                     the engine's own search over prompt pieces, draft counts and CPU threads, with prompts of up to 2048 tokens. It keeps
                     the result in ~/.cache/rusting_strata/, which every later run reads by itself. "tune" does not need it
The model is the one of "bin/bun-engine download UD-IQ3_XXS". --model NAME (run, tune, check, calibrate) takes another one: a quant of
Unsloth such as UD-IQ2_S, or "abliterated" ("bin/bun-engine download abliterated": Qwen4 that refuses less, by SC117, a GSQ-RCO IQ3_XXS
file of 15.5 GB; never run here), or "gsq-rco" (the same kind of file with unchanged weights, by ISTA-DASLab). Or a .gguf file, such as "bin/bun-engine get LINK" fetches.
QUANT_NAME in the environment does the same, RUSTING_MODEL names any file.
The source is third_party/rustingstrata (a git submodule) with patches/rustingstrata; RUSTING_SRC builds another folder as it is.
The server has no key and no web page. It listens on 127.0.0.1; Q4_HOST=0.0.0.0 opens it to the network (trusted LAN only).
It answers under this PC's own names and addresses; another name, such as that of the PC around a container: STRATA_ALLOWED_HOSTS=NAME,NAME.
The version is 1.9.3 with patches/rustingstrata, never run on a card with them. On a card below 24 GB their switches are set; one of them
off: STRATA_...=0 (--set or the environment), all off: --plain. A tester measured 1.9.0 on a GTX 1660 with 31 GiB of RAM: 28-32 tok/s, prompts 343-366 (issue #23). With 16 GB expect less: the model does not fit the RAM then.
"""

import os
import shlex
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)

# Its parts: rusting_files.py (where things are, the cards, building), rusting_table.py (the options of "run") and rusting_options.py (its settings). Here: start(), which puts
# the command and its environment together, and the words of the command line. Others take names from this file (rusting.NAME); they are passed on below.

import binaries
import rusting_tuned
from rusting_files import (
    ANY, any_build, BIN, board_env, BOARDS, cards, deepseek, die, FLASH_NEXT, flash_next_file, image_reader, LOOPS, model, muse, muse_env, MUSE_MARGIN, MUSE_WINDOW, OTHER_WINDOW, STATE,
    use_model)
from rusting_options import (
    card_env, chats_fit, chats_in_ram, CPU_READS, cpu_reads, DFLASH_DRAFTS, dflash_file, DFLASH_WINDOW, FEW_RAM, join_free, LARGE, LONG_ENV, long_window, network,
    our_switches, own_names, picked, QWEN_ONLY, ram_gib, ram_plan, ram_words, ready_to_run, RPC_CHUNK, RPC_ENV, RPC_OFF, RPC_ONE,
    rpc_pieces, run_parser, settings, shelf, SHELF_CACHE, skip_range, SLOT_DRAFTS, slot_drafts, SMALL, SMOOTH_REST, SMOOTH_SHELF, SWITCHES,
    VALUES, window_grows, window_size)

# what others take from this file by its name
from rusting_lookup import lookup  # noqa: F401
from rusting_files import build, build_any, build_boards, native_build, ROOT, say  # noqa: F401
from rusting_options import LONG, cluster_chats, rpc_settings  # noqa: F401
from rusting_table import help_text

__doc__ = __doc__.replace("@OPTIONS@", help_text())  # the part of -h about the options of "run"


class Run:
    """what a start works out, step by step: the options, the cards, the command and its environment"""


def start_refusals(r):
    """the options that do not go together are refused; what the others mean for the steps that follow"""
    a, argv, cut, what = r.a, r.argv, r.cut, r.what
    bridge, specfit = (a.bridge, a.specfit) if what == "run" else (False, False)
    sure = getattr(a, "draft_min_p", None)
    if sure is not None and (not 0 < sure <= 1 or bridge or specfit or a.mtp == 0 or (a.parallel or 1) > 1 or a.deepseek or a.rpc):
        die("--draft-min-p is a number above 0 and up to 1 for one chat of Qwen4, and not for --bridge, --specfit, --mtp 0, --parallel, --rpc or --deepseek")
    smooth = getattr(a, "smooth", False)
    if smooth:
        if a.deepseek or a.rpc or a.plain:
            die("--smooth is for Qwen4 on one PC, and not for --plain. In the cluster: --endless")
        a.endless = a.endless or not a.dflash
        if a.shelf is None and not os.environ.get("RUSTING_SHELF"):
            a.shelf = SMOOTH_SHELF
    if getattr(a, "endless", False) and (a.deepseek or a.dflash):
        die("--endless is for Qwen4, and not for --dflash or --deepseek")
    if getattr(a, "chat_modes", None) and (a.deepseek or a.dflash):
        die("--chat-modes is for Qwen4, and not for --dflash or --deepseek")
    skip = getattr(a, "draft_skip", None)
    if skip is not None and (not skip_range(skip) or bridge or specfit or sure is not None or a.mtp or (a.parallel or 1) > 1 or a.deepseek or a.rpc):
        die("--draft-skip is A-B with 1 <= A <= B for one chat of Qwen4 (20-35), and not with --mtp, --bridge, --specfit, --draft-min-p, --parallel, --rpc or --deepseek")
    dflash = getattr(a, "dflash", None)
    if dflash:
        if bridge or specfit or sure is not None or a.fast or skip is not None or a.mtp == 0 or (a.parallel or 1) > 1 or a.rpc or a.boards or a.loops or a.split or a.cards and "," in a.cards + "," * (a.cards == "all"):
            die("--dflash is for one chat of Qwen4 on one card, and drafts by itself: not with --bridge, --specfit, --draft-min-p, --draft-skip, --fast, --mtp 0, --parallel, --rpc, --boards, --loops, --cards or --split")
    if (bridge or specfit) and (a.mtp == 0 or (a.parallel or 1) > 1):
        die("--bridge and --specfit need the draft head: not with --mtp 0 or --parallel above 1")
    if getattr(a, "jlens", None) and (a.deepseek or a.rpc or a.split or (a.parallel or 1) > 1 or a.cards and (a.cards == "all" or "," in a.cards)):
        die("--jlens is for one chat of Qwen4 on one card: not with --parallel, --cards, --split, --rpc or --deepseek")
    looks = any(getattr(a, x, None) for x in ("lookup", "lookup_text", "lookup_session"))
    if looks and (bridge or dflash or skip is not None or (a.parallel or 1) > 1 or a.rpc or a.deepseek):
        die("--lookup, --lookup-text and --lookup-session are for one chat of Qwen4: not with --bridge, --dflash, --draft-skip, --parallel, --rpc or --deepseek")
    if getattr(a, "keep_thinking", False) and getattr(a, "drop_thinking", False):
        die("either --keep-thinking or --drop-thinking")
    ds = getattr(a, "deepseek", False)
    if ds and (a.fast or a.bridge or a.specfit or a.dflash or a.boards or a.loops or a.vision or a.mtp or a.shelf or (a.parallel or 1) > 1):
        die("--fast, --bridge, --specfit, --dflash, --boards, --loops, --vision, --mtp, --shelf and --parallel are for Qwen4, not for --deepseek")
    muses = getattr(a, "muse", False)
    file = getattr(a, "other", None)
    if a.model and (ds or muses or file):
        die("--model names a file of Qwen4: not with --deepseek, --muse or --other (their files: DEEPSEEK_MODEL, MUSE_MODEL, --other FILE)")
    if file:
        refuse_for_other(r, ds, muses)
    if muses:
        wrong = [x for x in QWEN_ONLY if getattr(a, x[2:].replace("-", "_"))]
        if ds or wrong or (a.parallel or 1) > 1:
            die("not together with --muse: %s" % ", ".join((["--deepseek"] if ds else []) + wrong + (["--parallel"] if (a.parallel or 1) > 1 else [])))
        if not any(x.split("=")[0] == "--ctx" for x in argv[:cut]) and ram_gib() < FEW_RAM:
            a.ctx = MUSE_WINDOW
    rpc = getattr(a, "rpc", None) and not ds  # DeepSeek takes --rpc as it is
    if rpc and muses:
        die("--rpc is for Qwen4 and --deepseek, not for --muse")
    if rpc and (a.boards or a.loops or a.fast or bridge or specfit or a.shelf):
        die("--boards, --loops, --fast, --bridge, --specfit and --shelf do not work with --rpc")
    if rpc and a.chunk == "dynamic":
        die("--rpc reads a prompt in pieces of one size: --chunk N (%d)" % RPC_CHUNK)
    r.bridge, r.specfit, r.sure, r.smooth, r.skip, r.dflash, r.ds, r.muses, r.rpc, r.looks = bridge, specfit, sure, smooth, skip, dflash, ds, muses, rpc, looks
    r.file = os.path.abspath(os.path.expanduser(flash_next_file(file))) if file else None


def refuse_for_other(r, ds, muses):
    """--other FILE is a model that none of our switches was made for; its window starts small, because many end far below Qwen4's"""
    a = r.a
    network = a.other in FLASH_NEXT and bool(getattr(a, "rpc", None))  # "cluster --rusting --other NAME": Flash-Next's first layers on another PC
    own = ("--split", "--chunk", "--kv") if network else ()  # what that needs of the options that are else Qwen4's
    wrong = (["--deepseek"] if ds else []) + (["--muse"] if muses else []) + [x for x in QWEN_ONLY if x not in own and getattr(a, x[2:].replace("-", "_"))]
    wrong += ["--parallel"] * ((a.parallel or 1) > 1) + ["--rpc"] * bool(getattr(a, "rpc", None) and not network)
    if wrong:
        die("not together with --other: %s" % ", ".join(wrong))
    if not any(x.split("=")[0] == "--ctx" for x in r.argv[:r.cut]):
        a.ctx = OTHER_WINDOW


def start_this_pc(r):
    """what start_refusals leaves out because it depends on this PC: the web page asks start_refusals what goes together, on any PC"""
    a = r.a
    if r.dflash and not r.ds and not r.muses:
        r.dflash = dflash_file(r.dflash) or die("no DFlash2 draft model: bin/bun-engine download dflash2   (or --dflash FILE)")
    if getattr(a, "cycles", None) or "STRATA_CYCLES" in os.environ or any(x.startswith("STRATA_CYCLES=") for x in getattr(a, "set", [])):
        die("--cycles and STRATA_CYCLES are a part of --loop-guard now: note, end, rounds=N, similar=X, such as --loop-guard act,note")


def start_cards(r):
    """the cards of this start, what both kinds of command share, and the build that runs"""
    a, what, ds, muses = r.a, r.what, r.ds, r.muses
    found = cards()
    if muses and a.main is None and a.cards in (None, "all") and found:  # its weights fill the cards in this order, and the fast card should hold the most
        a.cards = ",".join(str(c[0]) for c in sorted(found, key=lambda c: ("GTX 16" in c[1].upper(), -c[2])))
    if ds and a.main is None and a.cards is None and len(found) > 1:  # the engine puts its layers on every card
        a.cards = "all"
    by_itself = what == "run" and join_free(a, found)
    use = picked(a, found)
    if what == "run" and a.split and len(use) < 2 and not getattr(a, "rpc", None):
        die("--split is for a model on several cards: --cards 0,1")
    shared = ["--backend", "cuda", "--device", ",".join(map(str, range(max(len(use), 1)))), "--model", r.file or (deepseek()[0] if ds else muse() if muses else model()), "--ctx", str(a.ctx)]
    host = os.environ.get("Q4_HOST") or "127.0.0.1"
    binary, other = BIN, ""
    if what == "run" and a.build == "any":
        other = any_build()  # settings of "rusting tune" may name it long after an update made it old
        binary = BIN if other else ANY
    r.by_itself, r.use, r.shared, r.host, r.binary, r.other = by_itself, use, shared, host, binary, other


def start_command(r):
    """the command: the engine's own options for this card and window, then what was asked for, then the words behind \"--\""""
    a, argv, cut, what, use, shared, host, binary = r.a, r.argv, r.cut, r.what, r.use, r.shared, r.host, r.binary
    bridge, specfit, sure, skip, dflash, ds, muses, rpc = r.bridge, r.specfit, r.sure, r.skip, r.dflash, r.ds, r.muses, r.rpc
    slots = helps = theirs = reader = None  # only "run" has them
    if what == "run":
        cmd = [binary, "serve", "--gpu", *shared, "--addr", "%s:%d" % ("[%s]" % host if ":" in host else host, a.port), "--no-webui", "--alias", alias(r)]
        if "--max-body" not in " ".join(argv):  # MiB; a message as vectors (patch 17) is about 1 MB, and a chat holds many
            cmd += ["--max-body", "64"]
        if dflash:
            cmd += ["--draft-model", dflash]
        for flag, value in (("--mtp", a.mtp), ("--parallel", a.parallel)):
            if value is not None:
                cmd += [flag, str(value)]
    else:
        cmd = [BIN, "calibrate", *shared, "--minutes", str(a.minutes)]
    extra = argv[cut + 1:]
    if getattr(a, "rpc", None):
        cmd += ["--rpc", a.rpc]
    if ds and not any(x == "--ple" or x.startswith("--ple=") for x in extra):
        cmd += ["--ple", deepseek()[1]]  # its Engram table is a file of its own
    want = {"--kv": "q4"} if a.fast else {}
    size = min((c[2] for c in use), default=0)  # what fits the smallest card
    lies = window_size(use)
    many = max(a.parallel or 1, 1) if what == "run" else 1
    qwen = not ds and not muses and not r.file  # our switches and the drafts are made for it
    if muses:
        want["--vram-margin"] = str(MUSE_MARGIN)
    r.moved = what == "run" and qwen and not rpc and chats_in_ram(a, use, many, extra)
    lies = SMALL if r.moved else lies
    usual = () if not qwen else long_window(a.ctx * many, lies, a.plain or what == "calibrate" and lies <= SMALL)
    for flag, value in rpc_pieces(usual, RPC_CHUNK) if rpc and not a.plain else usual:
        if what == "calibrate" and flag == "--chunk":
            flag = "--chunk-values"  # it has no --chunk: it searches these sizes
        want.setdefault(flag, value)
    if what == "run":
        if a.fast or bridge:
            want["--spec-type"] = "ngram-mod"
        own_drafts = bool(skip) or "STRATA_CACHE_DRAFT" in dict(os.environ, **settings(a))  # patch 08 drafts without the draft head
        slots = slot_drafts(size, many, usual, a.plain) and not rpc  # with a worker no chat drafts beside others
        if a.mtp is None and qwen and (a.fast and many == 1 or bridge or specfit or sure or dflash or slots or 0 < size < LARGE and many == 1 and not a.plain and not own_drafts):
            want["--mtp"] = "4" if specfit else "3" if sure else str(DFLASH_DRAFTS) if dflash else "1"
        for flag, name in VALUES.items():
            value = getattr(a, flag[2:].replace("-", "_"))
            if value is not None:
                want[name] = str(value)
        if want.get("--kv-host") == "none":  # the window on the card, also where it usually goes to the RAM
            del want["--kv-host"]
        if a.loops:
            cmd += ["--loop-adapter", "%s/%d" % (LOOPS, a.loops)]
        if a.jlens:  # the server starts in another folder
            cmd += ["--jlens", os.path.abspath(os.path.expanduser(a.jlens))]
        theirs = next((x for x in extra if x.split("=")[0] == "--mmproj"), None)
        reader = None if not qwen or theirs else image_reader(a.vision)
        if reader:
            cmd += ["--mmproj", reader]
        cmd += [flag for flag in SWITCHES if getattr(a, flag[2:].replace("-", "_")) and flag not in extra]
        helps = cpu_reads(a, size, extra, not qwen or bool(rpc))
        cmd += [CPU_READS] if helps else []
    kind, _, most = want.get("--spec-type", "").partition(":")  # --spec ngram-mod:6, at most so many drafted tokens at once
    if most:
        want.update({"--spec-type": kind, "--spec-draft-n-max": most})
    r.looked = ""
    if r.looks:
        options, r.looked = lookup(a, write=not a.dry_run)
        want.setdefault("--spec-type", "ngram-cache")  # the engine reads its caches only with a drafter from text
        cmd += options
    for flag, value in want.items():
        if not any(x == flag or x.startswith(flag + "=") for x in extra):
            cmd += [flag, value]
    cmd += extra
    r.cmd, r.size, r.lies, r.many, r.qwen, r.usual, r.slots, r.helps, r.theirs, r.reader = cmd, size, lies, many, qwen, usual, slots, helps, theirs, reader


def alias(r):
    """the name under which the server answers"""
    if r.file:
        return os.path.basename(r.file).removesuffix(".gguf")
    return "deepseek" if r.ds else "muse" if r.muses else "qwen4"


def start_drafts(r, env):
    """the engine's variables for the ways to draft that were asked for"""
    a, bridge, specfit, sure, skip, dflash, mine = r.a, r.bridge, r.specfit, r.sure, r.skip, r.dflash, {}
    if bridge:
        mine["STRATA_DRAFTBRIDGE"] = "1"
    if specfit:
        mine["STRATA_SPECFIT"] = "1"
        if "STRATA_MTP_ADAPT" not in env:  # its rule (all drafts only after 11 right ones of 12) would decide before SpecFit does
            mine["STRATA_MTP_ADAPT"] = "0"
    modes = getattr(a, "chat_modes", None)
    if modes:
        mine["STRATA_CHAT_MODES"] = modes
    if getattr(a, "endless", False):
        mine["STRATA_ENDLESS"] = "1"
    if modes or getattr(a, "endless", False):  # the model is loaded for chats that outgrow the window
        if "STRATA_MTP_WINDOW" not in env:  # the draft layer has to count its own rows then
            mine["STRATA_MTP_WINDOW"] = LONG_ENV["STRATA_MTP_WINDOW"]
    if sure:
        mine["STRATA_DRAFT_MIN_P"] = "%g" % sure
    if skip:
        mine["STRATA_DRAFT_SKIP"] = "%d-%d" % skip_range(skip)
        if "STRATA_CACHE_DRAFT" not in env:
            mine["STRATA_CACHE_DRAFT"] = "2"
    if dflash and "STRATA_DFLASH_GATE" not in env:
        mine["STRATA_DFLASH_GATE"] = "1"
    if dflash and "STRATA_DFLASH_WINDOW" not in env:  # what the model looks back; without it each of its layers holds K/V of the whole window
        mine["STRATA_DFLASH_WINDOW"] = DFLASH_WINDOW
    if (a.fast or r.looks) and "STRATA_SNAP_DRAFTS" not in env:  # without it a draft from the context or a text is no longer than --mtp
        mine["STRATA_SNAP_DRAFTS"] = "8"
    return mine


def start_environment(r):
    """the variables of the server; those that this start sets itself are r.mine. The RAM may add an option to the command"""
    a, what, cmd, use, host, size, lies, many, qwen, usual, slots = r.a, r.what, r.cmd, r.use, r.host, r.size, r.lies, r.many, r.qwen, r.usual, r.slots
    muses, rpc, smooth = r.muses, r.rpc, r.smooth
    env = dict(os.environ)
    mine, ram_says, shelf_says = {}, "", ""
    if what == "run":
        mine = start_drafts(r, env)
        given = lambda flag: any(x == flag or x.startswith(flag + "=") for x in cmd)
        if muses:
            mine.update(muse_env(a, use, env))
        if not a.plain and qwen:
            mine.update({k: v for k, v in our_switches(size, [c[1] for c in use], given("--kv-host") or usual and lies > SMALL, given("--kv-host")).items() if k not in env})
        if rpc:
            mine = {k: v for k, v in mine.items() if k not in RPC_OFF}
            over = dict(RPC_ENV, **(RPC_ONE if many == 1 else {})) if qwen else {"STRATA_RPC_EXIT": "1"}  # another model: only that it ends with its worker
            mine.update({} if a.plain else {k: v for k, v in over.items() if k not in env})
        if many > 1 and not a.plain and qwen and not rpc and (a.mtp or slots and a.mtp is None):
            mine.update({k: v for k, v in SLOT_DRAFTS.items() if k not in env and k not in mine})
        kept, shelf_says = shelf(a.shelf) if qwen and not rpc and "STRATA_SHELF" not in env else ({}, "")
        whole_model = not rpc or env.get("STRATA_RPC_HANDOVER", "0") != "0"  # with --rpc only the PC that writes alone holds all of it
        if not a.plain and qwen and whole_model and 0 < size < LARGE:
            value = lambda flag: next((cmd[i + 1] for i, x in enumerate(cmd[:-1]) if x == flag), None)
            need, spare = ram_plan(model(), sum(c[2] for c in use), a.ctx * many, value("--kv"), given("--kv-host"))
            ram_says = ram_words(need, spare)
            # Chats put aside and the checkpoints of the one in use: the engine's 4096 MB is much of 16 GB, and less still where the model leaves no room
            # for them, because the experts would go to the SSD instead (issue #45: 4 to 5 GiB of swap in use on a laptop with 15.4 GiB)
            if ram_gib() < FEW_RAM and not given("--cache-ram"):
                most = 1024 if os.environ.get("RUSTING_INSTANCE") else 2048  # less in the pool, where another model may run beside it
                if kept:
                    most = SHELF_CACHE
                whole = lambda gib: min(most, max(256, int(gib * 1024) // 256 * 256))
                # A full window wants its room too; for a chat that far the ones put aside give way, but not below 1 GB as long as the model fits
                cache = max(whole(spare - window_grows(a.ctx * many, value("--kv"), given("--kv-host"))), min(whole(spare), 1024))
                cmd += ["--cache-ram", str(cache)]
                if cache < most:
                    ram_says += "%schats put aside get %d instead of %d MB of RAM, so that the model keeps its own (yours wins: -- --cache-ram MB)" % ("; " if ram_says else "", cache, most)
        # Earlier replies keep the model's own tokens, so their thinking is not read again; 2: also where the program leaves it out. Not with a
        # cache on the disk: after a restart the tokens are gone, and the state there would not fit the text
        if (a.keep_thinking or not a.plain and not given("--prompt-cache")) and qwen and "STRATA_KEEP_THINKING" not in env:
            mine["STRATA_KEEP_THINKING"] = "2" if a.keep_thinking else "1"
        if a.drop_thinking and not given("--preserve-thinking"):
            cmd += ["--preserve-thinking", "false"]
        if not a.plain and qwen and not rpc and "STRATA_READ_AHEAD" not in env:  # where earlier thinking leaves a chat, the rest is read again while nobody waits (44)
            mine["STRATA_READ_AHEAD"] = "1"
        # Replies and agents that go in circles (43): counting them changes nothing; doing something about them is asked for by name
        if "STRATA_LOOP_GUARD" not in env and (a.loop_guard or not a.plain) and a.loop_guard != "off":
            mine["STRATA_LOOP_GUARD"] = a.loop_guard or "log"
        # Thinking that went in circles is not shown to the model again (52): the rule of templates/qwen4, a change to the prompt that the owner asked for
        if qwen and (a.trim_loops or not a.plain and a.loop_guard != "off" and "STRATA_TRIM_LOOPS" not in env):
            mine["STRATA_TRIM_LOOPS"] = "0" if a.trim_loops == "off" else "1"
        if qwen and a.count_term:
            mine["STRATA_COUNT_TERM"] = "%g" % a.count_term
        if qwen and a.tool_check:
            mine["STRATA_TOOL_CHECK"] = "1"
        mine.update(kept)
        daily = getattr(a, "chat_modes", None) and env.get("STRATA_SHELF_ONLY_DAILY") == "1"  # the shelf of the pool's "daily" agents
        if (smooth or daily) and kept and "STRATA_REST" not in env:  # ten minutes after the last request the chats are on the SSD only (51)
            mine["STRATA_REST"] = SMOOTH_REST
        if not a.plain and qwen and "STRATA_WARM" not in env:  # while nobody asks, the experts that the CPU needs are read into the RAM (51); nothing if the model fits
            mine["STRATA_WARM"] = "1"
        if many > 1 and not a.plain and qwen and not rpc and "STRATA_QUEUE" not in env:  # a short message goes between two pieces of a long prompt (19, 50)
            mine["STRATA_QUEUE"] = "1"
        if not a.plain and "STRATA_DROP_GONE" not in env:  # a program that hangs up leaves the queue at once, and its prompt is not read to the end (39)
            mine["STRATA_DROP_GONE"] = "1"
        if not a.plain and qwen and "STRATA_CPU_STATS" not in env:  # the server's statistics also tell what the CPU really computed, for "rusting load" (41)
            mine["STRATA_CPU_STATS"] = "1"
        if a.boards:
            mine.update(board_env(a.boards, env))
        if not any(given(x) for x in ("--allowed-hosts", "--api-key", "--api-keys")) and "STRATA_API_KEY" not in env:
            mine.update(network(host))
        mine.update(settings(a))
        env.update(mine)
    env = card_env(use, env)
    r.env, r.mine, r.ram_says, r.shelf_says = env, mine, ram_says, shelf_says


def start_told(r):
    """what a start says before it runs: what it does by itself, the variables it sets, the command"""
    a, what, use, host, cmd, mine, qwen, muses = r.a, r.what, r.use, r.host, r.cmd, r.mine, r.qwen, r.muses
    by_itself, helps, theirs, reader, shelf_says, ram_says, other = r.by_itself, r.helps, r.theirs, r.reader, r.shelf_says, r.ram_says, r.other
    if by_itself:
        print("          every free card joined by itself, so that none idles (one card: --main N)")
    if what == "run" and helps:
        print("prompts : the CPU computes a part of the experts that are not on the card, so that it does not idle while a prompt is read. It rounds\n"
              "          differently from the card: answers can differ a little (without: --no-prefill-cpu)")
    if what == "run" and os.environ.get(rusting_tuned.LOSSY):  # set by a start file of "tune --lossy", the pool or the cluster
        print("answers : can differ from the usual ones, by these settings of a tuning with --lossy: %s" % os.environ[rusting_tuned.LOSSY])
    if what == "run" and a.loops:
        print("loops   : the middle layers run %d times: slower, other answers, more RAM for the window (docs/rustingstrata.md)" % a.loops)
    if what == "run" and a.jlens:
        print("jlens   : replies can be read at layers of the model (docs/rustingstrata.md); not verified with a real model or lens")
    if what == "run" and muses:
        print("muse    : %d tokens of window, in RAM; the CPU computes its attention and what does not fit the card%s" % (a.ctx, "s" * (len(use) > 1)))
    if what == "run" and r.file:
        print("other   : %s, %d tokens of window, none of Qwen4's switches. Never tried here" % (os.path.basename(r.file), a.ctx))
    if what == "run" and qwen:
        print("pictures: " + ("as behind \"--\"" if theirs else "off" if reader == "none" else
                              "on, " + reader if reader else "off (bin/bun-engine download vision, 614 MB)"))
    if what == "run" and a.endless:
        print("endless : a chat may outgrow its window; what the model no longer looks at is dropped then (patch 47)")
    if what == "run" and a.chat_modes:
        print("modes   : a request may name \"chat_mode\" normal, endless or daily; without one it is %s (patch 77, never run on a card)" % a.chat_modes)
    if what == "run" and qwen and r.many > 1 and len(use) == 1 and 0 < r.size < LARGE and not r.rpc:
        value = lambda flag: next((cmd[i + 1] for i, x in enumerate(cmd[:-1]) if x == flag), None)
        fit = chats_fit(r.size, a.ctx, None if value("--kv-host") else value("--kv") or "f16")
        if fit < r.many:
            print("chats   : this card has room for %d at once with %d tokens each, further ones wait. For more: a smaller --ctx" % (fit, a.ctx))
        elif r.moved:
            print("chats   : %d at once, their windows in RAM: on the card there is room for %d of them (kept there: --kv-host none)" % (r.many, chats_fit(r.size, a.ctx, a.kv or "q8")))
    if what == "run" and shelf_says:
        print("shelf   : " + shelf_says)
    if what == "run" and r.looked:
        print("lookup  : " + r.looked)
    if ram_says:
        print("ram     : " + ram_says)
    if other:
        print("build   : %s, so the usual one runs: bin/bun-engine rusting build --any-cpu" % other)
    if mine:
        print("env     : %s" % " ".join("%s=%s" % (k, shlex.quote(v)) for k, v in mine.items()))
    if "STRATA_ALLOWED_HOSTS" in mine:
        seen = [x for x in own_names() if x[0].isdigit()] if host in ("0.0.0.0", "::") else [host]
        print("network : %s   no key: trusted LAN only. Under another name (a container, a proxy) it answers 403: STRATA_ALLOWED_HOSTS=NAME" %
              "  ".join("http://%s:%d/v1" % (x, a.port) for x in seen))
    print("command : %s" % " ".join(cmd), flush=True)


def start(argv, what):
    r = Run()
    r.argv, r.what = argv, what
    r.cut = argv.index("--") if "--" in argv else len(argv)
    r.a = run_parser(what).parse_args(argv[:r.cut])
    use_model(r.a.model)
    start_refusals(r)
    start_this_pc(r)
    start_cards(r)
    start_command(r)
    start_environment(r)
    start_told(r)
    a, ds, muses, qwen, reader, binary, cmd, env = r.a, r.ds, r.muses, r.qwen, r.reader, r.binary, r.cmd, r.env
    if a.dry_run:
        return
    if what == "run":
        binaries.refresh("rusting")
    ready_to_run(ds, muses, r.file)
    if what == "run" and a.boards and not os.path.isfile(BOARDS):
        die("the library for the boards is not built: bin/bun-engine rusting build --boards")
    if what == "run" and a.loops and not os.path.isfile("%s/%d/loop_adapter_mlx.safetensors" % (LOOPS, a.loops)):
        die("no loop adapter in %s/%d: bin/bun-engine download loops" % (LOOPS, a.loops))
    if what == "run" and a.jlens and not os.path.isfile(os.path.expanduser(a.jlens)):
        die("no lens file at %s" % a.jlens)
    if what == "run" and qwen and reader not in (None, "none") and not os.path.isfile(reader):
        die("no image reader at %s: bin/bun-engine download vision" % reader)
    if what == "run" and env.get("STRATA_SHELF_ONLY_DAILY") == "1" and "STRATA_SHELF" in r.mine:
        shelf_for_daily(binary, env)
    folder = STATE + ("/pool-" + os.environ["RUSTING_INSTANCE"] if os.environ.get("RUSTING_INSTANCE") else "")  # one for each model of the pool
    os.makedirs(folder, exist_ok=True)
    os.chdir(folder)  # whatever the server writes lands here
    os.execve(binary, cmd, env)


def shelf_for_daily(binary, env):
    """the shelf that the pool added for "daily" agents alone (pools_plan.with_modes): a build from before patch 77 does not know
    STRATA_SHELF_ONLY_DAILY and would write every chat to the SSD, unencrypted. Then there is no shelf"""
    with open(binary, "rb") as f:
        if b"STRATA_SHELF_ONLY_DAILY" in f.read():
            return
    env.pop("STRATA_SHELF", None)
    print("warning : this engine is older than patch 77: no shelf, or every chat would go to the SSD. For \"daily\" chats: bin/bun-engine rusting build", flush=True)


if __name__ == "__main__":
    what, rest = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("-h", [])
    if what == "build" and rest in ([], ["--again"]):
        build(bool(rest))
    elif what == "build" and rest == ["--any-cpu"]:
        build_any()
    elif what == "build" and rest == ["--boards"]:
        build_boards()
    elif what in ("run", "calibrate"):
        start(rest, what)
    elif what == "cluster":
        import rusting_cluster
        rusting_cluster.cluster(rest)
    elif what == "model" and len(rest) < 2:  # for "cluster --rusting" on another PC; NAME: as "run --model NAME", or as "run --other" for Flash-Next
        if rest and rest[0] in FLASH_NEXT:
            print(flash_next_file(rest[0]))
        else:
            use_model(rest[0] if rest else None)
            print(model())
    elif what == "ahead":
        import read_ahead
        read_ahead.main(rest)
    elif what in ("tune", "check"):
        import rusting_tune
        getattr(rusting_tune, what)(rest)
    elif what == "load":
        sys.path.append(ROOT + "/benchmarks")
        import load
        print(load.__doc__.strip()) if rest[:1] in (["-h"], ["--help"]) else load.main(rest)
    else:
        print(__doc__.strip())
        sys.exit(0 if what in ("-h", "--help") else 2)
