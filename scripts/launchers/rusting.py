#!/usr/bin/env python3
"""Qwen4-35B-A3B and Muse on RustingStrata (third_party/rustingstrata, by Vasyl Trefilov), the standard engine, for the GTX 1660, RTX 2060 and RTX 3060.

usage: bin/bun-engine rusting build --boards            only the library for --boards (clang 17 or newer, cmake, ninja; on NixOS: nix-shell)
       bin/bun-engine rusting build                     compile it with patches/rustingstrata (Rust 1.95 or newer; on NixOS: nix-shell shell-rusting.nix)
                                                        If another PC of the pool has this version, it is taken from there (--again: compiled all the same)
       bin/bun-engine rusting build --any-cpu           a second build beside it, for every CPU with AVX2 instead of this PC's own (about 5 minutes). On
                                                        another PC (i5-10400) that one wrote 22 % faster; "rusting tune" compares the two
       bin/bun-engine rusting run [options] [-- engine options]
       --main N      the card, as nvidia-smi counts (default: the first GTX 16, else the first card)
       --cards 0,1   one model on several cards, its layers divided ("all": every card, the GTX 16 first; the last one also computes
                     the output and the drafts). More experts are in video memory; the cards work one after the other
                     Without --main and --cards a second card joins by itself, so that it does not idle: 4 GB or more, below 24 GB, and
                     no program holds 1 GB of it (a game, another model). For one chat; not with --parallel, --plain, --boards, --loops,
                     --rpc or in the pool. Never run on two real cards
       --split 40,60   with --cards: the share of the layers in percent (default: by the free memory)
       --ctx N       window in tokens (262144)     --port N      (8080; address: Q4_HOST)
                     From 65536 on (all chats of --parallel together), what fits the card is set by itself and printed; yours wins:
                       8 GB or less   the window in RAM (--kv-host all), with less than 24 GB of RAM in 4 bits (--kv q4), else in 8
                       below 24 GB    the window on the card in 8 bits (--kv q8) instead of the engine's 16; from token 65536 on a prompt
                                      only loads the cells it has picked (STRATA_CUDA_QSA_GATHER, +22 % at 128K on an RTX 3060)
                       both           1 MTP draft, prompts in pieces of up to 4096 tokens (GTX 16: 2048) that borrow the experts' room, and
                                      the memory switches of our patches (printed as "env"); below 24 GB of RAM up to 2 GB for chats put aside,
                                      less where the model leaves no room for them (the line "ram" then says so)
       --deepseek    DeepSeek V4.1 Flash (1214) instead of Qwen4: first "bin/bun-engine download deepseek" (214 GB; DEEPSEEK_DIR=/folder
                     for another disk, DEEPSEEK_MODEL=/path for the first file of another build). Every card is used (--main N: one). Greedy decoding only, and none of
                     the switches below that are about Qwen4. Never run with the real model
                     On two PCs: "bin/bun-engine cluster --deepseek [USER@]OTHER_PC"
       --muse        Muse Glimmer 1.5 30B instead of Qwen4 (first "bin/bun-engine download muse", 11.7 GB; MUSE_MODEL = another file). Every card is
                     used, the largest first (--main N: one); what does not fit is computed by the CPU. The window lies in RAM without compression
                     (about 27 KB a token) and its attention is computed by the CPU: slower the longer the chat. Without --ctx it is 65536 tokens
                     below 24 GB of RAM, else 262144. One request at a time, no temperature, and an answer appears when it is complete. None
                     of the options for Qwen4 below. Never run with the real model. On llama.cpp: "bin/bun-engine start muse --llama"
       --plain       none of our switches, and --chunk 512 as in 1.9.0: if it does not start otherwise, or to compare
       --boards N    N FPGA 1768 boards compute whole expert layers in place of the CPU (patch 25): one board holds 10 of the 40. First
                     "rusting build --boards"; the boards' setup is in docs/fpga.md. They round the experts once more, so
                     answers change a little. Which layers: --set STRATA_BOARD_LAYERS=0,1,2. BUN_ENGINE_FPGA="--fpga-mock" simulates them
       --loops N     every token goes 2 or 3 times through the middle layers (Looped-Qwen4, patch 27; first "bin/bun-engine download loops",
                     47 MB). Its makers saw shorter thinking in planning and bug fixing and no better answers; others measured 24 % (2)
                     and 40 % (3) less tok/s on an RTX 4070 Ti. The window takes up to 40 % (2) or 80 % (3) more RAM. Changes the answers
       --vision X    pictures in the chat: by itself once "bin/bun-engine download vision" (614 MB) is done; off, or another mmproj file. The file
                     is only opened while a picture is read. A chat with a picture writes without MTP drafts. Smaller pictures, fewer
                     tokens: --set STRATA_IMAGE_MAX_TOKENS=1024 (4096; a 1920x1080 screenshot takes about 2000)
       --mtp N       draft N tokens a step (1 below 24 GB of video memory, else the engine decides; 0: none)
       --parallel N  chats answered at once, each with the whole window; their RAM grows with their length. MTP drafts then only help
                     while a single chat writes: set by itself between 8 and 24 GB, elsewhere with --mtp 1 (patch 33)
       --dry-run     only show the command
       --fast        smaller KV cache (--kv q4), 1 MTP draft and drafts from the context (--spec-type ngram-mod), up to 8
                     tokens long (STRATA_SNAP_DRAFTS=8, costs some VRAM); what you give yourself wins. Answers can differ
                     slightly, and nobody has measured it here.
       --bridge      DraftBridge: longer drafts where the answer repeats text of the prompt or itself (edits, code). Sets
                     STRATA_DRAFTBRIDGE=1, --spec-type ngram-mod and, without --mtp, 1 MTP draft. Not measured.
       --rpc HOST:PORT   the first layers are computed by another PC, where the engine runs as "rpc-worker" with the same model and
                     the same --kv. A prompt is read in pieces of one size then (--chunk, 512), and while this PC computes one, the
                     other PC computes the next. A turn reads the last reply again, a chat that was put aside all of it, and with
                     --parallel no chat drafts. --split 40,60: the other PC's share of the layers first. Not with pictures, --boards,
                     --loops, --fast, --bridge or --specfit. Never run on two PCs
       --specfit     SpecFit, chain form: each step checks only as many drafts as are likely to pay off. Sets STRATA_SPECFIT=1,
                     STRATA_MTP_ADAPT=0 (else the engine's own rule mostly allows one) and, without --mtp, 4 MTP drafts. Not measured.
       --draft-min-p P   Strata's rule for drafts: another one only while the draft layer gave the one before at least the probability P (0.5 is
                     Strata's value). Sets STRATA_DRAFT_MIN_P=P (patch 40) and, without --mtp, 3 MTP drafts. In Strata 3 drafts took an RTX 3060
                     from 61 to 71-86 tok/s; not measured here. "rusting tune" tries 0.5, 0.8 and 0.3 and keeps what is faster
       --draft-skip A-B   drafts by the model itself that leave out its layers A to B (counted from 0; "20-35" keeps the first 20 and the last 4
                     of Qwen4's 40) and take only experts on the card; the check after them runs every layer, so the answers stay. Instead of
                     the draft head: sets STRATA_DRAFT_SKIP=A-B (patch 42), STRATA_CACHE_DRAFT=2 unless you set it, and no --mtp. The form of an
                     early exit that needs no training (SWIFT, CLaSp); those papers measured 1.3 to 1.7 times on Llama. Never run on a card:
                     "rusting tune" tries three ranges and keeps one only where it writes faster than the draft head
       --dflash [FILE]   drafts by DFlash2, a small model of its own (first "bin/bun-engine download dflash2", 431 MB), in place of the MTP layer: up to 7
                     tokens at once. How many follows its hits (STRATA_DFLASH_GATE=1): one more after a draft that was all right, one less
                     after one that was all wrong, a pause when even one is wrong; --mtp N: at most N. It keeps the last 2,048 tokens
                     (STRATA_DFLASH_WINDOW=2048, patch 46), which is as far as it looks back. Elsewhere, with the whole model on the
                     card, it wrote code 1.5 times as fast as MTP and prose as fast; with experts on the CPU it was slower on an RTX 3060.
                     So "rusting tune" tries it once the file is there. For one chat on one card. Never run here
       --kv X (q8 | q4 | f16)   --kv-host X (all | N | none)   --chunk N (tokens of a prompt read at once, or dynamic)   --threads N
       --vram-margin MB   --spec X (ngram-mod, ...)   --ple-rows X (auto | ram | disk)   --pin   --fast-cpu   --prefill-cpu   --arena
                     the engine's own options of these names (--spec: --spec-type), here so that they need no "--"
       --no-prefill-cpu   while a prompt is read, the CPU only copies. Without this option it computes a part of the experts that are
                     not on the card (the engine's --prefill-cpu, set by itself below 24 GB of video memory, not with --plain, --boards
                     or --rpc), so that it does not idle. It rounds differently from the card: answers can differ a little, also
                     between two runs. Not measured on a card by us
       --keep-thinking   the model sees its earlier thinking again also when your program leaves it out (Qwen4 is made for that); it takes room in
                     the window. Without this option only what your program sends back counts, and is not read again (patch 34)
       --smooth        for a PC that is used all day: --shelf 8, --endless, and ten minutes after the last request the chats leave the RAM for the
                     SSD (patch 51; other seconds: --set STRATA_REST=N). The first message after that waits for the SSD, 1 to 4 s (calculated).
                     The chats lie there unencrypted. Not in the cluster and not with --plain. Never run on a real card
       --endless       a chat may grow longer than its window: at three quarters each attention layer keeps what was looked at most and gives the rest back,
                     beside the chat (patch 47, STRATA_ENDLESS=1). Words that nothing looked at lately are lost to the model; "bun-engine diet" finds
                     such passages again. Also with several cards and with --rpc ("cluster --rusting PC --endless"), not with --deepseek. Never run
       --drop-thinking   the opposite, to save the window: with your next message the thinking of earlier turns leaves the chat (the engine's
                     --preserve-thinking false). The model no longer knows it. What must be read again for that is read while you read the
                     answer (STRATA_READ_AHEAD=1, patch 44; set in any case, since a program can do the same. --set STRATA_READ_AHEAD=0: not)
       --loop-guard X  replies and agents that go round in circles (patch 43). Words with commas, such as act,note:
                     log (what "run" sets): only a line in the log and a count; no answer changes
                     act: thinking that repeats itself is closed, an answer ends, a tool call that brought the same result three times is refused
                     redraw: as act, but thinking that loops first starts again with another seed
                     note: the model is told, behind the last tool result, that its calls go in circles
                     end: also, after twice as many rounds the server answers itself, without a call, so the agent stops
                     off: nobody looks. What counts as a circle: rounds=3,similar=0.83. A request can ask for its own with "loop_guard". Never
                     run on a card
       --count-term X  a penalty against loops of short lines, which DRY lets through (patch 43; X = 1 is a guess, 0 to 5, off by default)
       --shelf GB      what was read of a chat stays on the SSD (runs/rusting/shelf, up to so many GB): after a restart, another model in between
                     or when the RAM had no room for the chat, only new text is read (patch 37). The chats lie there unencrypted, readable for
                     your user only. RUSTING_SHELF=GB: always; --shelf 0: not this time. 10 GB of the disk stay free
       --tail-skip N   leaves out CPU experts that every token ranks at N or lower (answers change a little)
       --short N       prompts below N tokens go word by word (32)
       --set NAME=VALUE   a setting of the engine (environment). The switches of our patches go this way too:
                     patches/rustingstrata/README.md lists them, and "rusting tune" tries every one
       --build any   the second build of "rusting build --any-cpu" instead of the usual one; if it is older than the source, the usual one runs
       bin/bun-engine rusting tune [run options] [--tokens N] [--fill N] [--minutes N] [--each]
                     on a card of 8 GB or less with a long window and 24 GB of RAM or more it starts from --chunk 512, the best measured on a
                     GTX 1660 with 31 GiB of RAM (issue #23); with less RAM from the bigger pieces that "rusting run" sets by itself
                     as "strata tune": tries drafts, prompt pieces, room for experts, CPU threads and switches, keeps what is faster and writes
                     runs/rusting/start-tuned.sh, which "start rusting" uses; also behind a long prompt (--fill, 22500 tokens; 0 = never).
                     With cards that joined by themselves it first tries each one alone, and later prompts without the CPU's help.
                     What changes the answers is only told, not taken. With FPGA boards in the PC it also tries --boards, and says that answers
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
       bin/bun-engine rusting tune --report        only that report, with all of its measurements; goes on where it stopped
       bin/bun-engine rusting tune --math          only the questions, with the settings of start-tuned.sh; goes on where it stopped
       bin/bun-engine rusting tune --jepa          only that last step; goes on where it stopped
       bin/bun-engine rusting tune --prompt [--goal N] [--fill N] [--minutes N]
                     only what reads unseen prompts (8000 tokens) faster, on top of start-tuned.sh; shows which kernels and which parts of a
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
file of 15.5 GB; never run here). QUANT_NAME in the environment does the same, RUSTING_MODEL names any file.
The source is third_party/rustingstrata (a git submodule) with patches/rustingstrata; RUSTING_SRC builds another folder as it is.
The server has no key and no web page. It listens on 127.0.0.1; Q4_HOST=0.0.0.0 opens it to the network (trusted LAN only).
It answers under this PC's own names and addresses; another name, such as that of the PC around a container: STRATA_ALLOWED_HOSTS=NAME,NAME.
The version is 1.9.1 with patches/rustingstrata, never run on a card with them. On a card below 24 GB their switches are set; one of them
off: STRATA_...=0 (--set or the environment), all off: --plain. gredo11dev measured 1.9.0 on a GTX 1660 with 31 GiB of RAM: 28-32 tok/s, prompts 343-366 (issue #23). With 16 GB expect less: the model does not fit the RAM then.
"""
import argparse
import glob
import ipaddress
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import ports  # noqa: E402  every standard port, in one place (scripts/tools/ports.py)

import binaries  # noqa: E402
import engines  # noqa: E402
import qwen4_files  # noqa: E402
import ram  # noqa: E402
from launchlib import DEEPSEEK_DIR, DEEPSEEK_ENGRAM, DEEPSEEK_FILES, find_qwen  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STATE = os.environ.get("RUSTING_DIR") or ROOT + "/runs/rusting"
SRC = os.environ.get("RUSTING_SRC") or STATE + "/src"  # RUSTING_SRC: a source folder of your own, taken as it is; else the recorded commit with patches/rustingstrata (scripts/engines.py)
BIN = os.environ.get("RUSTING_BIN") or STATE + "/target/release/rustingstrata"
# A second build beside it, for every CPU with AVX2 (x86-64-v3) where the first is for this PC's own CPU: "rusting build --any-cpu", "rusting run --build any".
# On an i5-10400 the engine's own target-cpu=native was 22 % slower than x86-64-v3 (github.com/nicoloproietti/qwen4-gtx1660); "rusting tune" compares the two
ANY = STATE + "/target-any/release/rustingstrata"
BOARDS_BUILD = STATE + "/boards"
BOARDS = os.environ.get("RUSTING_BOARDS_LIB") or BOARDS_BUILD + "/libbun-engine-experts.so"  # patches/tritfabric/05
LOOPS = os.environ.get("RUSTING_LOOPS") or ROOT + "/models/loops"  # its folders 2 and 3: a loop adapter each (patch 27)
# Qwen4's image reader, a file of its own: from "download vision", or the one of the AitherZeal model (the same file)
VISION = [ROOT + "/models/" + folder + "/mmproj-Qwen4-35B-A3B-Q8_0.gguf" for folder in ("vision", "qwen4-ternary")]
MUSE = ROOT + "/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-hybrid-TQ1_0.gguf"  # "download muse"; MUSE_MODEL: another file
MUSE_WINDOW = 65536  # tokens, where the RAM is small: the engine keeps Muse's window in 32 bits, 1.7 GB for so many
MUSE_MARGIN = 300  # MiB of each card that Muse's weights leave free; the engine itself would fill the last one to the brim
QWEN_ONLY = ("--fast", "--boards", "--loops", "--vision", "--mtp", "--bridge", "--specfit", "--draft-min-p", "--draft-skip", "--dflash", "--keep-thinking", "--drop-thinking", "--endless", "--smooth", "--count-term", "--shelf", "--kv", "--kv-host", "--chunk", "--spec",
             "--ple-rows", "--tail-skip", "--short", "--split")
NEEDS = (1, 95)  # rust-version in its Cargo.toml
LONG = 65536  # from this window on a small card has to keep it in RAM, and a middle one has more room for experts with it in 8 bits
LONG_SMALL = (("--kv", "q8"), ("--kv-host", "all"), ("--chunk", "dynamic"))
PLAIN_SMALL = LONG_SMALL[:2] + (("--chunk", "512"),)  # what starts without our patches (issue #24)
# the engine's 16 bits take 5 GB at 256K; on an RTX 3060 8 bits took its owner from 52 to 72 tok/s (reports/Qwen4 in RustingStrata on three small cards.md)
LONG_MIDDLE = (("--kv", "q8"), ("--chunk", "dynamic"))
FEW_RAM = 24  # GiB: below it the window of a small card is in 4 bits, because the RAM runs out before the card does
# patches/rustingstrata, on a small card (none changes what is computed; a longer prompt piece rounds a little differently):
# the saved state in RAM (02); faster kernels for the experts on the CPU, and their rows fetched ahead (12); a step of writing in fewer launches (28);
# a reply and the last turn's start stay read, also with --parallel (29); the SSD is asked early for the experts that a prompt needs, and side requests
# below 2048 tokens leave the RAM before a long chat does (49)
SMALL_ENV = {"STRATA_SAVED_HOST": "1", "STRATA_IQ3_FAST": "1", "STRATA_ROW_PF": "1568", "STRATA_HC_FUSE": "1", "STRATA_KEEP_TURNS": "1",
             "STRATA_SSD_ASK": "1", "STRATA_KEEP_LONG": "2048"}
SLOT_DRAFTS = {"STRATA_PARALLEL_DRAFTS": "1", "STRATA_MTP_WINDOW": "32768"}  # with --parallel: a chat that writes alone drafts (31)
# with a window that lies in RAM: its RAM grows with the chat (14), the draft head keeps 32768 tokens (15), prompts borrow the experts' room (16)
LONG_ENV = {"STRATA_KV_STEPS": "1", "STRATA_MTP_WINDOW": "32768", "STRATA_PF_LEND": "1", "STRATA_PF_PARK_MB": "0", "STRATA_CHUNK_MAX": "4096"}
GTX16_CHUNK = "2048"  # its own computing is the limit there: more tokens at once would only take more room
# the window on the card: from this token on a prompt loads the picked cells only. On an RTX 3060 781 -> 950 tok/s at 128K (upstream PR 377), slower before 64K
MIDDLE_ENV = {"STRATA_CUDA_QSA_GATHER": "65536"}
# with --rpc the engine reads a prompt in pieces of one size: no growing piece, and nothing to borrow for it (16). 512 is the size that
# starts on a GTX 1660 without our patches (issue #24). And a reply is not kept (31): see STRATA_RPC_HISTORY
RPC_CHUNK = 512
RPC_OFF = ("STRATA_PF_LEND", "STRATA_PF_PARK_MB", "STRATA_CHUNK_MAX", "STRATA_KEEP_TURNS")
# the other PC computes the next piece while this one computes; when the other PC is lost, the server ends; and the next turn starts where
# the history ended, because the other PC cannot hold a reply's state beside it: a reply whose thoughts the next prompt leaves out would
# make both read the whole chat again (35)
RPC_ENV = {"STRATA_RPC_AHEAD": "1", "STRATA_RPC_EXIT": "1", "STRATA_RPC_HISTORY": "1"}
RPC_ONE = {"STRATA_RPC_GUESS": "auto"}  # one chat: the other PC computes a guessed token ahead (38), if that is faster than drafts
SHELF_FREE = 10  # GB of the disk that --shelf does not touch
SMOOTH_SHELF, SMOOTH_REST = 8, "600"  # --smooth: GB of the shelf; seconds after which the chats leave the RAM
SHELF_CACHE = 512  # MB for chats put aside with --shelf and little RAM: what does not fit comes back from the SSD in a second or so
# What a start can count on in RAM, in GiB (estimates from research_notes/rustingstrata_three_cards/08-files-and-machine.md): a card holds its size less
# CARD_REST of weights (buffers, the room kept free); the rest of the model file stays in RAM. A window takes KV_BYTES a token; one in RAM grows with
# the chat (patch 14), so WINDOW_COUNTED tokens of it count. SYSTEM_RAM is for the system itself. UD-IQ3_XXS, 6 GB card, 16 GB of RAM: 12 of 14 GiB
CARD_REST, SYSTEM_RAM, WINDOW_COUNTED = 1.8, 1.5, 65536
KV_BYTES = {"q4": 5200, "q8": 10400, "f16": 20800}
SMALL = 8192  # MiB: a GTX 1660 or RTX 2060 has 6144
LARGE = 24000  # MiB: from here on the engine decides, the model fits
TOGETHER = 20000  # MiB of all cards of one model: see window_size
# our option: the engine's, where it takes a value; and those that are only on or off
VALUES = {"--kv": "--kv", "--kv-host": "--kv-host", "--chunk": "--chunk", "--spec": "--spec-type", "--threads": "--threads", "--vram-margin": "--vram-margin",
          "--ple-rows": "--ple-rows", "--tail-skip": "--tail-skip", "--short": "--short", "--split": "--split"}
SWITCHES = ("--pin", "--fast-cpu", "--prefill-cpu", "--arena")
DFLASH_DRAFTS = 7  # tokens a step at most: its block has 8 places, and the first one is the token that is there already
DFLASH_WINDOW = "2048"  # tokens DFlash2 for Qwen4-35B looks back (its sliding_window)
# Nothing idles (the owner's wish of 29 December 2026). While a prompt is read, the card computes and the CPU only copies: with CPU_READS the
# CPU computes a part of the experts that are not on the card, and the engine moves that part until both take the same time for a layer.
# The CPU rounds differently from the card, as it does for every token that is written, so answers can differ a little, also between two
# runs. Never measured on a card by us; the engine's own benchmark commands use it, with the model in RAM (--arena), which 16 GB do not allow
CPU_READS = "--prefill-cpu"
# ... and a second card of the PC joins by itself if it is as small as the first (below LARGE), has JOIN MiB or more and no program holds
# BUSY MiB of it (a game, another model)
JOIN, BUSY = 4096, 1024


def say(*a):
    print(*a, flush=True)


def die(text):
    raise SystemExit("rusting: " + text)


def use_model(name):
    """--model NAME: from here on model() is that file. NAME: one of scripts/launchers/qwen4_files.py ("abliterated"), else a quant as QUANT_NAME takes it"""
    if name:
        os.environ["QUANT_NAME"] = qwen4_files.quant(name)
        os.environ.pop("RUSTING_MODEL", None)  # what is asked for by name wins over a file from the environment


def model():
    if os.environ.get("RUSTING_MODEL"):
        return os.environ["RUSTING_MODEL"]
    quant = os.environ.get("QUANT_NAME", "UD-IQ3_XXS")
    folder = os.environ.get("Q4_MODELS") or ROOT + "/third_party/bantam/models/unsloth"
    name = "/Qwen4-35B-A3B-%s-00001-of-00002.gguf" % quant
    usual = "%s/%s" % (folder, quant)
    return (usual if os.path.isfile(usual + name) else find_qwen(quant) or usual) + name


def image_reader(wanted=None):
    """the engine's --mmproj for "--vision WANTED": a file, "none", or None without one (the engine then looks beside the model)"""
    wanted = wanted or os.environ.get("RUSTING_VISION")
    if wanted:
        return "none" if wanted == "off" else os.path.abspath(os.path.expanduser(wanted))
    return next((f for f in VISION if os.path.isfile(f)), None)


def deepseek():
    """(first file of DeepSeek, its Engram table)"""
    first = os.environ.get("DEEPSEEK_MODEL") or DEEPSEEK_DIR + "/" + DEEPSEEK_FILES[0][0]  # RUSTING_MODEL is Qwen4's
    return first, os.path.join(os.path.dirname(first), DEEPSEEK_ENGRAM)


def muse():
    return os.environ.get("MUSE_MODEL") or MUSE


def muse_env(a, use, env):
    """what the engine reads about Muse: the threads, and with several cards how much of its weights each one takes before the next has its turn"""
    import dual
    out = {"RAYON_NUM_THREADS": str(a.threads or len(dual.cores()))}
    if len(use) > 1:  # below what the margin leaves, or the engine would never go on to the next card
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
            free = {int(x.split(",")[0]): int(x.split(",")[1]) for x in r.stdout.splitlines() if x.strip()}
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            free = {}
        room = min(free.get(n, size) for n, _, size in use[:-1]) - (a.vram_margin or MUSE_MARGIN) - 300
        out["STRATA_DS_ROOM_GB"] = "%.2f" % (max(room, 0) * 2**20 / 1e9)
    return {k: v for k, v in out.items() if k not in env}


def cards():
    """[(number as nvidia-smi counts, name, MiB)]"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return []
    rows = ([y.strip() for y in x.split(",")] for x in r.stdout.splitlines())
    return [(int(p[0]), p[1], int(p[2])) for p in rows if len(p) == 3 and p[0].isdigit() and p[2].isdigit()]


def build(again=False):
    """from another PC of the pool if one has this version, else compiled here, for all of them (scripts/binaries.py)"""
    if os.environ.get("RUSTING_SRC"):
        return compile_here(False)
    engines.ready("rustingstrata")  # first: it saves edits, which make another version
    if not binaries.build("rusting", compile_here, again):
        print("built   : %s/target/release/rustingstrata" % STATE)
    if os.path.isfile(ANY) and any_build():  # the second build follows the source too
        build_any()


def build_any():
    """the same source for every CPU with AVX2, beside the usual build"""
    if not os.environ.get("RUSTING_SRC"):
        engines.ready("rustingstrata")  # as build() does: it saves edits, which make another version
    compile_here(True, beside=True)


def any_build():
    """why the second build cannot be used; "": it can"""
    if not os.path.isfile(ANY):
        return "there is no build for every CPU yet"
    try:
        with open(ANY + ".made-of") as f:
            made = f.read().strip()
    except OSError:
        made = ""
    return "" if os.environ.get("RUSTING_SRC") or made == binaries.wanted("rusting") else "the build for every CPU is older than the source"


def native_build():
    """is the usual build made for this PC's own CPU? (One that the pool shares is for every CPU already)"""
    note = binaries.read_note("rusting")
    return os.path.isfile(BIN) and not (note or {}).get("any")


def compile_here(any_cpu, beside=False):
    """any_cpu: also for the CPUs of other PCs.   beside: into the folder of the second build, which no other PC takes"""
    cargo = shutil.which("cargo") or die("no cargo: on NixOS run this inside nix-shell shell-rusting.nix, elsewhere install Rust 1.95 or newer")
    out = subprocess.run(["rustc", "--version"], capture_output=True, text=True).stdout if shutil.which("rustc") else ""
    found = re.match(r"rustc (\d+)\.(\d+)", out)
    if found and (int(found[1]), int(found[2])) < NEEDS:
        die("%s is too old, it wants %d.%d or newer (NixOS: nix-shell shell-rusting.nix)" % ((out.strip(),) + NEEDS))
    if not os.environ.get("RUSTING_SRC"):
        engines.checkout("rustingstrata", SRC)
    target = os.path.dirname(os.path.dirname(ANY)) if beside else STATE + "/target"
    if beside and os.path.exists(ANY + ".made-of"):
        os.remove(ANY + ".made-of")
    if not beside:
        binaries.drop_note("rusting")
    env = dict(os.environ)
    if any_cpu:
        env["RUSTFLAGS"] = (env.get("RUSTFLAGS", "") + " " + binaries.ANY_CPU_RUST).strip()  # takes the place of target-cpu=native
    # from inside the folder, so that its .cargo/config.toml (target-cpu=native) counts; --locked: only the listed versions
    if subprocess.call([cargo, "build", "--release", "--locked", "--target-dir", target], cwd=SRC, env=env):
        die("the build failed (see above)")
    if beside:
        os.makedirs(os.path.dirname(ANY), exist_ok=True)
        with open(ANY + ".made-of", "w") as f:
            f.write("" if os.environ.get("RUSTING_SRC") else binaries.wanted("rusting"))
    elif not os.environ.get("RUSTING_SRC"):
        binaries.write_note("rusting", any_cpu)
    print("built   : %s/release/rustingstrata%s" % (target, "   (\"rusting tune\" compares it with the usual build; by hand: rusting run --build any)" if beside else ""))


def build_boards():
    """the board code of third_party/tritfabric as a library that the engine loads"""
    for tool in ("clang++", "cmake", "ninja"):
        shutil.which(tool) or die("no %s: on NixOS run this inside nix-shell, elsewhere install clang, cmake and ninja-build" % tool)
    source = ROOT + "/runs/tritfabric"  # as "bun-engine llama build" has it
    engines.ready("tritfabric")
    engines.checkout("tritfabric", source)
    for cmd in (["cmake", "-S", source + "/host", "-B", BOARDS_BUILD, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_COMPILER=clang++"],
                ["ninja", "-C", BOARDS_BUILD, "bun-engine-experts"]):
        if subprocess.call(cmd):
            die("the build failed (see above)")
    print("built   : %s/libbun-engine-experts.so" % BOARDS_BUILD)


def board_env(n, env):
    """what the engine needs for N boards. The pool says in BUN_ENGINE_FPGA which ones are ours (--fpga-first)"""
    given = env.get("BUN_ENGINE_FPGA", "").split()
    if not any(x in ("--fpga", "--fpga-mock", "--fpga-mock-dsp") for x in given):
        given.insert(0, "--fpga")
    if "--fpga-cards" in given:
        i = given.index("--fpga-cards")
        given[i:i + 2] = []
    return {"STRATA_BOARDS": BOARDS, "BUN_ENGINE_FPGA": " ".join(given + ["--fpga-cards", str(n)])}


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


def run_parser(what):
    """the options of "rusting run"; "tune" and "check" take them too"""
    ap = argparse.ArgumentParser(prog="bin/bun-engine rusting " + what, allow_abbrev=False)
    ap.add_argument("--model", metavar="NAME")
    ap.add_argument("--main", type=int, action=Where)
    ap.add_argument("--cards", action=Where)
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--plain", action="store_true")
    if what == "calibrate":
        ap.add_argument("--minutes", type=int, default=30)
        return ap
    if what == "run":
        ap.add_argument("--deepseek", action="store_true")
        ap.add_argument("--muse", action="store_true")
        ap.add_argument("--rpc", metavar="HOST:PORT")
    ap.add_argument("--port", type=int, default=ports.ENGINE)
    ap.add_argument("--boards", type=int, choices=range(1, 5), metavar="N")
    ap.add_argument("--loops", type=int, choices=(2, 3))
    ap.add_argument("--vision", metavar="off|FILE")
    ap.add_argument("--mtp", type=int)
    ap.add_argument("--parallel", type=int)
    ap.add_argument("--bridge", action="store_true")
    ap.add_argument("--specfit", action="store_true")
    ap.add_argument("--draft-min-p", type=float, metavar="P")
    ap.add_argument("--draft-skip", metavar="A-B")
    ap.add_argument("--dflash", nargs="?", const="usual", metavar="FILE")
    ap.add_argument("--cycles", help=argparse.SUPPRESS)  # until 29 December 2026; says what took its place
    ap.add_argument("--keep-thinking", action="store_true")
    ap.add_argument("--endless", action="store_true")
    ap.add_argument("--smooth", action="store_true")
    ap.add_argument("--drop-thinking", action="store_true")
    ap.add_argument("--loop-guard", type=loop_guard, metavar="X")
    ap.add_argument("--count-term", type=float, metavar="X")
    ap.add_argument("--build", choices=("any",))
    ap.add_argument("--shelf", type=float, metavar="GB")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    for flag in VALUES:
        ap.add_argument(flag, type=int if flag in ("--threads", "--vram-margin", "--tail-skip", "--short") else str)
    for flag in SWITCHES:
        ap.add_argument(flag, action="store_true")
    ap.add_argument("--no-prefill-cpu", action="store_true")
    return ap


def skip_range(text):
    """A and B of --draft-skip A-B, None if it is not such a range"""
    a, _, b = text.partition("-")
    return (int(a), int(b)) if a.strip().isdigit() and b.strip().isdigit() and 1 <= int(a) <= int(b) else None


def dflash_file(name="usual"):
    """the DFlash2 draft model of --dflash; None: not there. "usual": DFLASH_MODEL, or what "download dflash2" fetched"""
    if name not in ("usual", True):
        return os.path.abspath(name) if os.path.exists(name) else None
    given = os.environ.get("DFLASH_MODEL")
    if given:
        return given if os.path.isfile(given) else None
    folder = os.environ.get("Q4_MODELS") or ROOT + "/third_party/bantam/models/unsloth"  # where bin/bun-engine puts it
    there = [f for d in dict.fromkeys((os.path.dirname(os.path.dirname(model())), folder)) for f in glob.glob(glob.escape(d) + "/MTP/dflash-*.gguf")]
    return min(there, key=os.path.getsize, default=None)  # the smaller one leaves more room for experts


def settings(a):
    if any("=" not in x for x in a.set):
        die("--set wants NAME=VALUE")
    return dict(x.split("=", 1) for x in a.set)


def shelf(wanted):
    """what the engine reads about --shelf GB ({}: none), and what to say about it"""
    if wanted is None:
        try:
            wanted = float(os.environ.get("RUSTING_SHELF") or 0)
        except ValueError:
            die("RUSTING_SHELF wants a number of GB")
    if wanted <= 0:
        return {}, ""
    folder = there = STATE + "/shelf"
    have = sum(os.path.getsize(os.path.join(d, f)) for d, _, files in os.walk(folder) for f in files) / 2**30
    while not os.path.isdir(there):
        there = os.path.dirname(there)
    fits = min(wanted, have + shutil.disk_usage(there).free / 2**30 - SHELF_FREE)
    if fits < 1:
        return {}, "off, the disk is too full (%d GB of it stay free)" % SHELF_FREE
    return {"STRATA_SHELF": folder, "STRATA_SHELF_GB": "%.1f" % fits}, "what was read stays in %s, up to %.1f GB. The chats lie there unencrypted" % (folder, fits)


def slow_first(c):
    """the order of the cards for one model on several: the last one also computes the output and the drafts, so the fastest goes last. A GTX 16
    first, then by memory: GTX 1660, RTX 2060, RTX 3060"""
    return "GTX 16" not in c[1].upper(), c[2]


def window_size(use):
    """MiB of the card that decides where a long window lies (long_window). For one model on several cards usually the smallest one. But from TOGETHER
    MiB on, such as a GTX 1660, an RTX 2060 and an RTX 3060, they hold nearly the whole model beside a window in 8 bits, and each card only
    keeps the window of its own layers: then as on a card of 12 GB, not in RAM"""
    size = min((c[2] for c in use), default=0)
    return max(size, SMALL + 1) if len(use) > 1 and 0 < size <= SMALL and sum(c[2] for c in use) >= TOGETHER else size


def usual_card(found):
    return next((c[0] for c in found if "GTX 16" in c[1].upper()), found[0][0])


def in_use():
    """{number: MiB of the card that programs hold now}; {} if nvidia-smi does not say"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return {}
    rows = ([y.strip() for y in x.split(",")] for x in r.stdout.splitlines())
    return {int(p[0]): int(p[1]) for p in rows if len(p) == 2 and p[0].isdigit() and p[1].isdigit()}


def free_cards(a, found, used=None):
    """Qwen4 without --main and --cards: the usual card and every other small one that no program uses, as --cards wants them
    (None: the usual card alone). Not in the pool, which gives each model its cards. used: in_use(), for the tests"""
    if a.main is not None or a.cards is not None or len(found) < 2 or os.environ.get("RUSTING_INSTANCE"):
        return None
    first = usual_card(found)
    if next(c[2] for c in found if c[0] == first) >= LARGE:  # the model fits that card
        return None
    used = in_use() if used is None else used
    join = [c for c in found if c[0] == first or JOIN <= c[2] < LARGE and used.get(c[0], BUSY) < BUSY]
    return ",".join(str(c[0]) for c in sorted(join, key=slow_first)) if len(join) > 1 else None


def join_free(a, found):
    """one chat of Qwen4 on one card would leave the other cards of the PC idle: sets a.cards to free_cards() and says whether it did. Only for
    what was tried with two simulated cards: one chat, no boards, no loops, no other PC, no drafts by the experts (those are for one card)"""
    other = getattr(a, "deepseek", False) or getattr(a, "muse", False) or getattr(a, "rpc", None) or a.plain or a.boards or a.loops or a.dflash
    if other or (a.parallel or 1) > 1 or getattr(a, "draft_skip", None) or "STRATA_CACHE_DRAFT" in dict(os.environ, **settings(a)):
        return False
    joined = free_cards(a, found)
    a.cards = joined or a.cards
    return bool(joined)


def cpu_reads(a, size, extra=(), other=False):
    """does the CPU compute a part of a prompt's experts by itself (CPU_READS)? size: MiB of the smallest card. other: not Qwen4 alone on this PC"""
    asked = a.prefill_cpu or a.no_prefill_cpu or any(x.split("=")[0] == CPU_READS for x in extra)
    return not (other or asked or a.plain or a.boards) and 0 < size < LARGE


def picked(a, found):
    """the cards to use, as cards() lists them, in the engine's order: [(number, name, MiB)]; [] without nvidia-smi"""
    if a.cards is None:
        main = a.main if a.main is not None else usual_card(found) if found else None
        numbers = [] if main is None else [main]
    elif a.cards == "all":
        numbers = [c[0] for c in sorted(found, key=slow_first)]
    elif re.fullmatch(r"\d+(,\d+)*", a.cards) and len(set(a.cards.split(","))) == len(a.cards.split(",")):
        numbers = [int(x) for x in a.cards.split(",")]
    else:
        die("--cards wants numbers of nvidia-smi such as 0,1, or all")
    for n in numbers:
        if found and n not in [c[0] for c in found]:
            die("no card %d; nvidia-smi lists %s" % (n, ", ".join("%d %s" % c[:2] for c in found)))
    return [next((c for c in found if c[0] == n), (n, "", 0)) for n in numbers]


def long_window(ctx, size, plain=False, ram=None):
    """the options for a long window (all chats together): a small card does not start without them, one below LARGE has more room for experts.
    [] = what the engine does by itself. ram: GiB, if not this PC's"""
    if ctx < LONG or not 0 < size < LARGE:
        return ()
    if size > SMALL:
        return () if plain else LONG_MIDDLE
    return tuple((f, "q4" if f == "--kv" and (ram or ram_gib()) < FEW_RAM else v) for f, v in (PLAIN_SMALL if plain else LONG_SMALL))


def rpc_pieces(usual, chunk):
    """USUAL (long_window) for --rpc: pieces of one size"""
    return tuple(x for x in usual if x[0] != "--chunk") + (("--chunk", str(chunk)),)


def rpc_settings(ctx, size, ram, chunk, names=(), own=None):
    """for two PCs that share a model (--rpc on one, rpc-worker on the other). ctx: tokens of all chats together, size: MiB of the smaller of
    their cards, ram: GiB of the smaller of their memories. Returns (the engine's options, of which both need the same --kv; our switches for
    the worker, whose card has OWN MiB and the names NAMES)"""
    flags = rpc_pieces(long_window(ctx, size, ram=ram), chunk)
    host, mine = any(f == "--kv-host" for f, _ in flags), own or size
    return flags, {k: v for k, v in our_switches(mine, names, host or len(flags) > 1 and mine > SMALL, host).items() if k not in RPC_OFF}


def our_switches(size, names, window, host):
    """the switches of patches/rustingstrata for this card. window: it is a long one, host: it lies in RAM"""
    if not 0 < size < LARGE:
        return {}
    out = dict(SMALL_ENV)
    if window:
        out.update(LONG_ENV if host else {k: v for k, v in dict(LONG_ENV, **MIDDLE_ENV).items() if k != "STRATA_KV_STEPS"})
        if any("GTX" in n.upper() for n in names):
            out["STRATA_CHUNK_MAX"] = GTX16_CHUNK
    return out


def slot_drafts(size, many, window, plain=False):
    """several chats: does one that writes alone draft by itself? The draft layer takes room from the experts: simulated 1412 instead of 1567 stay on a
    6 GB card (two chats), 3968 instead of 4240 on 12 GB (four)"""
    return many > 1 and bool(window) and SMALL < size < LARGE and not plain


def ready_to_run(ds=False, muses=False):
    if not os.path.isfile(BIN):
        die("not built yet: bin/bun-engine rusting build")
    if ds:
        for file in deepseek():
            os.path.isfile(file) or die("no file %s: bin/bun-engine download deepseek" % file)
    elif muses:
        os.path.isfile(muse()) or die("no model at %s: bin/bun-engine download muse" % muse())
    elif not os.path.isfile(model()):
        die("no model at %s: bin/bun-engine download %s" % (model(), qwen4_files.asked_as(os.environ.get("QUANT_NAME", "UD-IQ3_XXS"))))


def ram_gib():
    if os.environ.get("RUSTING_RAM_GIB"):  # the tests: another PC's
        return float(os.environ["RUSTING_RAM_GIB"])
    return ram.total()


def ram_now():
    """(GiB of RAM in this PC, GiB that a new program can get now)"""
    if os.environ.get("RUSTING_RAM_GIB"):  # the tests: another PC's
        return (float(os.environ["RUSTING_RAM_GIB"]),) * 2
    return ram.total(), ram.available()


def ram_plan(file, cards, tokens, kv, in_ram):
    """an estimate in GiB: (what the model and its window keep in RAM, what this PC has left beside that; below 0: the SSD has to help).
    cards: MiB of all cards together, tokens: the window of all chats, in_ram: the window lies in RAM"""
    weights = os.path.getsize(file) / 2**30 if os.path.isfile(file) else 0
    each = KV_BYTES.get(kv, KV_BYTES["f16"]) / 2**30
    on_card = max(cards / 1024 - CARD_REST - (0 if in_ram else tokens * each), 0)
    need = max(weights - on_card, 0) + (min(tokens, WINDOW_COUNTED) * each if in_ram else 0)
    total, free = ram_now()
    return need, min(total - SYSTEM_RAM, free) - need


def window_grows(tokens, kv, in_ram):
    """GiB that the window still takes beside what ram_plan counts, once the chats fill it"""
    return max(tokens - WINDOW_COUNTED, 0) * KV_BYTES.get(kv, KV_BYTES["f16"]) / 2**30 if in_ram else 0


def ram_words(need, spare):
    """what to say about ram_plan; "" while there is room"""
    if spare >= 1:
        return ""
    if spare >= 0:
        return "about %.1f GiB of the model and its window stay in RAM, and only %.1f GiB are left: close other programs before a long chat" % (need, spare)
    return ("about %.1f GiB of the model and its window stay in RAM, %.1f more than this PC has free: the SSD helps out, which is slower and makes speeds jump. "
            "What helps: closing other programs, no desktop, a smaller file (bin/bun-engine download UD-IQ2_S: 3 GB less, answers change a little), or one "
            "model on two PCs, each with its part of it (bin/bun-engine cluster --rusting)" % (need, -spare))


def own_names():
    """the names and addresses under which other PCs reach this one"""
    name = socket.gethostname().split(".")[0].lower()
    found = [name, name + ".local", name + ".lan", socket.gethostname().lower()] if name else []
    try:
        with open(os.environ.get("RUSTING_FIB", "/proc/net/fib_trie")) as f:  # RUSTING_FIB: the tests, another PC's
            found += re.findall(r"\|-- (\S+)\n\s+/32 host LOCAL", f.read())
    except OSError:
        pass
    try:
        with open("/proc/net/if_inet6") as f:
            found += ["[%s]" % ipaddress.ip_address(bytes.fromhex(line.split()[0])) for line in f]
    except OSError:
        pass
    return [x for x in dict.fromkeys(found) if not x.startswith("127.") and x not in ("[::1]", "localhost", "localhost.local", "localhost.lan")]


def network(host):
    """for a server that the network reaches without a key: the engine answers only requests that name a host it knows (against web pages that point
    their own name at this PC), and it does not know its own LAN address. {} for a server of this PC alone"""
    if host in ("", "localhost", "::1") or host.startswith("127."):
        return {}
    given = [x.strip() for x in os.environ.get("STRATA_ALLOWED_HOSTS", "").split(",") if x.strip()]
    return {"STRATA_ALLOWED_HOSTS": ",".join(dict.fromkeys(own_names() + given))}


def card_env(use, env):
    """the environment that shows the engine these cards and NVIDIA's kernel compiler; says which cards"""
    if use:
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(str(c[0]) for c in use))
        print("%s : %s%s" % ("cards  " if len(use) > 1 else "card   ", ", ".join("%d%s" % (n, " (%s)" % name if name else "") for n, name, _ in use),
                             "   one model, its layers divided" if len(use) > 1 else ""))
    cuda = os.environ.get("CUDA_PATH", "")
    if not env.get("STRATA_NVRTC") and os.path.exists(cuda + "/lib/libnvrtc.so"):  # the engine compiles its kernels with NVRTC
        env["STRATA_NVRTC"] = cuda + "/lib/libnvrtc.so"
        env["LD_LIBRARY_PATH"] = ":".join(x for x in (cuda + "/lib", env.get("LD_LIBRARY_PATH")) if x)
    return env


def start(argv, what):
    cut = argv.index("--") if "--" in argv else len(argv)
    a = run_parser(what).parse_args(argv[:cut])
    use_model(a.model)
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
    skip = getattr(a, "draft_skip", None)
    if skip is not None and (not skip_range(skip) or bridge or specfit or sure is not None or a.mtp or (a.parallel or 1) > 1 or a.deepseek or a.rpc):
        die("--draft-skip is A-B with 1 <= A <= B for one chat of Qwen4 (20-35), and not with --mtp, --bridge, --specfit, --draft-min-p, --parallel, --rpc or --deepseek")
    dflash = getattr(a, "dflash", None)
    if dflash:
        if bridge or specfit or sure is not None or a.fast or skip is not None or a.mtp == 0 or (a.parallel or 1) > 1 or a.rpc or a.boards or a.loops or a.split or a.cards and "," in a.cards + "," * (a.cards == "all"):
            die("--dflash is for one chat of Qwen4 on one card, and drafts by itself: not with --bridge, --specfit, --draft-min-p, --draft-skip, --fast, --mtp 0, --parallel, --rpc, --boards, --loops, --cards or --split")
        if not getattr(a, "deepseek", False) and not getattr(a, "muse", False):
            dflash = dflash_file(dflash) or die("no DFlash2 draft model: bin/bun-engine download dflash2   (or --dflash FILE)")
    if (bridge or specfit) and (a.mtp == 0 or (a.parallel or 1) > 1):
        die("--bridge and --specfit need the draft head: not with --mtp 0 or --parallel above 1")
    if getattr(a, "cycles", None) or "STRATA_CYCLES" in os.environ or any(x.startswith("STRATA_CYCLES=") for x in getattr(a, "set", [])):
        die("--cycles and STRATA_CYCLES are a part of --loop-guard now: note, end, rounds=N, similar=X, such as --loop-guard act,note")
    if getattr(a, "keep_thinking", False) and getattr(a, "drop_thinking", False):
        die("either --keep-thinking or --drop-thinking")
    ds = getattr(a, "deepseek", False)
    if ds and (a.fast or a.bridge or a.specfit or a.dflash or a.boards or a.loops or a.vision or a.mtp or a.shelf or (a.parallel or 1) > 1):
        die("--fast, --bridge, --specfit, --dflash, --boards, --loops, --vision, --mtp, --shelf and --parallel are for Qwen4, not for --deepseek")
    muses = getattr(a, "muse", False)
    if a.model and (ds or muses):
        die("--model names a file of Qwen4: not with --deepseek or --muse (their files: DEEPSEEK_MODEL, MUSE_MODEL)")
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
    found = cards()
    if muses and a.main is None and a.cards in (None, "all") and found:  # its weights fill the cards in this order, and the fast card should hold the most
        a.cards = ",".join(str(c[0]) for c in sorted(found, key=lambda c: ("GTX 16" in c[1].upper(), -c[2])))
    if ds and a.main is None and a.cards is None and len(found) > 1:  # the engine puts its layers on every card
        a.cards = "all"
    by_itself = what == "run" and join_free(a, found)
    use = picked(a, found)
    if what == "run" and a.split and len(use) < 2 and not getattr(a, "rpc", None):
        die("--split is for a model on several cards: --cards 0,1")
    shared = ["--backend", "cuda", "--device", ",".join(map(str, range(max(len(use), 1)))), "--model", deepseek()[0] if ds else muse() if muses else model(), "--ctx", str(a.ctx)]
    host = os.environ.get("Q4_HOST") or "127.0.0.1"
    binary, other = BIN, ""
    if what == "run" and a.build == "any":
        other = any_build()  # settings of "rusting tune" may name it long after an update made it old
        binary = BIN if other else ANY
    if what == "run":
        cmd = [binary, "serve", "--gpu", *shared, "--addr", "%s:%d" % ("[%s]" % host if ":" in host else host, a.port), "--no-webui", "--alias", "deepseek" if ds else "muse" if muses else "qwen4"]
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
    qwen = not ds and not muses  # our switches and the drafts are made for it
    if muses:
        want["--vram-margin"] = str(MUSE_MARGIN)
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
        theirs = next((x for x in extra if x.split("=")[0] == "--mmproj"), None)
        reader = None if not qwen or theirs else image_reader(a.vision)
        if reader:
            cmd += ["--mmproj", reader]
        cmd += [flag for flag in SWITCHES if getattr(a, flag[2:].replace("-", "_")) and flag not in extra]
        helps = cpu_reads(a, size, extra, not qwen or bool(rpc))
        cmd += [CPU_READS] if helps else []
    for flag, value in want.items():
        if not any(x == flag or x.startswith(flag + "=") for x in extra):
            cmd += [flag, value]
    cmd += extra
    env = dict(os.environ)
    mine, ram_says = {}, ""
    if what == "run":
        if bridge:
            mine["STRATA_DRAFTBRIDGE"] = "1"
        if specfit:
            mine["STRATA_SPECFIT"] = "1"
            if "STRATA_MTP_ADAPT" not in env:  # its rule (all drafts only after 11 right ones of 12) would decide before SpecFit does
                mine["STRATA_MTP_ADAPT"] = "0"
        if getattr(a, "endless", False):
            mine["STRATA_ENDLESS"] = "1"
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
        if a.fast and "STRATA_SNAP_DRAFTS" not in env:  # without it a draft from the context is no longer than --mtp
            mine["STRATA_SNAP_DRAFTS"] = "8"
        given = lambda flag: any(x == flag or x.startswith(flag + "=") for x in cmd)
        if muses:
            mine.update(muse_env(a, use, env))
        if not a.plain and qwen:
            mine.update({k: v for k, v in our_switches(size, [c[1] for c in use], given("--kv-host") or usual and lies > SMALL, given("--kv-host")).items() if k not in env})
        if rpc:
            mine = {k: v for k, v in mine.items() if k not in RPC_OFF}
            mine.update({} if a.plain else {k: v for k, v in dict(RPC_ENV, **(RPC_ONE if many == 1 else {})).items() if k not in env})
        if many > 1 and not a.plain and qwen and not rpc and (a.mtp or slots and a.mtp is None):
            mine.update({k: v for k, v in SLOT_DRAFTS.items() if k not in env and k not in mine})
        kept, shelf_says = shelf(a.shelf) if qwen and not rpc and "STRATA_SHELF" not in env else ({}, "")
        if not a.plain and qwen and not rpc and 0 < size < LARGE:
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
        if qwen and a.count_term:
            mine["STRATA_COUNT_TERM"] = "%g" % a.count_term
        mine.update(kept)
        if smooth and kept and "STRATA_REST" not in env:  # ten minutes after the last request the chats are on the SSD only (51)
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
    if by_itself:
        print("          every free card joined by itself, so that none idles (one card: --main N)")
    if what == "run" and helps:
        print("prompts : the CPU computes a part of the experts that are not on the card, so that it does not idle while a prompt is read. It rounds\n"
              "          differently from the card: answers can differ a little (without: --no-prefill-cpu)")
    if what == "run" and a.loops:
        print("loops   : the middle layers run %d times: slower, other answers, more RAM for the window (docs/rustingstrata.md)" % a.loops)
    if what == "run" and muses:
        print("muse    : %d tokens of window, in RAM; the CPU computes its attention and what does not fit the card%s" % (a.ctx, "s" * (len(use) > 1)))
    if what == "run" and qwen:
        print("pictures: " + ("as behind \"--\"" if theirs else "off" if reader == "none" else
                              "on, " + reader if reader else "off (bin/bun-engine download vision, 614 MB)"))
    if what == "run" and a.endless:
        print("endless : a chat may outgrow its window; what the model no longer looks at is dropped then (patch 47)")
    if what == "run" and shelf_says:
        print("shelf   : " + shelf_says)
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
    if a.dry_run:
        return
    if what == "run":
        binaries.refresh("rusting")
    ready_to_run(ds, muses)
    if what == "run" and a.boards and not os.path.isfile(BOARDS):
        die("the library for the boards is not built: bin/bun-engine rusting build --boards")
    if what == "run" and a.loops and not os.path.isfile("%s/%d/loop_adapter_mlx.safetensors" % (LOOPS, a.loops)):
        die("no loop adapter in %s/%d: bin/bun-engine download loops" % (LOOPS, a.loops))
    if what == "run" and qwen and reader not in (None, "none") and not os.path.isfile(reader):
        die("no image reader at %s: bin/bun-engine download vision" % reader)
    folder = STATE + ("/pool-" + os.environ["RUSTING_INSTANCE"] if os.environ.get("RUSTING_INSTANCE") else "")  # one for each model of the pool
    os.makedirs(folder, exist_ok=True)
    os.chdir(folder)  # whatever the server writes lands here
    os.execve(binary, cmd, env)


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
    elif what == "model" and len(rest) < 2:  # for "cluster --rusting" on another PC; NAME: as "run --model NAME"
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
