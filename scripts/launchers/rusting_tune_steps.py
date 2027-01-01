"""rusting tune, single steps of a run: what is usual for a card, the report to send back, the questions of mathematics, what the PC and a running server tell.
A part of rusting_tune.py, which is the file to import."""

import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request

import pools
import rusting as R
from bench_tps import ask, lines
from rusting import die, say
from tries import stamp
from tune import free_port, run_once
from rusting_tune_tables import (
    BORROW, CHUNKS, GROW, KERNELS, LAUNCH, LEND, PROMPTS, ROUNDS, RTX20, SO_FAR, STRATA_1660, SYSTEM, TIMES, WAVES)
from rusting_tune_tries import CARD, command, cores, DIFFER, own_lists, parts, reading, set_aside, start_config, TRIED, usual_options, write_start


def opening(a, first):
    """what both ways of tuning ask first: (number, name, MiB) of the card; of several ("0,1", "name + name", the least MiB)"""
    found = R.cards()
    a.joined = []  # the cards that "rusting run" takes by itself beside the usual one
    if R.join_free(a, found):
        first["args"]["--cards"] = a.cards  # every try on the same cards, whatever a program holds of them by then
        a.joined = [c[:2] for c in found if str(c[0]) in a.cards.split(",")]
    use = R.picked(a, found) or die("nvidia-smi finds no card")
    card = use[0] if len(use) == 1 else (",".join(str(c[0]) for c in use), " + ".join(c[1] for c in use), R.window_size(use))
    if a.lossy:
        say("lossy   : also the settings with which answers can differ; the faster ones are kept, and named in the result and at every start")
    if a.dry_run:
        say("the first of the tries:\nbin/bun-engine rusting run %s" % shlex.join(command(first)))
        raise SystemExit(0)
    R.ready_to_run()
    CARD[:] = [card[1]] if card[1] else []
    TRIED[:] = ["--lossy"] if a.lossy else []
    DIFFER.clear()
    return card


def usual_env(t, card):
    """the switches of our patches that it sets by itself"""
    usual = usual_options(t.a, card)
    in_ram = (t.on("--kv-host") or usual.get("--kv-host") or "none") != "none"
    return {} if t.a.plain else R.our_switches(card[2], [card[1]], in_ram or bool(usual) and card[2] > R.SMALL, in_ram)


def other_build():
    """is there a second build to compare, made of this source? (asked once: the counting and the run must agree)"""
    if OTHER_BUILD is None:
        globals()["OTHER_BUILD"] = not R.any_build()
    return OTHER_BUILD


OTHER_BUILD = None


def one_draft(a, card):
    """does "rusting run" start with an MTP draft by itself?"""
    return 0 < card[2] < R.LARGE and not a.plain and (a.parallel or 1) == 1


def drafting(t, card):
    n = t.on("--mtp")
    return bool(t.on("--bridge") or t.on("--specfit") or t.on("--dflash") or (one_draft(t.a, card) and "STRATA_CACHE_DRAFT" not in t.best["config"]["set"] if n is None else n))


def chunks(t, card, **how):
    """other sizes of the pieces in which a prompt is read"""
    usual = usual_options(t.a, card).get("--chunk")
    if usual == "dynamic":  # a prompt borrows the experts' room (patch 16), at most for so many tokens
        size = {} if t.on("--chunk") in (None, "dynamic") else {"--chunk": "dynamic"}  # from another start: go to dynamic too
        back = borrowing_again(t)
        if size:
            t.go("prompts: pieces as big as each prompt needs", {"--chunk": "dynamic"}, back, **how)
        for n in lent(t, card):
            t.go("prompts: up to %s tokens at once" % n, size, dict(back, STRATA_CHUNK_MAX=n), **how)
        for n in FIXED_SIZES[::2] if t.a.quick else FIXED_SIZES:
            t.go(*fixed(n), **how)
        return
    for n in CHUNKS[:2] if t.a.quick else CHUNKS:
        if n != usual and (not n.isdigit() or int(n) < t.a.ctx) and not (n == "dynamic" and (t.a.parallel or 1) > 1):
            t.go("prompts: %s" % ("pieces as big as each prompt needs" if n == "dynamic" else "%s tokens at once" % n), {"--chunk": n}, **how)
            if n == "dynamic":
                t.go(*BORROW, **how)


def cpu_reads(t, card, **how):
    """prompts with and without the CPU's help. "rusting run" turns it on by itself so that the CPU does not idle while the card reads; if reading
    is faster without, it goes off again. Where it is not on by itself (--plain, --boards, 24 GB), it rounds differently from before: only told"""
    a = t.a
    if a.prefill_cpu or a.no_prefill_cpu:
        return
    if R.cpu_reads(a, card[2], t.first["extra"]):
        t.go("prompts: the card alone, the CPU only copies (--no-prefill-cpu)", {"--no-prefill-cpu": True}, margin=1.02, **how)
    elif not a.quick or a.lossy:
        t.go("prompts: some experts on the CPU (--prefill-cpu)", {"--prefill-cpu": True}, margin=1.05, offer=ROUNDS, **how)


# The other way round (patches 03 and 10): the prompts have a buffer of one size, which holds experts between prompts. 512 is what 1.9.0 ran with on a
# GTX 1660 (issue #23). With 2048 a GTX 1660 SUPER with 16 GB of RAM read about 550 tok/s and wrote 53, against 580 and 47 with 4096, and the engine's own
# "dynamic" (without our patch 16) left it 1372 instead of 2378 experts on the card (github.com/nicoloproietti/qwen4-gtx1660, 1.8.6, a 2-bit file)
FIXED_SIZES = ("512", "1024", "2048")


def fixed(n):
    return ("prompts: %s tokens at once, in a buffer of their own (patches 03, 10 instead of 16)" % n, {"--chunk": n},
            dict({"STRATA_PF_LEND": "0", "STRATA_CHUNK_MAX": None}, **LEND[1], **GROW[1]))


def borrowing_again(t):
    """fixed() switches lending off. A later try with pieces that borrow the experts' room takes that back, or it would run without patch 16.
    Gives the switches as the run started with them (None: as "rusting run" sets them), {} where lending is not off"""
    if t.set("STRATA_PF_LEND") != "0":
        return {}
    return {k: t.first["set"].get(k) for k in dict({"STRATA_PF_LEND": "0"}, **LEND[1], **GROW[1])}


WORSE = "answers can get worse, because the boards round the experts once more"


def boards(t):
    """how many FPGA boards to try: one, and all of this PC. Without the library for them: none, and how to get it"""
    here = pools.this_pc()[1]
    if here and not os.path.isfile(R.BOARDS):
        t.say("FPGA    : %d board(s) here, not tried: bin/bun-engine rusting build --boards first" % here)
        return ()
    return sorted({1, min(here, 4)} - {0}) if here else ()


def waves(t, card, **how):
    """prompts layer by layer (patch 20). They need the room that the experts lend (patch 16), so that is switched on with it where it is not"""
    if (t.on("--chunk") or usual_options(t.a, card).get("--chunk")) == "dynamic" or R.long_window(t.a.ctx, card[2]) and not t.a.plain:
        back = borrowing_again(t)
        for label, env in WAVES[:1] if t.a.quick else WAVES:
            t.go(label, {"--chunk": "dynamic"}, {**back, **BORROW[2], **env}, **how)


def reading_switches(t, card, fill):
    """the switches that change how a prompt is read were judged by a short one (a few thousand tokens): those not kept there, again behind the long one"""
    left = [(label, None, env) for label, env in PROMPTS + KERNELS[4:] + SYSTEM[3:] if any(t.set(k) != v for k, v in env.items())]
    t.many(left, key="read", margin=1.02, fill=fill)
    if "RTX 20" in card[1]:
        for label, env in RTX20:
            t.go(label, env=env, key="read", margin=1.02, fill=fill)


def lent(t, card):
    """other limits for the pieces than the one that "rusting run" sets (GTX 16: 2048, else 4096)"""
    return [n for n in (("2048", "4096") if t.a.quick else ("1024", "2048", "4096")) if n != usual_env(t, card).get("STRATA_CHUNK_MAX")]


WRITTEN = []  # start-tuned.sh, once this run has written it


TOLD = []  # what the run says at its end, for the report


def tell(text):
    TOLD.append(text)
    say(text)


def field_report(options, began, light):
    """one file to send back (benchmarks/fieldtest.py): what this PC is, a day of its server from the log, and the result of this tuning. Not light: also the
    engine as it starts by itself, Strata on the same prompt if that is set up, how busy the PC is, whether the answers stay, and the tuned engine"""
    program = shlex.split(os.environ.get("TUNE_REPORT", "")) or [R.ROOT + "/bin/bun-engine", "fieldtest"]  # the tests replace it
    if program == ["0"]:
        return
    path = R.STATE + "/tune-told.json"
    with open(path, "w") as f:
        json.dump({"minutes": round((time.time() - began) / 60, 1), "output": "\n".join(TOLD).splitlines()}, f)
    if not light:
        say("report  : the settings are written. Now what a report needs besides, about 40 minutes: the engine as it starts by itself, Strata if it is set up, how busy the PC is,\n"
            "          the answers compared, the tuned engine. Changes no setting; Ctrl-C loses nothing: bin/bun-engine rusting tune --report goes on. Leave it out: --no-report")
    if subprocess.call(program + ["--after-tune", path] + (["--light"] if light else []) + (["--"] + options if options else [])):
        say("report  : not complete; bin/bun-engine rusting tune --report goes on")
    elif light:
        say("          with more in it, about 40 minutes: bin/bun-engine rusting tune --report")


def report_alone(argv):
    """only the report; what the last tuning said stays in it"""
    a, first = start_config([x for x in argv if x != "--report"])
    options, path = command(first), R.STATE + "/tune-told.json"
    program = shlex.split(os.environ.get("TUNE_REPORT", "")) or [R.ROOT + "/bin/bun-engine", "fieldtest"]
    os.path.exists(path) or die("no tuning to report yet: bin/bun-engine rusting tune   (without tuning: bin/bun-engine fieldtest --short)")
    sys.exit(subprocess.call(program + ["--after-tune", path] + (["--"] + options if options else [])))


def jepa():
    """the last step: StepJEPA, thinking in vectors, against written thinking (research_notes/stepjepa). A tiny model of its own on the CPU, so it changes no
    setting; what is finished counts, the rest goes on where it stopped"""
    program = shlex.split(os.environ.get("TUNE_JEPA", ""))  # the tests replace it
    if not program:
        program = [sys.executable, R.ROOT + "/research_notes/stepjepa/stepjepa.py"]
        if subprocess.call([sys.executable, "-c", "import torch, transformers"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL):
            return say("jepa    : left out, it needs Python with torch and transformers. Later, alone: bin/bun-engine rusting tune --jepa")
    out, jobs = R.STATE + "/tune-jepa.json", max(1, min(6, cores()[0] - 1))
    if os.path.exists(out):
        return say("jepa    : done before, the numbers are in %s (delete it to repeat)" % out)
    os.makedirs(R.STATE, exist_ok=True)
    say("jepa    : last step, thinking in vectors against written thinking: 12 trainings of a tiny model, %d at a time on the CPU. Takes hours; changes no setting.\n"
        "          Ctrl-C loses nothing: bin/bun-engine rusting tune --jepa goes on. Leave it out: --no-jepa" % jobs)
    if subprocess.call(program + ["compare", "--seeds", "0,1,2", "--jobs", str(jobs), "--out", out]):
        return say("jepa    : not complete; bin/bun-engine rusting tune --jepa goes on")
    say("jepa    : all numbers in %s; please report them" % out)


def so_far(t, r, fill=0, done=False, words=None):
    """writes start-tuned.sh, also on the way: a run that is stopped or runs out of time leaves "start rusting" its best so far, not nothing"""
    c = r["config"]
    if not done and fill >= 2048 and not t.proven:  # less room kept free has not met a long prompt yet, which may need that room
        c = dict(c, args={k: v for k, v in c["args"].items() if k != "--vram-margin"})
    if not done:
        set_aside()
    words = words or ", ".join(TIMES[k] % r[k] for k in TIMES if k in r) + " tok/s"
    WRITTEN.append(write_start(c, words if done else "%s: %s" % (SO_FAR, words)))
    return WRITTEN[-1]


def profile(t, fill):
    """the best setting once more with the engine's own clock in every piece of a prompt: what takes the time while it reads?"""
    if fill < 2048:
        return
    c = t.best["config"]
    r = t.measure("where the time goes while it reads", dict(c, set=dict(c["set"], STRATA_PF_PROF="1")), fill, tokens=1, log=parts)
    if not t.counting:
        say("failed: %s" % r["error"] if "error" in r else "done\n" + reading(r["log"]) if r.get("log") else "nothing in the log")


SHELF = "chats on the SSD (--shelf, patch 37)"


def reads_once(tokens):
    """a prompt of so many tokens, the same at every start: {"shelf": [tokens read, tokens taken over, seconds to the first word]}"""
    def read(url):
        per_line = ask(url, "Count these lines.\n" + lines(200), 1)["prompt_n"] / 200
        r = talk(url, [{"role": "user", "content": "Ship's log.\n%sWhich station is the last one?" % lines(int(tokens / per_line))}], 4)
        time.sleep(float(os.environ.get("TUNE_SHELF_WAIT", 5)))  # the shelf is written beside the answer
        return {"shelf": [r["prompt_n"], r.get("cache_n", 0), r["prompt_ms"] / 1000]}

    return read


def after_restart(t):
    """--shelf had never run on a card: two starts with a folder of their own. The first reads a prompt, the second gets the same one.
    Not through the saved results: one of the two alone says nothing"""
    size = min(16000, t.a.ctx - 8192)
    if size < 4096 or (t.a.parallel or 1) > 1 or t.a.plain:
        return
    if t.counting:
        t.count += 2
        return
    folder, c, got = R.STATE + "/tune-shelf", t.best["config"], []
    c = dict(c, set=dict(c["set"], STRATA_SHELF=folder, STRATA_SHELF_GB="2"))
    shutil.rmtree(folder, ignore_errors=True)
    for label in (SHELF + ": a new prompt", "the same prompt after a restart"):
        t.saved.begin(label, 46)
        port = free_port()
        r = run_once(LAUNCH + command(c, port), own_lists(), R.STATE + "/tune.log", port, 1, then=reads_once(size))
        if "error" in r:
            say("failed: %s" % r["error"])
            break
        got.append(r["shelf"])
        say("%d tokens read, first word after %.0f s" % (got[-1][0], got[-1][2]))
    shutil.rmtree(folder, ignore_errors=True)
    if len(got) < 2:
        return t.ended.append((SHELF, "failed"))
    (n, _, wait), (again, _, back) = got
    if back < 0.5 * wait:
        t.ended.append((SHELF, "faster, your choice"))
        say("  after a restart : the chat was back after %.0f s instead of %.0f; %d of its %d tokens had to be read again\n"
            "  keep it         : bin/bun-engine start rusting --shelf 8   (the chats then lie unencrypted in %s/shelf, up to 8 GB)" % (back, wait, again, n, R.STATE))
    else:
        t.ended.append((SHELF, "no gain"))
        say("  after a restart : the chat took %.0f s again (%.0f the first time), so the shelf gave nothing back. Please report it with %s/tune.log" % (back, wait, R.STATE))


def talk(url, chat, n):
    """one request of a chat: its timings, the answer as "text" """
    body = {"model": "qwen4", "messages": chat, "max_tokens": n, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=7200))
    return dict(r["timings"], text=r["choices"][0]["message"].get("content") or "")


def live(tokens, more=2800):
    """what issue #39 did with a running server: an unseen prompt, then the next turn of the same chat, which only adds a few lines.
    Fast reading with most of the chat in the cache says nothing about new prompts, so the two are kept apart"""
    def ask_twice(url):
        per_line = ask(url, "Count these lines.\n" + lines(200), 1)["prompt_n"] / 200
        chat = [{"role": "user", "content": "Station reports.\n%sWrite a story about these stations." % lines(int(tokens / per_line))}]
        first = talk(url, chat, 256)
        chat += [{"role": "assistant", "content": first["text"]}, {"role": "user", "content": "New reports.\n%sGo on with the story." % lines(int(more / per_line))}]
        return {"live": [[r["prompt_n"], r.get("cache_n", 0), r["prompt_per_second"], r["predicted_per_second"], r["prompt_ms"] / 1000] for r in (first, talk(url, chat, 256))]}

    return ask_twice


def running(t, card):
    """the best setting as a server in use"""
    size = min(16000, t.a.ctx - 8192)
    if size < 2048:
        return
    r = t.measure("the best as a running server: a new prompt, then the next turn", t.best["config"], again=0, then=live(size))
    if t.counting:
        return
    if "error" in r:
        return say("failed: %s" % r["error"])
    (n, _, read, wrote, wait), (n2, cached, read2, wrote2, wait2) = r["live"]
    say("done\n  new prompt : %d tokens read at %.0f tok/s, first word after %.0f s, then %.1f tok/s" % (n, read, wait, wrote))
    say("  next turn  : %d new tokens read at %.0f tok/s, %d came from the cache, first word after %.0f s, then %.1f tok/s" % (n2, read2, cached, wait2, wrote2))
    if "GTX 16" in card[1].upper():
        say("  to compare : Strata, tuned, on a user's GTX 1660 (issue #39): %d new tokens at %d and %.1f tok/s; next turn %d at %d and %.1f" % (STRATA_1660[0] + STRATA_1660[1]))


def about(a, first, card, fill):
    """results of an earlier run count only if all of this is the same"""
    return ["rusting", stamp(R.BIN), stamp(R.model()), card, first, a.tokens, fill]
