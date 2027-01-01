"""scripts/launchers/rusting.py tune and check: the tuning of Strata (strata_tune.py) for RustingStrata, with the settings that this engine has.

Here: the run itself (tune, tune_all, tries, tune_prompt) and check. Its parts: rusting_tune_tables.py (what is tried), rusting_tune_tries.py (the start
settings, the start files, the class that measures), rusting_tune_steps.py (single steps). The checks replace running, profile, after_restart,
last_word, run_once and say in this file: whatever calls those and is checked that way stays here (tries, with_math)."""

import json
import os
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/benchmarks")

import rusting as R
from rusting_options import KV_BYTES
from bench_tps import ask, lines, total_speed
import math_bench
from rusting import die, say
from strata_tune import joined, TEXTS
from tries import reached, Saved, stamp, stoppable
from tune import free_port, run_once
from rusting_tuned import marks_of, without
from rusting_tune_tables import (
    BLAS, BLOCKS, BORROW, CHECKED, CHUNKS, DRAFTS_GEMM, DRAFTS_ON, GATHER, GATHER_AT, GATHER_FAR, GROUP, GROW, HOST_KV, HOST_KV_FAST, INDEX, KERNELS,
    KERNELS_ROUND, LATER, LAUNCH, LEND, LOSSY, NO_RULE, NOT_OWN, OURS, OWN_DRAFTS, PROMPTS, RAM_SET, ROUNDS, RTX20, RULE, SEARCH, SET,
    SHORT, SHORT_WORDS, SKIP, SKIPS, START, START_USERS, SWITCHES, SYSTEM, TAIL, TENSOR, TIMES, USERS, WAVES, WHOLE_CARD, WRITES)
from rusting_tune_tries import (
    by_patch, command, cores, DIFFER, differing, kernels, parts, reading, start_config, TRIED, Tries, tuned_options, usual_options, write_start)
from rusting_tune_steps import (
    about, after_restart, boards, chunks, cpu_reads, drafting, field_report, fixed, FIXED_SIZES, jepa, lent, one_draft, opening, other_build,
    profile, reading_switches, report_alone, running, so_far, tell, usual_env, waves, WORSE, WRITTEN)

# what others take from this file by its name
from rusting_tune_tables import LEFT_OUT, notably, ssd_waits  # noqa: F401
from rusting_tune_tries import tuned_for  # noqa: F401
import pools  # noqa: F401
from tries import turn  # noqa: F401


def with_math(config):
    """the step before that: does the tool "math" (SymPy, Func-JEPA) pay for this model on this PC? One start with the tuned settings, twelve questions
    without and with it. It is only told: "math connect" is the owner's choice. Every answer is kept, so a run that is stopped goes on there"""
    if os.environ.get("TUNE_MATH") == "0":  # the tests
        return
    later = "Later, alone: bin/bun-engine rusting tune --math"
    tool = math_bench.M
    try:
        tool.python()
    except tool.Wrong:
        return say("math    : left out, SymPy is not there: bin/bun-engine math setup. " + later)
    missing, path = tool.jepa_there(), R.STATE + "/tune-math.json"
    now = [stamp(R.BIN), stamp(R.model()), command(config), bool(missing), stamp(math_bench.__file__)]
    now, old = json.loads(json.dumps(now)), {}
    try:
        with open(path) as f:
            old = json.load(f)
    except (OSError, ValueError):
        pass
    done = old.get("done", {}) if old.get("about") == now else {}
    if len(done) < len(math_bench.WAYS) * len(math_bench.QUESTIONS):
        say("math    : does Qwen4 answer mathematics better with \"math\" as a tool? 12 questions alone, with thinking, and with the tool; up to about 40 minutes at\n"
            "          30 tok/s, %d of 36 answers are there. Changes no setting; Ctrl-C loses nothing: bin/bun-engine rusting tune --math goes on. Leave it out: --no-math%s"
            % (len(done), "\n          SymPy alone: " + missing if missing else ""))
        os.makedirs(R.STATE, exist_ok=True)

        def keep(done):
            with open(path + ".new", "w") as f:
                json.dump({"about": now, "done": done}, f, indent=1)
            os.replace(path + ".new", path)

        jepa, port = missing or tool.Jepa(), free_port()
        try:
            r = run_once(LAUNCH + command(config, port), dict(os.environ), R.STATE + "/tune-math.log", port, 1,
                         then=lambda url: {"math": len(math_bench.run(lambda body: math_bench.request(url, body), jepa, done, keep, say))})
        finally:
            if not missing:
                jepa.close()
        if "error" in r:
            return say("math    : stopped, %s (see %s/tune-math.log). It goes on with: bin/bun-engine rusting tune --math" % (r["error"], R.STATE))
    say("math    : the numbers (%s)" % path)
    math_bench.report(done, say)


def math_alone(argv):
    a, config = start_config(joined(tuned_options(), [x for x in argv if x != "--math"]))
    opening(a, config)
    with_math(config)


def tune(argv):
    os.environ.pop("RUSTING_SHELF", None)  # reading is what it measures
    if "--jepa" in argv:
        return stoppable(jepa, "bin/bun-engine rusting tune --jepa")
    if "--report" in argv:
        return report_alone(argv)
    if "--math" in argv:
        return stoppable(lambda: math_alone(argv), "bin/bun-engine rusting tune --math")
    try:
        return stoppable(lambda: (tune_prompt if "--prompt" in argv else tune_all)(argv), " ".join(["bin/bun-engine rusting tune"] + argv))
    except SystemExit as e:
        if e.code == 130 and WRITTEN:
            before = START + ".before"
            say("          \"bin/bun-engine start rusting\" uses the best so far (%s)%s" % (START, "; the settings of the run before are in " + before if os.path.exists(before) else ""))
        raise


# where "tune" starts on a small card with a long window: the best values a tester measured on a GTX 1660 (issue #23: 1.9.0, q8 window
# in RAM, 512 tokens at once). --kv and --kv-host are what "rusting run" sets there anyway. Only the start: everything is still tried
TESTED = {"--chunk": "512"}


def tune_all(argv):
    a, first = start_config(argv)
    asked = command(first)  # the options of this command line, before the tuner's own start values join them
    card = opening(a, first)
    if card[2] <= R.SMALL and usual_options(a, card) and not a.chunk and not any(x == "--chunk" or x.startswith("--chunk=") for x in first["extra"]):
        # That PC had 31 GiB of RAM. With less, a part of the model lies on the SSD and every piece of a prompt reads it again, so smaller pieces cost more
        # there: both 16 GB PCs that were measured read faster with bigger ones (issue #45, 218 -> 275 tok/s; qwen4-gtx1660). Then "rusting run"'s own start
        if os.environ.get("TUNE_START") != "engine" and R.ram_gib() >= R.FEW_RAM:  # the tests: their stand-in's speeds are made for the engine's usual start
            first["args"].update(TESTED)
    fill = min(22500 if a.fill is None else a.fill, max(a.ctx - 8192, 0))
    far = 0 if a.quick or min(a.far, a.ctx - 8192) < 80000 else min(a.far, a.ctx - 8192)
    dry = tries(Tries(a, first, "tune", counting=True), card, fill)
    one = dry.count + 1
    if far:
        far_away(dry, card, far)
    if not a.quick:
        chats_at_once(dry, card, fill)
    planned = dry.count + 1
    t = Tries(a, first, "tune", saved=Saved(R.STATE + "/tune-state.json", about(a, first, card, fill), a.fresh, planned, "quick" if a.quick else "full"))
    say("card    : %s (%s)" % card[:2])
    say("tries   : about %d, each loads the model again; a gain is measured twice. Ctrl-C stops, the same command goes on%s" % (planned, "" if a.quick or a.each else
        "\n          Settings that mostly change nothing are tried %d in one start (\"+\"), and alone only if that start differs: more starts then. --each: all alone" % GROUP))
    began, t.kept_now = time.time(), lambda r: so_far(t, r, fill)
    if not a.quick and not a.build and not other_build() and R.native_build():
        say("note    : not compared: a build for every CPU with AVX2. On another PC (i5-10400) it wrote 22 %% faster than the build for that PC's own CPU, which is\n"
            "          what you have. To compare: Ctrl-C, bin/bun-engine rusting build --any-cpu (about 5 minutes), then this command again")
    t.begin("turn", card)
    t.deadline = a.minutes and began + 60 * a.minutes  # the first starts are not left out: without them there is nothing to compare with
    tries(t, card, fill)
    if t.cut:
        tell("time    : the %g minutes are used up after %d of about %d tries. The same command goes on from here (without --minutes: to the end)" % (a.minutes, t.saved.n, planned))
    # "as set up" is the mean of its two starts, which every try was compared with. The first of them alone could look faster than a best that is no more
    # than that mean ("as set up" 53.2 and 616 beside a best of 51.6 and 523, a night's tuning on an RTX 2060)
    best, start = t.best, t.start or next(r for r in t.results if "gen" in r)
    # a run that was cut has written every gain already; one without a gain leaves the file of the run before alone
    path = (START if os.path.exists(START) else "no settings yet: nothing was faster so far") if t.cut else so_far(t, best, fill, done=True)
    told, t.kept_now = t.cut, None  # from here on the file is written at the end of a phase
    said = lambda r: ", ".join(TIMES[k] % r[k] for k in TIMES if k in r)
    tell("best    : %s tok/s (as set up: %s)\n%s\nstart it: bin/bun-engine start rusting   (%s)\nthen    : bin/bun-engine rusting check\nall     : %s"
        % (said(best), ", ".join(TIMES[k] % start[k] for k in ("gen", "prompt")), reached(best), path, t.file))
    users = None
    if planned > one and not t.over():  # what only some need comes last, when the settings for one chat are written
        say("more    : %d further starts, %swith several chats at once. The settings above are written, so Ctrl-C from here on loses nothing"
            % (planned - one, "behind a prompt of %d tokens and " % far if far else ""))
        if far:
            far_away(t, card, far)
            if t.best["config"] != best["config"] and not t.cut:
                best = t.best
                tell("best    : faster far into a long prompt with another setting, written to %s" % so_far(t, best, fill, done=True))
        users = None if t.over() else chats_at_once(t, card, fill)
    t.saved.write(done=not t.cut)
    if t.cut and not told:
        say("time    : the %g minutes are used up. The same command goes on from here (without --minutes: to the end)" % a.minutes)
    tell("patches : " + "; ".join("%s: %s" % (what, " ".join("%02d" % n for n in got)) for what, got in by_patch(t.ended).items()) + "   (patches/rustingstrata)")
    if users:
        n = users["config"]["args"]["--parallel"]
        path = write_start(users["config"], "%s chats at once: %s tok/s" % (n, TIMES["all"] % users["all"]), START_USERS)
        tell("several users: %s\nstart it: bin/bun-engine start rusting --users %s   (%s)" % (", ".join(TIMES[k] % users[k] for k in ("all", "wait", "busy", "again") if k in users), n, path))
        tell("in a line : without --users the chats wait for each other and write %.1f in total%s" % (best["gen"], "" if users["all"] > 1.1 * best["gen"] else
            ": as good here, and each reply comes faster. Several at once then only help against waiting"))
        tell("put aside : chats beyond those on the card wait in RAM (--cache-ram MB), else they are read again: a chat of 100,000 tokens needs about %d MB at --kv q4, %d at q8" % (
            KV_BYTES["q4"] * 100000 >> 20, KV_BYTES["q8"] * 100000 >> 20))
        if users["all"] > 0:  # a token passes the layers one after the other, and card and CPU take turns: one chat cannot load the PC
            tell("hardware : one chat uses about %.0f %% of what this PC writes with %s chats at once (docs/speed.md)" % (100 * min(best["gen"] / users["all"], 1), n))
    differ_told(best, users)
    if not a.no_report:
        field_report(asked, began, light=bool(a.quick or a.minutes))
    if not a.quick and not a.minutes and not a.no_math:
        with_math(best["config"])
    if not a.quick and not a.minutes and not a.no_jepa:
        jepa()


def differ_told(*results):
    """--lossy: which of the kept settings can change answers"""
    marks = sorted({m for r in results if r for m in differing(r["config"])})
    if marks:
        tell("answers : can differ from the usual ones with: %s\n          every start says so; a tuning without --lossy leaves them out" % "; ".join(marks))
    elif TRIED:
        tell("answers : as without --lossy: nothing that changes them was faster")


def together(fill):
    """what several users notice. As many chats as the server takes write at the same time; then one of them reads a prompt of `fill` tokens while
    another sends a short message, and a third asks about the same text"""
    def then(url, c):
        n, got, came = int(c["args"].get("--parallel") or 1), {}, {}

        def one(i):
            try:
                got[i] = ask(url, "Chat %d of %d. Tell the story of a lighthouse keeper on island number %d, with every detail." % (i + 1, n, 7 * i + 3), 128)
                came[i] = time.time()
            except Exception as e:
                got[i] = {"error": e}

        chats = [threading.Thread(target=one, args=(i,)) for i in range(n)]
        for x in chats:
            x.start()
        for x in chats:
            x.join()
        failed = [r["error"] for r in got.values() if "error" in r]
        if failed:
            raise RuntimeError("with %d chats at once: %s" % (n, failed[0]))
        out = {"all": total_speed([(came[i], r) for i, r in got.items()])}
        if fill >= 2048:
            text = "Log of today.\n" + lines(fill // 16) + "Say OK."
            slow = threading.Thread(target=lambda: got.update(long=ask(url, text, 1, True)))
            slow.start()
            time.sleep(float(os.environ.get("TUNE_HEAD_START", 1)))  # by now it is being read
            began = time.time()
            ask(url, "Say OK.", 1)
            out["wait"] = time.time() - began
            out["quick"] = 1 / max(out["wait"], 0.05)  # below that nobody notices, and it is mostly chance
            slow.join()
            if "long" in got:
                out["busy"] = got["long"]["prompt_per_second"]
                began = time.time()
                ask(url, text[:-len("Say OK.")] + "Which station is the last one?", 1, True)
                out["again"] = time.time() - began
                out["share"] = 1 / max(out["again"], 0.05)
        return out
    return then


ONE_CHAT = ("--mtp", "--spec", "--bridge", "--specfit", "--draft-min-p", "--draft-skip", "--dflash")  # drafts: with --parallel only the draft layer's, while one chat writes (patch 33)
ONE_CHAT_ENV = ("STRATA_SNAP_DRAFTS", "STRATA_CACHE_DRAFT", SKIP, "STRATA_LEND_PREFILL", "STRATA_CARD_KV_GROW", "STRATA_KV_BLOCK_CACHE", "STRATA_MTP_ADAPT", "STRATA_MTP_FULL_VOCAB", "STRATA_VERIFY_GEMM", "STRATA_DRAFT_MIN_P", "STRATA_DRAFT_CUT", "STRATA_DRAFT_PRELOAD")


def for_several(best, n):
    """the best settings for one chat without what only one can use, for n at once"""
    return {"args": dict({k: v for k, v in best["args"].items() if k not in ONE_CHAT}, **{"--parallel": n}),
            "set": {k: v for k, v in best["set"].items() if k not in ONE_CHAT_ENV}, "extra": best["extra"]}


def chats_at_once(t, card, fill):
    """the settings for several users at once, from the best ones for a single user on; the best result, None if it does not start"""
    a, best = t.a, t.best["config"]
    given = (a.parallel or 1) > 1
    first = for_several(best, a.parallel if given else 4)
    if a.tail_skip is None:  # --lossy may have kept it; the engine does not take it with --parallel
        first["args"].pop("--tail-skip", None)
    if (a.fast or a.bridge or a.specfit) and not given:
        first["args"].pop("--fast", None)
    if getattr(a, "joined", None) and not a.split:  # the cards that joined by themselves: several chats were only tried on one card
        first["args"].pop("--cards", None)
        first["args"].pop("--split", None)  # a share of the layers that was kept for them: "rusting run" refuses it for one card
    drafts = 0 if "STRATA_CACHE_DRAFT" in best["set"] else 1 if best["args"].get("--mtp") is None else best["args"]["--mtp"]  # what is best for a single chat
    kept = {k: best["set"][k] for k in ("STRATA_MTP_ADAPT", "STRATA_MTP_FULL_VOCAB", RULE) if k in best["set"]}
    usual = R.slot_drafts(card[2], first["args"]["--parallel"], usual_options(a, card), a.plain)
    if a.mtp is not None:
        first["args"]["--mtp"] = a.mtp
    elif usual and drafts != 1:
        first["args"]["--mtp"] = drafts
        first["set"].update(kept)
    u = Tries(a, first, "tune-users", then=together(min(fill, 8192)), saved=t.saved, counting=t.counting, tag="users")
    u.deadline = t.deadline
    if u.over():
        return None
    u.say("now with several chats at once (--parallel %s)" % first["args"]["--parallel"])
    if t.counting:
        u.go("%s chats at once" % first["args"]["--parallel"])
    else:
        u.steady("%s chats at once" % first["args"]["--parallel"], "all")
    if not u.best:
        u.say("several chats at once do not start here; see %s/tune.log" % R.STATE)
        return None
    if not given:
        for n in (2, 8):
            u.go("%d chats at once" % n, {"--parallel": n}, key="all", margin=1.05)
    for label, env, key, margin in USERS:
        u.go(label, env=env, key=key if key in u.best else "all", margin=margin)
    if a.mtp is None and not a.plain and (drafts or t.counting):
        if usual:
            u.go("without drafts for a chat that writes alone (patch 33)", {"--mtp": 0}, key="all", margin=1.03)
        else:
            u.go("drafts for a chat that writes alone (patch 33)", {"--mtp": max(drafts, 1)}, kept, key="gen", margin=1.05)
    t.count += u.count
    t.ended += u.ended
    return u.best


def far_away(t, card, far):
    """the search of the window far into a long prompt. Loading only the picked cells starts at 65536 tokens there, so a prompt of 22500 says nothing about it"""
    t.say("now behind a prompt of about %d tokens; each reads for minutes" % far)
    near, name = t.best, "STRATA_CUDA_QSA_GATHER"
    r = t.measure("the best so far", near["config"], far)
    if "error" in r:
        return t.say("failed: %s\nwarning : a prompt of this length does not run; see %s/tune.log" % (r["error"], R.STATE))
    t.keep(r, anew=True)
    t.say("%s tok/s" % ", ".join(TIMES[k] % r[k] for k in TIMES if k in r))
    if "RTX 20" in card[1] and not t.set("STRATA_QSA_TC"):
        t.go(TENSOR[0], env=TENSOR[1], key="read", margin=1.03, fill=far)
    tensor = t.set("STRATA_QSA_TC") == "1"  # it loads only the picked cells from 8192 tokens on
    now = t.set(name) or usual_env(t, card).get(name) or "0"
    if now != "0" and not tensor:
        t.go("window search: all cells, also far into a prompt", env={name: "0"}, key="read", margin=1.03, fill=far)
    if now != "65536" and not tensor:
        t.go(GATHER_FAR[0], env=GATHER_FAR[1], key="read", margin=1.03, fill=far)
    if now != "auto" and not tensor:
        t.go("window search: only the chosen cells, from 102400 tokens on", env=GATHER[1], key="read", margin=1.03, fill=far)
    t.go(WHOLE_CARD[0], env=WHOLE_CARD[1], key="filled", margin=1.01, fill=far)
    t.keep(dict(near, config=t.best["config"]), anew=True)  # the speeds at the end are those of an ordinary prompt


def by_rule(p):
    return "drafts: up to 3, the next only if the last was %.0f %% sure (Strata's rule, patch 40)" % (100 * float(p))


def drafts_again(t, card):
    """drafts were tried first; the switches chosen since then can turn the result round (asked for in issue #45)"""
    a = t.a
    if (a.parallel or 1) > 1 or a.mtp is not None or a.fast or a.bridge or a.specfit or a.draft_min_p or a.dflash or t.on("--dflash"):
        return
    if t.counting or drafting(t, card) and "STRATA_CACHE_DRAFT" not in t.best["config"]["set"]:
        t.go("without drafts, now with the other settings", {"--mtp": 0, "--bridge": None, "--specfit": None, "--spec": None}, NO_RULE, key="gen")
    if not t.counting and (not drafting(t, card) or t.on("--mtp") not in (None, 1)) or t.counting:
        t.go("one draft, now with the other settings", {"--mtp": 1, "--specfit": None}, dict(NO_RULE, **NOT_OWN), **(WRITES if t.counting or drafting(t, card) else {}))
    if t.counting or not t.set(RULE):
        t.go(by_rule("0.5") + ", now with the other settings", {"--mtp": 3, "--bridge": None, "--specfit": None}, dict(NOT_OWN, **{RULE: "0.5"}),
             **(WRITES if t.counting or drafting(t, card) else {}))


def last_word(t):
    """the best and the start once more, one after the other: over hours the PC gets warmer and its memory fuller"""
    if t.a.quick or t.best["config"] == t.first:
        return
    if t.counting:
        t.count += 2
        return
    now = []
    for label, config in (("once more: as set up", t.first), ("once more: the best", t.best["config"])):
        now.append(t.measure(label, config, again=2))
        t.say("failed: %s" % now[-1]["error"] if "error" in now[-1] else "%s tok/s" % ", ".join(TIMES[k] % now[-1][k] for k in ("gen", "prompt")))
    if any("error" in r for r in now):
        return
    start, best = now
    if best["turn"] < start["turn"]:
        t.say("warning : without a long prompt the settings as set up are as fast now. What was gained is speed behind long prompts, or chance: compare\n"
              "          both with \"bin/bun-engine measure rusting --only tuned\" and \"--only 'mtp 1'\"")


def card_tries(t, card, small, alone, several):
    """what depends on the cards: which of them, how a prompt is read, the room for experts. Gives (the usual options of this card, is the window in RAM)"""
    a = t.a
    for n, name in getattr(a, "joined", ()):  # the free cards joined by themselves: more experts in video memory, but the cards work one after the other
        t.go("only the %s (--main %d)" % (name.replace("NVIDIA GeForce ", ""), n), {"--cards": None, "--main": n})
    if several and t.on("--main") is None and not a.split and str(card[0]).count(",") == 1:  # without: by the free memory of each card
        for share in ("40,60", "60,40"):
            t.go("layers: %s %% on the two cards" % share.replace(",", " and "), {"--split": share})
    if not a.chunk:  # first what reading depends on: it also decides how much room the experts have
        chunks(t, card)
    usual = usual_options(a, card)
    in_ram = (t.on("--kv-host") or usual.get("--kv-host") or "none") != "none"
    if alone and (t.on("--chunk") or usual.get("--chunk")) != "dynamic":  # that one lends the buffer by itself
        t.go(LEND[0], env=LEND[1])
        if in_ram and a.ctx > 32768:
            t.go(GROW[0], env=GROW[1])
    if small and a.vram_margin is None:
        t.go("experts: 256 instead of 512 MB kept free", {"--vram-margin": 256})
    return usual, in_ram


def draft_tries(t, card, several):
    """the ways to draft, for one chat that named none"""
    a = t.a
    if one_draft(a, card):  # it starts with one
        t.go("drafts: none", {"--mtp": 0})
    # where the draft head is on the card already, more drafts take no more of it: writing alone counts. Asked at every try: where "none" has won, a
    # draft takes the room of experts again, so what it costs a prompt counts too
    head = lambda: WRITES if drafting(t, card) else {}
    for n in (1, 2) if a.quick else (1, 2, 3):
        if not (n == 1 and one_draft(a, card)) and not t.go("drafts: up to %d at once" % n, {"--mtp": n}, **head()) and n > 1:
            break
    for p in ("0.5",) if a.quick else ("0.5", "0.8", "0.3"):  # Strata starts with 3 and 0.5 on every NVIDIA card
        if p != "0.3" or t.counting or t.set(RULE) == "0.5":  # more drafts still, only where the stricter rule was not better
            t.go(by_rule(p), {"--mtp": 3}, {RULE: p}, **head())
    if not a.quick:
        t.go("drafts: from the text too", {"--spec": "ngram-mod"}, {"STRATA_SNAP_DRAFTS": "8"}, **head())
        for n in (3, 6):  # no draft head: it takes nothing of the card
            t.go("drafts: from the text alone, up to %d at once" % n, {"--mtp": 0, "--spec": "ngram-mod:%d" % n}, dict(NO_RULE, STRATA_SNAP_DRAFTS=None), **WRITES)
    t.go("drafts: from the text too (DraftBridge, patch 01)", {"--bridge": True, "--spec": None}, dict(NO_RULE, STRATA_SNAP_DRAFTS=None), **head())
    if a.mtp is None:
        t.go("drafts: one, checked only if it is likely (SpecFit, patches 01, 08)", {"--specfit": True, "--mtp": 1}, NO_RULE, **head())
    if not a.quick:
        t.go("drafts: only as many as pay off (SpecFit, patches 01, 08)", {"--specfit": True, "--mtp": 4}, NO_RULE, **head())
        # 81 checks other lengths, which can change an answer at a near tie: told, not taken
        t.go("drafts: up to 3, fewer where they miss experts (patch 81)", {"--mtp": 3, "--bridge": None, "--specfit": None},
             dict(NO_RULE, **NOT_OWN, STRATA_MTP_ADAPT="0", STRATA_DRAFT_CUT="0.5"), offer=ROUNDS)
        if t.counting or t.on("--mtp") != 0:  # only the draft head drafts further than the check
            t.go("drafts: 4 more than are checked, their experts loaded ahead (patch 83)", {}, {"STRATA_DRAFT_PRELOAD": "4"}, **WRITES)
        if not several:  # the engine does that on one card only
            t.go(OWN_DRAFTS[0], {"--mtp": 0, "--bridge": None, "--specfit": None, "--spec": None}, dict(NO_RULE, **OWN_DRAFTS[1]))
            for layers in SKIPS:
                if layers == SKIPS[0] or t.set(SKIP):
                    t.go("drafts: by the model itself without its layers %s (patch 42)" % layers.replace("-", " to "),
                         {"--mtp": 0, "--bridge": None, "--specfit": None, "--spec": None}, dict(NO_RULE, **OWN_DRAFTS[1], **{SKIP: layers}))
    if not several and not a.boards and not a.loops and R.dflash_file():  # on a GTX 1660 at 256K it takes the room of about 500 experts more than MTP: whether that pays depends on the card and on the text
        other = dict(NO_RULE, STRATA_CACHE_DRAFT=None, STRATA_SNAP_DRAFTS=None, **{SKIP: None})
        t.go("drafts: DFlash2, a draft model of its own, up to %d at once (patch 46)" % R.DFLASH_DRAFTS, {"--dflash": True, "--mtp": None, "--bridge": None, "--specfit": None, "--spec": None}, other)
        t.go("drafts: DFlash2, up to 3 at once (patch 46)", {"--dflash": True, "--mtp": 3, "--bridge": None, "--specfit": None, "--spec": None}, other)


def rounding_tries(t):
    """what rounds differently, so it changes answers a little"""
    blas = [BLAS] if t.a.lossy else []
    t.many([(label, None, env) for label, env in KERNELS_ROUND + SHORT + blas] + [(*SHORT_WORDS, None)], offer=ROUNDS)


def leaving_out_tries(t, card):
    """experts left out or others preferred: the answers change"""
    a, drafts = t.a, drafting(t, card)
    for label, env, checks in LOSSY:
        t.go(label, {"--mtp": 2} if checks and not drafts else None, env, margin=1.03, offer="changes the answers")
    if not a.boards:
        for n in boards(t):
            t.go("%d FPGA board%s compute%s expert layers in place of the CPU (--boards, patch 25)" % (n, *(("", "s") if n == 1 else ("s", ""))), {"--boards": n}, margin=1.03, offer=WORSE)
    if a.tail_skip is None:
        t.go(*TAIL, margin=1.03, offer="changes the answers")


def lossy_tries(t, card):
    """--quick --lossy: of the long list also what changes answers"""
    if drafting(t, card) or t.counting:
        t.go(DRAFTS_GEMM[0], env=DRAFTS_GEMM[1], offer=ROUNDS)
    rounding_tries(t)
    leaving_out_tries(t, card)


def switch_tries(t, card, in_ram, few):
    """the long list: threads, builds, the engine's switches one by one, what changes the answers (offered; set only with --lossy)"""
    a = t.a
    if a.threads is None:
        physical, logical = cores()
        for n in sorted({max(physical - 1, 1), logical} - {physical}):
            t.go("CPU: %d threads" % n, {"--threads": n})
    t.go("CPU: threads pinned to cores", {"--pin": True})
    if not a.build and other_build():
        t.go("CPU: the build for every CPU with AVX2 instead of the one for this CPU (rusting build --any-cpu)", {"--build": "any"})
    if not a.ple_rows:
        t.go("the n-gram table always from the SSD", {"--ple-rows": "disk"})
    # Not with little RAM: what STRATA_NO_PAGEOUT turns off took the first prompt after a restart from 94 to 334 tok/s on another PC, and these tries only see later ones.
    # Nor the model file in huge pages: with 15.4 GB of RAM it wrote 8.5 instead of 34 tok/s, and the laptop hardly answered meanwhile (issue #48)
    t.many([(label, None, env) for label, env in SWITCHES + OURS + PROMPTS + SYSTEM + KERNELS if not (few and ("STRATA_NO_PAGEOUT" in env or "STRATA_HUGEPAGE" in env))])
    if drafting(t, card) or t.counting:
        t.many([(label, None, env) for label, env in DRAFTS_ON], **WRITES)
        t.go(DRAFTS_GEMM[0], env=DRAFTS_GEMM[1], offer=ROUNDS)
    if t.on("--bridge") or t.on("--spec") or t.counting:
        t.go("drafts from the text: up to 16 words", env={"STRATA_SNAP_DRAFTS": "16"}, **WRITES)
    rounding_tries(t)
    if in_ram:
        physical, logical = cores()
        if logical > physical:
            t.go("window in RAM: its CPU part on %d threads" % physical, env={"STRATA_HA_THREADS": str(physical)})
    drafts, ours, plain = drafting(t, card), usual_env(t, card), []
    for label, name, on, off, why in SET:
        if (in_ram or name != "STRATA_KV_STEPS") and (drafts and a.ctx > 32768 or t.counting or name != "STRATA_MTP_WINDOW"):
            now = t.set(name) or ours.get(name)
            change = (("without " if now == on else "with ") + label, None, {name: off if now == on else on})
            if why and now == on:
                t.go(change[0], env=change[2], offer=why)
            else:
                plain.append(change)
    t.many(plain)
    if "RTX 20" in card[1]:
        for label, env in RTX20:
            t.go(label, env=env)
    leaving_out_tries(t, card)
    if R.ram_gib() >= 24:  # the engine wants 6 GiB to spare beside the model
        t.go("the weights copied into RAM (--arena)", {"--arena": True}, margin=1.03, offer="takes about 17 GB of RAM for itself")
        t.go("the experts locked in RAM, copied without a detour", env={"STRATA_MLOCK_EXPERTS": "1"}, margin=1.03, offer="keeps about 14 GB of RAM (and wants \"ulimit -l unlimited\")")
        t.go("the n-gram table read into RAM", {"--ple-rows": "ram"})
    drafts_again(t, card)


def filled_tries(t, card, fill, small, in_ram, usual):
    """the same PC behind a long prompt: what reads it faster, and what keeps writing fast behind it"""
    a = t.a
    t.say("now behind a prompt of about %d tokens" % fill)
    best = t.best
    r = t.measure("the best so far", best["config"], fill)
    if "error" in r and t.on("--vram-margin"):  # a long prompt may need the room that the experts took
        t.say("failed: %s" % r["error"])
        args = {k: v for k, v in best["config"]["args"].items() if k != "--vram-margin"}
        r = t.measure("again, with the usual 512 MB kept free", dict(best["config"], args=args), fill)
    if "error" in r:
        t.say("failed: %s\nwarning : nothing ran behind the long prompt; see %s/tune.log" % (r["error"], R.STATE))
    else:
        again = r if t.counting or t.over() else t.measure("the best so far", r["config"], fill, again=1)  # twice: how far reading and writing behind a long prompt jump here
        if "error" not in again and again is not r:
            t.twice(r, again)
            r = t.both(r, again)
        t.keep(r, anew=True)
        t.proven = True
        t.say("%s tok/s" % ", ".join(TIMES[k] % r[k] for k in TIMES if k in r))
        if not small and not in_ram and usual and not a.kv_host:
            in_ram = t.go("the window in RAM (--kv-host all)", {"--kv-host": "all"}, key="filled", margin=1.03, fill=fill)
        if not a.chunk:
            chunks(t, card, key="read", margin=1.05, fill=fill)
        waves(t, card, key="read", margin=1.02, fill=fill)
        if not a.quick:
            reading_switches(t, card, fill)
        if R.ram_gib() < R.FEW_RAM:
            t.go(RAM_SET[0], env=RAM_SET[1], key="read", margin=1.02, fill=fill)
        if "RTX 20" in card[1]:
            t.go(TENSOR[0], env=TENSOR[1], key="read", margin=1.02, fill=fill)
        if not a.quick:
            if not t.set("STRATA_QSA_TC"):
                t.go(GATHER_AT[0], env=GATHER_AT[1], key="read", margin=1.02, fill=fill)
            t.many([(label, None, env) for label, env in SEARCH + (HOST_KV if in_ram else []) + [WHOLE_CARD]], key="filled", margin=1.02, fill=fill)
        if in_ram and (not a.quick or a.lossy):
            t.go(HOST_KV_FAST[0], env=HOST_KV_FAST[1], key="filled", margin=1.02, fill=fill, offer=ROUNDS)
        if in_ram:
            for label, env in BLOCKS[:1] if a.quick else BLOCKS:  # the first is the size that was best in issue #39
                t.go(label, env=env, key="filled", margin=1.02, fill=fill)
        if not a.plain and in_ram:
            t.go(INDEX[0], env=INDEX[1], key="filled", margin=1.02, fill=fill, offer=ROUNDS)
        cpu_reads(t, card, key="read", fill=fill)
        if (not a.quick or a.lossy) and not a.kv and not a.fast and a.ctx >= R.LONG:
            if (t.on("--kv") or usual.get("--kv")) != "q4":
                t.go("the window in 4 bits (--kv q4)", {"--kv": "q4"}, key="filled", margin=1.03, fill=fill, offer=ROUNDS)
            elif not a.quick:
                t.go("the window in 8 bits (--kv q8)", {"--kv": "q8"}, key="filled", fill=fill, offer="it takes twice the RAM")


def tries(t, card, fill):
    """one setting after the other. a.quick: only those that mattered in the reports from a GTX 1660 (issues #30, #31 and #39)"""
    a, small, alone, several = t.a, card[2] <= R.SMALL, (t.a.parallel or 1) == 1, "," in str(card[0])
    if t.counting:
        t.go("as set up")
    if not t.best and not a.kv:
        t.go("again, the window in 4 bits", {"--kv": "q4"})
    if not t.best:
        die("it does not start; see %s/tune.log" % R.STATE)
    usual, in_ram = card_tries(t, card, small, alone, several)
    if alone and a.mtp is None and not (a.fast or a.bridge or a.specfit or a.draft_min_p or a.dflash):
        draft_tries(t, card, several)
    few = R.ram_gib() < R.FEW_RAM  # then the model does not fit the RAM, and what was measured with 31 GiB says less
    if a.quick:
        t.go(LATER[0], env=LATER[1])
        if few:  # +3 % writing on a GTX 1660 SUPER with 16 GB of RAM (github.com/nicoloproietti/qwen4-gtx1660)
            t.go(SWITCHES[1][0], env=SWITCHES[1][1])
        if a.lossy:
            lossy_tries(t, card)
    else:
        switch_tries(t, card, in_ram, few)
    if fill >= 2048 and not t.over():
        filled_tries(t, card, fill, small, in_ram, usual)
    if not t.over():
        last_word(t)
        running(t, card)
    if not a.quick and not t.over():
        profile(t, fill)
        after_restart(t)
    return t


def kernel_times(t, c):
    """the kernels that take the card's time, in a run of its own: the engine waits after each of them then"""
    found = t.measure("where the time goes", dict(c, set=dict(c["set"], STRATA_KPROF="1")), tokens=1, log=kernels).get("log")
    say("" if found else "nothing in the log")
    if found:
        say("  the card's time by kernel (copies from the RAM and the CPU's work are not in it): %s" % ", ".join("%s %.0f %%" % (n, p) for p, n in found[:8]))


def tune_prompt(argv):
    """tune --prompt: what reads long, unseen prompts fastest"""
    marks = marks_of(START)
    known = tuned_options() if "--lossy" in argv else without(tuned_options(), marks)
    a, first = start_config(joined(known, argv))
    card = opening(a, first)
    if a.lossy:
        DIFFER.update(marks)
    a.tokens, fill = min(a.tokens, 128), min(8000 if a.fill is None else a.fill, a.ctx - 1024)
    if fill < 512:
        die("--prompt wants a prompt of at least 512 tokens (--fill)")

    def read(url, _):
        """cold prompts: every one starts differently, so nothing of it is in the prompt cache. The first one only warms up"""
        per_line = ask(url, "Warm-up.\n" + lines(100), 1)["prompt_n"] / 100
        speeds = []
        for i in range(3):
            got = ask(url, "Report %d of this run.\n%sSay OK." % (i + 1, lines(int(fill / per_line))), 1)
            speeds.append(got["prompt_per_second"])
        return {"read": sum(speeds[1:]) / 2, "read_n": got["prompt_n"]}

    usual = usual_options(a, card).get("--chunk")
    t = Tries(a, first, "tune-prompt", then=read, saved=Saved(R.STATE + "/tune-prompt-state.json", about(a, first, card, fill), a.fresh, 21 + (card[2] <= R.SMALL) + 3 * ("RTX 20" in card[1])))
    began, t.kept_now = time.time(), lambda r: so_far(t, r, words="reads %.0f tok/s, writes %.1f" % (r["read"], r["gen"]))

    def go(label, args=None, env=None, offer=""):
        if not t.best or not a.goal or t.best["read"] < a.goal:
            t.go(label, args, env, key="read", margin=1.02, offer=offer)

    say("goal    : %s for unseen prompts of about %d tokens. Each try loads the model again. Ctrl-C stops, the same command goes on" % ("%.0f tok/s" % a.goal if a.goal else "as fast as it gets", fill))
    if known:
        say("from    : the settings of start-tuned.sh%s" % ("" if a.lossy or not marks else ", without those that change answers: " + "; ".join(marks)))
    t.begin("read", card)
    if not t.best:
        die("it does not start; see %s/tune.log" % R.STATE)
    start, t.deadline = t.best, a.minutes and began + 60 * a.minutes
    kernel_times(t, start["config"])
    go(GATHER[0], env=GATHER[1])
    if usual == "dynamic" and not t.on("--chunk"):
        for n in lent(t, card):
            go("up to %s tokens at once" % n, env={"STRATA_CHUNK_MAX": n})
        for n in FIXED_SIZES:
            go(*fixed(n))
    if usual == "dynamic":
        for label, env in WAVES:
            go(label, {"--chunk": "dynamic"}, dict(BORROW[2], **env))
    for n in ("512",) + CHUNKS if usual != "dynamic" else ():
        if n != (t.on("--chunk") or usual) and (not n.isdigit() or int(n) < a.ctx):
            go("pieces as big as each prompt needs" if n == "dynamic" else "%s tokens at once" % n, {"--chunk": n})
    if card[2] <= R.SMALL and not t.on("--vram-margin"):
        go("256 instead of 512 MB kept free", {"--vram-margin": 256})
    if "RTX 20" in card[1]:
        for label, env in RTX20 + ([TENSOR] if fill > 8192 else []):
            go(label, env=env)
    if a.lossy:
        prompt_lossy(t, card, go)
    if not a.goal or t.best["read"] < a.goal:  # how a prompt places, copies and computes its experts, and how the CPU waits for the card meanwhile
        in_ram = (t.on("--kv-host") or usual_options(a, card).get("--kv-host") or "none") != "none"
        t.many([(label, None, env) for label, env in PROMPTS + KERNELS[4:] + SYSTEM[3:] + (HOST_KV if in_ram else [])], key="read", margin=1.02)
        if R.ram_gib() < R.FEW_RAM:
            go(RAM_SET[0], env=RAM_SET[1])
        cpu_reads(t, card, key="read")
    best = t.best
    if best is not start and not t.over():
        kernel_times(t, best["config"])
    if not t.over():
        found = t.measure("where the time goes, part by part", dict(best["config"], set=dict(best["config"]["set"], STRATA_PF_PROF="1")), tokens=1, log=parts)
        say("failed: %s" % found["error"] if "error" in found else "done\n" + reading(found["log"]) if found.get("log") else "nothing in the log")
    t.saved.write(done=not t.cut)
    if t.cut:
        say("time    : the %g minutes are used up. The same command goes on from here" % a.minutes)
    path = (START if os.path.exists(START) else "no settings yet") if t.cut else so_far(t, best, done=True, words="reads %.0f tok/s, writes %.1f" % (best["read"], best["gen"]))
    goal = "" if not a.goal else "goal    : reached\n" if best["read"] >= a.goal else "goal    : NOT reached, %.0f tok/s are missing\n" % (a.goal - best["read"])
    say("best    : reads %.0f tok/s (as set up: %.0f), writes %.1f (%.1f)\n%sstart it: bin/bun-engine start rusting   (%s)\nall     : %s"
        % (best["read"], start["read"], best["gen"], start["gen"], goal, path, t.file))
    differ_told(best)


def prompt_lossy(t, card, go):
    """--prompt --lossy: what can read faster and changes answers (--prefill-cpu: cpu_reads)"""
    usual = usual_options(t.a, card)
    in_ram = (t.on("--kv-host") or usual.get("--kv-host") or "none") != "none"
    for label, env in KERNELS_ROUND + [BLAS, INDEX] + [(x[0], x[1]) for x in LOSSY[1:]] + ([HOST_KV_FAST] if in_ram else []):
        go(label, env=env, offer=ROUNDS)
    if not t.a.kv and (t.on("--kv") or usual.get("--kv")) != "q4":
        go("the window in 4 bits (--kv q4)", {"--kv": "q4"}, offer=ROUNDS)


# ---- check

def answers(url, _):
    """the greedy answers to the three texts, with what the model thought"""
    out = []
    for text in TEXTS:
        body = {"model": "qwen4", "messages": [{"role": "user", "content": text}], "max_tokens": 256, "temperature": 0, "cache_prompt": False}
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        m = json.load(urllib.request.urlopen(req, timeout=1800))["choices"][0]["message"]
        out.append((m.get("reasoning_content") or "") + "\0" + (m.get("content") or ""))
    return {"answers": out}


DRAFTS = ("--mtp", "--spec", "--bridge", "--specfit", "--draft-min-p", "--draft-skip", "--dflash", "--fast")


def check(argv):
    """up to four starts with the experts held in place: twice as set up (does this PC repeat its answers?), with the tuned settings
    but without drafts, and with the drafts as well"""
    tuned = tuned_options() or die("no start-tuned.sh yet: bin/bun-engine rusting tune")
    marks = marks_of(START)
    if marks:
        say("note    : left out here, answers can differ with them (\"tune --lossy\"): %s" % "; ".join(marks))
        tuned = without(tuned, marks)
    a, c = start_config(joined(tuned, argv))
    opening(a, c)
    same = ("--ctx", "--main", "--cards", "--split", "--boards", "--loops", "--kv", "--kv-host")
    drafts = any(k in c["args"] for k in DRAFTS) or "STRATA_CACHE_DRAFT" in c["set"]
    always = dict({"--mtp": 0}, **({"--kv": "q4"} if a.fast and not a.kv else {}))  # --fast also means the window in 4 bits
    if not a.prefill_cpu:  # the CPU's share of a prompt follows the clock, so with it no two starts round alike: the check is about the switches
        always["--no-prefill-cpu"] = True
    env = {k: v for k, v in c["set"].items() if k not in ("STRATA_SNAP_DRAFTS", "STRATA_CACHE_DRAFT", SKIP)}
    plain = {"args": {k: v for k, v in c["args"].items() if k in same} | always, "set": {k: v for k, v in env.items() if k not in CHECKED}, "extra": c["extra"]}
    quiet = {"args": {k: v for k, v in c["args"].items() if k not in DRAFTS} | always, "set": env, "extra": c["extra"]}
    runs = [("as set up", plain), ("the same again", plain)] + ([("tuned, without drafts", quiet)] if quiet != plain else []) + ([("tuned", dict(c, args=c["args"] | {k: v for k, v in always.items() if k != "--mtp" and k != "--kv"}))] if drafts else [])
    t, got = Tries(a, c, "check", then=answers), {}
    for label, conf in runs:  # the number of experts on the card follows the free video memory: fixed, so that every start computes the same ones there
        r = t.measure(label, dict(conf, set=dict(conf["set"], STRATA_FIXED_EXPERTS="1", STRATA_EXPERT_MB="512")), tokens=1)
        if "error" in r:
            die("%s: %s (see %s/tune.log)" % (label, r["error"], R.STATE))
        got[label] = r["answers"]
        first = got["as set up"]
        say("%-22s %s" % (label, "answers kept" if len(got) == 1 else "%d of %d answers are the same" % (sum(x == y for x, y in zip(first, r["answers"])), len(TEXTS))))
    first = got["as set up"]
    if got["the same again"] != first:
        return say("result  : cannot tell, this PC does not repeat its answers even as set up")
    if got.get("tuned, without drafts", first) != first:
        say("result  : DIFFERENT answers from the settings. Leave them out one by one in %s and check again" % START)
        raise SystemExit(1)
    if got.get("tuned", first) != first:
        return say("result  : the settings leave the answers unchanged; with drafts some differ. The engine's documentation allows that where two words are\n"
                   "          about equally likely; read them in %s" % t.file)
    say("result  : same answers, the settings only save time")
