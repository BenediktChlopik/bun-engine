#!/usr/bin/env python3
"""bin/bun-engine cardtest [--list] [--only ID,ID] [--fresh] [--pc me@laptop] [--switches on|off] [--cluster] [--new-minutes N] [-- options of "rusting run"]

The open points of this project that need a real graphics card, as tests: what each needs, its commands, a time limit and a result that is "passed",
"failed", "measured" or "skipped" with the reason. The night shift runs them after "featuretest", 30 minutes after the last request.

--list     the tests, what each lacks on this PC, and the last result; starts nothing
--only     these tests, also again if they are done
--fresh    all from the start
--pc PC    the second PC (without it the first one of the pool file, "cluster pcs"). A test is skipped while a game runs there
--switches on|off   the tests AB-..., which measure switches that were never measured and take many hours: off unless you say on. "on" stays, also
           for the night shift, until "off"; it only notes it and starts nothing. --only AB-... runs one without it
--cluster  only the tests over several PCs that need no model on this one: what the night shift runs on a server that has none

The tests NEW-... measure the switches of benchmarks/night_switches.py without and with: are the answers the same ("failed" if they have to be and
are not), and is it faster. Such a result is kept over updates while the built engine, the card, the model, the options and the tuned settings are the
same, and every measurement is a line in runs/cardtest/switches.jsonl. They run last and get 120 minutes a night (noon to noon; "--new-minutes N"
notes another number and starts nothing, 0 leaves them out): the rest stays "open" for the next night, which a running night shift waits for.
--only goes past that. Tests with the same side without the switch measure it once a night.

A stopped run goes on where it was: the command that ran begins anew. What has a result is not repeated before the repository changes; "skipped" is looked
at again each time. A result that "fieldtest", "featuretest" or the night's tuning found for this commit is taken over instead of measured twice; that of UNLOCK-READ
also from an earlier commit, while the built engine, its patches, the card, the model, the options and the STRATA_ switches are the same (--only measures again).

The report is runs/cardtest/REPORT.md, on this PC only. Nothing is downloaded, built, sent or posted, and no default or tuning file of yours is written:
what the tests measure and tune stays in runs/cardtest. It needs the card for itself: stop your servers first. The tests: benchmarks/cardtest_cases.py,
the points: benchmarks/cardtest_points.md. Never tried with an engine or a card."""
import argparse
import glob
import json
import mmap
import os
import re
import shlex
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fieldtest  # noqa: E402  which servers run, masking, one line of figures
import night_guard  # noqa: E402  ending what a test left behind (fieldtest put scripts/ on the import path)
import pools  # noqa: E402  where /proc says who runs
from cardtest_cases import CASES  # noqa: E402
from tune import free_port  # noqa: E402

ROOT = fieldtest.ROOT
OUT = os.environ.get("CARDTEST_DIR") or ROOT + "/runs/cardtest"
TOOL = shlex.split(os.environ.get("CARDTEST_LAUNCH", "")) or [ROOT + "/bin/bun-engine"]  # the tests replace it
RUSTING = os.environ.get("RUSTING_DIR") or ROOT + "/runs/rusting"
STRATA = os.environ.get("STRATA_DIR") or ROOT + "/runs/strata"
POOLTUNE = os.environ.get("POOL_TUNE_DIR") or ROOT + "/runs/pool-tune"
POOLS = os.path.abspath(os.environ.get("BUN_ENGINE_POOLS") or ROOT + "/runs/pools.json")
MINUTE = float(os.environ.get("CARDTEST_MINUTE", 60))  # seconds; the tests take less
MARK = "BUN_ENGINE_CARDTEST"
NEW_MINUTES = 120  # for the tests NEW-... from noon to noon, unless "--new-minutes" noted another number
GUESSED = {False: 25, True: 45}  # minutes of a test NEW-... that never ran here, on this PC / over several (guesses)
# what a command says when something is not there. That is "skipped", not "failed"
LACKS = re.compile(r"nothing to do:|no setting has that name|model not found|llama\.cpp is not built|is not built|is not set up|not set up for|no draft model|not there:|no start-tuned|no model is downloaded")
NEEDS = {"model": "the Qwen4 file UD-IQ3_XXS is not here", "rusting": "RustingStrata is not built (bin/bun-engine rusting build)",
         "strata": "Strata is not set up (bin/bun-engine strata setup)", "strata-own": "no own build of Strata (bin/bun-engine strata build)",
         "llama": "llama.cpp is not built (bin/bun-engine llama build)", "tuned": "\"rusting tune\" has found no settings yet", "strata-tuned": "ST-TUNE has no result yet"}


def read(file):
    try:
        with open(file) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def cards():
    """[(name, MiB)] as nvidia-smi says, [] without a card"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        return [(x.rsplit(",", 1)[0].strip(), int(x.rsplit(",", 1)[1])) for x in r.stdout.splitlines() if x.strip()] if r.returncode == 0 else []
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return []


def cluster_pcs(count):
    """(the PCs beside this one for a model over `count` PCs, None), or (None, why not now): the one with the model files, then the helpers of "cluster pcs" """
    pcs = (read(POOLS) or {}).get("pcs") or {}
    first, helpers = pcs.get("files"), pcs.get("helpers") or []
    if not first or count > 2 and len(helpers) < count - 2:
        return None, "needs %d PCs: \"bin/bun-engine cluster pcs\" with the PC that has the model%s" % (count, " and a helper" if count > 2 else "")
    others = [first] + (helpers if count > 2 else [])
    for pc in others:
        why = second_pc(pc)[1]
        if why:
            return None, "%s (%s)" % (why, pc)
    return others, None


def knows_engine(name):
    """does what is built here know this switch? A variable stands as text in the program; an option is one of "rusting run" """
    import rusting_files
    if name.startswith("--"):
        import rusting
        return any(name in a.option_strings for a in rusting.run_parser("run")._actions)
    try:
        with open(rusting_files.BIN, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as built:
            return built.find(name.encode()) >= 0
    except (OSError, ValueError):
        return False


def has_experts(kind):
    """has the model file experts of this type? By its headers"""
    import launchlib
    import rusting_files
    try:
        files = glob.glob(glob.escape(rusting_files.model()).replace("-00001-of-", "-*-of-"))
        return any("_exps" in name and t == {"IQ3_S": 21}[kind] for f in files for name, _, t in launchlib.read_gguf(f)[1])
    except (Exception, SystemExit):  # no GGUF file, or a broken one
        return False


def night():
    """the date of the night, which lasts from noon to noon"""
    return time.strftime("%Y-%m-%d", time.localtime(time.time() - 12 * 3600))


def new_minutes():
    got = read(OUT + "/new-minutes.json")
    return got if isinstance(got, int) else NEW_MINUTES


def budget():
    """{"night", "spent": minutes of NEW-... in it, "open": one was left for the next, "took": {test: minutes it ran}}"""
    old = read(OUT + "/new-budget.json") or {}
    return old if old.get("night") == night() else {"night": night(), "spent": 0, "open": False, "took": old.get("took", {})}


def keep_budget(b):
    os.makedirs(OUT, exist_ok=True)
    with open(OUT + "/new-budget.json", "w") as f:
        json.dump(b, f)


def budget_waits():
    """True: tests NEW-... are left for the next night, and that has not begun. The night shift asks"""
    return new_minutes() > 0 and budget()["open"]


def present(need):
    if need == "model":
        import rusting_files
        import qwen4_files
        return qwen4_files.whole(rusting_files.model())
    if need == "rusting":
        import rusting_files
        return os.path.isfile(rusting_files.BIN)
    if need == "llama":
        return os.path.isfile((os.environ.get("Q4_BIN") or ROOT + "/runs/llama.cpp/build/bin") + "/llama-server")
    if need == "strata":
        return bool(glob.glob(glob.escape(STRATA) + "/src/terminal/strata-*.json"))
    return os.path.isfile({"strata-own": STRATA + "/own/build/strata", "tuned": RUSTING + "/start-tuned.sh", "strata-tuned": OUT + "/strata-tune/start-tuned.sh"}[need])


def second_pc(named):
    """(the second PC, None), or (None, why there is none now). A game there goes first"""
    pcs = (read(POOLS) or {}).get("pcs") or {}
    pc = named or next((x for x in [pcs.get("files")] + pcs.get("helpers", []) if x), None)
    if not pc:
        return None, "no second PC: \"bin/bun-engine cluster pcs\", or --pc"
    import rusting_cluster  # the question that the cluster itself asks a helper
    try:
        why = rusting_cluster.look_at(argparse.Namespace(repo=pcs.get("repo") or "bun-engine", port=0), pc)
    except OSError as e:
        why = str(e)
    return (None, "the second PC: %s" % why) if why else (pc, None)


def wanted(test):
    """the tests that take many hours run only after "cardtest --switches on" """
    return not test.get("asked") or os.path.exists(OUT + "/switches.on")


def switch(to):
    """notes whether the AB tests run too; starts nothing"""
    os.makedirs(OUT, exist_ok=True)
    if to == "on":
        with open(OUT + "/switches.on", "w") as f:
            f.write("cardtest and the night shift also run the tests AB-...; \"bin/bun-engine cardtest --switches off\" ends that\n")
    elif os.path.exists(OUT + "/switches.on"):
        os.remove(OUT + "/switches.on")
    print("cardtest: the tests AB-... %s" % ("run too, after the others, also in the night shift" if to == "on" else "are left out"))


def missing(test, found, pc):
    """why this test cannot run here, or None"""
    if not found:
        return "no graphics card (nvidia-smi)"
    for need in test["needs"]:
        kind, _, value = need.partition(":")
        if kind == "rtx20" and not any(re.search(r"RTX 20[678]0", name) for name, _ in found):
            return "needs an RTX 20"
        if kind == "rtx20-or-3060" and not any(re.search(r"RTX 20[678]0|RTX 3060", name) for name, _ in found):
            return "needs an RTX 20 or RTX 3060"
        if kind == "cards" and len(found) < int(value):
            return "needs %s cards" % value
        if kind == "vram" and max(m for _, m in found) < float(value):
            return "needs a card with %s MiB" % value
        if kind == "ram" and os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") < float(value) * 1e9:
            return "needs %s GB of RAM" % value
        if kind == "path" and not os.path.exists(os.path.join(ROOT, value)):
            return "not here: %s" % value
        if kind == "pc" and (why := second_pc(pc)[1]):
            return why
        if kind == "pcs" and (why := cluster_pcs(int(value))[1]):
            return why
        if kind == "noavx512":
            import binaries
            if "avx512bw" in binaries.cpu():
                return "this CPU has AVX-512: the switch changes nothing here"
        if kind == "experts" and not has_experts(value):
            return "the model file has no %s experts" % value
        if kind == "built" and not knows_engine(value):
            return "the built engine does not know %s: update the repository, then bin/bun-engine rusting build" % value
        if need in NEEDS and not present(need):
            return NEEDS[need]
    return None


def adopted(test, commit, options=()):
    """(result, reason) out of what the night shift ran before this, or None"""
    kind, *names = test["adopt"] or ("",)
    if kind == "switch":
        import switch_bench  # like the next one, its result outlasts a commit that changed neither engine nor model nor settings
        return switch_bench.held("%s/%s" % (OUT, test["id"]), names[0], list(options))
    if kind == "unlock":
        import unlock_gain  # its report outlasts a commit that changed neither engine nor patches
        return unlock_gain.kept(OUT + "/unlock", list(options))
    if kind == "tune" and (read(RUSTING + "/tune-state.json") or {}).get("done"):
        return "measured", "\"rusting tune\" is through (runs/rusting)"
    if kind == "clustertune" and (read(POOLTUNE + "/best.json") or {}).get("finished") is True:
        return "measured", "\"cluster tune\" is through (runs/pool-tune/best.json)"
    if kind == "idletest":
        since = subprocess.run(["git", "-C", ROOT, "log", "-1", "--format=%ct"], capture_output=True, text=True).stdout.strip()
        for file in glob.glob(glob.escape(os.environ.get("IDLETEST_DIR") or ROOT + "/runs/idletest") + "/REPORT*.md"):
            if os.path.getmtime(file) >= float(since or 0):
                return "measured", "see runs/idletest/" + os.path.basename(file)
    if kind == "fieldtest":
        old = read((os.environ.get("FIELDTEST_DIR") or ROOT + "/runs/fieldtest") + "/state.json") or {}
        got = old.get("steps", {}).get(names[0]) if old.get("commit") == commit else None
        if got and got["state"] in ("done", "failed"):
            good = "passed" if test["check"] else "measured"
            return good if got["state"] == "done" else "failed", ("from fieldtest: " + fieldtest.figures(got)).strip()
    if kind == "featuretest":
        old = read((os.environ.get("FEATURETEST_DIR") or ROOT + "/runs/featuretest") + "/state.json") or {}
        got = {n: old.get("cases", {}).get(n, {}).get("state") for n in names} if old.get("commit") == commit else {}
        if got and all(got.values()):
            said = "from featuretest: " + ", ".join("%s %s" % x for x in got.items())
            return "failed" if "FAILED" in got.values() else "skipped" if "left out" in got.values() else "passed", said
    return None


def expand(command, values):
    """(environment, words, beside) of a row's command"""
    beside = command.startswith("&")
    words, env = shlex.split(command.lstrip("&")), {}
    while words and re.match(r"[A-Z][A-Z0-9_]*=", words[0]):
        env.update([words.pop(0).split("=", 1)])
    out = []
    for w in words:
        out += values[w[1:-1]] if w in ("{run}", "{engine}") else [w.replace("{port}", values["port"]).replace("{url}", values["url"]).replace("{pc}", values["pc"] or "")]
    while out and out[-1] == "--":
        out.pop()
    return env, out, beside


def environment(folder, n, more):
    """for one command: its reports, the engine that "measure" picks and what "tune" writes stay in runs/cardtest; nothing is fetched"""
    for sub in ("strata-tune", "tune"):
        os.makedirs("%s/%s" % (OUT, sub), exist_ok=True)
    return dict(os.environ, MEASURE_DIR="%s/%d" % (folder, n), UNLOCK_DIR=OUT + "/unlock", BUN_ENGINE_ENGINES=OUT + "/engines.json", STRATA_TUNE_DIR=OUT + "/strata-tune", TUNE_DIR=OUT + "/tune",
                BUN_ENGINE_JOB="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1", **{MARK: str(os.getpid())}, **more)


def end(p, seconds=10):
    """ends one command of ours, by its group: first as Ctrl-C, so that it stops its engine itself"""
    for sig in (signal.SIGINT, signal.SIGKILL):
        if p.poll() is not None:
            return
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            pass
        try:
            p.wait(seconds)
        except subprocess.TimeoutExpired:
            pass


def start(words, env, log):
    script = words[0].endswith(".py")  # of benchmarks/, and no command of the tool
    with open(log, "a") as f:
        f.write("$ %s %s\n" % ("python3" if script else "bin/bun-engine", shlex.join((["benchmarks/" + words[0]] + words[1:]) if script else words)))
        f.flush()
        return subprocess.Popen([sys.executable, HERE + "/" + words[0]] + words[1:] if script else TOOL + words, stdin=subprocess.DEVNULL, stdout=f, stderr=f, env=env, start_new_session=True)


def outcome(p, log, deadline, began_at):
    """[exit code, what was lacking or "", last line] of a command that was started when the log had began_at bytes"""
    try:
        code = p.wait(max(deadline - time.monotonic(), 0.1))
        late = False
    except subprocess.TimeoutExpired:
        end(p)
        code, late = -1, True
    with open(log, errors="replace") as f:
        f.seek(began_at)
        lines = [x for x in f.read().splitlines() if x.strip()]
    lack = next((x.strip() for x in lines if LACKS.search(x)), "") if code else ""
    return [code, lack[:200], "over its time limit" if late else (lines[-1][:200] if lines else "")]


def figures(folder):
    out = []
    for file in sorted(glob.glob(glob.escape(folder) + "/*/*.json")):
        got = read(file) or {}
        if got.get("results"):
            out.append(fieldtest.figures({"figures": got["results"], "output": [], "state": "done"}))
        if got.get("switch"):  # switch_bench.py: one switch without and with
            out.append("%s: %s" % (got["switch"], got.get("verdict")))
    try:
        with open(folder + "/log.txt", errors="replace") as f:  # "embeddings bench" says its figures only there: a line for each model
            out += [" ".join(x.split()) for x in f if "right text first" in x]
    except OSError:
        pass
    return " / ".join(x for x in out if x)


def verdict(test, done, folder):
    """(result, reason) out of the outcomes of all commands"""
    failed = [x for x in done if x[0] and not x[1]]
    lacked = [x[1] for x in done if x[1]]
    if failed:
        return "failed", "exit %d: %s" % (failed[0][0], failed[0][2])
    if len(lacked) == len(done):
        return "skipped", lacked[0]
    part = "; %d of %d commands skipped: %s" % (len(lacked), len(done), lacked[0]) if lacked else ""
    return "passed" if test["check"] else "measured", (figures(folder) + part).lstrip("; ")


def holds_card():
    busy = fieldtest.running()
    if busy:
        print("cardtest: stopped: %s runs and holds the card. The same command goes on" % " and ".join(busy), flush=True)
        raise KeyboardInterrupt


def attempt(test, entry, values, save):
    """runs a test's commands, from the first one that has no outcome yet; entry gets the result. Ctrl-C keeps what is done"""
    folder, began = OUT + "/" + test["id"], time.monotonic()
    os.makedirs(folder, exist_ok=True)
    log, deadline = folder + "/log.txt", began + test["minutes"] * MINUTE
    serves = any(c.startswith("start ") for c in test["commands"])  # a server does not outlive a stop: from the first command then
    done = [] if serves else entry.get("done", [])
    values = dict(values, port=str(free_port()))
    values["url"] = "http://127.0.0.1:" + values["port"]
    server, beside, p = None, None, None
    try:
        for n, command in enumerate(test["commands"]):
            if n < len(done):
                continue
            if not server:
                holds_card()
            env, words, aside = expand(command, values)
            at = os.path.getsize(log) if os.path.exists(log) else 0
            p = start(words, environment(folder, n, env), log)
            if aside:
                beside = (p, at)
                continue
            got = outcome(p, log, deadline, at)
            if words[0] == "start":
                server = None if got[0] else words[1]
            if words[0] == "stop":
                server = None
            done.append(got)
            if beside:
                done.append(outcome(beside[0], log, deadline, beside[1]))
                beside = None
            entry["done"] = done
            save()
            if got[0] and (words[0] == "start" or got[2] == "over its time limit"):
                break
        if server:
            stop_server(server, folder, log)
    except KeyboardInterrupt:
        for x in (p, beside and beside[0]):
            if x:
                end(x, 8)
        night_guard.sweep("%s=%d" % (MARK, os.getpid()), 3)
        raise
    night_guard.sweep("%s=%d" % (MARK, os.getpid()), 5)
    entry["result"], entry["reason"] = verdict(test, done, folder)
    entry["minutes"] = round((time.monotonic() - began) / MINUTE, 1)


def stop_server(server, folder, log):
    """stops the test's own server; what does not end in two minutes is swept afterwards"""
    p = start(["stop", server], environment(folder, 0, {}), log)
    try:
        p.wait(120)
    except subprocess.TimeoutExpired:
        end(p)


def report(state, found):
    """REPORT.md: a table of all tests, then the end of each log that has a result"""
    done = state["tests"]
    cases = [t for t in CASES if wanted(t) or t["id"] in done]
    count = {r: sum(x.get("result") == r for x in done.values()) for r in ("passed", "failed", "measured", "skipped")}
    row = lambda text: " ".join(str(text).split()).replace("|", "\\|")
    lines = ["# Tests that need a graphics card", "", "Commit `%s`, %s, card: %s, options `%s`." % (
        state["commit"], time.strftime("%Y-%m-%d %H:%M"), ", ".join("%s (%d MiB)" % x for x in found) or "none", " ".join(state["options"]) or "none"), "",
        ", ".join("%d %s" % (n, r) for r, n in count.items()) + ", %d open." % (len(cases) - sum(count.values())), "",
        "| Test | Question | Result | Minutes | Reason or figures | Points |", "|---|---|---|---:|---|---|"]
    for t in cases:
        got = done.get(t["id"], {})
        lines.append("| %s | %s | %s | %s | %s | %s |" % (t["id"], row(t["what"]), got.get("result", "open"), got.get("minutes", ""), row(got.get("reason", "")),
                                                     " ".join(t["points"])))
    for t in cases:
        log = "%s/%s/log.txt" % (OUT, t["id"])
        if done.get(t["id"], {}).get("result") in ("failed", "measured", "passed") and os.path.isfile(log):
            with open(log, errors="replace") as f:
                text = "\n".join(f.read().splitlines()[-25:])
            lines += ["", "## %s" % t["id"], "", "~~~~text", text, "~~~~"]
    with open(OUT + "/REPORT.md.new", "w") as f:
        f.write(fieldtest.mask("\n".join(lines) + "\n"))
    os.replace(OUT + "/REPORT.md.new", OUT + "/REPORT.md")


def arguments(argv):
    extra = []
    if "--" in argv:
        argv, extra = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    ap = argparse.ArgumentParser(prog="bun-engine cardtest", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--only", type=lambda x: x.split(","), default=[])
    ap.add_argument("--pc")
    ap.add_argument("--switches", choices=("on", "off"))
    ap.add_argument("--cluster", action="store_true")
    ap.add_argument("--new-minutes", type=int, metavar="N")
    a = ap.parse_args(argv)
    unknown = set(a.only) - {c["id"] for c in CASES}
    if unknown:
        ap.error("no test %s; --list names them" % ", ".join(sorted(unknown)))
    if a.pc and a.pc.startswith("-"):
        ap.error("--pc is [USER@]PC")
    return a, extra


def over_pcs(test):
    """a test over several PCs that needs no model on this one: what "--cluster" runs"""
    needs = test["needs"]
    return "model" not in needs and any(n == "pc" or n.startswith("pcs:") for n in needs)


def load(a, extra):
    now = fieldtest.commit()
    old = None if a.fresh else read(OUT + "/state.json")
    if old and old.get("commit") == now and old.get("options") == extra:
        return old
    return {"commit": now, "options": extra, "tests": {}}


def one(test, state, found, a, save):
    """the result of one test: taken over, skipped or run"""
    entry = state["tests"].setdefault(test["id"], {})
    if entry.get("result") == "skipped" or a.only:
        entry.clear()
    got = None if a.only else adopted(test, state["commit"], state["options"])
    why = None if got else missing(test, found, a.pc) or (not test["commands"] and "the night shift has not run this step (bin/bun-engine night --tests)")
    if got or why:
        entry.update(zip(("result", "reason"), got or ("skipped", why)), minutes=0)
    else:
        cut = state["options"].index("--") if "--" in state["options"] else len(state["options"])
        pc = second_pc(a.pc)[0] if "pc" in test["needs"] else a.pc
        values = {"run": state["options"][:cut], "engine": state["options"][cut + 1:], "pc": pc}
        if (test["adopt"] or ("",))[0] != "switch" or a.only:
            attempt(test, entry, values, save)
        elif not in_budget(test, entry, values, save):
            del state["tests"][test["id"]]
            print("%-13s open     not in this night: %d minutes for the tests NEW-... (cardtest --new-minutes)" % (test["id"], new_minutes()), flush=True)
            return
    print("%-13s %-8s %s" % (test["id"], entry["result"], entry["reason"][:150]), flush=True)


def in_budget(test, entry, values, save):
    """runs a test NEW-... if the night's minutes allow it; False: it stays open. The first one of a night always runs, as long as its own limit says:
    one that is longer than all the minutes would else never run. A later one is ended when they are used up"""
    most, b = new_minutes(), budget()
    first, left = b["spent"] < 1, most - b["spent"]
    if most <= 0 or not first and b["took"].get(test["id"], GUESSED[any(n.startswith("pcs:") for n in test["needs"])]) > left:
        keep_budget(dict(b, open=most > 0))
        return False
    cut = not first and left < test["minutes"]
    began = time.monotonic()
    try:
        attempt(dict(test, minutes=left) if cut else test, entry, values, save)
    finally:  # also what a request stopped has used the card
        took = (time.monotonic() - began) / MINUTE
        keep_budget(dict(b, spent=round(b["spent"] + took, 2)))
    b = budget()
    if cut and entry["result"] == "failed" and "over its time limit" in entry["reason"]:  # the night's end, no fault of the switch
        keep_budget(dict(b, open=True, took=dict(b["took"], **{test["id"]: test["minutes"]})))
        entry.clear()
        return False
    keep_budget(dict(b, took=dict(b["took"], **{test["id"]: round(took, 1)})))
    return True


def main(argv):
    a, extra = arguments(argv)
    if a.switches:
        return switch(a.switches)
    if a.new_minutes is not None:
        os.makedirs(OUT, exist_ok=True)
        with open(OUT + "/new-minutes.json", "w") as f:
            json.dump(max(a.new_minutes, 0), f)
        return print("cardtest: the tests NEW-... get %d minutes a night, from noon to noon%s" % (max(a.new_minutes, 0), "" if a.new_minutes > 0 else ": they are left out"))
    state, found = load(a, extra), cards()
    if a.list:
        for t in CASES:
            got = state["tests"].get(t["id"], {}).get("result")
            why = missing(dict(t, needs=[n for n in t["needs"] if n != "pc" and not n.startswith("pcs:")]), found, a.pc) or "ready"
            if not wanted(t):
                why = "off: cardtest --switches on; " + why
            print("%-13s %-8s %s%s" % (t["id"], got or "open", t["what"], "" if got else "   [%s]" % why))
        return
    os.makedirs(OUT, exist_ok=True)

    def save():
        with open(OUT + "/state.json.new", "w") as f:
            json.dump(state, f, indent=1)
        os.replace(OUT + "/state.json.new", OUT + "/state.json")

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    keep_budget(dict(budget(), open=False))
    if (a.fresh or a.only) and os.path.exists(OUT + "/base.json"):  # asked to measure again: also the side without
        os.remove(OUT + "/base.json")
    try:
        holds_card()
        for t in CASES:
            if (t["id"] in a.only) if a.only else wanted(t) and (over_pcs(t) or not a.cluster) and state["tests"].get(t["id"], {}).get("result") in (None, "skipped"):
                one(t, state, found, a, save)
                save()
                report(state, found)
    except KeyboardInterrupt:
        save()
        report(state, found)
        print("cardtest: stopped. What is done stays; the same command goes on", flush=True)
        sys.exit(130)
    report(state, found)
    print("report  : %s/REPORT.md" % os.path.relpath(OUT, ROOT))
    bad = [n for n, x in state["tests"].items() if x.get("result") == "failed"]
    if bad:
        sys.exit("cardtest: FAILED: %s" % ", ".join(bad))


if __name__ == "__main__":
    main(sys.argv[1:])
