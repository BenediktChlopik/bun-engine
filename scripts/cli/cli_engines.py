"""bin/bun-engine: the table of engines (ENGINES), what each of them can do, and the commands made from it: ENGINE build | run | tune | check."""

import os
import re
import shlex
import shutil
import subprocess
import sys
import time

import cli_update
from cli_base import binaries_module, die, POOLS, read_json, ROOT, RUSTING, say, STRATA, STRATA_OWN, TOOL
from cli_build import boards_source, build, call, cards, check_plugin, engine_built, env, executable, of_script
from cli_run import cluster, host_server


NEW_ENGINE_WAITS = 3  # the exit code of "update" that waits for --new-engine


def other_pcs():
    """[[USER@]PC:DIR] of "cluster pcs": the ones you named for one model over several PCs"""
    pcs = (read_json(POOLS) or {}).get("pcs") or {}
    return ["%s:%s" % (x, pcs.get("repo") or "bun-engine") for x in [pcs.get("files"), *pcs.get("helpers", [])] if x]


# asked of another PC before an update that nobody watches: where it is, and why not now
PROBE = ("import sys; sys.path[:0] = ['scripts']; import script_folders, cli_idle, cli_update as u; "
         "print('to=' + str(int('--to=' in open('scripts/cli/cli_engines.py').read()))); print('head=' + u.here()[0]); "
         "print('why=' + (cli_idle.busy() or u.own_changes() or ('' if u.here()[1] == 'refs/heads/main' else 'not on main')))")


def bring(b, pc, commit):
    """one other PC to COMMIT, the checked release that this PC took, only while nothing runs there: (why it is not there, try again later?)"""
    r = subprocess.run(b.ssh(pc, "rusting", "python3 -c " + shlex.quote(PROBE)), stdin=subprocess.DEVNULL, capture_output=True, text=True)
    got = dict(x.split("=", 1) for x in r.stdout.splitlines() if x.startswith(("to=", "head=", "why=")))
    if r.returncode or "why" not in got:
        return "does not answer, or its bun-engine is too old for this: bin/bun-engine update there once", True
    if got.get("head") == commit:
        return "", False
    if got.get("to") != "1":
        return "its bun-engine is too old for this: bin/bun-engine update there once", False
    if got["why"]:
        return "waits: " + got["why"], True
    code = subprocess.call(b.ssh(pc, "rusting", "bin/bun-engine update --to=" + commit), stdin=subprocess.DEVNULL)
    if code:
        return "another engine version waits there" if code == NEW_ENGINE_WAITS else "the update did not work", False
    return "", False


def update_others(pcs, new_engine, commit=None):
    """each of the other PCs runs its own "update" through SSH; then their commit is compared with this PC's. Ends with an error if one is not there.
    commit: unattended ("autoupdate"), to that commit only; ends without an error and returns whether a PC is worth another try"""
    b, mine, said, bad = binaries_module(), cli_update.here()[0], [], []
    again = False
    for pc in pcs:
        name = b.split(pc)[0]
        say("update  : on %s" % name)
        if commit:
            why, later = bring(b, pc, commit)
            again = again or later
            said.append("%s: %s" % (name, why or "the same as here, " + commit[:10]))
            continue
        code = subprocess.call(b.ssh(pc, "rusting", "bin/bun-engine update" + " --new-engine" * new_engine), stdin=subprocess.DEVNULL)
        r = subprocess.run(b.ssh(pc, "rusting", "git rev-parse HEAD"), stdin=subprocess.DEVNULL, capture_output=True, text=True)
        there = next((x for x in reversed(r.stdout.split()) if len(x) == 40), "") if r.returncode == 0 else ""
        if code == NEW_ENGINE_WAITS:
            why = "another engine version waits: bin/bun-engine update --pcs --new-engine"
        elif code:
            why = "the update did not work (does \"ssh %s true\" work without a password?)" % name
        else:
            why = "" if there == mine else "is at %s, this PC at %s" % (there[:10] or "an unknown commit", mine[:10])
        said.append("%s: %s" % (name, why or "the same as here, " + mine[:10]))
        bad += [name] if why else []
    cli_update.record(pcs="%s (%s)" % ("; ".join(said), time.strftime("%Y-%m-%d %H:%M")))
    for line in said:
        say("update  : " + line)
    if commit:
        return again
    if bad:
        die("update: not the same state everywhere: %s" % ", ".join(bad))


def update(args):
    """the newest bun-engine with its engines ("git pull": a newer engine comes with it once its pull request is merged), then built: the named engines, else
    those that are built on this PC, else the standard one. cmake options alone: llama.cpp, as before. RustingStrata and llama.cpp are built beside what
    runs and taken only when they work (cli_update.py); the others are built in place afterwards.
    --pcs: then the other PCs of "cluster pcs" too. Servers that run, here or there, keep their old state until they are started again.
    It asks nothing. Ends with 0 when done, with NEW_ENGINE_WAITS when another engine version would come and --new-engine is not given (then nothing
    is changed), else with another number"""
    names = [engine_word(a) for a in args if not a.startswith("-")]
    options = [a for a in args if a.startswith("-") and a not in ("--new-engine", "--pcs") and not a.startswith("--to=")]
    to = next((a[5:] for a in args if a.startswith("--to=")), "")
    if None in names or names and options:
        die("update [ENGINE...]: %s" % ", ".join(ENGINES))
    pcs = other_pcs() if "--pcs" in args else []
    if "--pcs" in args and not pcs:
        die("update --pcs: no other PCs are set up (bin/bun-engine cluster pcs)")
    if not names:
        names = ["llama"] if options else [n for n, e in ENGINES.items() if e["built"]()] or ["rusting"]
    call(["git", "-C", ROOT, "fetch", "-q"])
    coming = cli_update.coming()
    if to:  # another PC's "autoupdate": that commit, if it is one of the upstream branch, and never a newer one
        if not re.fullmatch("[0-9a-f]{40}", to) or cli_update.git("merge-base", "--is-ancestor", to, coming or "HEAD")[0]:
            die("update --to: not a commit of the upstream branch")
        coming = to
    others = cli_update.other_engines(coming)
    if others and "--new-engine" not in args:
        say("update  : nothing changed: this brings another version of %s. If you want it: bin/bun-engine update --new-engine" % ", ".join(others))
        sys.exit(NEW_ENGINE_WAITS)
    try:
        take(names, options, coming)
    except (SystemExit, OSError, subprocess.SubprocessError) as error:
        cli_update.record(error="%s (%s)" % (str(error)[:300], time.strftime("%Y-%m-%d %H:%M")))
        raise
    cli_update.record(last=cli_update.reached(cli_update.here()[0]), error=None)
    if pcs:
        update_others(pcs, "--new-engine" in args)


def take(names, options, coming):
    """the code to COMING (cli_update.coming) and NAMES built"""
    own = "llama" in names and cli_update.own_cmake_options()
    if own:
        say("update  : llama.cpp has cmake switches of your own (%s), so it is built in place, which keeps them" % ", ".join(own))
    target, why = cli_update.possible(names, coming)
    if why:
        say("update  : %s, so it is built in place: a build that fails leaves the new code with the old program" % why)
    if target:
        cli_update.beside([n for n in names if cli_update.stageable(n)], options, target)
        names = [n for n in names if not cli_update.stageable(n)]
    else:  # to the commit that was looked at above, not to one that came meanwhile
        call(["git", "-C", ROOT, "merge", "--ff-only", coming] if coming else ["git", "-C", ROOT, "pull", "--ff-only"])
    call(["git", "-C", ROOT, "submodule", "update", "--init", "third_party/bantam"])
    failed = []
    for name in names:
        say("update  : %s" % name)
        if subprocess.run([sys.executable, TOOL, name, "build"] + options).returncode:
            failed.append(name)
    if failed:
        die("not built (message above): %s. On NixOS each engine has its own shell; then: %s" % (
            ", ".join(failed), "; ".join("bun-engine %s build" % n for n in failed)))


def build_engine(args):
    """bun-engine's own engine (third_party/tritfabric with patches/tritfabric), into build-linux/; further words are cmake options"""
    for tool in ("clang++", "cmake", "ninja"):
        shutil.which(tool) or die("no %s: on NixOS run this inside nix-shell, elsewhere install clang, cmake and ninja-build" % tool)
    args = [x for x in args if x != "--again"]  # it is never taken from another PC, so always compiled
    call(["cmake", "-S", boards_source(ROOT + "/build-linux"), "-B", ROOT + "/build-linux", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
          "-DCMAKE_CXX_COMPILER=clang++", *args])
    call(["ninja", "-C", ROOT + "/build-linux"])
    say("built   : build-linux/bun-engine-server\nnow     : bin/bun-engine fpga check, then bin/bun-engine start fpga")


def check_engine(args):
    """the tests of our own engine that need no model and no board"""
    if args:
        die("fpga check takes no options")
    if not executable(ROOT + "/build-linux/bun-engine-server"):
        die("not built (bun-engine fpga build)")
    call(["ctest", "--test-dir", ROOT + "/build-linux", "-R", "^(%s)$" % "|".join(ENGINE_TESTS), "--output-on-failure", "--no-tests=error"])
    say("result  : our own engine works without a model and a board; these tests do not run the model")


ENGINE_TESTS = ("toolchain_smoke", "qsa_kernels", "balance", "board_guard", "multicard", "tq1_repack", "dense_ffn", "server_access")


def of_engine(name):
    """"bun-engine ENGINE WORD ..." for the engines that have no launcher script with these words of its own"""
    def run(args):
        does = ENGINES[name]["does"]
        if name == "fpga" and args and args[0].startswith("-") and args[0] not in ("-h", "--help"):  # as before it had words
            args = ["run"] + args
        if not args or args[0] not in does:
            say(engine_usage(name))
            sys.exit(0 if args[:1] in (["-h"], ["--help"]) else "bun-engine: %s %s" % (name, "wants one of these words" if not args else "does not know \"%s\"" % args[0]))
        does[args[0]][1](args[1:])
    return run


def engine_usage(name):
    e = ENGINES[name]
    wide = max(map(len, e["does"]))
    return "\n".join(["%s: %s" % (name, e["what"])] + ["  bun-engine %s %-*s  %s" % (name, wide, word, text) for word, (text, _) in e["does"].items()])


def engine_word(word):
    """the engine that is meant; None: none is"""
    word = {"llama.cpp": "llama", "rustingstrata": "rusting", "tritfabric": "fpga"}.get(word, word)
    return word if word in ENGINES else None


def check_only(args):
    cards()
    sys.exit(0 if check_plugin() else 1)


# The engines. All have the words build and run, and tune and check where there is something to try or to compare. "does": {word: (text, what it calls)}; None: the engine's
# script takes the word itself. "built": is it compiled here? "ready": or there without compiling? Also read by "help", "status" and "update"
ENGINES = {
    "rusting": {"what": "RustingStrata, the standard for Qwen4 and Muse", "built": lambda: bool(env("RUSTING_BIN")) or os.path.isfile(RUSTING + "/target/release/rustingstrata"),
                "does": {"build": ("compile it, or take it from another PC of yours (--again: compile all the same)", None), "run": ("the server in this terminal", None),
                         "tune": ("find the fastest settings for this card", None), "check": ("are the answers still the same with them?", None),
                         "load": ("how busy card and CPU are while it works", None), "calibrate": ("the engine's own search", None)}},
    "llama": {"what": "llama.cpp, for Qwen4, Muse and any GGUF file", "built": lambda: engine_built(),
              "does": {"build": ("compile it with the boards' plugin, or take it from another PC of yours (--again; --rtx20: tensor cores of an RTX 20, untested; --arch72: sm_72 code for a GTX 16, unmeasured, an update builds without it); further words are cmake options", build),
                       "run": ("Qwen4 on one or several cards, in this terminal: the options of \"cluster\"", cluster),
                       "tune": ("find the fastest settings for \"llama run\"", of_script("tune.py")),
                       "check": ("the devices it sees, and does it accept the boards' plugin?", check_only)}},
    "strata": {"what": "Strata, for Qwen4 and Muse", "built": lambda: executable(STRATA_OWN), "ready": lambda: os.path.isdir(STRATA + "/data"),
               "does": {"setup": ("the ready-made engine and its files, nothing to compile", None), "build": ("compile it with our patches (then: run --own)", None),
                        "run": ("the server in this terminal", None), "tune": ("find the fastest settings for these cards", None),
                        "check": ("are the answers still the same with them?", None), "lookup": ("drafts from the text of your own project", None)}},
    "fpga": {"what": "our own engine in C++, for the ternary AitherZeal on FPGA boards or the CPU", "built": lambda: executable(ROOT + "/build-linux/bun-engine-server"),
             "does": {"build": ("compile it (clang, cmake, ninja); further words are cmake options", build_engine),
                      "run": ("the server in this terminal: --port N, --dry-run, options of bun-engine-server", host_server),
                      "tune": ("measure the real board and keep the fastest shares", of_script("board.py", "tune", with_cards=True)),
                      "check": ("its tests that need no model and no board", check_engine),
                      "plan": ("the shares of board and CPU for this PC", of_script("board.py", "plan", with_cards=True)),
                      "rank": ("which experts do your texts use? Before pack", of_script("board.py", "rank", with_cards=True)),
                      "pack": ("the images for the boards", of_script("board.py", "pack", with_cards=True)),
                      "table": ("estimates for other CPUs and more boards", of_script("board.py", "table", with_cards=True))}},
    "glimmer15": {"what": "the Muse engine of a Strata fork, for RTX 30 cards and CUDA 13", "built": lambda: executable(ROOT + "/runs/glimmer15/build/glimmer_runner"),
                  "does": {"build": ("compile it (nix-shell shell-glimmer.nix)", of_script("glimmer15.py", "build")),
                           "run": ("Muse in this terminal, as \"muse --glimmer15\"", of_script("glimmer15.py", "run"))}},
}
ENGINE_WORDS = ("build", "run", "tune", "check")  # "build ENGINE" is the same as "ENGINE build"
# words that went on 29 December 2026. They are no commands any more; whoever types one is told what it is now
GONE = {"build": "llama build", "build-fast": "llama build", "build-glimmer15": "glimmer15 build", "build-host": "fpga build", "tune": "llama tune", "check": "llama check",
        "board": "fpga plan | rank | pack | tune | table", "host": "fpga run   (in the background: start fpga)", "model": "cluster add | load | unload | use | switch | swap | remove",
        "models": "cluster"}


def words_of(name):
    return "%s: %s" % (ENGINES[name]["what"], " | ".join(ENGINES[name]["does"]))
