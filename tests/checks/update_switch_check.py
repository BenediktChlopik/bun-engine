#!/usr/bin/env python3
"""Check of the moment in which "bin/bun-engine update" moves code and programs (scripts/cli/cli_update.py): a checkout that changed during the build, Ctrl-C
and errors in the switch, the FPGA plugin, and cmake switches of your own. With the small copy of update_check.py and stand-ins: nothing is compiled.
About 15 seconds."""
import os
import signal
import sys
import tempfile

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT + "/scripts", os.path.dirname(os.path.abspath(__file__))]
import script_folders  # noqa: E402,F401
import cli_build  # noqa: E402
import cli_update  # noqa: E402
import update_check  # noqa: E402
from update_check import check, write  # noqa: E402


def during_the_build(c):
    """something happens to the checkout while cargo runs"""
    cargo, hook = c.d + "/bin/cargo", c.d + "/hook"
    os.rename(cargo, cargo + ".real")
    write(cargo, '#!/bin/sh\n[ -f "%s" ] && sh "%s" && rm "%s"\nexec "%s.real" "$@"\n' % (hook, hook, hook, cargo), 0o755)
    c.tool("rusting", "build")
    c.has()
    for n, (what, command) in enumerate((("a newer commit arrived", "git -C %s merge -q --ff-only newer"), ("another branch was checked out", "git -C %s checkout -q -b other"),
                                         ("a tracked file was changed", "echo '# mine' >> %s/bin/bun-engine")), 2):
        target = c.patch("good-v%d" % n)
        if "newer" in command:
            later = c.patch("good-later")
            c.git(c.dev, "reset", "-q", "--hard", target)  # "update" is to build the older one
            c.git(c.pc, "fetch", "-q", "origin")
            c.git(c.pc, "branch", "-f", "newer", later)
            c.git(c.dev, "push", "-q", "-f", "origin", "main")
        start = c.git(c.pc, "rev-parse", "HEAD")
        write(hook, command % c.pc + "\n")
        r = c.tool("update", "rusting")
        head, program, _ = c.has()
        ok = r.returncode != 0 and program == "good-v1" and "changed while it was building" in r.stderr and head == (later if "newer" in command else start)
        check("update: %s during the build: nothing is moved" % what, ok, (head, program, r.stdout + r.stderr))
        if "newer" in command:
            c.git(c.pc, "reset", "-q", "--hard", start)
            c.git(c.dev, "reset", "-q", "--hard", later)
            c.git(c.dev, "push", "-q", "origin", "main")
        elif "checkout" in command:
            c.git(c.pc, "checkout", "-q", "main")


def signals_and_errors(d):
    got = []
    old = signal.signal(signal.SIGTERM, lambda *_: got.append("after"))
    with cli_update.uninterrupted():
        signal.raise_signal(signal.SIGTERM)
        got.append("through")
    signal.signal(signal.SIGTERM, old)
    check("switch: a signal waits until it is through", got == ["through", "after"], got)
    cli_update.git = lambda *a, **k: (0, "")
    try:
        cli_update.move([(d + "/no-such-file", d + "/dest")], ["rusting", "llama"], "x")
        said = ""
    except SystemExit as error:
        said = str(error)
    check("switch: a program that cannot be moved is said, with what to build", "rusting build" in said and "llama build" in said, said)


def plugin(d):
    cli_update.TREE, cli_update.LLAMA, cli_update.PLUGIN = d + "/tree", d + "/llama", d + "/build-bantam/plugin.so"
    stale = cli_update.TREE + "/build-bantam/libggml-bun-engine.so"

    def build(makes):
        write(stale, "stale")
        cli_update.run_build = lambda *_: makes and write(stale, "new")
        return cli_update.build_llama(["-DX=1"], "x", None)[1:]

    check("plugin: a new one is installed, also the first time", build(True) == [(stale, cli_update.PLUGIN, None)])
    check("plugin: none built: what an earlier update left is not taken", build(False) == [] and not os.path.exists(stale))
    write(cli_update.PLUGIN, "old")
    check("plugin: none built: the old one goes with the switch", build(False) == [(None, cli_update.PLUGIN, None)] and os.path.exists(cli_update.PLUGIN))
    cli_update.put(*cli_update.prepare(None, cli_update.PLUGIN, None))
    check("plugin: ... and is gone after it", not os.path.exists(cli_update.PLUGIN))


def switches(d):
    cli_build.LLAMA = d + "/own"
    write(d + "/own/ggml/CMakeLists.txt", 'option(GGML_VULKAN   "ggml: use Vulkan"   OFF)\noption(GGML_OPENMP "ggml: use OpenMP" ON)\noption(GGML_NATIVE "n" ON)\n')
    cache = "GGML_VULKAN:BOOL=OFF\nGGML_OPENMP:BOOL=ON\nGGML_CUDA:BOOL=ON\nGGML_NATIVE:BOOL=OFF\nCMAKE_BUILD_RPATH_USE_ORIGIN:UNINITIALIZED=ON\n"
    write(d + "/own/build/CMakeCache.txt", cache)
    check("cmake: what bun-engine sets itself is not yours", cli_build.own_cmake_options() == [], cli_build.own_cmake_options())
    write(d + "/own/build/CMakeCache.txt", cache.replace("VULKAN:BOOL=OFF", "VULKAN:BOOL=ON") + "MY_FLAG:UNINITIALIZED=1\n")
    got = cli_build.own_cmake_options()
    check("cmake: your own switches are found, and llama.cpp is then built in place", got == ["GGML_VULKAN", "MY_FLAG"] and not cli_update.stageable("llama"), got)


def main():
    with tempfile.TemporaryDirectory() as d:
        c = update_check.Copy(d)
        c.build()
        during_the_build(c)
        signals_and_errors(d)
        plugin(d)
        switches(d)
    print("%d failed" % update_check.bad if update_check.bad else "all checks passed")
    sys.exit(1 if update_check.bad else 0)


if __name__ == "__main__":
    main()
