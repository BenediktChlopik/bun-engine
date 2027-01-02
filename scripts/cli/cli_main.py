"""bin/bun-engine: reads the words and runs the command."""

import os
import re
import sys

# The order of these ten is the order of the help text and of the web page's buttons: each adds its commands to the table when it is read.
import cli_commands  # noqa: F401
import cli_pool_commands  # noqa: F401
import cli_agents  # noqa: F401
import cli_job_commands  # noqa: F401
import cli_sources  # noqa: F401
import cli_embeddings  # noqa: F401
import cli_freellm  # noqa: F401
import cli_checks  # noqa: F401
import cli_tunnel  # noqa: F401
import cli_stats  # noqa: F401
import cli_subagents  # noqa: F401
import cli_terminal  # noqa: F401
import cli_short  # noqa: F401
import cli_help  # noqa: F401
from cli_commands import refuse_card_job

from cli_base import die, ON_GPU, POOLS, read_json, rel, say, server_runs, STRATA
from cli_build import RUNS
from cli_engines import engine_word, ENGINE_WORDS, ENGINES, GONE
from cli_jobs import night_gives_way, note_terminal
from cli_table import cluster_alias, COMMANDS, parse, SHORTHANDS
from cli_short import NOW, six
from cli_start import note_server, terminal_server
from cli_help import help_text


def old_start_files():
    """start-tuned.sh files written while there was still a scripts/bantam.sh: what they started is this tool now"""
    for file in (STRATA + "/start-tuned.sh", RUNS + "/start-tuned.sh"):
        try:
            with open(file) as f:
                text = f.read()
            new = re.sub(r"/scripts/bantam\.sh(?=['\s])", "/bin/bun-engine", text)
            if new != text:
                with open(file, "w") as f:
                    f.write(new)
                print("note    : %s now starts through bin/bun-engine" % rel(file), file=sys.stderr)
        except OSError:
            continue


def main(argv):
    old_start_files()
    argv = list(argv) or ["status"]
    argv[0] = {"pools": "pool", "-h": "help", "--help": "help"}.get(argv[0], argv[0])
    argv = cluster_alias(argv)
    if argv[0] in ("start", "stop", "logs") and argv[1:2] == ["cluster"] and all(w in ("--llama", "--no-wait") for w in argv[2:]) and any(not m.get("external") for m in ((read_json(POOLS) or {}).get("pools") or {}).values()) and not server_runs("cluster"):
        argv = [argv[0], "pool"] + argv[2:]  # the cluster is set up: that is what these words mean
    if tuple(argv[:2]) in SHORTHANDS:
        argv[:2] = SHORTHANDS[tuple(argv[:2])]
    if argv[0] in ENGINE_WORDS and argv[1:] and engine_word(argv[1]):  # "build rusting" = "rusting build"
        argv[:2] = [engine_word(argv[1]), argv[0]]
    argv[0] = engine_word(argv[0]) or argv[0]
    if argv[0] in ENGINES:
        now = NOW.get(argv[0]) if argv[1:2] == ["run"] else None  # the other words are the only form
    else:
        now = None if argv[:2] in (["web", "install"], ["web", "uninstall"]) else NOW.get(argv[0])
    if now and not os.environ.get("BUN_ENGINE_INTERNAL") and sys.stderr.isatty():
        print("note    : the short form is now: bun-engine %s" % now, file=sys.stderr)
    typed = not os.environ.get("BUN_ENGINE_INTERNAL") and not os.environ.get("BUN_ENGINE_JOB")  # by somebody, not by this tool
    os.environ["BUN_ENGINE_INTERNAL"] = "1"  # what this tool starts itself gets no such note
    if argv[0] in ("start", "stop", "logs"):
        argv = six(argv, typed)
        if argv is None:
            return
    for n in (2, 1):
        c = next((c for c in COMMANDS if c["words"] == argv[:n]), None)
        if c:
            if typed:
                note_terminal(argv)
                if terminal_server(argv) in ON_GPU:
                    night_gives_way()  # here: note_server() holds the lock under which the night shift starts its server
                note_server(argv, refuse=refuse_card_job)
            return c["run"](*parse(c, argv[n:]))
    if argv[0] in GONE:
        die("no such command any more: %s. It is: bun-engine %s" % (argv[0], GONE[argv[0]]))
    say(help_text())
    die("no such command: %s" % argv[0])
