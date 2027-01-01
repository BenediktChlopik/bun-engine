"""bin/bun-engine: "claude-remote": the official Remote Control of Claude Code ("claude remote-control", code.claude.com/docs/en/remote-control), so that
the owner reaches a Claude Code session on this PC from claude.ai/code or the Claude app. No tunnel and no port of ours: the CLI only makes outgoing
HTTPS connections. Off unless started by hand, never at boot (it is not among SERVERS), and no permission check is switched off.

One process of ours stands beside the CLI and reads what it prints: the link goes into runs/judge/remote.json (0600) for the web page's page "Claude",
never into a log. The questions the CLI asks the first time (trust this folder, enable Remote Control) are for the owner: they are not answered here."""

import json
import os
import re
import signal
import subprocess
import sys
import time

import pools_judge as judge
import pools_judge_call as ask
from cli_base import boot, die, ROOT, say, stat, TOOL

LINK = re.compile(r"https://claude\.ai/code[^\s\"'<>\x1b\x07]*")
URL = re.compile(r"https?://[^\s\"'<>\x1b\x07]+")
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b.")
MAY = ("Whoever is signed in to your claude.ai account can, from such a device, have Claude read and change files and run commands on this PC, with your rights "
       "and in your network. Claude asks before it acts (permission mode \"default\"; your own allow rules in Claude Code still apply), and the connected device "
       "answers. Consider \"Require trusted devices\" in your claude.ai settings.")
COUNTS = "Remote Control sessions use your subscription's limit as any Claude Code session does. That is not part of the 1 % of the checks."
FIRST = "Once, in a terminal on this PC: cd %s && claude remote-control (answer its questions yourself: trust the folder, enable Remote Control), then stop it with Ctrl-C."


def file():
    return judge.home() + "/remote.json"


def running(got):
    """is the process that stands beside the CLI still the one that wrote this down?"""
    try:
        return bool(got.get("pid")) and got.get("boot") == boot() and stat(got["pid"])[2] == got.get("start") and stat(got["pid"])[0] != "Z"
    except (OSError, TypeError, IndexError, ValueError):
        return False


def info():
    got = judge.read(file(), {}) or {}
    on = running(got)
    directory = got.get("directory") or ROOT
    return {"on": on, "directory": directory, "since": got.get("since") if on else None, "url": got.get("url") if on else None,
            "said": got.get("said", []), "claude": bool(ask.claude_program()), "may": MAY, "counts": COUNTS, "first": FIRST % directory}


def status(as_json=False):
    got = info()
    if as_json:
        return say(json.dumps(got))
    say("Remote Control: %s" % ("on since %s, folder %s" % (time.strftime("%Y-%m-%d %H:%M", time.localtime(got["since"])), got["directory"]) if got["on"] else "off"))
    if got["on"]:
        say("link    : %s" % ("on the web page, under \"Claude\"; also in the session list at claude.ai/code" if got["url"] else "none was printed; look at the session list at claude.ai/code"))
    else:
        for line in got["said"]:
            say("          %s" % line)
    say("%s\n%s" % (MAY, COUNTS))


def keep(**changes):
    judge.folder()
    judge.write(file(), dict(judge.read(file(), {}) or {}, **changes))


def supervise(directory):
    """the process beside the CLI: starts it, keeps the link and the last lines (links taken out), ends it when it is told to"""
    environment = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}  # Remote Control takes the claude.ai login only
    keep(directory=directory, pid=os.getpid(), start=stat(os.getpid())[2], boot=boot(), since=time.time(), url=None, said=[])
    child = subprocess.Popen([ask.claude_program(), "remote-control", "--permission-mode", "default", "--spawn", "same-dir"], cwd=directory,
                             env=environment, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def end(*_):
        child.send_signal(signal.SIGINT)
        try:
            child.wait(10)
        except subprocess.TimeoutExpired:
            child.kill()

    signal.signal(signal.SIGTERM, end)
    said, rest, url = [], "", None
    while chunk := os.read(child.stdout.fileno(), 4096):
        *lines, rest = re.split(r"[\r\n]+", rest + chunk.decode(errors="replace"))
        for line in lines:
            line = ANSI.sub("", line).strip()
            if found := LINK.search(line):
                url = found[0].rstrip(".,)")
            if line:
                said = (said + [URL.sub("(link)", line)[:200]])[-8:]
        keep(url=url, said=said)
    if rest.strip():
        said = (said + [URL.sub("(link)", ANSI.sub("", rest).strip())[:200]])[-8:]
    keep(url=None, pid=0, said=said + ["ended with exit code %d" % child.wait()])


def start(directory):
    if running(judge.read(file(), {}) or {}):
        die("Remote Control is on already. Stop it first: bun-engine claude-remote off")
    directory = os.path.realpath(os.path.expanduser(directory or ROOT))
    if not os.path.isdir(directory) or directory == "/":
        die("not a folder that Remote Control is started in: %s" % directory)
    if not ask.claude_program():
        die("the program claude is not installed")
    judge.folder()
    p = subprocess.Popen([sys.executable, TOOL, "claude-remote", "run", directory], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
    end = time.time() + 15
    while p.poll() is None and time.time() < end:
        got = judge.read(file(), {}) or {}
        if got.get("pid") == p.pid and got.get("url"):
            break
        time.sleep(0.1)
    if p.poll() is not None:
        said = "\n".join((judge.read(file(), {}) or {}).get("said", []))
        die("Remote Control did not start. %s\nIt said:\n%s" % (FIRST % directory, said))
    say("on      : Remote Control in %s. %s\n%s" % (directory, MAY, COUNTS))


def stop():
    got = judge.read(file(), {}) or {}
    if not running(got):
        return say("Remote Control is off")
    for sign, seconds in ((signal.SIGTERM, 15), (signal.SIGKILL, 5)):
        try:
            os.killpg(got["pid"], sign)
        except ProcessLookupError:
            break
        end = time.time() + seconds
        while running(got) and time.time() < end:
            time.sleep(0.1)
        if not running(got):
            break
    keep(url=None, pid=0)
    say("off     : Remote Control is stopped")
