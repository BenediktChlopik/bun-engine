"""What the night shift (night.py) and "cardtest" look at so that a game, a start of yours or another engine goes first, and how what a run left behind is
ended: only processes that carry the run's own mark in their environment, one by one, never by a name."""
import argparse
import os
import shutil
import signal
import time

import cli_jobs  # the jobs and the commands in terminals that hold the card
import share  # how "share" notices a game, also on a card

RUN = "BUN_ENGINE_NIGHT_RUN"  # in the environment of every slice and test, and so of all engines that they start


def marked(*entries):
    """{pid} of the processes whose environment holds one of these entries; "NAME=" is any value"""
    want, found = [x.encode() for x in entries], set()
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            with open("/proc/%s/environ" % pid, "rb") as f:
                env = f.read().split(b"\0")
        except OSError:
            continue
        if any(x == w or w.endswith(b"=") and x.startswith(w) for x in env for w in want):
            found.add(int(pid))
    return found


def sweep(mark, seconds=10):
    """ends what still carries the mark "NAME=VALUE": engines that a stopped run left in sessions of their own. How many there were"""
    there = marked(mark)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        left = marked(mark)
        for pid in left:
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
        end = time.monotonic() + seconds
        while left and time.monotonic() < end:
            time.sleep(0.1)
            left = marked(mark)
    return len(there)


class Games:
    """.why() is None, or what says that somebody else needs the card: a game, "share play" or "share pause", a program that loads the card"""

    def __init__(self, *ours, every=3):
        self.ours, self.every, self.last, self.said = ours, every, -10 ** 9, None
        self.watch = None
        if shutil.which("nvidia-smi"):
            try:
                o = argparse.Namespace(gpu=share.best_card(), load=15, every=30, game=[], ignore=[])
                self.watch = share.Watch(o, lambda: marked(*self.ours))
            except SystemExit:
                pass  # no card answers: games of Steam, Lutris and umu are still seen

    def why(self):
        if time.monotonic() - self.last < self.every:
            return self.said
        self.last = time.monotonic()
        if self.watch:
            self.watch.look()
            self.said = self.watch.why
        else:
            self.said = share.holds() or share.game([])
        return self.said


def card_used():
    """a job of the web page or a command in a terminal that uses the card, in words, or None. The night shift itself is none"""
    for lane, x in cli_jobs.job_info().items():
        if x["state"] != "running" or lane == "night":
            continue
        if x.get("card") or x.get("terminal") and x["title"].split("bun-engine ", 1)[-1] in cli_jobs.CARD_TOOLS:
            if lane != "terminal-%d" % os.getpid():
                return x["title"]
    return None
