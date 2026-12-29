#!/usr/bin/env python3
"""How busy is this PC while Qwen4 reads and writes? Asks a server that runs already ("bin/bun-engine start qwen") and watches the PC meanwhile.

usage: bin/bun-engine rusting load [--port N] [--fill N] [--tokens N]
       --port N     the server's port (8080)
       --fill N     tokens of the prompt it reads; a new one each time, so nothing of it is in a cache (4000)
       --tokens N   tokens it writes (200)
It reads one prompt and writes one reply. If the server takes several chats ("start qwen --users 4"), as many write at once afterwards:
their speed together against one chat alone is how much of the PC a single chat uses.
What the lines mean:
  "utilization" (nvidia-smi) and "busy" (the CPU) count waiting in a loop as work. In every layer the card waits for the experts of
  the CPU and the CPU for the card, and both do it in a loop, so both show about 100 % although each works a part of the time.
  The watts of the card do not have that fault: a card that waits draws less.
  "experts on the card": how many of the experts that the tokens picked were in video memory; the CPU computed the others.
  "CPU work": what the CPU really computed, by the engine's own clock, as a share of the time the prompt or the reply took. The rest of
  its "busy" is waiting for the card. The engine tells it with our patch 41 (STRATA_CPU_STATS=1, which "rusting run" sets; first
  bin/bun-engine rusting build); without, the line is missing.
Takes a minute or two. Changes nothing. Tried with stand-in servers only (tests/bantam/load_check.py), never on a card.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_tps import ask, lines  # noqa: E402

SMI = ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total,power.draw,power.limit", "--format=csv,noheader,nounits", "-lms", "500"]
STORY = "Chat %d. Tell the story of a lighthouse keeper on island number %d, with every detail."


def number(text):
    try:
        return float(text)
    except ValueError:  # "[N/A]": some cards do not tell their watts
        return None


def proc(path, pattern):
    """{name: number} of a file of /proc; {} elsewhere"""
    try:
        with open(path) as f:
            return {k: int(v) for k, v in re.findall(pattern, f.read(), re.M)}
    except OSError:
        return {}


def cpu_times():
    """(busy, all) ticks of all threads together since the PC started"""
    try:
        with open("/proc/stat") as f:
            t = [int(x) for x in f.readline().split()[1:9]]
    except (OSError, ValueError):
        return 0, 0
    return sum(t) - t[3] - t[4], sum(t)  # without idle and waiting for the disk


class Watch:
    """what the PC does between start and stop()"""

    def __init__(self):
        self.rows, self.smi = [], None
        try:
            self.smi = subprocess.Popen(SMI, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            threading.Thread(target=self.read, daemon=True).start()
        except OSError:
            pass
        self.t, self.cpu, self.vm = time.time(), cpu_times(), proc("/proc/vmstat", r"^(pgpgin|pswpin|pswpout) (\d+)")

    def read(self):
        for line in self.smi.stdout:
            p = [x.strip() for x in line.split(",")]
            if len(p) == 6 and p[0].isdigit():
                self.rows.append((int(p[0]), [number(x) for x in p[1:]]))

    def stop(self):
        """{"cards": {number: [utilization %, MiB used, MiB, watts, watts at most]} (None: not told), "cpu": share busy, "disk": MB/s read, "swap": MB moved}"""
        dt = max(time.time() - self.t, 1e-3)
        if self.smi:
            time.sleep(0.6)  # a short phase gets one line at least
            self.smi.terminate()
            self.smi.wait()
        cards = {}
        for n in sorted({n for n, _ in self.rows}):
            mine = [v for m, v in self.rows if m == n]
            cols = [[v[i] for v in mine if v[i] is not None] for i in range(5)]
            cards[n] = [sum(c) / len(c) if c else None for c in cols]
        cpu, vm = cpu_times(), proc("/proc/vmstat", r"^(pgpgin|pswpin|pswpout) (\d+)")
        moved = lambda k: vm.get(k, 0) - self.vm.get(k, 0)
        return {"cards": cards, "cpu": (cpu[0] - self.cpu[0]) / max(cpu[1] - self.cpu[1], 1), "disk": moved("pgpgin") / 1024 / dt,
                "swap": (moved("pswpin") + moved("pswpout")) * 4 / 1024}


def stats(url):
    try:
        return json.load(urllib.request.urlopen(url + "/api/stats", timeout=10))
    except (OSError, ValueError):
        return {}


def worked(before, after, key, seconds):
    """the share of `seconds` in which the CPU computed experts, by the engine's clock (patch 41); None if the engine does not tell"""
    a, b = before.get(key), after.get(key)
    if a is None or b is None or seconds <= 0:
        return None
    return min(max(b - a, 0) / seconds, 1.0)


def pc(w):
    """the lines about the PC during one phase"""
    out = []
    for n, (util, used, total, watts, limit) in w["cards"].items():
        power = "" if watts is None else ", %.0f W" % watts + ("" if not limit else " of %.0f" % limit)
        out.append("card %d: %s%s, %.1f of %.1f GB" % (n, "" if util is None else "%.0f %% \"utilization\"" % util, power, (used or 0) / 1024, (total or 0) / 1024))
    out.append("CPU: %.0f %% \"busy\" of %d threads   SSD: %.0f MB/s read%s" % (100 * w["cpu"], os.cpu_count() or 1, w["disk"], "   swap: %.0f MB moved" % w["swap"] if w["swap"] >= 1 else ""))
    return ["          " + x for x in out]


def report(url, fill, tokens, say=print):
    """reads, writes, and with several slots lets them write at once: the lines are printed, the numbers returned"""
    first = stats(url)
    slots = int(first.get("slots") or 1)
    say("server  : %s on %s, %s" % (first.get("model") or "a model", first.get("device") or first.get("backend") or "its card", "%d chats at once" % slots if slots > 1 else "one chat at a time"))
    stamp = int(time.time() * 1000)
    per_line = ask(url, "Line count %d.\n%s" % (stamp, lines(100)), 1)["prompt_n"] / 100  # also loads what a first request loads
    before, w = stats(url), Watch()
    t = ask(url, "Report %d of this PC.\n%sSay OK." % (stamp, lines(max(int(fill / per_line), 1))), 1)
    read, got = w.stop(), {"read": t["prompt_per_second"], "read_n": t["prompt_n"]}
    say("reading : %d new tokens at %.0f tok/s" % (t["prompt_n"], t["prompt_per_second"]))
    say("\n".join(pc(read)))
    took = t["prompt_n"] / t["prompt_per_second"] if t["prompt_per_second"] else 0
    got["cpu_read"] = worked(before, stats(url), "cpu_prefill_secs", took)
    if got["cpu_read"] is not None:
        say("          CPU work: it computed experts for %.0f %% of that time%s" % (100 * got["cpu_read"], "" if got["cpu_read"] > 0 else
            ": none of the prompt's experts (--prefill-cpu is off, or all of them were on the card)"))
    before, w = stats(url), Watch()
    t = ask(url, STORY % (stamp, stamp % 97), tokens)
    wrote, after = w.stop(), stats(url)
    got.update(gen=t["predicted_per_second"], gen_n=t["predicted_n"])
    say("writing : %d tokens at %.1f tok/s" % (t["predicted_n"], t["predicted_per_second"]))
    say("\n".join(pc(wrote)))
    took = t["predicted_n"] / t["predicted_per_second"] if t["predicted_per_second"] else 0
    got["cpu_write"] = worked(before, after, "cpu_secs", took)
    if got["cpu_write"] is not None:
        say("          CPU work: it computed experts for %.0f %% of that time, %.1f of the %.1f ms of a token" % (
            100 * got["cpu_write"], 1000 * got["cpu_write"] * took / max(t["predicted_n"], 1), 1000 * took / max(t["predicted_n"], 1)))
    a, b = before.get("experts"), after.get("experts")
    if a and b and sum(b) > sum(a):
        got["hits"] = (b[0] - a[0]) / (sum(b) - sum(a))
        say("experts : %.0f %% of those that the tokens picked were on the card; the CPU computed the other %.0f %%" % (100 * got["hits"], 100 - 100 * got["hits"]))
    a, b = before.get("drafts") or (0, 0), after.get("drafts")
    if b and b[0] > a[0]:
        say("drafts  : %d of %d were right" % (b[1] - a[1], b[0] - a[0]))
    if slots > 1:
        speeds, w = {}, Watch()

        def one(i):
            try:
                speeds[i] = ask(url, STORY % (stamp + i + 1, 7 * i + 3), tokens)["predicted_per_second"]
            except (OSError, ValueError, KeyError) as e:
                speeds[i] = 0
                say("chat %d failed: %s" % (i + 1, e))

        threads = [threading.Thread(target=one, args=(i,)) for i in range(slots)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        many = w.stop()
        got["all"] = sum(speeds.values())
        say("%d chats : %.1f tok/s together" % (slots, got["all"]))
        say("\n".join(pc(many)))
    mem = proc("/proc/meminfo", r"^(MemTotal|MemAvailable|SwapTotal|SwapFree):\s+(\d+)")
    vram = after.get("vram")
    say("memory  : %sRAM %.1f of %.1f GB in use, swap %.1f GB" % ("card %.1f of %.1f GB, " % (vram[0] / 2**30, vram[1] / 2**30) if vram else "",
        (mem.get("MemTotal", 0) - mem.get("MemAvailable", 0)) / 2**20, mem.get("MemTotal", 0) / 2**20, (mem.get("SwapTotal", 0) - mem.get("SwapFree", 0)) / 2**20))
    say("mind    : \"utilization\" and \"busy\" count waiting in a loop as work. While a chat writes, card and CPU take turns in every layer\n"
        "          and wait for each other that way, so both show about 100 %%. The watts%s and the lines below say more."
        % (", \"CPU work\"" if got.get("cpu_write") is not None else ""))
    if got.get("cpu_write") is None and first.get("experts") is not None:
        say("          What the CPU really computed is told by an engine with our patch 41: bin/bun-engine rusting build")
    if "all" in got and got["gen"] > 0 and got["all"] > 0:
        share = min(got["gen"] / got["all"], 1)
        say("result  : one chat alone writes %.1f tok/s, %d at once %.1f together: a single chat uses about %.0f %% of what this PC can write%s"
            % (got["gen"], slots, got["all"], 100 * share, "" if share < 0.8 else ". More chats at once bring little here"))
    else:
        say("result  : one chat writes %.1f tok/s. A single chat cannot load the PC fully: its tokens pass the layers one after the other.\n"
            "          How much more this PC can write: bin/bun-engine stop, bin/bun-engine start qwen --users 4, then this command again" % got["gen"])
    return got


def main(argv):
    ap = argparse.ArgumentParser(prog="bin/bun-engine rusting load", allow_abbrev=False)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--fill", type=int, default=4000)
    ap.add_argument("--tokens", type=int, default=200)
    a = ap.parse_args(argv)
    url = "http://127.0.0.1:%d" % a.port
    try:
        urllib.request.urlopen(url + "/health", timeout=5).read()
    except (OSError, ValueError):
        sys.exit("no server on port %d. Start one first: bin/bun-engine start qwen   (several chats: start qwen --users 4)" % a.port)
    try:
        report(url, a.fill, a.tokens)
    except urllib.error.HTTPError as e:
        sys.exit("the server answered %s: %s" % (e.code, e.read().decode(errors="replace")[:300]))


if __name__ == "__main__":
    if sys.argv[1:2] in (["-h"], ["--help"]):
        print(__doc__.strip())
    else:
        main(sys.argv[1:])
