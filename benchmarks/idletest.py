#!/usr/bin/env python3
"""bin/bun-engine idletest [pool]: what of the hardware nobody uses while the model runs.

It only watches and sends the model no request: use it as always meanwhile (or not at all). Every few seconds it reads on each PC the cards (power,
video memory, utilization, memory bus, PCIe), CPU, RAM, swap, SSD, free disk space and network. A moment counts as "at work" if a card does something
(without a card: the CPU), and on this PC also if the model says that it answers; else as "at rest". Ctrl-C ends early and keeps what was seen.
Writes runs/idletest/REPORT.md, or REPORT-pool.md (send this back), with the .json beside it.

usage: bin/bun-engine idletest [--minutes N] [--every S] [--url URL]                       this PC
       bin/bun-engine idletest pool [--minutes N] [--every S] [--url URL] [--not-here] [PC ...]   every PC of the running pool

--minutes N   how long it watches (10)          --every S    seconds between two looks (2)
--url URL     where the model or pool answers   --not-here   this PC serves no model: leave it out
PC            [USER@]ADDRESS of another PC of the pool; without any, those of the pool file, of "cluster" and of "pool tune". It needs SSH without a
              password, python3 and nvidia-smi, and no copy of this repository. Where the engine runs in a Docker container (Unraid):
              USER@PC=CONTAINER, python3 and nvidia-smi then run in it; "pool tune --docker" is remembered and does not have to be named again.
"""
import argparse
import bisect
import json
import os
import shlex
import subprocess
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE) + "/scripts"]
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import binaries  # noqa: E402
import live  # noqa: E402
import ports  # noqa: E402

ROOT = os.path.dirname(HERE)
SAMPLER = HERE + "/sampler.py"
OUT = os.environ.get("IDLETEST_DIR") or ROOT + "/runs/idletest"
TUNED = os.environ.get("POOL_TUNE_DIR") or ROOT + "/runs/pool-tune"  # what "pool tune" remembers of its PCs
AT_WORK_CARD, AT_WORK_CPU = 5, 0.25  # per cent of a card's utilization, share of the CPU: a desktop alone stays under these


def answer(url):
    try:
        return json.load(urllib.request.urlopen(url.rstrip("/") + "/health", timeout=10))
    except (OSError, ValueError):
        return None


def pool_port():
    try:
        with open(binaries.POOLS) as f:
            return int(json.load(f)["port"])
    except (OSError, ValueError, KeyError, TypeError):
        return ports.POOL


def find(what, url):
    """(the address that answers, what its /health said); ends here if nothing runs"""
    tried = [url] if url else ["http://127.0.0.1:%d" % p for p in ((pool_port(),) if what == "pool" else (ports.ENGINE, pool_port()))]
    for u in tried:
        said = answer(u)
        if said is not None:
            return u.rstrip("/"), said
    how = "bin/bun-engine start pool" if what == "pool" else "bin/bun-engine start qwen"
    sys.exit("idletest: it watches a running model, and nothing answers at %s. First: %s   (another address: --url)" % (" or ".join(tried), how))


def tuned(name):
    """a file of "pool tune": the PCs (pcs.json), or their containers (docker.json); {} if there is none"""
    try:
        with open(TUNED + "/" + name) as f:
            got = json.load(f)
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def other_pcs():
    """[USER@]ADDRESS of the PCs that this repository knows of, every address once, the one with a user name before the bare one of the pool file"""
    out = {}
    for pc in binaries.known() + [str(x) for x in tuned("pcs.json").values()]:
        host = binaries.split(pc)[0]
        address = host.rpartition("@")[2]
        if address not in out or "@" in host and "@" not in out[address]:
            out[address] = host
    return list(out.values())


def reach(pc):
    """[USER@]PC[:DIR][=CONTAINER[:/REPO]] -> (what SSH is given, the container there or None: the one "pool tune --docker" was told)"""
    pc, _, box = pc.partition("=")
    host = binaries.split(pc)[0]
    known = {to.rpartition("@")[2]: v[0] for to, v in tuned("docker.json").items() if isinstance(v, list) and v}
    return host, box.partition(":")[0] or known.get(host.rpartition("@")[2])


class Watched:
    """one PC: the sampler runs there, its lines are kept with the time they came"""

    def __init__(self, name, host, every, seconds, url=None, box=None):
        self.name, self.url, self.rows, self.why = name, url, [], ""
        line = [sys.executable, "-", "%g" % every, "%g" % seconds]
        if host:
            there = ("docker exec -i %s " % shlex.quote(box) if box else "") + "python3 - %g %g" % (every, seconds)
            line = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=15", host, there]
        with open(SAMPLER) as f:
            self.proc = subprocess.Popen(line, stdin=f, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        for line in self.proc.stdout:
            try:
                row = json.loads(line)
            except ValueError:
                continue  # a greeting of the shell there
            if self.url:  # this PC: what the engine says it does right now
                got = live.of(self.url)
                row["state"], row["chats"] = (got["state"], got.get("chats")) if got else (None, None)
            self.rows.append((time.time(), row))
        errors = self.proc.stderr.read().strip().splitlines()
        self.why = errors[-1][:200] if errors else "no answer"

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
        self.proc.wait()
        self.thread.join(10)


def at_work(row):
    cards = [c for c in row["cards"].values() if c.get("util") is not None]
    busy = any(c["util"] >= AT_WORK_CARD for c in cards) if cards else row["cpu"] >= AT_WORK_CPU
    return busy or row.get("state") in ("reading", "writing", "busy")


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def averages(rows):
    """the mean of each number over some samples, cards by their number; None if there is nothing"""
    if not rows:
        return None
    keys = ("cpu", "ram", "ram_free", "swap_used", "swap_moved", "disk_read", "disk_written", "disk_busy", "space_free", "net", "net_max")
    out = {k: mean(r.get(k) for r in rows) for k in keys}
    out["threads"] = rows[-1].get("threads")
    out["cards"] = {n: {k: mean(r["cards"].get(n, {}).get(k) for r in rows) for k in ("util", "bus", "vram", "vram_total", "watts", "watts_max", "pcie")}
                    for n in sorted({n for r in rows for n in r["cards"]})}
    return out


def undrawn(card):
    """share of its power limit that a card does not draw: the nearest we have to "computing power left over"; None if it does not tell"""
    if card.get("watts") is None or not card.get("watts_max"):
        return None
    return max(1 - card["watts"] / card["watts_max"], 0.0)


def cells(a):
    """[(line of the table, its text)] of one group of samples"""
    if a is None:
        return []
    out, gb = [], lambda mib: mib / 1024
    for n, c in a["cards"].items():
        card = "card %s: " % n
        if undrawn(c) is not None:
            out.append((card + "power not drawn", "%.0f of %.0f W (%.0f %%)" % (c["watts_max"] - c["watts"], c["watts_max"], 100 * undrawn(c))))
        if c["vram"] is not None and c["vram_total"] is not None:
            out.append((card + "video memory free", "%.1f of %.1f GB" % (gb(c["vram_total"] - c["vram"]), gb(c["vram_total"]))))
        for key, what in (("util", "idle by \"utilization\""), ("bus", "memory bus idle")):
            if c[key] is not None:
                out.append((card + what, "%.0f %%" % (100 - c[key])))
        if c["pcie"] is not None:
            out.append((card + "PCIe in use", "%.0f MB/s" % c["pcie"]))
    out.append(("CPU idle", "%.0f %% of %d threads" % (100 * (1 - a["cpu"]), a["threads"])))
    out.append(("RAM free", "%.1f of %.1f GB" % (a["ram_free"], a["ram"])))
    out.append(("swap in use", "%.1f GB, %.1f MB/s moved" % (a["swap_used"], a["swap_moved"])))
    out.append(("SSD idle (busiest disk)", "%.0f %%" % (100 * (1 - a["disk_busy"]))))
    out.append(("SSD read / written", "%.1f / %.1f MB/s" % (a["disk_read"], a["disk_written"])))
    if a["net"] is not None:
        out.append(("network in use", "%.1f MB/s" % a["net"] + (" of %.0f" % a["net_max"] if a["net_max"] else "")))
    if a["space_free"] is not None:
        out.append(("disk space free", "%.0f GB" % a["space_free"]))
    return out


def table(rows):
    """the markdown table of one PC: at rest, at work, all the time"""
    groups = [[r for r in rows if not at_work(r)], [r for r in rows if at_work(r)], rows]
    columns = [dict(cells(averages(g))) for g in groups]
    out = ["| left unused | at rest | at work | all the time |", "|---|---|---|---|"]
    for name, _ in cells(averages(rows)):
        out.append("| %s | %s |" % (name, " | ".join(c.get(name, "-") for c in columns)))
    return out


def together(pcs, every):
    """[share of the time with 0, 1, 2, ... PCs at work], over the time in which every PC was watched. A PC is what its latest look said"""
    start, end = max(p.rows[0][0] for p in pcs), min(p.rows[-1][0] for p in pcs)
    times = [[t for t, _ in p.rows] for p in pcs]
    count = [sum(at_work(p.rows[bisect.bisect_right(ts, start + k * every) - 1][1]) for p, ts in zip(pcs, times))
             for k in range(int((end - start) / every) + 1)] if end >= start else []
    return [count.count(n) / len(count) for n in range(len(pcs) + 1)] if count else []


def of_pc(pc, every, slots, cpu_secs):
    """the lines about one PC"""
    rows = [r for _, r in pc.rows]
    work = sum(map(at_work, rows)) / len(rows)
    out = ["## %s" % pc.name, "", "Watched %.1f min. At work %.0f %% of the time, at rest %.0f %%." % ((pc.rows[-1][0] - pc.rows[0][0] + every) / 60, 100 * work, 100 * (1 - work))]
    for n, c in averages(rows)["cards"].items():
        if undrawn(c) is not None:
            out.append("Card %s did not draw %.0f %% of its power limit, over all the time." % (n, 100 * undrawn(c)))
    chats = [r["chats"] for r in rows if r.get("state") in ("reading", "writing") and r.get("chats")]
    if slots > 1 and chats:
        out.append("While it answered, %.1f of %d chat places were taken." % (mean(chats), slots))
    if cpu_secs is not None:
        out.append("The CPU computed experts %.0f %% of the time, by the engine's own clock; the rest of its \"busy\" is waiting in a loop." % (100 * cpu_secs))
    return out + [""] + table(rows) + [""]


def report(what, pcs, gone, every, loaded, slots=1, cpu_secs=None):
    head = ["# What stays unused%s" % (" in the pool" if what == "pool" else ""), "",
            "Measured %s, a look every %g s, while the model was loaded%s. No request was sent for this: it is what normal use left over." %
            (time.strftime("%Y-%m-%d %H:%M"), every, " (%s)" % ", ".join(loaded) if loaded else ""), ""]
    shares = together(pcs, every) if len(pcs) > 1 else []
    if shares:
        head += ["PCs at work at the same time: " + ", ".join("%s %.0f %%" % (n or "none", 100 * s) for n, s in enumerate(shares)) + " of the time.",
                 "Of all the time of all %d PCs together, %.0f %% was at rest." % (len(pcs), 100 * (1 - sum(n * s for n, s in enumerate(shares)) / len(pcs))), ""]
    head += ["Left out, no answer through SSH: " + "; ".join("%s (%s)" % (p.name, p.why) for p in gone), ""] if gone else []
    for p in pcs:
        head += of_pc(p, every, slots if p.url else 1, cpu_secs if p.url else None)
    head += ["How to read it: a card that waits draws less, so \"power not drawn\" says most about computing left over; it is not exact, and a card at rest",
             "still draws a little. \"Utilization\" and a busy CPU count waiting in a loop as work. A number that a PC does not tell is left out.", ""]
    return "\n".join(head)


def options(what, argv):
    ap = argparse.ArgumentParser(prog="bun-engine idletest" + (" pool" if what == "pool" else ""), description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--every", type=float, default=2)
    ap.add_argument("--url")
    if what == "pool":
        ap.add_argument("--not-here", action="store_true")
        ap.add_argument("pcs", nargs="*", metavar="PC")
    a = ap.parse_args(argv)
    if a.minutes <= 0 or a.every < 0.2:
        ap.error("--minutes above 0, --every from 0.2 on")
    for pc in getattr(a, "pcs", []):
        if pc.startswith("-") or not pc.partition(":")[0]:
            ap.error("a PC looks like me@laptop or an address, not %s" % pc)
    return a


def computed(before, after, seconds):
    """share of the time in which the CPU computed experts (RustingStrata with patch 41), else None"""
    both = [("cpu_secs" in s, (s.get("cpu_secs") or 0) + (s.get("cpu_prefill_secs") or 0)) for s in (before, after)]
    return min(max(both[1][1] - both[0][1], 0) / seconds, 1.0) if all(x[0] for x in both) else None


def stats(url):
    try:
        said = json.load(urllib.request.urlopen(url + "/api/stats", timeout=10))
        return said if isinstance(said, dict) else {}
    except (OSError, ValueError):
        return {}


def main(argv):
    what = "pool" if argv[:1] == ["pool"] else "this"
    a = options(what, argv[1:] if what == "pool" else argv)
    url, health = find(what, a.url)
    seconds, hosts = a.minutes * 60, []
    if what == "pool":
        hosts = [reach(pc) for pc in a.pcs or other_pcs()]
    first, start = stats(url) if what == "this" else {}, time.time()
    watched = []
    if not (what == "pool" and a.not_here):
        watched.append(Watched("this PC", None, a.every, seconds, url if what == "this" else None))
    watched += [Watched(h, h, a.every, seconds, box=box) for h, box in hosts]
    if not watched:
        sys.exit("idletest pool: no PC to watch: name one (me@laptop), or leave --not-here out")
    print("watching %s for %g min, a look every %g s; use the model as always. Ctrl-C: stop and report" %
          (", ".join(p.name for p in watched), a.minutes, a.every), flush=True)
    try:
        for p in watched:
            p.thread.join()
    except KeyboardInterrupt:
        print("stopped early", flush=True)
    for p in watched:
        p.stop()
    pcs, gone = [p for p in watched if p.rows], [p for p in watched if not p.rows]
    if not pcs:
        sys.exit("idletest: nothing was seen: %s" % ("; ".join("%s: %s" % (p.name, p.why) for p in gone)))
    loaded = [n for n, on in (health.get("pools") or {}).items() if on] if isinstance(health, dict) else []
    cpu_secs = computed(first, stats(url), max(time.time() - start, 1e-3)) if what == "this" else None
    text = report(what, pcs, gone, a.every, loaded, int(first.get("slots") or 1), cpu_secs)
    if answer(url) is None:
        text += "\nThe model did not answer at the end: it may not have run all the time.\n"
    os.makedirs(OUT, exist_ok=True)
    path = OUT + ("/REPORT-pool" if what == "pool" else "/REPORT")
    with open(path + ".json", "w") as f:
        json.dump({"every": a.every, "url": url, "loaded": loaded, "pcs": {p.name: p.rows for p in pcs}, "left_out": {p.name: p.why for p in gone}}, f)
    with open(path + ".md", "w") as f:
        f.write(text)
    print(text)
    print("report: %s.md (send this back)" % os.path.relpath(path, ROOT))


if __name__ == "__main__":
    main(sys.argv[1:])
