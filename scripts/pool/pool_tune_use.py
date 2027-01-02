"""What each PC uses while a try of "cluster tune" or "pool tune" runs: the card, the processor and its busiest core, RAM, swap, disks and network. A shell loop
on each PC prints the kernel's counters every two seconds, so the other PCs need neither this repository nor Python for it. Nothing here changes a setting.
Also: what the engine's lines "rpc-times:" (patch 71, STRATA_RPC_TIMES=1) say about the time of a written token, in one line for each PC."""
import os
import re
import signal
import subprocess
import threading
import time

import cli_times
import pool_tune_load as load

EVERY = 2  # seconds between two looks
DISK = re.compile(r"(sd[a-z]+|vd[a-z]+|xvd[a-z]+|nvme\d+n\d+|mmcblk\d+)$")  # whole disks: partitions and arrays on top would count twice
NOT_A_CABLE = ("lo", "docker", "veth", "br-", "virbr", "tailscale", "tun", "wg")  # what goes through these goes through a real one too
CARD = "power.draw,utilization.gpu,memory.used,memory.total,clocks.sm,temperature.gpu,pstate"
HEAD = re.compile(r"rpc-times: (\d+) tokens written, ([\d.]+) ms each")
MINE = re.compile(r"rpc-times:\s+this PC: ([\d.]+) ms without waiting for a worker; (.*)")
WORKER = re.compile(r"rpc-times:\s+worker (\S+): computes ([\d.]+) ms, (?:network ([\d.]+) ms|partly beside this PC \([^)]*\)), does nothing for ([\d.]+) ms; (.*)")
COUNTERS = (("CPU experts", re.compile(r"CPU experts ([\d.]+) ms")), ("drive", re.compile(r"drive: ([\d.]+) ms stalled")), ("pages swapped in", re.compile(r"(\d+) pages swapped in")))


def loop(card):
    """the shell line: ends by itself once nobody reads it any more"""
    return ("while :; do echo @@ || exit; sed 's/^/up: /' /proc/uptime; grep '^cpu' /proc/stat; grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo; "
            "sed -n 's/^ *\\([^ :]*\\): */net: \\1 /p' /proc/net/dev; sed 's/^/disk: /' /proc/diskstats; "
            "nvidia-smi -i %d --query-gpu=%s --format=csv,noheader,nounits | sed 's/^/gpu: /'; sleep %g; done" % (card, CARD, EVERY * load.PACE))


def number(text):
    try:
        return float(text)
    except ValueError:  # "[N/A]": a card that does not say
        return None


def read(lines):
    """one look: {"up", "cpu": {name: (busy, all)}, "mem": {name: KiB}, "net": (bytes in, out), "disk": (bytes read, written), "gpu": [watts, %, MiB used, MiB of the card, MHz, degrees], "pstate"}"""
    got = {"up": None, "cpu": {}, "mem": {}, "net": [0, 0], "disk": [0, 0], "gpu": []}
    for line in lines:
        words = line.split()
        if not words:
            continue
        kind, rest = words[0], words[1:]
        if kind == "up:":
            got["up"] = number(rest[0])
        elif kind.startswith("cpu"):
            ticks = [int(x) for x in rest[:8]]  # the two after that are counted in user and nice already
            got["cpu"][kind] = (sum(ticks) - sum(ticks[3:5]), sum(ticks))
        elif kind.endswith(":") and kind[:-1] in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
            got["mem"][kind[:-1]] = int(rest[0])
        elif kind == "net:" and len(rest) > 9 and not rest[0].startswith(NOT_A_CABLE):
            got["net"] = [got["net"][0] + int(rest[1]), got["net"][1] + int(rest[9])]
        elif kind == "disk:" and len(rest) > 9 and DISK.match(rest[2]):
            got["disk"] = [got["disk"][0] + 512 * int(rest[5]), got["disk"][1] + 512 * int(rest[9])]
        elif kind == "gpu:":
            said = line[5:].strip().split(", ")
            got["gpu"] = [number(x) for x in said[:6]]
            if len(said) > 6 and re.fullmatch(r"P\d+", said[6]):
                got["pstate"] = said[6]
    return got


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def told(looks):
    """what the looks of one PC say: {"watts", "card", "free", "mhz", "low", "temp", "pstate", "cpu", "core", "cpus", "ram", "of", "swap", "read", "wrote", "in", "out"},
    only what could be read"""
    out = {}
    free = [x["gpu"][3] - x["gpu"][2] for x in looks if len(x["gpu"]) > 3 and None not in x["gpu"][2:4]]
    if free:
        out["free"] = round(min(free))  # MB of the card that nothing took, at its fullest
    for i, key in ((0, "watts"), (1, "card")):
        value = mean([x["gpu"][i] for x in looks if len(x["gpu"]) > i])
        if value is not None:
            out[key] = round(value)
    out.update(clocks(looks))
    mems = [x["mem"] for x in looks if {"MemTotal", "MemAvailable"} <= set(x["mem"])]
    if mems:
        out["ram"] = round(max(m["MemTotal"] - m["MemAvailable"] for m in mems) / 2**20, 1)
        out["of"] = round(mems[0]["MemTotal"] / 2**20, 1)
        out["swap"] = round(max(m.get("SwapTotal", 0) - m.get("SwapFree", 0) for m in mems) / 2**20, 1)
    timed = [x for x in looks if x["up"] is not None]
    if len(timed) < 2 or timed[-1]["up"] <= timed[0]["up"]:
        return out
    first, last = timed[0], timed[-1]
    busy = {n: (last["cpu"][n][0] - first["cpu"][n][0]) / max(last["cpu"][n][1] - first["cpu"][n][1], 1) for n in last["cpu"] if n in first["cpu"]}
    if "cpu" in busy:
        out["cpu"] = round(100 * busy.pop("cpu"))
        out["cpus"] = len(busy)
        out["core"] = round(100 * max(busy.values(), default=0))
    for kind, names in (("disk", ("read", "wrote")), ("net", ("in", "out"))):
        for i, name in enumerate(names):
            out[name] = round((last[kind][i] - first[kind][i]) / (last["up"] - first["up"]) / 1e6)
    return out


def clocks(looks):
    """the card's clock (the mean and the lowest seen), its highest temperature and the power states it was in"""
    out = {}
    for i, key, pick in ((4, "mhz", mean), (4, "low", min), (5, "temp", max)):
        values = [x["gpu"][i] for x in looks if len(x["gpu"]) > i and x["gpu"][i] is not None]
        if values:
            out[key] = round(pick(values))
    states = sorted({x["pstate"] for x in looks if "pstate" in x}, key=lambda x: int(x[1:]))
    if states:
        out["pstate"] = "/".join(states)
    return out


def words(use):
    """one PC, for a person"""
    parts = []
    if "card" in use:
        parts.append("card %d %% busy" % use["card"] + (", %d W" % use["watts"] if "watts" in use else "") + (", %d MB of it free" % use["free"] if "free" in use else ""))
    if "mhz" in use:
        parts.append("%d MHz (lowest %d)" % (use["mhz"], use["low"]) + (", %d C" % use["temp"] if "temp" in use else "") + (", " + use["pstate"] if "pstate" in use else ""))
    if "cpu" in use:
        parts.append("CPU %d %% (busiest core %d %%)" % (use["cpu"], use["core"]))
    if "ram" in use:
        parts.append("RAM %.1f of %.1f GB" % (use["ram"], use["of"]) + (", swap %.1f GB" % use["swap"] if use["swap"] >= 0.1 else ""))
    if "read" in use:
        parts.append("disk %d MB/s read, %d written" % (use["read"], use["wrote"]))
        parts.append("network %d MB/s in, %d out" % (use["in"], use["out"]))
    return " | ".join(parts) or "nothing could be read"


def token_times(lines, names, writer):
    """the engine's "rpc-times:" lines, for a person: one line for each PC, in ms a written token. names: {address of a worker, as the engine has it: PC};
    writer: the PC whose engine says this. [] without such lines"""
    total, tokens, sums = 0.0, 0, {}
    n = 0

    def add(pc, values, rest):
        values.update({k: float(found[1]) for k, x in COUNTERS if (found := x.search(rest))})
        for key, value in values.items():
            got = sums.setdefault(pc, {}).setdefault(key, [0.0, 0])
            got[0], got[1] = got[0] + value * n, got[1] + n

    for line in lines:
        if found := HEAD.search(line):
            n = int(found[1])
            tokens, total = tokens + n, total + n * float(found[2])
        elif (found := MINE.search(line)) and n:
            add(writer, {"itself": float(found[1])}, found[2])
        elif (found := WORKER.search(line)) and n:
            values = {"computes": float(found[2]), "does nothing": float(found[4])}
            if found[3] is not None:
                values["network"] = float(found[3])
            add(names.get(found[1], found[1]), values, found[5])
    if not tokens:
        return []
    means = {pc: {k: v[0] / v[1] for k, v in values.items()} for pc, values in sums.items()}
    longest = cli_times.most([{"pc": pc, "computes": v.get("computes", v.get("itself")), "network": v.get("network"), "swapped": v.get("pages swapped in"),
                               "drive": v.get("drive")} for pc, v in means.items()], total / tokens)  # the same words as on the web page
    said = ["per token: %.1f ms over %d written tokens (ms a token; prompts are not counted)%s" % (total / tokens, tokens, "; longest: " + longest if longest else "")]
    for pc, values in means.items():
        said.append("  %-10s %s" % (pc, ", ".join("%s %.1f" % x for x in values.items())))
    return said


class Meter:
    """looks at all PCs while the load runs. pcs: {name: (SSH address or None, card number)}"""

    def __init__(self, pcs):
        self.got, self.procs, self.readers = {name: [] for name in pcs}, [], []
        for name, (to, card) in pcs.items():
            line = loop(card)
            try:
                p = subprocess.Popen(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", to, line] if to else ["sh", "-c", line], stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="replace", start_new_session=True)
            except OSError:
                continue
            self.procs.append(p)
            self.readers.append(threading.Thread(target=self.read, args=(p, name), daemon=True))
            self.readers[-1].start()

    def read(self, p, name):
        """the lines between two "@@" are one look"""
        lines = None
        for line in p.stdout:
            if line.strip() != "@@":
                if lines is not None:
                    lines.append(line)
                continue
            if lines:
                self.add(name, lines)
            lines = []

    def add(self, name, lines):
        try:
            self.got[name].append(read(lines))
        except (ValueError, IndexError):  # a line that was cut off
            pass

    def stop(self):
        """{name: what told() says} of the PCs that said anything"""
        until = time.time() + 8 * load.PACE
        while time.time() < until and not all(len(x) >= 2 for x in self.got.values()):  # a short load can end before a far PC has looked twice
            time.sleep(0.05)
        for p in self.procs:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except OSError:
                    pass
            p.wait()
        for t in self.readers:
            t.join(2)
        return {name: told(looks) for name, looks in self.got.items() if looks}
