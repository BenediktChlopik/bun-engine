"""What of this PC is in use: one line of JSON every few seconds, until the time is up or nobody listens. For "idletest" (benchmarks/idletest.py), which sends this very file to the other PCs of a pool through SSH: so it uses only Python's own library and nothing of the
repository, and it only reads. usage: python3 sampler.py SECONDS_BETWEEN SECONDS_IN_ALL
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time

CARD = ("index", "utilization.gpu", "utilization.memory", "memory.used", "memory.total", "power.draw", "power.limit")
DISKS = re.compile(r"(sd[a-z]+|vd[a-z]+|nvme\d+n\d+|mmcblk\d+)$")  # whole disks, not their parts


def read(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return ""


def output(cmd):
    try:
        return subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def number(text):
    try:
        return float(text)
    except ValueError:  # "[N/A]" or "-": the card does not tell it
        return None


def computing():
    """{card: {program: % of the card's cores}} of the programs that compute on a card now, as far as nvidia-smi says it"""
    out, head = {}, None
    for line in output(["nvidia-smi", "pmon", "-c", "1", "-s", "u"]).splitlines():
        p = line.lstrip("# ").split()
        if line.startswith("#"):
            head = head or (p if "pid" in p and "sm" in p else None)  # the columns differ between drivers
        elif head and len(p) >= len(head) and number(p[head.index("sm")]):
            name = os.path.basename(p[len(head) - 1])
            here = out.setdefault(p[0], {})
            here[name] = here.get(name, 0) + number(p[head.index("sm")])
    return out


def cards():
    """{number: what nvidia-smi says now}; PCIe: MB a second in both directions together; "computing": computing(), only for a card that does something"""
    out = {}
    for line in output(["nvidia-smi", "--query-gpu=" + ",".join(CARD), "--format=csv,noheader,nounits"]).splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == len(CARD) and p[0].isdigit():
            out[p[0]] = dict(zip(("util", "bus", "vram", "vram_total", "watts", "watts_max"), map(number, p[1:])))
    if out:
        for line in output(["nvidia-smi", "dmon", "-s", "t", "-c", "1"]).splitlines():
            p = line.split()
            if len(p) >= 3 and p[0] in out:
                moved = [number(x) for x in p[1:3]]
                out[p[0]]["pcie"] = None if None in moved else sum(moved)
    busy = [n for n, c in out.items() if (c["util"] or 0) > 0]
    if busy:
        by = computing()
        for n in busy:
            if n in by:
                out[n]["computing"] = by[n]
    return out


def programs():
    """what is on the cards beside the numbers, looked at once: [line], per card its link and heat, then the programs that hold memory on it"""
    out = []
    for line in output(["nvidia-smi", "--query-gpu=index,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,temperature.gpu", "--format=csv,noheader,nounits"]).splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 5 and p[0].isdigit():
            out.append("Card %s: PCIe gen %s of %s, x%s, %s °C." % tuple(p))
    got = {}
    for line in output(["nvidia-smi", "-q", "-d", "PIDS"]).splitlines():
        key, _, value = (x.strip() for x in line.partition(":"))
        if line.startswith("GPU "):
            card = line.split()[1]
        elif key in ("Process ID", "Type", "Name", "Used GPU Memory"):
            got[key] = value
            if key == "Used GPU Memory":
                out.append("On card %s: %s (%s, %s)." % (card if "card" in locals() else "?", os.path.basename(got.get("Name", "?").split(" ")[0]), got.get("Type", "?"), value))
                got = {}
    return out


def interfaces():
    """the network cards: what is real hardware, not the bridges of containers"""
    try:
        return [i for i in os.listdir("/sys/class/net") if os.path.exists("/sys/class/net/%s/device" % i)]
    except OSError:
        return []


def link():
    """MB a second that the network cards could move, None if none says (Wi-Fi does not)"""
    speeds = [number(read("/sys/class/net/%s/speed" % i).strip() or "-") for i in interfaces()]
    return sum(s for s in speeds if s and s > 0) / 8 or None


def counters():
    """what only counts up: CPU ticks, per disk (sectors read, written, ms busy), network bytes, pages swapped"""
    ticks = [int(x) for x in read("/proc/stat").split("\n")[0].split()[1:9]] or [0] * 8
    disks = {}
    for line in read("/proc/diskstats").splitlines():
        p = line.split()
        if len(p) > 12 and DISKS.match(p[2]):
            disks[p[2]] = (int(p[5]), int(p[9]), int(p[12]))
    real, net = set(interfaces()), 0
    for line in read("/proc/net/dev").splitlines():
        name, _, rest = line.partition(":")
        if name.strip() in real:
            p = rest.split()
            net += int(p[0]) + int(p[8])
    swapped = sum(int(n) for n in re.findall(r"^pswp(?:in|out) (\d+)", read("/proc/vmstat"), re.M))
    return {"cpu": (sum(ticks) - ticks[3] - ticks[4], sum(ticks)), "disks": disks, "net": net, "swapped": swapped, "at": time.time()}


def sample(a, b):
    """what happened between two counters(), and what is free now"""
    dt = max(b["at"] - a["at"], 1e-3)
    mem = {k: int(v) / 2**20 for k, v in re.findall(r"^(\w+):\s+(\d+)", read("/proc/meminfo"), re.M)}  # GiB
    disks = [(n, a["disks"].get(n, v), v) for n, v in b["disks"].items()]
    try:
        space = shutil.disk_usage(os.path.expanduser("~")).free / 2**30
    except OSError:
        space = None
    return {"cpu": (b["cpu"][0] - a["cpu"][0]) / max(b["cpu"][1] - a["cpu"][1], 1), "threads": os.cpu_count() or 1,
            "ram": mem.get("MemTotal", 0), "ram_free": mem.get("MemAvailable", 0),
            "swap_used": mem.get("SwapTotal", 0) - mem.get("SwapFree", 0), "swap_moved": (b["swapped"] - a["swapped"]) * 4 / 1024 / dt,
            "disk_read": sum(v[0] - u[0] for _, u, v in disks) * 512 / 1e6 / dt, "disk_written": sum(v[1] - u[1] for _, u, v in disks) * 512 / 1e6 / dt,
            "disk_busy": min(max(((v[2] - u[2]) / 1000 / dt for _, u, v in disks), default=0), 1.0),  # the busiest disk
            "space_free": space, "net": (b["net"] - a["net"]) / 1e6 / dt if interfaces() else None, "net_max": link(), "cards": cards()}  # none in a container


def main(argv):
    every, seconds = float(argv[0]), float(argv[1])
    end, before, held = time.time() + seconds, counters(), programs()
    try:
        while before["at"] < end:
            time.sleep(max(before["at"] + every - time.time(), 0))
            now = counters()
            row = sample(before, now)
            if held:  # only with the first line
                row["hardware"], held = held, []
            print(json.dumps(row), flush=True)
            before = now
    except (KeyboardInterrupt, BrokenPipeError):
        os._exit(0)  # nobody listens any more


if __name__ == "__main__":
    main(sys.argv[1:])
