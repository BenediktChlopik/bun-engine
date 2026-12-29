"""RAM of this PC in GiB. In a container its limit counts, not what the host has: the engine would otherwise be started for RAM that it never gets"""
import os
import re


def meminfo():
    try:
        with open("/proc/meminfo") as f:
            return {k: int(v) / 2**20 for k, v in re.findall(r"^(\w+):\s+(\d+)", f.read(), re.M)}
    except OSError:
        return {}


def number(path):
    try:
        with open(path) as f:
            return int(f.read())
    except (OSError, ValueError):  # no such file, or "max"
        return None


def group(root="/sys/fs/cgroup", own="/proc/self/cgroup"):
    """(limit, in use without the file cache) in GiB of the tightest control group around this process; None without a limit"""
    try:
        with open(own) as f:
            entries = [x.split(":", 2) for x in f.read().splitlines() if x.count(":") > 1]
    except OSError:
        return None
    found = []
    for _, kinds, path in entries:
        if kinds and "memory" not in kinds.split(","):
            continue
        base, names = (root + "/memory", ("memory.limit_in_bytes", "memory.usage_in_bytes")) if kinds else (root, ("memory.max", "memory.current"))
        parts = [x for x in path.split("/") if x]
        for n in range(len(parts), -1, -1):  # its own group and those above it; in a container the own one is the root
            folder = "/".join([base] + parts[:n])
            limit = number(folder + "/" + names[0])
            if limit and limit < 2**60:  # v1 writes a huge number for "none"
                cached = 0
                try:
                    with open(folder + "/memory.stat") as f:
                        stat = dict(x.split() for x in f.read().splitlines() if x.count(" ") == 1)
                    cached = sum(int(stat.get(k, 0)) for k in ("active_file", "inactive_file"))
                except (OSError, ValueError):
                    pass
                found.append((limit / 2**30, max((number(folder + "/" + names[1]) or 0) - cached, 0) / 2**30))
    return min(found, key=lambda x: x[0] - x[1]) if found else None


def total():
    """0 if unknown"""
    all_, limit = meminfo().get("MemTotal", 0), group()
    return min(all_, limit[0]) if limit and all_ else all_


def available():
    """what a new program can get now; 0 if unknown"""
    m, limit = meminfo(), group()
    free = m.get("MemAvailable", m.get("MemTotal", 0))
    return min(free, max(limit[0] - limit[1], 0)) if limit and free else free
