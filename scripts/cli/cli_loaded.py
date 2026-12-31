"""bin/bun-engine, where each running model lies: the graphics cards of this PC that hold it (nvidia-smi names the process of each), and for one model
over several PCs what every PC computes of it (scripts/launchers/rusting_cluster.py writes that down as "placed.json"). Shown on the start page."""

import os
import subprocess

from cli_base import load, pool_state, read_json, ROOT, server_runs, SERVERS

PLACED = (os.environ.get("RUSTING_DIR") or ROOT + "/runs/rusting") + "/placed.json"


def smi(query):
    try:
        found = subprocess.run(["nvidia-smi", query, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [[x.strip() for x in line.split(",")] for line in found.strip().splitlines()]


def family(pid):
    """the process, everything that started it and their groups: the worker of a model over several PCs has a group of its own below the model's"""
    found, pid = set(), int(pid) if str(pid).isdigit() else 0
    while pid > 1 and pid not in found:
        try:
            with open("/proc/%d/stat" % pid) as f:
                stat = f.read().rsplit(")", 1)[1].split()  # state, parent, group
        except OSError:
            break
        found |= {pid, int(stat[2])}
        pid = int(stat[1])
    return found


def card_users():
    """[(the family of a process, card index, MiB it holds there)]"""
    index = {row[1]: row[0] for row in smi("--query-gpu=index,uuid") if len(row) == 2}
    apps = [row for row in smi("--query-compute-apps=gpu_uuid,pid,used_memory") if len(row) == 3]
    return [(family(pid), index.get(uuid), int(used) if used.isdigit() else None) for uuid, pid, used in apps]


def engines(services):
    """(name, state, process) of every model that runs or loads on this PC"""
    for name, i in services.items():
        if name not in ("web", "pool") and i["state"] in ("ready", "loading") and SERVERS[name].get("gpu"):
            yield name, i["state"], i["pid"]
    if server_runs("pool"):
        for name, m in (pool_state(load("pool")) or {"models": {}})["models"].items():
            if m["state"] != "ended":
                yield name, m["state"], m["pid"]


def parts_of(process, cards, users, placed):
    """[{"pc", "card", "mib": this engine holds there, "total", "share": percent of the layers}]; what is not known is None"""
    by_index = {c["index"]: c for c in cards}
    here = {}
    for kin, index, used in users:
        if process in kin and index in by_index:
            here[index] = here.get(index, 0) + (used or 0)
    parts = [{"pc": "this PC", "index": x, "card": by_index[x]["name"], "mib": mib or None, "total": int(by_index[x]["total"].split()[0]), "share": None}
             for x, mib in sorted(here.items())]
    if placed and process in family(placed.get("pid")):  # one model over several PCs: the layers go from PC to PC in this order
        mine, ordered = next((x for x in parts if x["pc"] == "this PC"), None), []
        for p in placed["parts"]:
            if p["pc"] == "this PC" and mine:
                mine["share"] = p["share"]
                ordered.append(mine)
            else:
                ordered.append({"pc": p["pc"], "card": p["card"], "mib": None, "total": None, "share": p["share"]})
        parts = ordered + [x for x in parts if x not in ordered]
    return parts


def loaded_info(services, cards, cluster):
    """[{"name", "state": "ready" or "loading", "parts": as parts_of}] of every model that lies somewhere, also those of a pool's other PCs"""
    running = list(engines(services))
    users, placed = card_users() if running else [], read_json(PLACED)
    found = [{"name": name, "state": state, "parts": parts_of(process, cards, users, placed)} for name, state, process in running]
    for d in cluster["devices"] if cluster["kind"] != "split" else []:
        if d["where"] != "this PC" and d["state"] == "ready":  # also a second copy of a model that runs here
            model = next((x for x in found if x["name"] == d["name"]), None)
            if not model:
                model = {"name": d["name"], "state": "ready", "parts": []}
                found.append(model)
            model["parts"].append({"pc": d["where"], "card": d["card"], "mib": None, "total": None, "share": None})
    return found
