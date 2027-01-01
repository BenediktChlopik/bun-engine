"""bin/bun-engine, the cluster: the pool as a whole, which PC or card of it works and how fast. Also a pool that was not started by this tool, or
that runs on another PC and is reached through a tunnel: whatever answers on the pool's port is asked for it (GET /v1/cluster, scripts/pool/pools_log.py)."""

import concurrent.futures
import json
import re
import socket
import urllib.error
import urllib.parse
import urllib.request

import ports
from cli_base import address, live_module, load, LOCAL, pool_state, pools_module, POOLS, read_json, server_runs


def ask(url, path):
    """the JSON that a pool answers, or None"""
    pools = pools_module()
    key = pools.remote.load_keys().get(url) or next(iter(pools.users.load_keys()), None)
    try:
        with LOCAL.open(urllib.request.Request(url + path, headers={"Authorization": "Bearer " + key} if key else {}), timeout=4) as r:
            got = json.load(r)
        return got if isinstance(got, dict) else None
    except (OSError, ValueError):  # also an HTTP error: an older pool does not know the path
        return None


def pool_address():
    """(the pool's address, is it the one that "start pool" started?)"""
    if server_runs("pool"):
        return load("pool")["url"], True
    return address((read_json(POOLS) or {}).get("port", ports.POOL)), False


def outside_log(at):
    """(lines of a pool that this tool did not start, the next number, its start), or None: there is none, or it is ours and has its file"""
    url, ours = pool_address()
    got = None if ours else ask(url, "/v1/cluster?log=%d" % at)
    log = (got or {}).get("log")
    return (log["lines"], log["next"], str(got["began"])) if log else None


def in_file():
    """{name of the pool file: its settings}, without the names that stand for others"""
    return {n: p for n, p in ((read_json(POOLS) or {}).get("pools") or {}).items() if "like" not in p and "among" not in p}


def older(url, ours):
    """a pool from before /v1/cluster: which names answer, and what the engines say whose address we know; None if it is no pool"""
    health = ask(url, "/health")
    if health is None:
        return None
    if not isinstance(health.get("pools"), dict):  # one engine, not a pool
        return "server", [{"name": str(health.get("model") or "server"), "here": True, "state": "ready", "live": live_module().of(url)}]
    file, local = in_file(), (pool_state(load("pool")) or {"models": {}})["models"] if ours else {}
    groups = {n for n, p in ((read_json(POOLS) or {}).get("pools") or {}).items() if "like" in p or "among" in p}
    names = {n: on for n, on in health["pools"].items() if n not in groups}
    where = {n: file[n]["url"] if "url" in file.get(n, {}) else "http://127.0.0.1:%d" % local[n]["port"] if local.get(n, {}).get("port") else None for n in names}
    with concurrent.futures.ThreadPoolExecutor(8) as work:
        live = dict(zip(names, work.map(lambda n: live_module().of(where[n]) if names[n] and where[n] else None, names)))
    return "pool", [{"name": n, "here": "url" not in file.get(n, {}), "state": "ready" if on else "away", "live": live[n]} for n, on in names.items()]


def cards_of(name, cards):
    """the cards that the pool file gives a model of this PC"""
    p = in_file().get(name, {})
    gpus = p.get("gpus", [])
    if isinstance(gpus, str):
        gpus = ((read_json(POOLS) or {}).get("gpu_pools") or {}).get(gpus, {}).get("gpus", [])
    return ", ".join(c["name"] for c in cards if c["index"] in map(str, gpus))


def short(card):
    return re.sub(r"^NVIDIA |GeForce ", "", card or "")


def cluster_info(services, cards):
    """{"state": "off", "loading", "ready" or "empty" (it runs, no model does), "kind": "pool", "server" (one engine at the pool's port) or "split" (one model on several
    cards or PCs), "ours": did this tool start it, "older": it is from before /v1/cluster, "url", "devices": [{"name", "where", "card", "state", "live", "chats", "sums"}]}"""
    url, ours = pool_address()
    got = ask(url, "/v1/cluster")
    kind, devices, old = "pool", None, False
    if got and isinstance(got.get("devices"), list):
        devices = got["devices"]
    elif found := older(url, ours):
        (kind, devices), old = found, True
    split = services.get("cluster")
    if devices is None and split and split["state"] != "stopped":
        typed = split.get("typed") or []
        others = re.findall(r"(?:--rusting|--deepseek|--rpc)[ =](\S+)", " ".join(typed))
        if not others and not {"--llama", "--mtp", "--dflash"} & set(typed):  # started without a PC named: those of "cluster pcs"
            pcs = (read_json(POOLS) or {}).get("pcs") or {}
            others = [pcs["files"], *pcs.get("helpers", [])] if pcs else []
        return {"state": split["state"], "kind": "split", "ours": True, "older": False, "url": split["url"],
                "devices": [{"name": "One model", "where": "this PC" + "".join(" and " + x for x in others), "card": ", ".join(short(c["name"]) for c in cards), "state": split["state"],
                             "live": split.get("live"), "chats": None, "sums": None}]}
    if devices is None:
        return {"state": "loading" if ours else "off", "kind": kind, "ours": ours, "older": False, "url": url + "/v1",
                "devices": [{"name": n, "where": "internet" if "external" in p else "other PC" if "url" in p else "this PC", "card": "" if "url" in p else short(cards_of(n, cards)), "state": "off", "live": None, "chats": None, "sums": None}
                            for n, p in in_file().items() if ours or not p.get("off") or "url" in p]}
    pc = (got or {}).get("pc")
    near = "this PC" if ours or pc in (None, socket.gethostname()) else pc
    shown = [{"name": d["name"], "where": near if d["here"] else "other PC", "state": d["state"], "live": d.get("live"), "chats": d.get("chats"), "sums": d.get("sums"), "times": d.get("times"), "running": d.get("running"),
              "card": short((d.get("live") or {}).get("card") or (cards_of(d["name"], cards) if d["here"] and near == "this PC" else ""))} for d in devices]
    states = {d["state"] for d in shown}
    return {"state": next((s for s in ("ready", "loading") if s in states), "empty"), "kind": kind, "ours": ours, "older": old, "url": url + "/v1", "devices": shown}


def other_pcs(services):
    """the other PCs that the user named: those of "cluster pcs", and those a running cluster was started with"""
    pcs = (read_json(POOLS) or {}).get("pcs") or {}
    out = [pcs.get("files"), *pcs.get("helpers", [])] if pcs else []
    split = services.get("cluster")
    if split and split["state"] != "stopped":
        out += re.findall(r"(?:--rusting|--deepseek|--helper)[ =](\S+)", " ".join(split.get("typed") or []))
    return [p for p in out if p]


def cluster_words(info):
    """lines for "status" """
    words = {"off": "off", "empty": "runs, no model is loaded", "loading": "loading", "ready": "ready"}
    yield "cluster: %s, %s%s" % (words.get(info["state"], info["state"]), info["url"], "" if info["ours"] else ", not started with this bun-engine")
    for d in info["devices"]:
        yield "       %-16s %-10s %-20s %s" % (d["name"], d["state"], d["card"] or d["where"], live_module().words(d["live"]) if d["live"] else "")
