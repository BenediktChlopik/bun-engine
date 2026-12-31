"""bin/bun-engine, what the start page shows of the cluster at work: the chats that are answered right now, one by one, and which cards of this PC another
program holds. The pool counts each chat that goes through it (pools_log.py); without it, it is what the engine says about them (live.py)."""

import subprocess

import cli_cards
from cli_base import SERVERS

ACTIVE = ("reading", "writing")
OWN = ("read", "to_read", "guess", "read_rate", "written", "write_rate")


def of_live(engine, where, live):
    """[chat] of one engine that no pool counts: "engine" is its name as in "loaded" (cli_loaded.py), "model" the one to show, "at" when this was.
    One line, with "chats", if only one is at work or the engine does not tell them apart"""
    if not live or live.get("state") not in ACTIVE:
        return []
    base = {"engine": engine, "model": engine, "where": where, "at": live.get("at")}
    each = live.get("each") or []
    if len(each) < 2:  # then the engine's own figures are this chat's, and they are better than its slot's
        return [dict(base, key=engine, state=live["state"], chats=max(live.get("chats") or 1, 1), **{k: live[k] for k in OWN if live.get(k) is not None})]
    out = []
    for c in each:
        one = dict(base, key="%s slot %s" % (engine, c["slot"]), state=c["state"], chats=1, **{k: c[k] for k in ("read", "to_read", "written") if k in c})
        if c["state"] == "writing" and "written" not in c:  # RustingStrata counts what all of them write, not each one
            one["all_written"] = live.get("written")
        out.append(one)
    return out


def chats_now(services, cluster):
    """[{"key", "engine", "model", "where", "state": "reading", "writing" or "working", ...}] of every chat that is answered now"""
    rows, split = [], cluster["kind"] == "split"
    for d in cluster["devices"]:
        engine = "cluster" if split else d["name"]
        if d.get("running") is None:  # no pool in front, or one from before this
            rows += of_live(engine, d["where"], d.get("live"))
        else:
            rows += [dict(c, engine=engine, where=d["name"], key="pool %s" % c["id"], chats=1) for c in d["running"]]
    for name, i in services.items():
        if SERVERS.get(name, {}).get("gpu") and not (split and name == "cluster"):
            rows += of_live(name, "this PC", i.get("live"))
    return rows


def with_games(cards):
    """this PC's cards, each with "busy": the name of another program that holds much of it, as those of the other PCs have it (cli_cards.py)"""
    if not any(c.get("used", "0").split()[0].isdigit() and int(c["used"].split()[0]) >= cli_cards.GAME for c in cards):
        return cards
    try:
        found = subprocess.run(["nvidia-smi", "pmon", "-c", "1", "-s", "m"], capture_output=True, text=True, errors="replace", timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return cards
    games = cli_cards.game_on(found.splitlines())
    return [dict(c, busy=games.get(c["index"], "")) for c in cards]
