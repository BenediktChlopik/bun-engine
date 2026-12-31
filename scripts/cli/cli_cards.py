"""bin/bun-engine: the graphics cards of the other PCs, for the head of the web page. They are asked through SSH (only PCs that the user named:
"cluster pcs", or those a running cluster was started with) by a process of its own, so that "status" and the page never wait for a PC that sleeps.
What it finds is kept in runs/cli/cards.json.

  python3 scripts/cli/cli_cards.py FILE HOST ...    asks these PCs and writes FILE"""
import concurrent.futures
import json
import os
import socket
import subprocess
import sys
import time

EVERY = 20  # seconds between two rounds of asking
BUSY_EVERY = 5  # while a chat is answered, so that the page shows which card computes
GAME = 1500  # MiB of video memory from which another program is named (share.py counts the same as a game)
OURS = ("rustingstrata", "llama-server", "llama-", "strata", "rpc-worker", "rpc-server", "bun-engine", "python")
DESKTOP = ("xorg", "xwayland", "gnome-shell", "kwin", "plasmashell", "sway", "hyprland", "cosmic-comp", "steam")
ASK = ("hostname; nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader; "
       "echo ===; nvidia-smi pmon -c 1 -s m 2>/dev/null")


def host_of(pc):
    """me@laptop[:DIR] -> me@laptop; "" for what is no PC's name"""
    host = str(pc).partition(":")[0]
    return "" if not host or host.startswith("-") or any(c.isspace() for c in host) else host


def game_on(lines):
    """{card: name of another program that holds much of it}, from "nvidia-smi pmon -s m" """
    head, found = None, {}
    for line in lines:
        words = line.lstrip("# ").split()
        if line.startswith("#"):
            head = head or (words if "pid" in words else None)  # the columns differ between drivers
        elif head and len(words) >= len(head) and words[head.index("pid")].isdigit() and "fb" in head:
            name, fb = os.path.basename(" ".join(words[len(head) - 1:])), words[head.index("fb")]
            if fb.isdigit() and int(fb) >= GAME and not name.lower().startswith(OURS + DESKTOP):
                found[words[head.index("gpu")]] = name[:40]
    return found


def parse(text):
    """(hostname, [card]) of what ASK printed"""
    top, _, programs = text.partition("===")
    lines = top.strip().splitlines()
    if not lines:
        return "", []
    games, cards = game_on(programs.splitlines()), []
    for line in lines[1:]:
        got = [x.strip() for x in line.split(",", 4)]
        if len(got) >= 4 and got[0].isdigit():
            cards.append(dict(zip(("index", "name", "used", "total", "util"), got), busy=games.get(got[0], "")))
    return lines[0].strip(), cards


def ask(host):
    """{"ok", "name", "cards", "t"} of one PC"""
    try:
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, ASK], stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=30)
        name, cards = parse(r.stdout)
    except (OSError, subprocess.TimeoutExpired):
        name, cards = "", []
    return {"ok": bool(name), "name": name, "cards": cards, "t": time.time()}


def read(file):
    try:
        with open(file) as f:
            got = json.load(f)
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def write(file, value):
    os.makedirs(os.path.dirname(file), exist_ok=True)
    new = "%s.%d" % (file, os.getpid())
    with open(new, "w") as f:
        json.dump(value, f)
    os.replace(new, file)


def shown(file, pcs, now=None, start=None, every=EVERY):
    """[{"pc", "state": "ok" | "away" | "asked", "cards"}] of these PCs, from what is known; asks anew in the background when that is old"""
    hosts = list(dict.fromkeys(h for h in map(host_of, pcs) if h))
    if not hosts:
        return []
    now = time.time() if now is None else now
    got = read(file)
    known = got.get("pcs", {})
    if now - got.get("asked", 0) >= every or set(hosts) - set(known) and now - got.get("asked", 0) >= 2:
        write(file, {"asked": now, "pcs": known})
        (start or background)(file, hosts)
    here, out = socket.gethostname(), []
    for host in hosts:
        pc = known.get(host)
        if pc and pc["name"] == here:
            continue  # this PC, named for SSH: its cards are there already
        out.append({"pc": host.partition("@")[2] or host, "state": "asked" if not pc else "ok" if pc["ok"] else "away", "cards": pc["cards"] if pc else []})
    return out


def background(file, hosts):
    subprocess.Popen([sys.executable, os.path.abspath(__file__), file, *hosts], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def main(file, hosts):
    with concurrent.futures.ThreadPoolExecutor(8) as work:
        found = dict(zip(hosts, work.map(ask, hosts)))
    got = read(file)
    before = got.get("pcs", {})
    for host, pc in found.items():
        if not pc["ok"] and host in before:  # what it had when it last answered stays, marked as away
            found[host] = dict(before[host], ok=False, t=pc["t"])
    write(file, {"asked": got.get("asked", time.time()), "pcs": found})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
