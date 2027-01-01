"""bin/bun-engine tunnel USER@SERVER: run on a PC at home, in another network, to use the model, the embeddings and the vector databases of another PC.

Only SSH: every server there keeps listening on that PC alone, and what comes through the tunnel counts as a program of it. With --tool PORT the other
way round as well: a search tool or database that runs here is asked by the model there ("sources add NAME --url http://127.0.0.1:PORT/search")."""
import re
import socket
import subprocess
import time

import ports
from cli_base import die, say
from cli_table import command, opt, arg

# (what it is, the port there)
THERE = (("model, one server", ports.ENGINE), ("model, cluster", ports.POOL), ("embeddings", ports.EMBED), ("vector databases", ports.DIET),
         ("web page", ports.WEB), ("voice", ports.VOICE))
DESTINATION = r"[A-Za-z0-9_][A-Za-z0-9_.@-]*"  # never an option of ssh
AGAIN = 5  # seconds before it connects again
HELD = 30  # a connection that lasted that long was one: connect again; a shorter one is a mistake to read


def free(port):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def number(text, low=1, high=65535):
    if not re.fullmatch(r"\d{1,5}", text) or not low <= int(text) <= high:
        die("not a port: %s" % text)
    return int(text)


def ssh_words(host, got, usable=free):
    """(the command, [(what, port here)], [what is taken here])"""
    for word in [host] + ([got["jump"]] if "jump" in got else []):
        if not re.fullmatch(DESTINATION, word):
            die("the other PC is USER@NAME or a name of ~/.ssh/config: %s" % word)
    offset = number(got["offset"], 0, 50000) if "offset" in got else 0
    words = ["ssh", "-N", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3"]
    words += ["-J", got["jump"]] if "jump" in got else []
    words += ["-p", str(number(got["ssh-port"]))] if "ssh-port" in got else []
    here, taken = [], []
    for what, port in THERE:
        if usable(port + offset):
            words += ["-L", "127.0.0.1:%d:127.0.0.1:%d" % (port + offset, port)]
            here.append((what, port + offset))
        else:
            taken.append("%s (%d)" % (what, port + offset))
    for tool in (got.get("tool") or "").split(","):
        if tool:
            words += ["-R", "127.0.0.1:%d:127.0.0.1:%d" % (number(tool), number(tool))]
    return words + [host], here, taken


@command("tunnel", "use the model, embeddings and vector databases of another PC from here, over SSH (run it on your PC at home)",
         args=[arg("USER@SERVER", hint="me@my-server.example")],
         options=[opt("tool", "PORT", "A search tool that runs here, for the model there (several: 9000,9001)"), opt("jump", "USER@HOST", "Reach it through this PC"),
                  opt("ssh-port", "PORT", "Its SSH port", hint="22"), opt("offset", "N", "Add to the ports here, if they are taken", hint="10000"),
                  opt("dry-run", label="only show the ssh command")], web=False)
def tunnel(names, got, extra):
    words, here, taken = ssh_words(names[0], got)
    if taken:
        say("taken   : %s is used here already and is left out (--offset 10000 moves all)" % ", ".join(taken))
    if "-L" not in words:
        die("every port is taken here: --offset 10000")
    for what, port in here:
        say("%-18s http://127.0.0.1:%d" % (what, port))
    if "dry-run" in got:
        return say(" ".join(words))
    say("connected as long as this runs; Ctrl-C ends it. The web page's link with its key: \"bin/bun-engine web\" on the other PC")
    try:
        while True:
            began = time.monotonic()
            code = subprocess.call(words)
            if time.monotonic() - began < HELD:
                die("ssh did not connect (exit %d): try \"ssh %s\" alone first" % (code, names[0]))
            say("the connection was lost; again in %d seconds" % AGAIN)
            time.sleep(AGAIN)
    except KeyboardInterrupt:
        say("closed")
    except FileNotFoundError:
        die("ssh is not installed here")
