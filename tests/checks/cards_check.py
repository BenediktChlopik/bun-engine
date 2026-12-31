#!/usr/bin/env python3
"""Check of the other PCs' graphics cards on the web page (scripts/cli/cli_cards.py): what is read from nvidia-smi, what is kept, and that nothing
waits for a PC. A stand-in "ssh" answers; no card, no network."""
import os
import socket
import sys
import tempfile
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/scripts")
import script_folders  # noqa: E402,F401

import cli_cards as C  # noqa: E402

bad = 0
SAID = """server
0, NVIDIA GeForce GTX 1660, 5120 MiB, 6144 MiB
===
# gpu         pid   type     fb   ccpm   command
# Idx           #    C/G     MB     MB   name
    0        1000      G    100      0   Xorg
    0        2000    C+G   4200      0   Cyberpunk2077.e
    0        3000      C   5000      0   rustingstrata
"""


def check(what, ok, more=""):
    global bad
    bad += not ok
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "   " + str(more)[:600]))


def main():
    name, cards = C.parse(SAID)
    check("name, memory and the program that holds the card", name == "server" and cards == [{"index": "0", "name": "NVIDIA GeForce GTX 1660", "used": "5120 MiB", "total": "6144 MiB",
                                                                                            "busy": "Cyberpunk2077.e"}], (name, cards))
    check("nothing printed: no PC", C.parse("") == ("", []))
    check("what is no name of a PC is not asked", [C.host_of(x) for x in ("me@laptop:dir", "-oProxyCommand=x", "a b", "")] == ["me@laptop", "", "", ""])
    with tempfile.TemporaryDirectory() as d:
        file, asked = d + "/cards.json", []
        start = lambda f, hosts: asked.append(hosts)
        got = C.shown(file, ["me@server:bun", "me@gaming"], 1000.0, start)
        check("at first: asked in the background, nothing waited for", asked == [["me@server", "me@gaming"]] and [p["state"] for p in got] == ["asked", "asked"], got)
        C.shown(file, ["me@server", "me@gaming"], 1001.0, start)
        check("... and not again at once", len(asked) == 1, asked)
        ssh = d + "/ssh"
        with open(ssh, "w") as f:
            f.write('#!/bin/sh\ncase "$*" in *gaming*) exit 255;; *here*) printf "%%s\\n" "%s";; *) cat <<X\n%sX\n;; esac\n' % (socket.gethostname(), SAID))
        os.chmod(ssh, 0o755)
        os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
        C.main(file, ["me@server", "me@gaming", "me@here"])
        got = C.shown(file, ["me@server", "me@gaming", "me@here"], time.time(), start)
        check("one answers, one does not, this PC named for SSH is not there twice", [(p["pc"], p["state"], len(p["cards"])) for p in got] == [("server", "ok", 1), ("gaming", "away", 0)], got)
        with open(ssh, "w") as f:
            f.write("#!/bin/sh\nexit 255\n")
        C.main(file, ["me@server"])
        got = C.shown(file, ["me@server"], time.time(), start)
        check("a PC that goes away keeps its card, marked", got[0]["state"] == "away" and len(got[0]["cards"]) == 1, got)
        before = len(asked)
        check("no other PC: nothing asked", C.shown(file, [], 9e9, start) == [] and len(asked) == before)
    print("all passed" if not bad else "%d failed" % bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
