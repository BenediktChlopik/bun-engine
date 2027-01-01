"""bin/bun-engine unlock: the GPU unlock check (issue #125, benchmarks/unlock_gain.py) with words of its own, so that the web page can run and show it.
"cardtest" runs the same as its tests UNLOCK-CARDS and UNLOCK-READ; "unlock report" shows both reports."""
import os

from cli_base import ROOT, say
from cli_build import of_script
from cli_table import command, terminal


def reports():
    """the reports there are: of "unlock measure", and of the test UNLOCK-READ of "cardtest" (the night shift)"""
    own = os.environ.get("UNLOCK_DIR") or ROOT + "/runs/unlock"
    night = (os.environ.get("CARDTEST_DIR") or ROOT + "/runs/cardtest") + "/unlock"
    return [(what, folder + "/report.md") for what, folder in (("unlock measure", own), ("cardtest UNLOCK-READ", night)) if os.path.isfile(folder + "/report.md")]


@command("unlock cards", "GPU unlock (#125): every NVIDIA card with its ID and what the issue's table says about it; only reads", reads=True, own=True, label="Cards")
def unlock_cards(names, got, extra):
    of_script("unlock_gain.py", "cards")([])


@command("unlock report", "what \"unlock measure\" and the night's UNLOCK-READ found", reads=True, own=True, label="Report")
def unlock_report(names, got, extra):
    found = reports()
    for what, file in found:
        with open(file, encoding="utf-8", errors="replace") as f:
            say("---- %s\n%s" % (what, f.read().strip()))
    if not found:
        say("no report yet: bin/bun-engine unlock measure (or the night shift's cardtest)")


terminal("unlock measure", "how much of reading a prompt the GPU unlock could speed up at most (RTX 20 or 3060; needs the card for itself)", of_script("unlock_gain.py", "measure"))
