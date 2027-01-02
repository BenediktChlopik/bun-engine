#!/usr/bin/env python3
"""Check of what the web page got beside the databases: the switches of "start diet" (scripts/cli/cli_diet_fields.py, scripts/page/extras.js), the memory
across chats ("sources chats"), the night shift's lossy switch, the tuning jobs with --lossy, "unlock cards|report" and "download rerank". Nothing is started.
python3 tests/checks/webmore_check.py"""
import json
import os
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT + "/scripts")
sys.path.insert(0, HERE)
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path
import diet_check  # noqa: E402  its check()

check = diet_check.check


def tool(env, *args):
    return subprocess.run([sys.executable, ROOT + "/bin/bun-engine", *args], env=env, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)


def chats_checks(env):
    import diet_chats
    store = diet_chats.Store(env["CHATS_DIR"])
    for owner, q in (("", "where is the key?"), ("ben", "who keeps the lighthouse?")):
        store.keep(owner, diet_chats.turns([{"role": "user", "content": q}, {"role": "assistant", "content": "Ada."}]))
    listed = lambda: json.loads(tool(env, "sources", "chats", "list", "--json").stdout)
    got = listed()
    check("sources chats: the list of all, with owner and title", sorted(c["owner"] for c in got) == ["", "ben"] and all(c["title"] and c["id"] for c in got), got)
    r = tool(env, "sources", "chats", "show", got[0]["id"])
    check("... show: its text", r.returncode == 0 and "A: Ada." in r.stdout, r.stdout + r.stderr)
    r = tool(env, "sources", "chats", "delete", got[0]["id"])
    check("... delete: that one only", r.returncode == 0 and [c["id"] for c in listed()] == [got[1]["id"]], r.stdout + r.stderr)
    r = tool(env, "sources", "chats", "forget")
    check("... forget: none is left", r.returncode == 0 and listed() == [], r.stdout + r.stderr)


def other_checks(env):
    status = lambda: json.loads(tool(env, "status", "--json").stdout)
    before = status().get("nightshift_lossy")
    tool(env, "nightshift", "lossy", "off")
    check("status says whether the night tuning takes lossy settings", (before, status().get("nightshift_lossy")) == (True, False), before)
    r = tool(env, "unlock", "report")
    check("unlock report: none yet", r.returncode == 0 and "no report yet" in r.stdout, r.stdout + r.stderr)
    for folder in (env["UNLOCK_DIR"], env["CARDTEST_DIR"] + "/unlock"):
        os.makedirs(folder)
        with open(folder + "/report.md", "w") as f:
            f.write("walrus %s\n" % os.path.basename(folder))
    r = tool(env, "unlock", "report")
    check("... both reports", r.stdout.count("walrus") == 2 and "cardtest UNLOCK-READ" in r.stdout, r.stdout + r.stderr)


def page_checks(env):
    import web
    known = json.loads(tool(env, "help", "--json").stdout)
    beside = known["qwen4"]["beside"]
    argv = lambda words, args=(), options=None, extra="": web.command({"command": words.split(), "args": list(args), "options": options or {}, "extra": extra}, known)
    fields = next(b["fields"] for b in beside if b.get("server") == "diet")
    words = ["--url", "http://127.0.0.1:8000/v1"]
    for f in fields:
        if f["flag"] not in ("--no-sources", "--no-embed") and not f.get("of"):
            words += [f["flag"]] if f["type"] == "flag" else [f["flag"], {"--source-tokens": "600", "--source-window": "25", "--vector-share": "10", "--context-window": "32000",
                                                                  "--budget": "16384", "--share": "20"}.get(f["flag"], "0.4")]
    words = ["--trim=4000" if w == "--trim" else w for w in words]
    got = argv("start", ["diet"], extra=" ".join(words))
    check("web: \"start diet\" takes the switches", got[0] and got[0][-len(words):] == words, got)
    r = tool(env, "start", "diet", "--dry-run", *words)
    check("... and the diet knows each of them", r.returncode == 0, r.stdout + r.stderr)
    r = tool(env, "start", "diet", "--dry-run", "--url", words[1], "--no-sources")
    check("... --no-sources too", r.returncode == 0, r.stdout + r.stderr)
    r = tool(env, "start", "diet", "--dry-run", "--url", words[1], "--no-embed")
    check("... and --no-embed", r.returncode == 0, r.stdout + r.stderr)
    check("web: the page may read how much was put in, and nothing else runs for it", argv("sources inserted", options={"json": True})[:2] == (["sources", "inserted", "--json"], True))
    tuners = [b for b in beside if b.get("lossy")]
    check("web: each tuning job with and without --lossy", sorted(b["job"] for b in tuners) == ["llamatune", "pooltune", "stratatune"]
          and all(argv("job start", [b["job"]], extra=x)[0] for b in tuners for x in ("", "--lossy"))
          and argv("job start", ["pooltune"], extra="--allow-drop --lossy")[0], [b["job"] for b in tuners])
    check("web: the reranker is a job of the page, the tests are the night shift's", argv("job start", ["download", "rerank"])[0] and not {"unlock", "bench", "load", "check"} & {b.get("job") for b in beside})
    reads = [words for b in beside for words in b.get("shows", [])]
    check("web: what \"shows\" names only reads", all(argv(w)[1] for w in reads), reads)
    switch = next(b for b in beside if b.get("words"))
    check("web: the night shift's lossy switch", argv(switch["words"][0], [switch["words"][1], "off"])[0] == ["nightshift", "lossy", "off"], argv("nightshift", ["lossy", "off"]))
    with open(ROOT + "/scripts/page/extras.js") as f:
        code = f.read()
    check("web: the page has the switches of the diet and the memory", "dietForm" in web.page() and 'id="chatrows"' in web.page())
    check("... no markup from a chat", not any(x in code for x in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write")))


def main():
    with tempfile.TemporaryDirectory() as d:
        env = dict(os.environ, SOURCES_DIR=d + "/sources", CHATS_DIR=d + "/chats", BUN_ENGINE_STATE=d + "/state", BUN_ENGINE_POOLS=d + "/pools.json",
                   UNLOCK_DIR=d + "/unlock", CARDTEST_DIR=d + "/cardtest", BUN_ENGINE_AUTOUPDATE="0")
        env.pop("Q4_HOST", None)
        os.environ.update(env)
        chats_checks(env)
        other_checks(env)
        page_checks(env)
    print("%d failed" % diet_check.failed if diet_check.failed else "all ok")
    return bool(diet_check.failed)


if __name__ == "__main__":
    sys.exit(main())
