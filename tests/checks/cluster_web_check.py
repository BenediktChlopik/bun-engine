#!/usr/bin/env python3
"""The web page's card "Start a cluster" (scripts/cli/cli_cluster_start.py): it has every option that the three parsers of a cluster start take, its
words arrive at "cluster run" as they are meant, and scripts/web.py turns away every value that is not one of the field's. Takes a few seconds; stand-ins
take the place of the engine: nothing is started, no PC is asked, no card."""
import argparse
import json
import os
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401

import cli_cluster_start as S  # noqa: E402
import cli_run  # noqa: E402
import cluster  # noqa: E402
import rusting_cluster  # noqa: E402
import tune  # noqa: E402
import web  # noqa: E402

bad = 0
# a value of each field with a rule of its own
EXAMPLES = {"pc": "me@laptop", "helper": "me@gaming 192.168.1.9", "split": "40,60", "first": "me@gaming", "elsesplit": "memory", "threads": "here=6 me@laptop=8",
            "margin": "me@laptop=300", "repo": "code/bun-engine", "dir": "/mnt/ssd/models", "copy": "/home/me/models", "docker": "root@192.0.2.10=bun-qwen4:/work/repo",
            "rpc": "192.168.1.5:50052,gaming:50052", "main": "CUDA0", "vram": "CUDA0=5000,RPC0=4000", "visible": "0,1", "dflashfile": "/m/draft.gguf",
            "modelfile": "/m/model.gguf", "lora": "/m/coding-lora.gguf", "cpubw": "auto",
            "kvstore": "me@spare", "lossy": "STRATA_SK=4 STRATA_PF_WAVE=16384,256"}


def check(what, ok, more=""):
    global bad
    bad += not ok
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "   " + str(more)[:900]))


def parser_of(kind):
    """the argparse parser that takes the words of this kind"""
    if kind != "llama":
        return rusting_cluster.parser(kind == "deepseek")
    taken, real, argv = [], argparse.ArgumentParser.parse_args, sys.argv

    def take(self, *a):
        taken.append(self)
        raise LookupError
    argparse.ArgumentParser.parse_args, sys.argv = take, ["cluster.py"]
    try:
        cluster.options()
    except LookupError:
        pass
    finally:
        argparse.ArgumentParser.parse_args, sys.argv = real, argv
    return taken[0]


def flags_of(kind):
    """the options that the fields of a kind can set"""
    words = [w for f in kind["fields"] for w in [f.get("flag"), *f.get("words", []), *(w for c in f.get("choices", []) for w in c["words"])]]
    return {w for w in words if w and w.startswith("--")}


def complete(kinds):
    for kind in kinds:
        parser = parser_of(kind["id"])
        takes = {a.option_strings[0] for a in parser._actions if a.option_strings} - {"-h"}
        have, left = flags_of(kind) - {"--rusting", "--deepseek"}, set(S.LEFT_OUT[kind["id"]])  # those two say the kind: cluster() takes them out
        check("%s: every option of its parser is a field, or left out for a reason" % kind["id"], takes <= have | left, takes - have - left)
        more = have - takes - ({"--lora"} if kind["id"] == "llama" else set())  # "--lora": "start" moves it behind "--" (cli_short.py)
        check("... the page has no option that the parser does not take, and no reason for one that is gone", not more and left <= takes and not left & have, (more, left - takes, left & have))
        ids = [f["id"] for f in kind["fields"]]
        check("... every field has a name of its own and says what it is for", len(ids) == len(set(ids)) and all(f["label"] and (f["help"] or f["type"] == "int") for f in kind["fields"]), ids)
    llama = {f.get("env") for f in next(k for k in kinds if k["id"] == "llama")["fields"]} - {None}
    # CPU_SHARE and THREADS are options there; Q4_MODELS is the place of all models; BUN_ENGINE_FPGA is free text for the plugin
    missing = set(tune.KEEP) - llama - {"CPU_SHARE", "THREADS", "Q4_MODELS", "BUN_ENGINE_FPGA"}
    check("llama: the variables that \"tune\" keeps for a start are fields", not missing, missing)
    sources = "".join(open(os.path.join(d, f)).read() for d in (ROOT + "/scripts/cli", ROOT + "/scripts/launchers", ROOT + "/scripts/pool") for f in os.listdir(d)
                      if f.endswith(".py") and f != "cli_cluster_start.py")
    patches = "".join(open(os.path.join(d, f), errors="replace").read() for d in (ROOT + "/patches/llama.cpp", ROOT + "/patches/tritfabric") for f in os.listdir(d) if f.endswith(".patch"))
    unread = [f["env"] for k in kinds for f in k["fields"] if f.get("env") and f["env"] not in sources + patches]
    check("every variable of a field is read somewhere", not unread, unread)


def values_of(f):
    if f["type"] == "flag":
        return [True]
    if f["type"] == "choice":
        return [c["value"] for c in f["choices"][1:]]
    if f["type"] in ("int", "float"):
        return [str(f["low"]), str(f["high"])]
    return [EXAMPLES[f["id"]]]


def parsed(kind, words):
    """the words as "cluster run" hands them on, read by the launcher's parser; ends the check's case with SystemExit if it does not take them"""
    if kind == "llama":
        words = [w for w in words if w != "--llama"]
        if "--lora" in words:
            del words[words.index("--lora"):words.index("--lora") + 2]
        if "--dflash" in words:
            words.insert(words.index("--dflash") + 1, "draft.gguf")
        if "misses" in words:  # the launcher wants a board for that; cli_run.py passes the number of CARDS
            words += ["--cards", "1"]
        argv = sys.argv
        sys.argv = ["cluster.py", "--bin", "b", "--model", "m", "--plugin", "p", *words]
        try:
            return cluster.options()
        finally:
            sys.argv = argv
    if kind == "rusting":
        words = cli_run.with_pcs(words, {"files": "me@files", "helpers": ["me@helper"]})
    return rusting_cluster.parser(kind == "deepseek").parse_args([w for w in words if w not in ("--deepseek", "--rusting")])


def taken(kinds):
    for kind in kinds:
        refused, n = [], 0
        for f in kind["fields"]:
            for value in values_of(f):
                values = {"pc": "me@laptop"} if kind["id"] == "deepseek" else {}
                words, env, why = web.cluster_words(kind, {**values, f["id"]: value})
                n += 1
                if why or (f.get("env") and env != {f["env"]: value}):
                    refused.append((f["id"], value, why or env))
                    continue
                try:
                    parsed(kind["id"], words)
                except SystemExit as e:
                    refused.append((f["id"], value, words, str(e)))
        check("%s: each of %d values passes web.py and the launcher's parser" % (kind["id"], n), not refused, refused)
    rusting, deepseek, llama = kinds
    check("nothing set: the PCs of \"cluster pcs\", no variable", web.cluster_words(rusting, {}) == (["--rusting"], {}, None))
    check("... llama.cpp is named, so that the words do not mean the pool's models", web.cluster_words(llama, {}) == (["--llama", "--experts", "auto"], {}, None))
    check("... DeepSeek wants its PC", "needed" in web.cluster_words(deepseek, {})[2])
    a = parsed("rusting", web.cluster_words(rusting, {"pc": "me@laptop", "helper": "me@a me@b", "handover": "always", "tuned": "off"})[0])
    check("a second PC, two helpers and choices reach the launcher", (a.other, a.helper, a.hand_over, a.tuned) == ("me@laptop", ["me@a", "me@b"], "always", "off"), vars(a))


WRONG = ["-oProxyCommand=x", "--port", "a b", "x;reboot", "$(id)", "`id`", "a|b", "a&b", "'q'", "a\nb", "../x", "x/../y", "ü@pc", ""]


def refused_values(kinds):
    passed = []
    for kind in kinds:
        for f in kind["fields"]:
            wrong = [None, 1, ["x"], {}, False]
            if f["type"] == "flag":
                wrong += ["true", "--x"]
            else:
                wrong += [True, "x" * 600] + [w for w in WRONG if not (f.get("many") and w in ("a b", "a\nb"))]  # several names
            if f["type"] in ("int", "float"):
                wrong += [str(f["low"] - 1), str(f["high"] + 1), "1e3", "0x10", " 5", "5\n", "nan"] + (["1.5"] if f["type"] == "int" else [])
            if f["type"] == "choice":
                wrong += ["nonsense"]
            if f["type"] == "text" and f["many"]:
                wrong += [" ".join(["pc"] * (f["many"] + 1)), "me@pc --download", "  "]
            for value in wrong:
                words, _, why = web.cluster_words(kind, {"pc": "me@laptop", f["id"]: value} if f["id"] != "pc" else {"pc": value})
                if not why:
                    passed.append((kind["id"], f["id"], value, words))
    check("web.py refuses every value that is not one of the field's", not passed, passed[:8])
    check("... and a field that is not in the table", all(web.cluster_words(k, {name: "1"})[2] for k in kinds for name in ("bin", "host", "PATH", "Q4_HOST", "--x")))


def refused_requests(known):
    good = {"command": ["start"], "args": ["cluster"], "cluster": {"kind": "rusting", "values": {}}}
    check("web.py builds \"start cluster\" from the card", web.cluster_command(good, known) == (["start", "cluster", "--no-wait", "--rusting"], {}, None), web.cluster_command(good, known))
    others = [dict(good, command=["stop"]), dict(good, args=["qwen"]), dict(good, args=["cluster", "web"]), dict(good, extra="--set LD_PRELOAD=x"), dict(good, options={"llama": True}),
              dict(good, options={"port": "1"}), dict(good, options=["x"]), dict(good, cluster=None), dict(good, cluster={"kind": "nope", "values": {}}),
              dict(good, cluster={"kind": "rusting"}), dict(good, cluster={"kind": "rusting", "values": ["pc"]}), dict(good, cluster="rusting")]
    passed = [(body, got) for body in others if (got := web.cluster_command(body, known))[2] is None]
    check("... and nothing else with it: another command or server, further words, other options", not passed, passed)


def stand_in():
    """in place of "cluster run": says what it got"""
    print("GOT " + json.dumps({"words": sys.argv[2:], "env": {k: v for k, v in os.environ.items() if k in ("QUANT_NAME", "CARDS", "CLUSTER_LOOK")}}))


def through_the_page(folder):
    os.environ.update(BUN_ENGINE_STATE=folder, BUN_ENGINE_POOLS=folder + "/pools.json", BUN_ENGINE_AUTOUPDATE="0",
                      BUN_ENGINE_LAUNCH="%s %s --stand-in" % (sys.executable, os.path.abspath(__file__)))
    for name in ("QUANT_NAME", "CARDS", "CLUSTER_LOOK"):
        os.environ.pop(name, None)
    server = ThreadingHTTPServer(("127.0.0.1", 0), web.handler("k" * 24))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def post(body):
        request = urllib.request.Request("http://127.0.0.1:%d/api/run" % server.server_address[1], json.dumps(body).encode(),
                                         {"Content-Type": "application/json", "X-Bun-Key": "k" * 24})
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=60) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, json.load(e)

    try:
        for kind, values, words, env in (
                ("rusting", {"pc": "me@laptop", "users": "3", "look": "10"}, ["--rusting", "me@laptop", "--users", "3"], {"CLUSTER_LOOK": "10"}),
                ("deepseek", {"pc": "me@laptop", "layers": "8"}, ["--deepseek", "me@laptop", "--layers", "8"], {}),
                ("llama", {"quant": "UD-IQ2_S", "boards": "0", "draft": "mtp", "users": "2", "port": "8123"}, ["--llama", "--users", "2", "--mtp"], {"QUANT_NAME": "UD-IQ2_S", "CARDS": "0"})):
            code, got = post({"command": ["start"], "args": ["cluster"], "options": {"dry-run": True}, "cluster": {"kind": kind, "values": values}})
            said = next((json.loads(x[4:]) for x in got.get("output", "").splitlines() if x.startswith("GOT ")), None)
            arrived = said and said["words"]
            ok = code == 200 and arrived and arrived[:2] == ["cluster", "run"] and "--dry-run" in arrived and "--port" in arrived and all(w in arrived for w in words) and said["env"] == env
            check("the page: a check of %s reaches \"cluster run\" with its words and variables" % kind, ok, (code, got, said))
            check("... and the page says the line for a terminal, with the variables", all("%s=%s " % x in got.get("command", "") for x in env.items()), got)
        code, got = post({"command": ["start"], "args": ["cluster"], "cluster": {"kind": "rusting", "values": {"pc": "-oProxyCommand=id"}}})
        check("the page: a PC that is an option of ssh is refused", code == 400 and "not a possible value" in got["error"], got)
        check("... and nothing was written down as running", not os.path.exists(folder + "/cluster.json"))
    finally:
        server.shutdown()


def main():
    kinds = json.loads(json.dumps(S.cluster_start_table()))  # as "help --json" hands it out
    complete(kinds)
    taken(kinds)
    refused_values(kinds)
    refused_requests(web.table())
    with tempfile.TemporaryDirectory() as folder:
        through_the_page(folder)
    print("all passed" if not bad else "%d failed" % bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stand-in"]:
        stand_in()
    else:
        main()
