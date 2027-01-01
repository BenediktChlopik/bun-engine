"""bin/bun-engine freellm: free tiers of providers on the internet behind a proxy on this PC (#144, scripts/tools/freellm.py). Off until a provider is switched
on and has a key; what is asked there leaves this PC. No command here is a button of the web page's tables: the page has a tab of its own for them."""

import getpass
import json
import re
import subprocess
import sys

import freellm
import ports
from cli_base import die, LAUNCH, load, path, pools_module, say, server_runs
from cli_pool import apply, config
from cli_table import arg, command, NO_WAIT, opt

LEAVES = "prompts, code, file contents and tool results that are asked of FreeLLM may go to it"


def told(run):
    """what freellm.py refuses is said in its words"""
    def run_it(names, got, extra):
        try:
            return run(names, got, extra)
        except freellm.Wrong as e:
            die(str(e))
    return run_it


def server_state():
    if not server_runs("freellm"):
        return {"state": "off", "port": ports.FREELLM}
    return {"state": "running", "port": load("freellm")["port"]}


def entry():
    """the cluster's entry of FreeLLM, or None"""
    return next((dict(p, name=n) for n, p in config()["pools"].items() if p.get("external") == "freellm"), None)


def overview():
    """what "freellm --json" gives the web page: nothing secret"""
    on, said, server = freellm.consented(), freellm.last_words(path("freellm", "log")), server_state()
    rests = freellm.resting(path("freellm", "log")) if server["state"] == "running" else {}
    return {"built": freellm.built(), "server": server, "cluster": entry(), "usage": freellm.usage(),
            "providers": [{"id": n, "title": p["title"], "host": p["url"].split("/")[2], "keys": p["keys"], "note": p["note"], "on": on.get(n),
                           "cost": p["cost"], "says": p["says"], "terms": p["terms"],
                           "key": bool(freellm.key(n)), "saved": saved(n), "last": said.get(n, ""),
                           "rests": rests.get(n, "")} for n, p in freellm.PROVIDERS.items()],
            "most": freellm.MOST, "terms_read": freellm.TERMS_READ}


def saved(name):
    """the keys of a provider as the page and the status may know them: label and what the last check said, never the key"""
    return [{"label": k["label"], "checked": dict(zip(("ok", "at", "said"), k["checked"])) if k["checked"] else None} for k in freellm.keys(name)]


@command("freellm", "free models of providers on the internet, as one more server: what is on, and which providers have a key. Off until you switch one on",
         options=[opt("json", label="for programs")], web=False)
@told
def show(names, got, extra):
    info = overview()
    if "json" in got:
        return print(json.dumps(info))
    say("FreeLLM : requests to it LEAVE THIS PC. Proxy: %s, server: %s" % ({"ok": "built", "old": "to be built again", "missing": "not built"}[info["built"]],
                                                                       info["server"]["state"]))
    for p in info["providers"]:
        say("  %-12s %-4s key %-4s %s%s" % (p["id"], "on" if p["on"] else "off", "yes" if p["key"] else "no", p["host"], "  (%s)" % p["note"] if p["note"] else ""))
        for k in p["saved"] if len(p["saved"]) > 1 or any(k["checked"] for k in p["saved"]) else ():
            c = k["checked"]
            say("               key \"%s\": %s" % (k["label"], "checked %s, %s" % (c["at"], c["said"]) if c else "not checked"))
        for word in ("rests", "last"):
            if p[word]:
                say("               %s: %s" % (word, p[word]))
    c = info["cluster"]
    say("cluster : %s" % ("model \"%s\", %s chats at once%s%s" % (c["name"], c.get("chats", 1), ", for " + ", ".join(c["for"]) if c.get("for") else "",
                                                               ", waits up to %d s" % c["wait"] if c.get("wait") else "") if c else "not in it"))
    say("use     : bin/bun-engine freellm build | on PROVIDER | key PROVIDER | start freellm | freellm cluster   (docs/freellm.md)")


@command("freellm build", "compile the proxy (third_party/freellm-proxy with our patches); needs Go", web=False)
@told
def build(names, got, extra):
    freellm.build(say)


def again():
    """a running proxy read what is switched on and the keys when it started: anew with what holds now, or not at all"""
    if not server_runs("freellm"):
        return
    port = load("freellm")["port"]
    subprocess.run(LAUNCH + ["stop", "freellm"], stdin=subprocess.DEVNULL)
    if freellm.ready() and freellm.built() == "ok":
        subprocess.run(LAUNCH + ["start", "freellm", "--port", str(port), "--no-wait"], stdin=subprocess.DEVNULL)
    else:
        say("freellm : no provider is left that is switched on and has a key: it stays stopped")


@command("freellm on", "switch a provider on: from then on what you ask FreeLLM may go to it", args=[arg("PROVIDER")], web=False)
@told
def switch_on(names, got, extra):
    p = freellm.known(names[0])
    freellm.switch(names[0], True)
    say("on      : %s. From now on %s (%s).%s" % (p["title"], LEAVES, p["url"].split("/")[2], "\nnote    : " + p["note"] if p["note"] else ""))
    say("cost    : %s" % p["cost"])
    say("terms   : %s. Read on %s, short and not legal advice: read them yourself. %s" % (p["says"], freellm.TERMS_READ, " ".join(p["terms"])))
    if not freellm.key(names[0]):
        say("key     : none yet: bin/bun-engine freellm key %s (one of your own: %s)" % (names[0], p["keys"]))
    again()


@command("freellm off", "switch a provider off: nothing goes to it any more", args=[arg("PROVIDER")], web=False)
@told
def switch_off(names, got, extra):
    freellm.switch(names[0], False)
    say("off     : %s" % freellm.PROVIDERS[names[0]]["title"])
    again()


SEVERAL = ("Limits hold per account. Save only keys that are yours to use: several keys of one account, own keys of several people, paid keys. Several free "
           "accounts of one person to multiply a limit break the terms of many providers and can get them all closed")


def key_words(extra):
    """(provider, label, remove?) of the words behind "freellm key"; whatever else stands there is not repeated: it may be a key"""
    rest, label, remove = list(extra[1:]), "", False
    while rest:
        word = rest.pop(0)
        if word == "--remove" and not remove:
            remove = True
        elif word == "--label" and rest and not label:
            label = rest.pop(0)
        elif word.startswith("--label=") and not label:
            label = word[len("--label="):]
        else:
            rest = None
            break
    if not extra or rest is None or extra[0].startswith("-"):
        die("usage: bun-engine freellm key PROVIDER [--label NAME] [--remove]. A key does not go on the command line, where the shell's history and the process "
            "list show it. If that was your key, revoke it at the provider and make a new one")
    return extra[0], label, remove


@command("freellm key", "save your own key of a provider (asked for, or read from a pipe), or --remove it. One is the normal case; --label NAME adds or names "
         "a further one", extra="all", web=False)
@told
def key(names, got, extra):
    name, label, remove = key_words(extra)
    p = freellm.known(name)
    if remove:
        gone = freellm.remove_key(name, label)
        say("removed : the key \"%s\" of %s" % (gone, p["title"]) if gone else "removed : %s had no key" % p["title"])
    else:
        label = freellm.a_label(label) if label.strip() else ""
        text = getpass.getpass("key of %s (%s), it is not shown: " % (p["title"], p["keys"])) if sys.stdin.isatty() else sys.stdin.read(2000)
        label = freellm.save_key(name, text, label)
        count = len(freellm.keys(name))
        say("saved   : the key \"%s\" of %s, for you alone to read%s" % (label, p["title"], " (%d keys now; the proxy goes on to the next one when one is refused "
                                                                         "or over its limit)" % count if count > 1 else ""))
        if count > 1:
            say("note    : %s." % SEVERAL)
    again()


@command("freellm check", "ask a provider that is switched on whether it answers with your keys (sends the key and nothing else)", args=[arg("PROVIDER")],
         options=[opt("label", "NAME", "Only the key with this label")], web=False)
@told
def check(names, got, extra):
    ok, message = freellm.check(names[0], got.get("label", ""))
    for line in message.split("\n"):
        say("check   : %s" % line)
    if not ok:
        sys.exit(1)


def people_of(text):
    names = [x.strip() for x in text.split(",") if x.strip()]
    known = set(pools_module().users.load_keys().values())
    if set(names) - known:
        die("no key for %s: bin/bun-engine users add NAME" % ", ".join(sorted(set(names) - known)))
    return names


@command("freellm cluster", "put FreeLLM into the cluster as the model \"freellm\", so that several chats and agents can ask it at once; --remove takes it out",
         options=[opt("chats", "N", "Chats at once, 1 to 8", hint="4"), opt("for", "NAMES", "With keys (users add): who may use it", hint="me"),
                  opt("wait", "SECONDS", "On 503 with Retry-After: wait up to this long for a request and ask again, 0 to 600 (0: pass the error on)", hint="0"),
                  opt("remove", label="take it out"), NO_WAIT], web=False)
@told
def to_cluster(names, got, extra):
    cfg, old = config(), entry()
    if "remove" in got:
        if not old:
            return say("cluster : FreeLLM is not in it")
        del cfg["pools"][old["name"]]
        say("removed : model %s" % old["name"])
        return apply(cfg, waits="no-wait" not in got)
    if not freellm.ready():
        die("no provider is switched on that has a key: bin/bun-engine freellm")
    if not old and "freellm" in cfg["pools"]:
        die("the cluster has a model \"freellm\" already: rename or remove it first")
    chats = got.get("chats", str((old or {}).get("chats", 4)))
    if chats not in [str(n) for n in range(1, 9)]:
        die("--chats is 1 to 8")
    people = people_of(got["for"]) if "for" in got else (old or {}).get("for", [])
    wait = got.get("wait", str((old or {}).get("wait", 0)))
    if not re.fullmatch(r"\d{1,3}", wait) or int(wait) > 600:
        die("--wait is 0 to 600 seconds")
    port = load("freellm")["port"] if server_runs("freellm") else ports.FREELLM
    freellm.token()
    name = old["name"] if old else "freellm"
    cfg["pools"][name] = {"url": "http://127.0.0.1:%d" % port, "external": "freellm", "model": "auto", "chats": int(chats), **({"for": people} if people else {}),
                          **({"wait": int(wait)} if int(wait) else {})}
    say("added   : model %s, %s chats at once. A request or an agent has to name it: it is never the model by itself. Its answers come from the internet" % (name, chats))
    if pools_module().users.load_keys() and not people:
        say("note    : this cluster asks for keys, so nobody can use it yet: bin/bun-engine freellm cluster --for NAME")
    if not server_runs("freellm"):
        say("note    : the proxy does not run: bin/bun-engine start freellm")
    apply(cfg, waits="no-wait" not in got)


@command("freellm run", "the proxy in this terminal (\"start freellm\" runs it in the background)", options=[opt("port", "N", "port")], web=False)
@told
def run(names, got, extra):
    port = got.get("port", str(ports.FREELLM))
    if not port.isdigit() or not 0 < int(port) < 65536:
        die("--port wants a number")
    sys.exit(freellm.serve(int(port)))
