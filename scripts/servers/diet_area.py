"""diet: the vector area, which is what stands in a request because a search found it: pieces of your databases, of earlier chats (--memory) and,
in a shortened chat, passages of it. --vector-share sizes it as a part of the model's context window, and after every chat request its size is
written down: numbers only, no text of a chat or a database ("bin/bun-engine sources inserted", and the web page)."""
import http.client
import json
import os
import re
import sys
import time

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on
import diet_access  # noqa: E402
import diet_chats  # noqa: E402
import diet_sources  # noqa: E402

WEIGHTS = {"databases": 2, "passages": 2, "memory": 1}  # how the parts that are there share the area
AGAIN = 30.0  # seconds until the model is asked again for its window, after it did not tell
PIECES = re.compile(r"^--- source (.+?), ", re.M)
BLOCK = re.compile(re.escape(diet_sources.HEAD) + ".*?" + re.escape(diet_sources.END), re.S)


def told(model, headers):
    """the context window of one chat as the model's server says it (llama-server and RustingStrata: /props), or None"""
    up = model.connect()
    try:
        up.timeout = 5
        up.request("GET", model.base + "/props", None, {k: v for k, v in headers.items()
                    if k.lower() in ("authorization", "x-api-key") and k not in diet_access.connection_keys(headers)})
        r = up.getresponse()
        got = json.loads(r.read())["default_generation_settings"]["n_ctx"] if r.status == 200 else None
        return got if type(got) is int and got > 0 else None
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException):
        return None
    finally:
        up.close()


def split(area, present, fixed):
    """{part: tokens}. present: the parts that are there; fixed: {part: tokens} of those that the user set by an option of their own"""
    rest, free = max(area - sum(fixed.get(p, 0) for p in present), 0), [p for p in present if p not in fixed]
    return {p: fixed[p] if p in fixed else rest * WEIGHTS[p] // sum(WEIGHTS[x] for x in free) for p in present}


class Area:
    """share: per cent of the context window, 0: off. budget, passages: --budget and --share (None: not set by the user). given: the window by
    --context-window, 0: the model's server is asked. databases: tokens by --source-tokens or --source-window, None: not set"""

    def __init__(self, share=0, budget=16384, passages=None, given=0, databases=None):
        self.share, self.budget, self.passages, self.given, self.databases = share, budget, passages, given, databases
        self.window, self.known, self.asked, self.said = given, bool(given), 0.0, None

    def size_of_window(self, model, headers):
        if not self.known and time.monotonic() - self.asked >= AGAIN:
            got = told(model, headers)
            self.asked = time.monotonic()
            if got:
                self.window, self.known = got, True
            else:
                self.window = self.budget
        return self.window

    def apply(self, model, headers):
        """sets the sizes of the passages, the databases and the memory for the request that comes now"""
        diet, sources, memory = model.diet, model.sources, model.extras.memory
        if sources and any("share" in s for s in [*diet_sources.registry().values(), *diet_access.registry().values()]):
            sources.model_window = self.size_of_window(model, headers)
        if not self.share:
            return
        window = self.size_of_window(model, headers)
        present = ["passages"] + (["databases"] if sources and sources.on() else []) + (["memory"] if memory else [])
        base = self.budget - self.budget * (25 if self.passages is None else self.passages) // 100  # what stays for the chat itself
        fixed = {} if self.passages is None else {"passages": self.budget * self.passages // 100}
        if self.databases is not None:
            fixed["databases"] = self.databases
        parts = split(window * self.share // 100, present, fixed)
        if self.passages is None:
            if self.known:  # chat and area together never more than the window
                base = min(base, window - window * self.share // 100)
            parts["passages"] = min(parts["passages"], 3 * base)  # as --share: at most 75 per cent of the chat's budget
            diet.budget, diet.share = base + parts["passages"], parts["passages"]
        if sources:
            sources.tokens, sources.whole, sources.window = parts.get("databases", sources.tokens), int(diet.budget * 3.5), int(diet.budget / 4 * 3.5)
        if memory:
            memory.tokens = parts.get("memory", diet_chats.TOKENS)
        said = "vectors : %d %% of a context window of %d tokens%s: %s" % (
            self.share, window, "" if self.known else " (NOT KNOWN: the model's server does not tell it, so --budget stands in; set it with --context-window)",
            ", ".join("%s %d" % (p, parts[p]) for p in present))
        if said != self.said:
            self.said = said
            print(said, flush=True)


# ---- what was put in

def file():
    return os.path.dirname(diet_sources.FOLDER) + "/inserted.json"


def counted(messages, passages=()):
    """numbers of what stands in the messages of a request as the model gets it; passages: the tokens of each passage of the older chat"""
    out = {"databases": [0, 0], "memory": [0, 0], "passages": [len(passages), int(sum(passages))]}
    by, known = {}, {*diet_sources.registry(), diet_chats.NAME}
    for block in BLOCK.findall(diet_sources.all_text(messages)):
        names = [n for n in PIECES.findall(block) if n in known]  # any other "name" would be text of a chat
        for n in names:
            by[n] = by.get(n, 0) + 1
        of = "memory" if names and all(n == diet_chats.NAME for n in names) else "databases"
        out[of][0] += len(names)
        out[of][1] += int(len(block) / 3.5)
    return dict({k: {"pieces": n, "tokens": t} for k, (n, t) in out.items()}, by=by)  # by: pieces of each database


def note(area, always, messages, passages=()):
    """writes the numbers of this request down; a failure does not concern the chat"""
    record = dict(counted(messages, passages), at=int(time.time()), always=always, share=area.share,
                  window=area.window if area.share else None, window_known=area.known if area.share else None)
    try:
        os.makedirs(os.path.dirname(file()), exist_ok=True)
        tmp = "%s.%d" % (file(), os.getpid())
        with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
            json.dump(record, f)
        os.replace(tmp, file())
    except OSError:
        pass


def show(argv):
    """bun-engine sources inserted [--json]"""
    try:
        with open(file()) as f:
            got = json.load(f)
    except (OSError, ValueError):
        got = None
    if argv == ["--json"]:
        return print(json.dumps(got))
    if not got:
        return print("nothing yet: the diet writes it after a chat request")
    print("last    : %s, %s" % (time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(got["at"])), "always the best hits" if got["always"] else "only near enough"))
    for part in ("databases", "memory", "passages"):
        print("%-9s: %d pieces, about %d tokens" % (part, got[part]["pieces"], got[part]["tokens"]))
    if got["share"]:
        print("area    : %d %% of a context window of %d tokens%s" % (got["share"], got["window"], "" if got["window_known"] else " (not known: assumed)"))
