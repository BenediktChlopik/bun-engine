"""The pool, Claude Confidence (issue #138): now and then Claude looks at what a local model answered and gives a verdict. Off unless "cluster judge on".
This part: the settings, what is kept on the disk, who may be sent where, the excerpt and the limits. pools_judge_call.py asks Claude,
pools_judge_capture.py takes the finished answers of the pool.

Two ways, chosen by the owner and never changed by itself: "abo" is the owner's own "claude -p" and gets only the owner's own requests (the rule of the
subscription); "api" is the Anthropic API with the owner's key and gets the requests of everybody. may_send() is the one gate, asked right before a text leaves.

The subscription has a limit of its own: at most 1 % of a usage window a day. "claude -p /usage" shows whole percents of the whole account only, so what one
call took cannot be measured reliably: there are no automatic checks on that way, and the button stops once a window was seen to move by 1 % during our calls.

runs/judge/ (0700, files 0600): config.json, state.json, api-key (written by the user), candidates/ (the last answers, for the button), checks/ (the sent text
and what came back; both deleted after KEEP_DAYS), ledger.jsonl (every call with its tokens, no text of a chat)."""

import contextlib
import fcntl
import ipaddress
import json
import os
import re
import secrets
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KEEP_DAYS = 7
CANDIDATES = 10
ROUTES = ("abo", "api")
SIGNS = ("length", "tool", "loop")  # an answer cut at its length limit, a tool call that cannot be run, the same text over and over (pools_judge_capture.py)
DEFAULTS = {"on": False, "auto": False, "route": "abo", "owner": "", "every": 50, "per_day": 20, "usd_month": 1.0, "day_tokens": 0, "month_tokens": 0,
            "check_model": "claude-haiku-5-5", "answer_model": "claude-sonnet-5-6",
            # "also": occasions (SIGNS, by commas) on which an automatic check is made besides every Nth; "not_agents": agents whose answers are never looked at
            "also": "", "not_agents": "",
            # Claude as a chat model (pools_claude_chat.py): off, and with limits of its own
            "chat_abo": False, "chat_api": False, "chat_usd_month": 1.0, "chat_per_day": 50, "chat_model": "claude-sonnet-5-6"}
CHECK_MODEL = "claude-haiku-5-5"
SHARE = 1  # percent of a usage window of the subscription that a day's calls may be seen to take
NO_AUTO = ("with the subscription there are no automatic checks: the share of its limit that a check takes cannot be measured reliably "
           "(\"claude -p /usage\" shows whole percents of the whole account)")
# the models that can be chosen, and their list price in USD per million tokens: input, cache write, cache read, output. Global routing, no fast mode.
# platform.claude.com/docs/en/about-claude/pricing and .../models/overview, read on 2027-01-01. A model without a price here is never asked
PRICES = {"claude-haiku-5-5": (0.10, 0.125, 0.01, 0.50), "claude-sonnet-5-6": (2.0, 2.5, 0.10, 10.0),
          "claude-opus-5-6": (4.0, 5.0, 0.20, 20.0), "claude-fable-5-2": (8.0, 10.0, 0.20, 40.0)}
LONG = {"claude-haiku-5-5": (0.50, 0.625, 0.05, 2.50)}  # for a request whose prompt (cache reads and writes too) is over LONG_FROM tokens
LONG_FROM = 100_000
MODEL_KEYS = ("check_model", "answer_model", "chat_model")
PRICES_OF = "2027-01-01"
PARTS = (("question", 2500), ("context", 2500), ("answer", 3000))  # characters: together about 2,000 tokens
SECRETS = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)|\b(?:sk|rk)-[\w-]{16,}|\bgh[pousr]_\w{20,}|\bgithub_pat_\w{20,}|"
                     r"\bhf_\w{20,}|\bAKIA[0-9A-Z]{16}\b|\bAIza[\w-]{30,}|\bxox[abpr]-[\w-]{10,}|\beyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{5,}|(?<=Bearer )[\w.~+/-]{12,}=*", re.S)
ASSIGNED = re.compile(r"(?i)((?:password|passwd|secret|api[_-]?key|access[_-]?key|token)[\"']?\s*[:=]\s*[\"']?)([^\s\"',;]{6,})")
IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
ID = re.compile(r"\d{8,}-[0-9a-f]{8}")


def home():
    return os.environ.get("BUN_ENGINE_JUDGE") or ROOT + "/runs/judge"


def folder(name=""):
    for path in (home(), os.path.join(home(), name)):
        os.makedirs(path, mode=0o700, exist_ok=True)
        os.chmod(path, 0o700)
    return os.path.join(home(), name)


def write(path, value):
    tmp = path + ".new%d" % os.getpid()
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        json.dump(value, f)
    os.replace(tmp, path)


def read(path, otherwise=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return otherwise


@contextlib.contextmanager
def locked(name="lock"):
    """the pool and the command line write the same files"""
    with open(os.open(folder() + "/" + name, os.O_WRONLY | os.O_CREAT, 0o600), "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def config():
    """the settings; a file that cannot be read or holds nonsense leaves the feature off"""
    said = read(home() + "/config.json", {})
    got = dict(DEFAULTS)
    for key, usual in DEFAULTS.items():
        value = said.get(key, usual) if isinstance(said, dict) else usual
        fits = isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0 if type(usual) in (int, float) else type(value) is type(usual)
        got[key] = value if fits else usual
    if got["route"] not in ROUTES or any(got[k] not in PRICES for k in MODEL_KEYS):
        got.update({k: DEFAULTS[k] for k in MODEL_KEYS}, on=False, auto=False, route="abo", chat_abo=False, chat_api=False)
    got["auto"] = got["auto"] and got["route"] == "api"
    return got


def save_config(**changes):
    with locked():
        write(home() + "/config.json", dict(config(), **changes))


def state():
    return read(home() + "/state.json", {}) or {}


def save_state(**changes):
    with locked():
        write(home() + "/state.json", dict(state(), **changes))


# ---- who may be sent where

def loopback(address):
    try:
        a = ipaddress.ip_address(address)
    except ValueError:
        return False
    return (getattr(a, "ipv4_mapped", None) or a).is_loopback


def may_send(item, cfg, keys):
    """None: this text may go the way that is set; else why not. item: {"local": a program of this PC asked, "person": whose pool key it brought,
    "later": a task for a quiet time}. keys: {key: name} of the pool. The api way takes everybody's; the abo way only what is surely the owner's"""
    if cfg["route"] == "api":
        return None
    if not item.get("local"):
        return "subscription: the request did not come from a program on this PC"
    if item.get("later"):
        return "subscription: a task for later can be anybody's"
    if not keys:  # a tunnel or a reverse proxy looks like a program on this PC: without keys nobody can be told apart
        return "subscription: the pool has no keys, so nobody is surely the owner (bun-engine users add NAME, cluster judge owner NAME)"
    if not cfg["owner"]:
        return "subscription: no owner is named (cluster judge owner NAME)"
    if item.get("person") != cfg["owner"]:
        return "subscription: the request is not the owner's"
    return None


# ---- the excerpt

def clean(text, keys=()):
    for key in keys:
        text = text.replace(key, "(key)")
    text = SECRETS.sub("(secret)", text)
    return IPV4.sub("(address)", ASSIGNED.sub(r"\1(secret)", text))


def cut(text, most):
    if len(text) <= most:
        return text
    half = (most - 40) // 2
    return "%s\n[... %d characters cut ...]\n%s" % (text[:half], len(text) - 2 * half, text[-half:])


def excerpt(parts, keys=()):
    """{"question", "context", "answer"}: redacted and capped. Redacted first, so that a cut cannot leave half a secret"""
    return {name: cut(clean(str(parts.get(name) or ""), keys), most) for name, most in PARTS}


# ---- candidates and checks: files with text, deleted after KEEP_DAYS

def new_id():
    return "%d-%s" % (int(time.time() * 1000), secrets.token_hex(4))


def kept(kind):
    """the records of "candidates" or "checks", newest first"""
    try:
        names = sorted(os.listdir(os.path.join(home(), kind)), reverse=True)
    except OSError:
        return []
    return [x for x in (read(os.path.join(home(), kind, n)) for n in names if n.endswith(".json")) if x]


def load(kind, ident):
    """one record by its id, or "latest"; None if there is none"""
    if ident in ("", "latest"):
        all_of = kept(kind)
        return all_of[0] if all_of else None
    return read(os.path.join(home(), kind, ident + ".json")) if ID.fullmatch(ident) else None


def store(kind, record):
    write(os.path.join(folder(kind), record["id"] + ".json"), record)


def drop(kind, keep=0, older=0):
    """removes all but the newest `keep` records, and those from before `older`"""
    try:
        names = sorted((n for n in os.listdir(os.path.join(home(), kind))), reverse=True)
    except OSError:
        return
    for i, name in enumerate(names):
        stamp = name.split("-")[0]
        if i >= keep or not stamp.isdigit() or int(stamp) / 1000 < older:
            with contextlib.suppress(OSError):
                os.remove(os.path.join(home(), kind, name))


def purge():
    if os.path.isdir(home()):
        old = time.time() - KEEP_DAYS * 86400
        drop("candidates", CANDIDATES, old)
        drop("checks", 10**9, old)


# ---- the book of tokens, and the limits

def ledger():
    """every call, oldest first: what was written when it started, and over that what came of it"""
    calls = {}
    try:
        with open(home() + "/ledger.jsonl") as f:
            for line in f:
                try:
                    got = json.loads(line)
                    calls.setdefault(got["id"], {}).update(got)
                except (ValueError, KeyError, TypeError):
                    pass
    except OSError:
        pass
    return list(calls.values())


def note(entry):
    with open(os.open(folder() + "/ledger.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a") as f:
        f.write(json.dumps(entry) + "\n")


def tokens_of(call):
    return sum((call.get("tokens") or {}).values())


def usd_of(call):
    """what a call counts against the cost limit: its price, or what was set aside for it while the tokens are not known"""
    if call.get("route") != "api":
        return 0.0
    return call["usd"] if call.get("usd") is not None else call.get("reserved") or 0.0


def summed(calls):
    got = {"calls": len(calls), "failed": sum(c.get("state") != "ok" for c in calls), "unknown": sum(c.get("tokens") is None for c in calls)}
    for kind in ("input", "cache_write", "cache_read", "output"):
        got[kind] = sum((c.get("tokens") or {}).get(kind, 0) for c in calls)
    got["usd"] = round(sum(c.get("usd") or 0 for c in calls), 6)
    return got


def checks(calls):
    """the calls of Claude Confidence; those of a chat have limits and sums of their own"""
    return [c for c in calls if c.get("kind") != "chat"]


def today(calls, now=None):
    day = time.strftime("%Y-%m-%d", time.localtime(now))
    return [c for c in calls if time.strftime("%Y-%m-%d", time.localtime(c.get("at", 0))) == day]


def share_taken(calls, now=None):
    """{usage window: percent it was seen to move during today's calls by the subscription}. The account's other use in those seconds counts too"""
    taken = {}
    for c in today(calls, now):
        before, after = c.get("before") or {}, c.get("after")
        if after is None:  # no reading after it (it still runs, or we were ended): as if it had taken the whole share
            after = {window: percent + SHARE for window, percent in before.items()}
        for window in before.keys() & after.keys():
            taken[window] = taken.get(window, 0) + max(after[window] - before[window], 0)
    return taken


def sums(calls=None, now=None):
    calls, now = checks(ledger() if calls is None else calls), time.localtime(now)
    of = lambda fmt: [c for c in calls if time.strftime(fmt, time.localtime(c.get("at", 0))) == time.strftime(fmt, now)]
    day, month = of("%Y-%m-%d"), of("%Y-%m")
    by = lambda key: {name: summed([c for c in month if (c.get(key) or "-") == name]) for name in sorted({c.get(key) or "-" for c in month})}
    return {"today": summed(day), "month": summed(month), "by_model": by("model"), "by_route": by("route"), "by_why": by("why"), "by_agent": by("agent"),
            "month_cost_counted": round(sum(map(usd_of, month)), 6)}


def over(cfg, calls, reserve, now=None):
    """None, or why no further call is made. reserve: the most that this call can cost in USD"""
    calls = checks(calls)
    paused = state()
    if paused.get("paused_until", 0) > (now or time.time()):
        return "paused until %s: %s" % (time.strftime("%Y-%m-%d %H:%M", time.localtime(paused["paused_until"])), paused.get("paused_why", "a limit"))
    got, at = sums(calls, now), time.localtime(now)
    if got["today"]["calls"] >= cfg["per_day"]:
        return "the limit of %d calls a day is reached" % cfg["per_day"]
    for span, fmt, most in (("day", "%Y-%m-%d", cfg["day_tokens"]), ("month", "%Y-%m", cfg["month_tokens"])):
        used = sum(tokens_of(c) for c in calls if time.strftime(fmt, time.localtime(c.get("at", 0))) == time.strftime(fmt, at))
        if most and used >= most:
            return "the limit of %d tokens a %s is reached" % (most, span)
    if cfg["route"] == "api" and got["month_cost_counted"] + reserve > cfg["usd_month"]:
        return "the cost limit of %.2f $ a month is reached" % cfg["usd_month"]
    if cfg["route"] == "abo":
        for window, percent in share_taken(calls, now).items():
            if percent >= SHARE:
                return "the usage window \"%s\" of the subscription moved by %d %% during today's calls (limit: %d %%)" % (window, percent, SHARE)
    return None


def price(model, tokens):
    """USD by the list price; None if the tokens are not known"""
    if tokens is None or model not in PRICES:
        return None
    long = sum(tokens.get(k, 0) for k in ("input", "cache_write", "cache_read")) > LONG_FROM
    rates = LONG.get(model, PRICES[model]) if long else PRICES[model]
    return sum(tokens.get(k, 0) * p for k, p in zip(("input", "cache_write", "cache_read", "output"), rates)) / 1e6
