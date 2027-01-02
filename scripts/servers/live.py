"""What a running engine does right now, in one form for "bun-engine status" and the web page: reading or writing, how far, how fast, how full the window is.

RustingStrata tells most (GET /api/stats), Strata a part (/status, /v1/status), llama.cpp the rest (/slots). An engine that tells nothing, or wants a key,
gives None. Nothing here changes anything in the engine.
"""
import json
import time
import urllib.error
import urllib.request

LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))
WAIT = 1.5  # seconds: the page asks again in two


class Silent(Exception):
    """it is there, but too busy to answer in time"""


def ask(url):
    try:
        with LOCAL.open(url, timeout=WAIT) as r:
            return json.load(r)
    except urllib.error.HTTPError:
        return None
    except (TimeoutError, urllib.error.URLError) as e:
        if isinstance(e, TimeoutError) or isinstance(getattr(e, "reason", None), TimeoutError):
            raise Silent from None
        return None
    except (OSError, ValueError):
        return None


def number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else 0


def rate(tokens, ms):
    return round(1000 * tokens / ms, 1) if tokens > 0 and ms > 0 else None


def each_of(slots):
    """one record for every chat that the engine works on right now, from its /slots: {"slot", "state": "reading" | "writing", "read": tokens of the prompt, and
    where the engine says it "to_read" (RustingStrata) or "written" (llama.cpp)}; [] if it does not say"""
    slots = slots.get("slots") if isinstance(slots, dict) else slots  # RustingStrata wraps them in an object
    out = []
    for i, x in enumerate(slots if isinstance(slots, list) else []):
        if not isinstance(x, dict) or not x.get("is_processing"):
            continue
        tokens = x.get("next_token")  # only llama.cpp has it
        written = sum(number(t.get("n_decoded")) for t in (tokens if isinstance(tokens, list) else [tokens]) if isinstance(t, dict))
        written += number(x.get("n_decoded"))  # RustingStrata (patch 72) names it for the slot itself
        read, prompt = number(x.get("n_prompt_tokens_processed")), number(x.get("n_prompt_tokens"))
        one = {"slot": x.get("id", i), "state": "writing" if written or tokens is None and 0 < prompt <= read else "reading", "read": read}
        if tokens is None:
            one["to_read"] = prompt
        out.append(dict(one, written=written) if tokens is not None or written else one)
    return out


def rusting(url):
    s = ask(url + "/api/stats")
    if not isinstance(s, dict) or "live_prompt" not in s:
        return None
    recent = [r for r in s.get("recent") or [] if isinstance(r, dict)]
    last = recent[-1] if recent else None
    got = {"state": {"reading": "reading", "generating": "writing", "loading": "loading"}.get(s.get("state"), "idle"), "ctx": number(s.get("ctx")), "chats": number(s.get("busy"))}
    if s.get("device"):
        got["card"] = str(s["device"])[:80]
    if isinstance(s.get("expert_map"), dict):  # STRATA_EXPERT_MAP (patch 121): for the page "Inside"
        got["experts"] = s["expert_map"]
    if last:
        new = number(last.get("prompt_tokens")) - number(last.get("cached_tokens"))
        got["last"] = {"read": new, "written": number(last.get("completion_tokens")), "read_rate": rate(new, number(last.get("prefill_ms"))),
                       "write_rate": rate(number(last.get("completion_tokens")), number(last.get("decode_ms")))}
        got["window"] = number(last.get("prompt_tokens")) + number(last.get("completion_tokens"))
    if got["state"] in ("reading", "writing"):
        prompt = number(s["live_prompt"])
        got.update(window=prompt + number(s.get("live_tokens")), written=number(s.get("live_tokens")))
    if got["state"] == "reading":
        # The engine says how much it has read and how long the prompt is, but not how much of it the cache already holds. If the prompt is longer than
        # the last chat was, it probably goes on with it, and only the rest is new: "about" so many. If that proves too few, or it is another chat: "up to" all of it
        known = number(last.get("prompt_tokens")) + number(last.get("completion_tokens")) if last and number(last.get("prompt_tokens")) > 0 else 0
        got.update(read=number(s.get("live_prompt_read")), read_rate=round(number(s.get("live_prefill_tok_s")), 1) or None, prompt=prompt, to_read=prompt, guess="up to " if last else "")
        if 0 < known < prompt and got["read"] <= prompt - known:
            got.update(to_read=prompt - known, guess="about ")
    if got["state"] in ("reading", "writing"):
        try:
            got["each"] = each_of(ask(url + "/slots"))
        except Silent:  # what the engine does is known; only the chats one by one are not
            pass
    return got


def strata(url):
    s = ask(url + "/status")
    if not isinstance(s, dict) or "busy" not in s:
        return None
    more = ask(url + "/v1/status") or {}
    t = more.get("last_timings") or {}
    got = {"state": "idle", "ctx": number((more.get("context") or {}).get("max_positions")), "chats": int(bool(s["busy"]))}
    if t:
        got["last"] = {"read": number(t.get("prompt_n")), "written": number(t.get("predicted_n")), "read_rate": round(number(t.get("prompt_per_second")), 1) or None,
                       "write_rate": round(number(t.get("predicted_per_second")), 1) or None}
    if s["busy"]:
        got.update(state="writing" if s.get("tokens_per_s") else "reading", window=number(s.get("prompt_tokens")))
        if s.get("tokens_per_s"):
            got["write_rate"] = s["tokens_per_s"]
        else:
            got["prompt"] = number(s.get("prompt_tokens"))
    return got


def llama(url):
    s = ask(url + "/slots")
    if not isinstance(s, list) or not all(isinstance(x, dict) for x in s) or not s:
        return None
    busy = [x for x in s if x.get("is_processing")]
    written = lambda x: sum(number(t.get("n_decoded")) for t in (x.get("next_token") if isinstance(x.get("next_token"), list) else [x.get("next_token") or {}]))
    full = max(busy or s, key=lambda x: number(x.get("n_prompt_tokens")))
    got = {"state": "idle", "ctx": number(full.get("n_ctx")), "chats": len(busy), "window": number(full.get("n_prompt_tokens"))}
    if busy:
        got.update(state="writing" if any(written(x) for x in busy) else "reading", written=sum(written(x) for x in busy), each=each_of(s))
        if got["state"] == "reading":  # it does not say how long the prompt is
            got["read"] = sum(number(x.get("n_prompt_tokens_processed")) for x in busy)
    return got


def of(url):
    """{"state": "idle" | "reading" | "writing" | "loading" | "busy", "at", "ctx", "window": tokens in it, "chats", "last": {...} "card": its name if the engine says it, and, while it reads, "read",
    "to_read", "guess": "", "about " or "up to ", "read_rate", while it writes "written" (and "write_rate" if the engine says it), and while it does either "each": the chats one by one
    (each_of), where the engine says them}, or None"""
    try:
        got = rusting(url) or strata(url) or llama(url)
    except Silent:
        got = {"state": "busy"}
    return got and dict(got, at=time.time())


def words(got):
    """one line for a terminal"""
    count = lambda n: format(int(n), ",")
    if got["state"] == "busy":
        return "busy, does not answer right now"
    text = got["state"]
    if got["state"] == "reading" and "read" in got:
        text += " %s%s" % (count(got["read"]), " of %s%s new tokens" % (got["guess"], count(got["to_read"])) if "to_read" in got else " tokens")
        if got.get("read_rate"):
            text += ", %.0f tok/s" % got["read_rate"]
            left = (got.get("to_read", 0) - got["read"]) / got["read_rate"]
            if left > 0:
                text += ", %s%s left" % (got["guess"], "%.0f s" % left if left < 90 else "%.0f min" % (left / 60))
    elif got["state"] == "writing" and "written" in got:
        text += ", %s tokens so far" % count(got["written"])
    elif got["state"] == "idle" and got.get("last"):
        rates = ["%s %.0f tok/s" % (what, got["last"][key]) for what, key in (("wrote", "write_rate"), ("read", "read_rate")) if got["last"].get(key)]
        text += "; last answer " + ", ".join(rates) if rates else ""
    if got.get("ctx") and got.get("window"):
        text += "; window %s of %s (%.0f %%)" % (count(got["window"]), count(got["ctx"]), 100 * got["window"] / got["ctx"])
    return text
