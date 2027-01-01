"""Claude as a model that can be chosen for a chat (issue #138): "claude-abo" (your own "claude -p") and "claude-api" (your API key), at the pool's
OpenAI-compatible address and on the web page "Claude". "claude-api-opus-5-6" and so on choose the API's model by name. Each is off unless "cluster judge chat abo|api on". Only a request that names one of them goes
there: nothing ever falls back to Claude, and from one way to the other nothing either. No tools: Claude only writes text.

"claude-abo" answers the owner alone, by the same gate as the checks (pools_judge.may_send), and unclear means no. Its use and that of "claude-api" are
written into the same ledger as "chat" and have limits of their own: they count neither for the checks' limits nor for their 1 %."""

import json
import time

import pools_judge as judge
import pools_judge_call as ask
import users
from pools_judge_capture import origin, text_of

# name -> (way, model; None: the one that "set chat_model" names). By the API each model has a name of its own too
MODELS = {"claude-abo": ("abo", None), "claude-api": ("api", None), **{"claude-api" + m[len("claude"):]: ("api", m) for m in judge.PRICES}}
SYSTEM = ("You are Claude, asked through the user's own local chat setup. The conversation so far is given to you; answer its last message. You have no tools. "
          "Lines in [system] are the instructions of the program that asks.")
MOST_TEXT = 200_000  # characters of a whole conversation
MOST_TOKENS, USUAL_TOKENS = 8192, 2000  # of a reply by the API


class Refused(Exception):
    def __init__(self, code, text):
        super().__init__(text)
        self.code = code


def on(way):
    return judge.config()["chat_" + way]


def chosen(handler, name):
    """is this request for Claude? Only in the pool that "up" starts, by exactly this name, switched on, and no model of the pool is called so"""
    return bool(name in MODELS and handler.desk.judge and not handler.only and handler.own is None and on(MODELS[name][0]) and not handler.desk.knows(name))


def conversation(body):
    """[(role: "system" | "user" | "assistant", text)] of a request for /v1/chat/completions"""
    if body.get("tools"):
        raise Refused(400, "this connection has no tools: send the request without \"tools\", or use a local model")
    out = []
    for m in body.get("messages") if isinstance(body.get("messages"), list) else ():
        if not isinstance(m, dict):
            continue
        role = {"developer": "system", "tool": "user"}.get(m.get("role"), m.get("role"))
        if role in ("system", "user", "assistant") and (text := text_of(m.get("content"))):
            out.append((role, text))
    if not any(role == "user" for role, _ in out):
        raise Refused(400, "there is no message of a user")
    if sum(len(t) for _, t in out) > MOST_TEXT:
        raise Refused(413, "the conversation is longer than %d characters" % MOST_TEXT)
    return out


def over(cfg, way, reserve):
    """None, or why no further chat call is made"""
    paused = judge.state()
    if paused.get("paused_until", 0) > time.time():
        return "paused after a limit: %s" % paused.get("paused_why", "")
    calls = [c for c in judge.ledger() if c.get("kind") == "chat"]
    if len(judge.today(calls)) >= cfg["chat_per_day"]:
        return "the limit of %d chat calls a day is reached (cluster judge set chat_per_day N)" % cfg["chat_per_day"]
    month = time.strftime("%Y-%m")
    spent = sum(judge.usd_of(c) for c in calls if time.strftime("%Y-%m", time.localtime(c.get("at", 0))) == month)
    if way == "api" and spent + reserve > cfg["chat_usd_month"]:
        return "the chat's cost limit of %.2f $ a month is reached" % cfg["chat_usd_month"]
    return None


def by_cli(model, turns, most):
    text = "\n\n".join("[%s]\n%s" % turn for turn in turns)
    return ask.cli_reply(model, SYSTEM, text)


def by_api(model, turns, most):
    system = "\n\n".join([SYSTEM, *(t for r, t in turns if r == "system")])
    body = {"model": model, "max_tokens": most, "system": system, "messages": [{"role": r, "content": t} for r, t in turns if r != "system"]}
    if model == judge.CHECK_MODEL:
        body["thinking"] = {"type": "disabled"}
    body["output_config"] = {"effort": "low"}
    return ask.api_reply(body)


def reply_to(way, body, agent=None, model=None):
    """-> (the reply, the ledger's entry with tokens). The caller has checked who asks. model: None for the one set"""
    cfg = judge.config()
    if not cfg["chat_" + way]:
        raise Refused(403, "the chat with claude-%s is off (cluster judge chat %s on)" % (way, way))
    turns, model, asked = conversation(body), model or cfg["chat_model"], body.get("max_completion_tokens") or body.get("max_tokens")
    most = min(asked, MOST_TOKENS) if type(asked) is int and asked > 0 else USUAL_TOKENS
    reserve = judge.price(model, {"cache_write": sum(len(t.encode()) for _, t in turns) + 1500, "output": most}) if way == "api" else 0.0
    if reserve is None:
        raise Refused(400, "no price is known for %s, so the cost limit cannot be kept: nothing is sent" % model)
    with judge.locked():
        if why := over(cfg, way, reserve):
            raise Refused(429, why)
        entry = {"id": judge.new_id(), "at": time.time(), "kind": "chat", "why": "chat", "route": way, "model": model, "agent": agent,
                 "reserved": reserve, "state": "started", "tokens": None, "usd": None}
        judge.note(entry)
    try:
        reply, tokens = (by_cli if way == "abo" else by_api)(model, turns, most)
        entry.update(state="ok", tokens=tokens)
    except ask.Failed as e:
        reply = None
        entry.update(state="error", tokens=e.tokens, error=str(e))
        if e.pause:
            judge.save_state(paused_until=time.time() + e.pause, paused_why=str(e)[:200])
    if way == "api":
        entry["usd"] = judge.price(model, entry["tokens"])
    with judge.locked():
        judge.note(entry)
    if reply is None:
        raise Refused(502, entry["error"])
    return reply, entry


def openai(name, body, reply, entry):
    """the reply as /v1/chat/completions words it: (content type, bytes). A stream comes in one piece, after Claude is done"""
    t = entry["tokens"] or {}
    prompt = t.get("input", 0) + t.get("cache_write", 0) + t.get("cache_read", 0)
    usage = {"prompt_tokens": prompt, "completion_tokens": t.get("output", 0), "total_tokens": prompt + t.get("output", 0)} if entry["tokens"] else None
    head = {"id": "chatcmpl-" + entry["id"], "created": int(entry["at"]), "model": name}
    if body.get("stream") is not True:
        choice = {"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}
        return "application/json", json.dumps(dict(head, object="chat.completion", choices=[choice], usage=usage)).encode()
    head["object"] = "chat.completion.chunk"
    pieces = [dict(head, choices=[{"index": 0, "delta": {"role": "assistant", "content": reply}, "finish_reason": None}]),
              dict(head, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}])]
    if (body.get("stream_options") or {}).get("include_usage") and usage:
        pieces.append(dict(head, choices=[], usage=usage))
    return "text/event-stream", b"".join(b"data: %s\n\n" % json.dumps(p).encode() for p in pieces) + b"data: [DONE]\n\n"


def allowed(handler, way):
    """may the sender of this request use this way at all? The subscription only the owner"""
    return way == "api" or not judge.may_send(origin(handler), dict(judge.config(), route="abo"), users.load_keys())


def listed(handler):
    """the names for /v1/models"""
    return [name for name, (way, _) in MODELS.items() if on(way) and allowed(handler, way)]


def serve(handler, name, body):
    """a request of the pool that names one of these models"""
    way, model = MODELS[name]
    try:
        if handler.path.split("?")[0] != "/v1/chat/completions":
            raise Refused(404, "%s answers at /v1/chat/completions only" % name)
        if not allowed(handler, way):
            raise Refused(403, "claude-abo answers the owner of this PC only (a subscription must not be used for others)")
        reply, entry = reply_to(way, body, model=model)
    except Refused as e:
        return handler.refuse(e.code, str(e))
    t = entry["tokens"] or {}
    handler.desk.book.note("%s: done, tokens in %d, cache write %d, cache read %d, out %d" % (name, t.get("input", 0), t.get("cache_write", 0),
                           t.get("cache_read", 0), t.get("output", 0)), handler.person)
    kind, data = openai(name, body, reply, entry)
    try:
        handler.head(kind)
        handler.send(data)
    except OSError:
        pass
    except Exception as e:  # the program left: remote.ClientGone
        if type(e).__name__ != "ClientGone":
            raise
