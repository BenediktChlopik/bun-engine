"""bin/bun-engine: "cluster judge", Claude Confidence (scripts/pool/pools_judge.py, issue #138) and Claude as a chat model: what the command line and the web page's page "Claude" show and set.
The pool itself takes the answers; a check or an answer asked for here is made by this process."""

import json
import os
import re
import time

import pools_claude_chat as claude_chat
import pools_judge as judge
import pools_judge_call as ask
import pools_judge_capture as capture
import users
from cli_base import die, say

DOC = "https://github.com/BenediktChlopik/bun-engine/blob/main/docs/pools.md#claude-confidence"
WAYS = {"abo": "your Claude subscription, through your own \"claude -p\"; only your own requests",
        "api": "the Anthropic API with your key, paid per token; requests of ALL people who use the pool"}
SENDS = {"abo": "Sent to Anthropic: an excerpt of one of YOUR requests and its answer (your question, tool calls and results, the answer; no system prompt, no history). "
                "With usage credits switched on in your account, use over the limit can cost money. "
                "Answers of the cluster are taken only if it has keys (users add NAME), yours is named (owner NAME) and the request brought it.",
         "api": "Sent to Anthropic: excerpts of requests and answers of EVERYBODY who uses this pool, also of other people. Use this only if you may pass their text on "
                "(API terms: you need the rights to what you submit). Costs money."}
SHARE_NOTE = ("At most 1 % of a usage window a day. \"claude -p /usage\" shows whole percents of the whole account, so a single check cannot be measured reliably: "
              "no automatic checks, and the button stops once a window was seen to move during our calls. A coarse guard, not a guarantee.")
NUMBERS = ("every", "per_day", "usd_month", "day_tokens", "month_tokens", "chat_per_day", "chat_usd_month")
CHAT_SENDS = {"abo": "claude-abo: what you type there (the whole conversation) goes to Anthropic through your own \"claude -p\"; it answers you alone and uses your subscription.",
              "api": "claude-api (and claude-api-opus-5-6 and so on, one name a model): the whole conversation goes to Anthropic with your API key and costs money. Everybody who may use your pool can choose it, until the chat's cost limit."}


def info():
    """for the page and "status": settings, what can be checked, what was checked and what it took. The key itself is never in it"""
    judge.purge()
    cfg, keys, calls = judge.config(), users.load_keys(), judge.ledger()
    try:
        key = bool(ask.api_key())
    except ask.Failed:
        key = False
    mine = lambda c: {"id": c["id"], "at": c.get("at"), "request": c.get("request"), "model_local": c.get("model_local"), "question": c["parts"]["question"][:100],
                      "refused": judge.may_send(c, cfg, keys)}
    return {"config": cfg, "way": WAYS[cfg["route"]], "sends": SENDS[cfg["route"]], "key": key, "key_file": judge.home() + "/api-key", "claude": bool(ask.claude_program()),
            "people": sorted(keys.values()), "share_note": SHARE_NOTE, "usage": judge.state().get("usage"), "taken": judge.share_taken(calls),
            "paused": judge.over(cfg, calls, 0), "sums": judge.sums(calls), "prices_of": judge.PRICES_OF, "prices": {m: [p[0], p[3]] for m, p in judge.PRICES.items()}, "candidates": [mine(c) for c in judge.kept("candidates")],
            "checks": [dict({k: c.get(k) for k in ("id", "at", "kind", "why", "route", "model", "cli", "request", "state", "tokens", "usd", "verdict", "reply", "sent", "error")},
                            refused=judge.may_send(c, cfg, keys)) for c in judge.kept("checks")[:20]],
            "url": DOC, "chat_sends": CHAT_SENDS, "chat": judge.summed([c for c in calls if c.get("kind") == "chat" and time.strftime("%Y-%m", time.localtime(c["at"])) == time.strftime("%Y-%m")])}


def words():
    """one line for "status" and the top of the list"""
    cfg = judge.config()
    if not cfg["on"]:
        return "off"
    got = judge.sums()["today"]
    return "on, way %s, automatic %s; today %d calls, %d tokens" % (cfg["route"], "every %d" % cfg["every"] if cfg["auto"] else "off", got["calls"],
                                                                     got["input"] + got["cache_write"] + got["cache_read"] + got["output"])


def tokens_words(s):
    return "%d calls (%d failed, %d with unknown tokens): in %d, cache write %d, cache read %d, out %d%s" % (
        s["calls"], s["failed"], s["unknown"], s["input"], s["cache_write"], s["cache_read"], s["output"], ", %.6f $ by list price" % s["usd"] if s["usd"] else "")


def overview(as_json=False):
    got = info()
    if as_json:
        return say(json.dumps(got))
    cfg = got["config"]
    say("Claude Confidence: %s" % words())
    say("way     : %s: %s" % (cfg["route"], got["way"]))
    if cfg["also"] or cfg["not_agents"]:
        say("checks  : also on %s; never looked at: agents %s" % (cfg["also"] or "nothing else", cfg["not_agents"] or "none"))
    say("limits  : %d calls a day; %.2f $ a month (API); tokens a day %s, a month %s" % (cfg["per_day"], cfg["usd_month"], cfg["day_tokens"] or "no limit", cfg["month_tokens"] or "no limit"))
    say("models  : check %s, Claude's answer %s, chat %s" % (cfg["check_model"] if cfg["route"] == "api" else judge.CHECK_MODEL, cfg["answer_model"], cfg["chat_model"]))
    say("          by name in the pool: claude-api%s" % "".join(", " + n for n, (_, m) in claude_chat.MODELS.items() if m))
    if cfg["route"] == "abo":
        say("          %s" % SHARE_NOTE)
        if got["usage"]:
            say("usage   : %s (read %s)" % (", ".join("%s %d %%" % x for x in got["usage"]["windows"].items()), time.strftime("%Y-%m-%d %H:%M", time.localtime(got["usage"]["at"]))))
    if got["paused"]:
        say("stopped : %s" % got["paused"])
    for span in ("today", "month"):
        say("%-8s: %s" % (span, tokens_words(got["sums"][span])))
    for group in ("by_model", "by_route", "by_why", "by_agent"):
        for name, s in got["sums"][group].items():
            say("  %s %s: %s" % (group[3:], name, tokens_words(s)))
    say("chat    : claude-abo %s, claude-api %s; this month %s" % ("on" if cfg["chat_abo"] else "off", "on" if cfg["chat_api"] else "off", tokens_words(got["chat"])))
    for c in got["candidates"]:
        say("answer  : %s  #%s %s: %s" % (c["id"], c["request"], c["model_local"], " ".join(shown(c["question"]).split())))
    for c in judge.kept("checks")[:10]:
        say("check   : %s  #%s %s" % (c["id"], c.get("request"), capture.line(c, c.get("error"))))


def shown(text):
    """text of a chat or of a model for the terminal: without control characters"""
    return "".join(c if c == "\n" or c.isprintable() else " " for c in str(text))


def switch(on):
    judge.save_config(on=on)
    if not on:
        judge.drop("candidates")
        return say("off     : nothing is kept or sent; what was sent before stays readable until it is %d days old" % judge.KEEP_DAYS)
    cfg = judge.config()
    say("on      : way %s: %s\n%s" % (cfg["route"], WAYS[cfg["route"]], SENDS[cfg["route"]]))
    say("The pool keeps its last %d answers of this kind on this PC for the button (a running pool takes them from now on)." % judge.CANDIDATES)


def set_value(action, values):
    value = values[0] if values else ""
    if action == "auto" and value in ("on", "off"):
        if value == "on" and judge.config()["route"] != "api":
            die(judge.NO_AUTO)
        judge.save_config(auto=value == "on")
    elif action == "also" and (value == "off" or value and set(value.split(",")) <= set(judge.SIGNS)):
        judge.save_config(also="" if value == "off" else value)
        if value != "off":
            say("also    : with automatic checks on (API only), an answer with this is checked too: %s. The limits of the day and month stay." % value)
    elif action == "skip" and re.fullmatch(r"[^\s/:?#%,]{1,64}(,[^\s/:?#%,]{1,64})*", value):  # any name that an agent can have (pools_agents.py)
        judge.save_config(not_agents="" if value == "off" else value)
    elif action == "route" and value in judge.ROUTES:
        judge.save_config(route=value, auto=False)  # a new way starts without automatic checks
        judge.drop("candidates")
        say("way     : %s: %s\n%s" % (value, WAYS[value], SENDS[value]))
    elif action == "owner" and (not value or value in users.load_keys().values()):
        judge.save_config(owner=value)
    elif action == "chat" and len(values) == 2 and value in judge.ROUTES and values[1] in ("on", "off"):
        judge.save_config(**{"chat_" + value: values[1] == "on"})
        if values[1] == "on":
            say(CHAT_SENDS[value])
    elif action == "set" and len(values) == 2 and values[0] in NUMBERS:
        try:
            number = float(values[1]) if values[0].endswith("usd_month") else int(values[1])
        except ValueError:
            die("%s needs a number" % values[0])
        if not 0 <= number < 10**12:
            die("%s needs a number from 0 on" % values[0])
        judge.save_config(**{values[0]: number})
    elif action == "set" and len(values) == 2 and values[0] in judge.MODEL_KEYS and values[1] in judge.PRICES:
        judge.save_config(**{values[0]: values[1]})
    else:
        die("cluster judge auto on|off | also %s|off | skip AGENT,AGENT|off | route abo|api | owner [NAME of a key] | chat abo|api on|off | set %s NUMBER | set %s %s"
            % (",".join(judge.SIGNS), "|".join(NUMBERS), "|".join(judge.MODEL_KEYS), "|".join(judge.PRICES)))
    say("saved")


def run_call(kind, ident):
    item = judge.load("candidates" if kind == "check" else "checks", ident)
    if not item:
        die("there is no such %s. See: bun-engine cluster judge" % ("answer to check" if kind == "check" else "check"))
    record, why = ask.call(kind, item, "button")
    if not record:
        die("not sent: %s" % why)
    say(capture.line(record, why))
    if record.get("error"):
        die(shown(record["error"]))
    got = record.get("verdict")
    say(shown("reason  : %s" % got["grund"] if got else record.get("reply", "")))


def preview(ident):
    """what a check of this answer would send, without sending it"""
    item = judge.load("candidates", ident)
    if not item:
        die("there is no such answer")
    say("refused : %s" % judge.may_send(item, judge.config(), users.load_keys()) if judge.may_send(item, judge.config(), users.load_keys()) else "would send:")
    say(shown(ask.prompt("check", judge.excerpt(item["parts"], users.load_keys()))))


def chat(way, text):
    """one turn of a chat for the web page (or a script): the conversation comes as JSON on the standard input. The one who runs this is the owner"""
    if way not in judge.ROUTES:
        die("claude-chat abo|api")
    try:
        body = {"messages": json.loads(text)}
        reply, entry = claude_chat.reply_to(way, body)
    except ValueError:
        die("the conversation: JSON, a list of {\"role\", \"content\"}")
    except claude_chat.Refused as e:
        die(shown(e))
    say(json.dumps({"reply": reply, "tokens": entry["tokens"], "usd": entry["usd"]}))


def act(words_given):
    action, values = (words_given[0], words_given[1:]) if words_given else ("status", [])
    ident = values[0] if values else "latest"
    judge.purge()
    if action == "status":
        overview()
    elif action in ("on", "off"):
        switch(action == "on")
    elif action in ("auto", "also", "skip", "route", "owner", "set", "chat"):
        set_value(action, values)
    elif action in ("check", "answer"):
        run_call(action, ident)
    elif action == "preview":
        preview(ident)
    elif action == "show":
        item = judge.load("checks", ident)
        say(shown("sent:\n%s\n\nanswer:\n%s" % (item["sent"], item.get("reply") or json.dumps(item.get("verdict"), ensure_ascii=False))) if item else "there is no such check")
    elif action == "usage":
        try:
            say("usage   : %s" % ", ".join("%s %d %%" % x for x in ask.usage_windows().items()))
        except ask.Failed as e:
            die(str(e))
    elif action == "resume":
        judge.save_state(paused_until=0)
        say("the pause is ended; the limits stay")
    else:
        die("cluster judge on|off|status|auto|route|owner|set|preview|check|answer|show|usage|resume")
