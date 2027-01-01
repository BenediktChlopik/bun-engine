#!/usr/bin/env python3
"""Preserved thinking, on or off for one chat at a time, while it runs. The front door ("start door") does it; this file has the rules, and the command:

usage: bin/bun-engine preserve                     the chats that came through the door lately, and what holds for each
       bin/bun-engine preserve on|off|auto [N]     for chat N of that list; without N the latest one
       ... [--door http://127.0.0.1:8092]

Or in the chat itself, in any program, as a message of its own or as the first or last line of one:

       #preserve on       the model goes on seeing its thinking of earlier turns
       #preserve off      with each new message of yours the thinking of the turns before it leaves the chat; that saves room in the window
       #preserve auto     as without a setting: what the program or the server wants
       #preserve          what holds now?

The door takes these lines out, so the model never sees them, and answers a message with nothing else in it by itself. The last word counts, whether it was said in the
chat or here. A line in the chat belongs to the chat: it holds after every restart, in a copy of the chat too. What was set with the command is kept in runs/door/.

What makes a chat the same one: the session number that some programs send, else its first message. Two chats that begin with the same words then share what the command sets
(a line in the chat still counts for its own chat only).
It is not the switch for thinking as such: the model thinks as before, and the turn it is working on always keeps its thinking.
A switch in the middle of a chat makes the engine read part of the chat again, once."""
import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import live  # noqa: E402
import ports  # noqa: E402
import users  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FILE = os.environ.get("BUN_ENGINE_PRESERVE") or ROOT + "/runs/door/preserve.json"
STATES = ("on", "off", "auto")
CHAT, MESSAGES, COUNT = "/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens"
PATHS = (CHAT, MESSAGES, COUNT)
LINE = re.compile(r"^[#/]preserve(?:[ \t]+(on|off|auto))?[ \t]*$", re.I)
SAID = "[door] preserved thinking: "  # how the door's own answers begin; that is how it finds them again in the next request
REMINDER = "<system-reminder>"  # what a coding agent adds to a message of yours, in a part of its own
SESSION = ("x-claude-code-session-id", "x-session-id", "x-session-affinity", "x-opencode-session", "x-conversation-id")
MOST = 200  # chats that are remembered


def texts(message):
    """[(text, function that puts another text there)] of what a person typed: not the results of tools, which come as user messages too"""
    content = message.get("content")
    if isinstance(content, str):
        return [(content, lambda t: message.update(content=t))]
    parts = [p for p in content if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str)] if isinstance(content, list) else []
    return [(p["text"], lambda t, p=p: p.update(text=t)) for p in parts if not p["text"].lstrip().startswith(REMINDER)]


def cut(text):
    """(the text without its command, the command: "on", "off", "auto", "" for the question; None: there is none). Only the first and the last line count, so that a
    pasted file is not taken for one"""
    lines = text.strip().split("\n")
    for i in (-1, 0):
        if m := LINE.match(lines[i].strip()):
            del lines[i]
            return "\n".join(lines).strip("\n"), (m[1] or "").lower()
    return text, None


def is_said(message):
    """is this an answer of the door?"""
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(p.get("text") or "" for p in content if isinstance(p, dict))
    return message.get("role") == "assistant" and isinstance(content, str) and content.lstrip().startswith(SAID)


def commands(messages):
    """(the messages without commands and the door's answers, the commands in their order, does the last message want an answer of the door?)"""
    out, found, i = [], [], 0
    while i < len(messages):
        m, i = messages[i], i + 1
        if not isinstance(m, dict) or m.get("role") != "user":
            out.append(m)
            continue
        new = json.loads(json.dumps(m))
        got = [(put, *cut(text)) for text, put in texts(new)]
        said = [c for _, _, c in got if c is not None]
        if not said:
            out.append(m)
            continue
        others = isinstance(new["content"], list) and any(not isinstance(p, dict) or p.get("type") != "text" for p in new["content"])  # a picture, a tool's result
        if not others and not any(rest.strip() for _, rest, _ in got):  # nothing but the command
            if i < len(messages) and not is_said(messages[i]):
                out.append(m)  # the model answered this one, past the door: it stays what it is
                continue
            found += said
            if i == len(messages):
                return out, found, True
            i += 1
            continue
        found += said
        for put, rest, _ in got:
            put(rest)
        if isinstance(new["content"], list):
            new["content"] = [p for p in new["content"] if not (isinstance(p, dict) and p.get("type") == "text" and p.get("text") == "")]
        out.append(new)
    return out, found, False


def without_thinking(messages):
    """the thinking of every reply before the last message of the person is left out, as Qwen4's template does it. For the Messages API, in which RustingStrata does not take
    the switch, and for engines that do not know it"""
    def typed(m):
        return isinstance(m, dict) and m.get("role") == "user" and (isinstance(m.get("content"), str) or bool(texts(m)))

    last = max((i for i, m in enumerate(messages) if typed(m)), default=0)
    out = []
    for i, m in enumerate(messages):
        if i < last and isinstance(m, dict) and m.get("role") == "assistant":
            m = {k: v for k, v in m.items() if k not in ("reasoning_content", "reasoning", "reasoning_details")}
            if isinstance(m.get("content"), list):
                kept = [p for p in m["content"] if not (isinstance(p, dict) and p.get("type") in ("thinking", "redacted_thinking"))]
                m["content"] = kept or [{"type": "text", "text": ""}]
        out.append(m)
    return out


def first_words(messages):
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "user":
            return " ".join(t for t, _ in texts(m)).strip()
    return ""


def session(headers, body):
    """the number a program gives its session, "" if it gives none"""
    for name in SESSION:
        if headers.get(name):
            return headers[name]
    who = body.get("metadata").get("user_id") if isinstance(body.get("metadata"), dict) else None
    if isinstance(who, str) and "session" in who:  # Claude Code
        return who
    return next((v for v in (body.get("session_id"), body.get("conversation_id")) if isinstance(v, str) and v), "")


class Chats:
    """what is known of the chats that came through; only settings go to the disk, never a word of a chat"""

    def __init__(self, file=FILE, default="auto", keep_effort=False):
        self.file, self.default, self.lock, self.known = file, default, threading.Lock(), {}
        self.keep_effort, self.efforts = keep_effort, {}  # {chat: the reasoning effort of its first request}, not kept on the disk
        try:
            with open(file) as f:
                self.known = {k: {"set": v["set"], "marks": int(v["marks"]), "at": float(v["at"]), "owner": v["owner"], "words": "", "holds": v["set"]} for k, v in json.load(f).items() if v["set"] in STATES}
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            print("door    : %s cannot be read (%s); it begins anew" % (file, e), flush=True)

    def keep(self):
        """with self.lock held"""
        for k in sorted(self.known, key=lambda k: self.known[k]["at"])[:-MOST]:
            del self.known[k]
        held = {k: {x: v[x] for x in ("set", "marks", "at", "owner")} for k, v in self.known.items() if v["set"]}
        try:
            os.makedirs(os.path.dirname(self.file), mode=0o700, exist_ok=True)
            with open(os.open(self.file + ".new", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
                json.dump(held, f)
            os.replace(self.file + ".new", self.file)
        except OSError as e:
            print("door    : the setting holds until the door restarts, %s cannot be written (%s)" % (self.file, e), flush=True)

    def take(self, path, headers, data, owner=""):
        """(the request as the engine gets it, None) or (the request, what the door answers itself)"""
        try:
            body = json.loads(data)
            messages = body["messages"]
            if path not in PATHS or not isinstance(messages, list):
                return data, None
        except (ValueError, KeyError, TypeError):
            return data, None  # the engine says what is wrong with it
        clean, found, alone = commands(messages)
        marks = [c for c in found if c]
        name = session(headers, body)
        words = first_words(clean)
        state = self.holds(owner, name or words, words, marks) if name or words else marks[-1] if marks else "auto"
        if alone and path != COUNT:
            return data, self.words(state, bool(found[-1]))
        state = self.default if state == "auto" else state
        pinned = self.keep_effort and path == CHAT and bool(words) and self.pin(owner, [session(headers, body), words], body)
        if state == "auto" and not found and not pinned:
            return data, None  # byte by byte as it came
        body["messages"] = without_thinking(clean) if state == "off" else clean
        if state != "auto" and path == CHAT:
            given = body.get("chat_template_kwargs")
            body["chat_template_kwargs"] = dict(given if isinstance(given, dict) else {}, preserve_thinking=state == "on")
        return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8", "surrogatepass"), None

    def pin(self, owner, name, body):
        """--keep-effort: Qwen4's prompt begins with the reasoning effort, so another one has the engine read the whole chat again. The effort
        of a chat's first request, or that it named none, holds for its later ones. A request with thinking off stays as it is. True: changed.
        name: the session and the first words, so that a program's side requests with other words have their own"""
        given = body.get("chat_template_kwargs")
        inside = dict(given) if isinstance(given, dict) else {}
        asked = body.get("reasoning_effort", inside.get("reasoning_effort"))
        if asked in ("off", "none", "false", "disabled", 0) or inside.get("enable_thinking") is False:  # the engines' names for no thinking
            return False
        key = hashlib.sha256(json.dumps([owner, *name]).encode()).hexdigest()[:16]
        with self.lock:
            held = self.efforts[key] = self.efforts.pop(key, asked)  # the latest used last
            while len(self.efforts) > MOST:
                del self.efforts[next(iter(self.efforts))]
        if held == asked:
            return False
        body.pop("reasoning_effort", None)
        if inside.pop("reasoning_effort", None) is not None:
            body["chat_template_kwargs"] = inside
        if held is not None:
            body["reasoning_effort"] = held
        return True

    def holds(self, owner, name, words, marks):
        """what holds for this chat now. marks: what the lines in it said, in their order"""
        key = hashlib.sha256(json.dumps([owner, name]).encode()).hexdigest()[:16]
        with self.lock:
            chat = self.known.setdefault(key, {"set": None, "marks": 0, "at": 0, "owner": owner, "words": ""})
            if chat["set"] and chat["marks"] < len(marks):  # a line came into the chat after the command
                chat["set"] = None
                self.keep()
            state = chat["set"] or (marks[-1] if marks else "auto")
            chat.update(at=time.time(), words=words[:200] or chat["words"], holds=state, lines=len(marks))
            if len(self.known) > 2 * MOST:
                self.keep()
            return state

    def words(self, state, new):
        means = {"on": "the model goes on seeing its thinking of earlier turns.",
                 "off": "with each new message of yours the thinking of the turns before it leaves the chat.",
                 "auto": "this chat has no setting of its own; %s." % ("the program or the server decides" if self.default == "auto" else "the door's --preserve %s holds" % self.default)}
        return SAID + "%s. %s" % (state, means[state][0].upper() + means[state][1:]) + (" Your next message may take longer once, because part of the chat is read again." if new else "")

    def list(self, owner=""):
        """the chats of this key, the latest first"""
        with self.lock:
            mine = sorted(((k, v) for k, v in self.known.items() if v["owner"] == owner and v["words"]), key=lambda x: -x[1]["at"])
            return {"default": self.default, "chats": [{"id": k, "preserve": v["set"] or v["holds"], "at": v["at"], "words": v["words"]} for k, v in mine]}

    def set(self, key, state, owner=""):
        """False: there is no such chat"""
        with self.lock:
            chat = self.known.get(key)
            if state not in STATES or not chat or chat["owner"] != owner:
                return False
            # "auto" is remembered as well, or an earlier line in the chat would count again
            chat.update(set=state, marks=chat.get("lines", chat["marks"]), holds=state)
            self.keep()
            return True


def answer(path, body, text):
    """(content type, the bytes) of an answer with this text, as the engine would give it"""
    name, now, stream = body.get("model") or "bun-engine", int(time.time()), body.get("stream") is True
    if path == MESSAGES:
        whole = {"id": "msg_door", "type": "message", "role": "assistant", "model": name, "content": [{"type": "text", "text": text}], "stop_reason": "end_turn", "stop_sequence": None,
                 "usage": {"input_tokens": 0, "output_tokens": 0}}
        events = [{"type": "message_start", "message": dict(whole, content=[], stop_reason=None)}, {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                  {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}, {"type": "content_block_stop", "index": 0},
                  {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 0}}, {"type": "message_stop"}]
        lines = "".join("event: %s\ndata: %s\n\n" % (e["type"], json.dumps(e)) for e in events)
    else:
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        whole = {"id": "chatcmpl-door", "object": "chat.completion", "created": now, "model": name, "usage": usage,
                 "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}
        part = {"id": "chatcmpl-door", "object": "chat.completion.chunk", "created": now, "model": name}
        events = [dict(part, choices=[{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}]), dict(part, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}])]
        if isinstance(body.get("stream_options"), dict) and body["stream_options"].get("include_usage"):
            events.append(dict(part, choices=[], usage=usage))
        lines = "".join("data: %s\n\n" % json.dumps(e) for e in events) + "data: [DONE]\n\n"
    return ("text/event-stream", lines.encode()) if stream else ("application/json", json.dumps(whole).encode())


# --- the command
def ask(door, value=None):
    keys = users.load_keys()
    headers = dict({"Authorization": "Bearer " + next(iter(keys))} if keys else {}, **{"Content-Type": "application/json"})
    try:
        with live.LOCAL.open(urllib.request.Request(door + "/door/chats", json.dumps(value).encode() if value else None, headers), timeout=5) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit("error: the door says %d" % e.code + (". Is it from before the update? bin/bun-engine stop door, then start door" if e.code == 404 else ""))
    except (OSError, ValueError):
        sys.exit("error: no front door at %s. First: bin/bun-engine start door, and point your program at %s/v1" % (door, door))


def ago(at):
    s = max(0, int(time.time() - at))
    return "%d s ago" % s if s < 60 else "%d min ago" % (s // 60) if s < 3600 else "%d h ago" % (s // 3600)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bun-engine preserve", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("state", nargs="?", choices=STATES)
    ap.add_argument("chat", nargs="?", type=int, default=1, metavar="N")
    ap.add_argument("--door", default="http://127.0.0.1:%d" % ports.DOOR)
    a = ap.parse_args(argv)
    door = a.door.rstrip("/").removesuffix("/v1")
    got = ask(door)
    chats = got["chats"]
    if a.state:
        if not 1 <= a.chat <= len(chats):
            sys.exit("error: %s" % ("there is no chat %d in the list: bin/bun-engine preserve" % a.chat if chats else "no chat has come through the door yet"))
        chat = chats[a.chat - 1]
        ask(door, {"id": chat["id"], "preserve": a.state})
        print("preserve: %s from the next message on, for \"%s\"" % (a.state, chat["words"].split("\n")[0][:60]))
        return
    if not chats:
        print("preserve: no chat has come through the door yet (%s/v1)" % door)
    for i, c in enumerate(chats[:20], 1):
        print("%3d  %-5s %-11s %s" % (i, c["preserve"], ago(c["at"]), " ".join(c["words"].split())[:70]))
    if got["default"] != "auto":
        print("auto here means: %s (the door's --preserve)" % got["default"])


if __name__ == "__main__":
    main()
