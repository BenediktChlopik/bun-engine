"""A model of the pool that also runs on another PC ("remote" in runs/pools.json; there: bin/bun-engine share, scripts/servers/share.py).

Requests go to that PC while its card is free, else to the model on this one. An answer that breaks off there because somebody starts a game goes
on here: from the start if the client has seen no text of it yet, else from the place where it stopped.
"""
import collections
import http.client
import json
import os
import socket
import sys
import threading
import time
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import front  # brief_thinking
import users  # hung-up clients

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KEYS = os.environ.get("REMOTE_KEYS") or ROOT + "/runs/remote-keys.json"  # {address: key}, not in pools.json, which people show each other
TEXT = ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses")
PART = 4096  # characters
# A chat that this PC has read already has to be read again over there. That is worth it at once up to FREE characters (about 8,000 tokens); every answer
# that stays here for this reason adds WORTH, so that a long chat moves too if it goes on (both are estimates for a GTX 1660 and an RTX 3060)
FREE, WORTH = 32000, 16000
GO_ON = ("Your last message was cut off by a technical fault. Continue it from the exact place where it stopped: start with the next word, repeat nothing "
         "and do not mention the interruption.")
# How an engine goes on in an unfinished reply, a last message of the assistant: in its answer only, or in its thinking too
ANSWER, THINKING = "answer", "thinking"


def load_keys():
    try:
        with open(KEYS) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_key(url, key):
    keys = dict(load_keys(), **{url: key})
    os.makedirs(os.path.dirname(os.path.abspath(KEYS)), exist_ok=True)
    with open(os.open(KEYS + ".new", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        json.dump(keys, f)
    os.replace(KEYS + ".new", KEYS)


def split(url):
    """(host, port) of http://HOST[:PORT], or None"""
    try:
        u = urllib.parse.urlsplit(url)
        return (u.hostname, u.port or 8100) if u.scheme == "http" and u.hostname and not u.path.strip("/") and not u.query and not u.username else None
    except (ValueError, AttributeError):
        return None


def ask(url, path, key=None, timeout=3):
    """(status, JSON) of a GET; OSError if nothing answers"""
    c = http.client.HTTPConnection(*split(url), timeout=timeout)
    try:
        c.request("GET", path, headers={"Authorization": "Bearer " + key} if key else {})
        r = c.getresponse()
        return r.status, json.loads(r.read() or b"{}")
    except (http.client.HTTPException, ValueError) as e:
        raise OSError(str(e))
    finally:
        c.close()


def parts(body):
    """what the model has to read, in pieces: two requests of one chat begin with the same ones"""
    chat = body.get("messages", body.get("input", body.get("prompt")))
    if isinstance(chat, str):
        return [chat[i:i + PART] for i in range(0, len(chat), PART)]
    first = [json.dumps(body[k]) for k in ("system", "tools") if body.get(k)]
    return first + [json.dumps(m) for m in chat] if isinstance(chat, list) else []


def noted(seen, chat):
    """the last request of each chat: an earlier one that this one goes on from gives way, so that the room holds chats and not requests"""
    for old in [o for o in seen if o and o == chat[:len(o)]]:
        seen.remove(old)
    seen.append(chat)


def unread(chat, before):
    """characters of a request that none of the earlier ones began with"""
    most = 0
    for old in before:
        same = 0
        for a, b in zip(old, chat):
            if a != b:
                break
            same += len(a)
        most = max(most, same)
    return sum(map(len, chat)) - most


class ClientGone(Exception):
    pass


def goes_on(job):
    """ANSWER, THINKING or None: how the engine that a job of pools.py starts goes on in an unfinished reply"""
    engine, words = job["engine"], job["cmd"]
    if engine == "rusting":  # it writes a finished think block in front of the reply; its Muse cannot go on at all
        return None if "--muse" in words else ANSWER
    if engine == "muse":  # llama.cpp; Strata's own server for Muse cannot
        return None if "--strata" in words else THINKING
    return THINKING if engine in ("strata", "cluster", "ternary") else None  # Strata, llama.cpp


def fewer(body, steps):
    """the request with the tokens that are left of its limit"""
    body = dict(body)
    for k in ("max_tokens", "max_completion_tokens"):
        if isinstance(body.get(k), int) and body[k] > 0:
            body[k] = max(16, body[k] - steps)
    return body


class Rest(dict):
    """the request that brings the missing part of a broken chat answer. As it is, every server takes it: what was heard, then a new message that asks
    for the rest (thoughts alone: the request from the start). own() is the request in which the engine goes on in the unfinished reply itself"""

    def __init__(self, plain, asked, text, thought, steps):
        super().__init__(plain)
        self.asked, self.text, self.thought, self.steps = asked, text, thought, steps  # asked: what the program sent

    def own(self, how):
        """how: goes_on() of the server. None: it cannot go on there"""
        if not how or self.asked.get("tool_choice") not in (None, "auto", "none"):
            return None
        messages, text, thought = list(self.asked["messages"]), self.text, self.thought
        last = messages[-1] if messages else None
        if isinstance(last, dict) and last.get("role") == "assistant":  # the program had begun the reply itself
            begun, mused = last.get("content") or "", last.get("reasoning_content") or ""
            if last.get("tool_calls") or not isinstance(begun, str) or not isinstance(mused, str):
                return None
            messages.pop()
            text, thought = begun + text, mused + thought
        if not self.text and (how != THINKING or text):
            return None
        if not thought and ("<think>" in text or "</think>" in text):  # thoughts inside the text: the template would add a second block
            return None
        if how == ANSWER and text != text.rstrip():  # RustingStrata's template trims: the model would write the blank end a second time
            return None
        reply = dict({"role": "assistant", "content": text}, **({"reasoning_content": thought} if thought else {}))
        # the last two: llama.cpp and Strata ask for them, RustingStrata goes on without
        return dict(fewer(self.asked, self.steps), messages=messages + [reply], continue_final_message=True, add_generation_prompt=False)


class Heard:
    """reads along in a streamed answer: what the client has of it, and whether it is complete"""

    def __init__(self, path, before=None):
        """before: the Rest that the server was asked, if its answer adds to what the client has already"""
        self.path, self.text, self.steps, self.done, self.fixed = path, "", 0, False, False  # fixed: something that cannot be continued
        self.thought, self.earlier = "", 0  # earlier: steps of the answers before this one
        if before:
            self.text, self.thought, self.earlier = before.text, before.thought, before.steps

    def add(self, line):
        if not line.startswith(b"data:"):
            return
        data = line[5:].strip()
        if data == b"[DONE]":
            self.done = True
            return
        try:
            v = json.loads(data)
        except ValueError:
            return
        if not isinstance(v, dict):
            return
        kind = v.get("type") or ""
        if kind in ("message_stop", "response.completed", "response.incomplete", "response.failed"):
            self.done = True
        elif kind.endswith("delta") or kind in ("content_block_start", "response.output_item.added"):
            self.fixed = True
        for c in v.get("choices") or []:
            delta = c.get("delta") or {}
            more = delta.get("content") or c.get("text") or ""
            self.text += more if isinstance(more, str) else ""
            mused = delta.get("reasoning_content")
            self.thought += mused if isinstance(mused, str) else ""
            self.steps += bool(more or delta.get("reasoning_content"))
            self.fixed |= bool(delta.get("tool_calls") or c.get("index"))
            self.done |= bool(c.get("finish_reason"))

    def rest(self, body):
        """the request that brings the missing part, or None. body: what that server was asked (a Rest, if an answer had broken off before)"""
        asked = body.asked if isinstance(body, Rest) else body
        chat = self.path == "/v1/chat/completions" and isinstance(asked.get("messages"), list)
        formed = any(asked.get(k) for k in ("response_format", "grammar", "json_schema"))
        if not self.text and not self.fixed:  # at most thoughts were sent
            if chat and self.thought and not formed:
                return Rest(asked, asked, "", self.thought, self.earlier + self.steps)  # from the start, or on in the thoughts
            return body  # once more
        if self.fixed or formed:
            return None
        if chat:
            plain = fewer(asked, self.earlier + self.steps)
            plain["messages"] = asked["messages"] + [{"role": "assistant", "content": self.text}, {"role": "user", "content": GO_ON}]
            # the rest without much thought, and with the prompt's beginning as it was, so that the chat stays read
            return Rest(front.brief_thinking(plain), asked, self.text, self.thought, self.earlier + self.steps)
        if self.path == "/v1/completions" and isinstance(body.get("prompt"), str):
            return dict(fewer(body, self.steps), prompt=body["prompt"] + self.text)
        return None


class Remote:
    """the same model on another PC"""

    def __init__(self, name, url, say=print):
        self.name, self.url, self.say = name, url, say
        self.state, self.slots, self.running = "asking", 1, 0  # state: ready, busy, freeing, waiting, loading; unreachable, wrong key
        self.why = ""  # for the pool's log: why the last request that first() was asked about stayed here
        self.there, self.here = collections.deque(maxlen=4), collections.deque(maxlen=4)  # what each PC read last
        self.kept = 0
        self.lock, self.open, self.closed = threading.Lock(), set(), False
        threading.Thread(target=self.watch, daemon=True).start()

    def set(self, state):
        if state != self.state:
            self.state = state
            if state != "ready":  # its model is gone or its card is another's: what it had read is lost
                with self.lock:
                    self.there.clear()
            self.say("%-8s: %s: %s" % (self.name, self.url, {"ready": "its card is free, requests go there", "busy": "its card is needed there, requests stay here",
                     "wrong key": "it does not take our key: bin/bun-engine cluster remote %s %s --key KEY" % (self.name, self.url)}.get(state, state)), flush=True)

    def watch(self):
        silent, tried = 0, None
        while not self.closed:
            try:
                now = ask(self.url, "/health")[1]
                silent = 0
                key = load_keys().get(self.url)
                if tried != key or self.state in ("wrong key", "unreachable", "asking"):
                    tried, ok = key, ask(self.url, "/v1/models", key)[0] != 401
                if not ok:
                    self.set("wrong key")
                else:
                    self.slots = max(1, now.get("slots") or 1)
                    self.set(str(now.get("card") or "ready"))
            except OSError:
                silent += 1
                if silent >= 3:
                    self.set("unreachable")
                    with self.lock:  # switched off or asleep: a running answer would wait for ever
                        for s in self.open:
                            try:
                                s.shutdown(socket.SHUT_RDWR)
                            except OSError:
                                pass
            time.sleep(1)

    def first(self, body, here):
        """is the other PC to answer this request? here: how many this one works on, None if its model is not ready"""
        chat = parts(body)
        go, self.why = self.state == "ready", "" if self.state == "ready" else {"busy": "its card is needed there"}.get(self.state, self.state)
        if go and here is not None:
            with self.lock:
                again = unread(chat, self.there) - unread(chat, self.here)
                if self.running >= self.slots and here < self.running:
                    go, self.why = False, "it has enough to do, and this PC has less"
                elif again > FREE + self.kept:
                    self.kept += WORTH
                    go, self.why = False, "this PC has read more of the chat"
        with self.lock:
            noted(self.there if go else self.here, chat)
            if go:
                self.kept = 0
        return go

    def answer(self, to, path, body):
        """gives the request to the other PC and the answer to the client. None: done; else (request for the model here or None, are the headers sent?)"""
        heard, started, sock = Heard(path), False, None
        c = http.client.HTTPConnection(*split(self.url), timeout=5)

        def send(work, *a):
            try:
                work(*a)
            except OSError:
                raise ClientGone

        note = to.record.add if getattr(to, "record", None) else lambda piece: None  # the pool's log
        with self.lock:
            self.running += 1
        try:
            c.connect()
            sock = c.sock
            sock.settimeout(3600)
            with self.lock:
                self.open.add(sock)
            c.request("POST", path, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + load_keys().get(self.url, "")})
            r = users.answer_for(to.connection, c)
            if not r:
                return None
            if r.status != 200:
                return body, False
            kind = r.getheader("Content-Type", "application/json")
            if body.get("stream") is not True:
                data = r.read()
                json.loads(data)  # cut off: not JSON
                send(to.head, kind)
                send(to.wfile.write, data)
                note(data)
                return None
            while line := r.readline():
                if not line.endswith(b"\n"):
                    break
                if not started:
                    send(to.head, kind)
                    started = True
                send(to.wfile.write, line)
                if line == b"\n":
                    send(to.wfile.flush)
                heard.add(line)
                note(line)
            if heard.done:
                return None
        except ClientGone:
            return None
        except (OSError, http.client.HTTPException, ValueError):
            if heard.done:
                return None
        finally:
            with self.lock:
                self.running -= 1
                self.open.discard(sock)
            c.close()
        self.say("%-8s: %s broke off, this PC goes on" % (self.name, self.url), flush=True)
        with self.lock:
            self.here.append(parts(body))
        return heard.rest(body), started
