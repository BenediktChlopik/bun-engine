"""Claude Confidence in the pool (pools_judge.py): takes a copy of a finished answer as it goes to the program, without holding it up, and keeps the
owner's last ones for the button (with the api way: everybody's). With "auto" (api way only) every Nth of them is checked, in a thread of its own."""

import json
import queue
import threading
import time

import front
import pools_judge as judge
import pools_judge_call as ask
import users

PATHS = ("/v1/chat/completions", "/v1/messages", "/v1/responses")
PROXY = ("Forwarded", "X-Real-IP", "X-Forwarded-Host", "CF-Connecting-IP")
MOST = 4 * 2**20  # bytes of an answer that are looked at; a longer one is left alone


class Tee:
    """the connection to the program, and a copy of what goes there"""

    def __init__(self, out):
        self.out, self.copy, self.size = out, [], 0

    def write(self, data):
        got = self.out.write(data)
        self.size += len(data)
        if self.size <= MOST:
            self.copy.append(bytes(data))
        return got

    def __getattr__(self, name):
        return getattr(self.out, name)


def origin(handler):
    """who asked, as far as the pool can tell (pools_judge.may_send)"""
    forwarded = [a.strip() for v in handler.headers.get_all("X-Forwarded-For") or [] for a in v.split(",") if a.strip()]
    came = [handler.connection.getsockname()[0], handler.client_address[0], *forwarded]
    proxied = any(handler.headers.get(h) is not None for h in PROXY)  # a proxy in front that does not say for whom it forwards as we read it
    return {"local": not proxied and all(map(judge.loopback, came)) and front.this_pc(handler.headers), "person": handler.person,
            "later": handler.headers.get("X-Bun-Engine-Later") is not None}


def text_of(content):
    """the words of a message content: a string, or a list of blocks of any of the three APIs"""
    if isinstance(content, str):
        return content
    out = []
    for block in content if isinstance(content, list) else ():
        if not isinstance(block, dict):
            continue
        if isinstance(block.get("text"), str):
            out.append(block["text"])
        elif "image" in str(block.get("type")):
            out.append("[image]")
    return "\n".join(out)


def tool_line(name, arguments):
    said = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
    return "tool call %s: %s" % (name, said[:400])


def steps(body):
    """[(kind: "question" | "context", text)] of a request, in order. System prompt and thinking are left out"""
    chat = body.get("messages", body.get("input"))
    if isinstance(chat, str):
        return [("question", chat)]
    out = []
    for m in chat if isinstance(chat, list) else ():
        if not isinstance(m, dict):
            continue
        role, kind, blocks = m.get("role"), m.get("type"), m.get("content")
        listed = [b for b in blocks if isinstance(b, dict)] if isinstance(blocks, list) else []
        if role == "tool" or kind == "function_call_output":
            out.append(("context", "tool result: " + (text_of(blocks) if blocks is not None else str(m.get("output", "")))))
        elif kind == "function_call":
            out.append(("context", tool_line(m.get("name"), m.get("arguments", ""))))
        elif role == "assistant":
            out += [("context", tool_line(c.get("function", {}).get("name"), c.get("function", {}).get("arguments", ""))) for c in m.get("tool_calls") or ()]
            out += [("context", tool_line(b.get("name"), b.get("input"))) for b in listed if b.get("type") == "tool_use"]
        elif role == "user":
            out += [("context", "tool result: " + text_of(b.get("content"))) for b in listed if b.get("type") == "tool_result"]
            if words := text_of(blocks):
                out.append(("question", words))
    return out


def asked(body):
    """(the last question of the user, the tool calls and results since then)"""
    got = steps(body)
    last = next((i for i in range(len(got) - 1, -1, -1) if got[i][0] == "question"), None)
    if last is None:
        return "", ""
    return got[last][1], "\n".join(t for k, t in got[last + 1:] if k == "context")


class Reply:
    """the answer of the model, put together from its whole body or from the events of its stream"""

    def __init__(self):
        self.words, self.calls, self.whole, self.cut = [], {}, False, False  # cut: at its length limit

    def call(self, key, name="", arguments=""):
        got = self.calls.setdefault(key, ["", ""])
        got[0] += name or ""
        got[1] += arguments or ""

    def body(self, said):
        """an answer in one piece, of any of the three APIs"""
        self.whole = True
        self.cut |= said.get("stop_reason") == "max_tokens" or said.get("status") == "incomplete"
        for choice in said.get("choices") or ():
            self.cut |= choice.get("finish_reason") == "length"
            message = choice.get("message") or {}
            self.words.append(text_of(message.get("content")))
            for i, c in enumerate(message.get("tool_calls") or ()):
                self.call(i, c.get("function", {}).get("name"), c.get("function", {}).get("arguments"))
        for i, item in enumerate((said.get("content") or []) + (said.get("output") or [])):
            if item.get("type") == "text":
                self.words.append(item.get("text", ""))
            elif item.get("type") == "message":
                self.words.append(text_of(item.get("content")))
            elif item.get("type") in ("tool_use", "function_call"):
                self.call(i, item.get("name"), item.get("arguments") or json.dumps(item.get("input")))

    def event(self, said):
        kind, delta = said.get("type"), said.get("delta")
        for choice in said.get("choices") or ():
            part = choice.get("delta") or {}
            self.words.append(part.get("content") or "")
            for c in part.get("tool_calls") or ():
                self.call(c.get("index", 0), c.get("function", {}).get("name"), c.get("function", {}).get("arguments"))
            self.whole |= bool(choice.get("finish_reason"))
            self.cut |= choice.get("finish_reason") == "length"
        self.cut |= kind == "message_delta" and isinstance(delta, dict) and delta.get("stop_reason") == "max_tokens" or kind == "response.incomplete"
        if kind == "content_block_start" and said.get("content_block", {}).get("type") == "tool_use":
            self.call(said.get("index"), said["content_block"].get("name"))
        elif kind == "content_block_delta" and isinstance(delta, dict):
            self.words.append(delta.get("text") or "")
            if delta.get("partial_json"):
                self.call(said.get("index"), arguments=delta["partial_json"])
        elif kind == "response.output_text.delta":
            self.words.append(delta or "")
        elif kind == "response.output_item.done" and said.get("item", {}).get("type") == "function_call":
            self.call(said.get("output_index"), said["item"].get("name"), said["item"].get("arguments"))
        self.whole |= kind in ("message_stop", "response.completed", "response.incomplete")

    def text(self):
        return "".join(self.words) + "".join("\n" + tool_line(n, a) for n, a in self.calls.values())


def looped(text):
    """does the text end in the same piece of up to 300 signs four times or more, over 200 signs at least? Lines of one sign and the like do not count"""
    tail = text[-1200:]
    for size in range(2, 301):
        length = max(4 * size, 200)
        if length > len(tail):
            return False
        if tail[-length:-size] == tail[size - length:] and any(c.isalnum() for c in tail[-size:]):
            return True
    return False


def broken(calls, body):
    """is there a tool call that cannot be run: arguments that are no JSON object, or a name that the request did not offer?"""
    offered = {(t.get("function") or t).get("name") for t in body.get("tools") or () if isinstance(t, dict)} - {None}
    for name, arguments in calls:
        try:
            given = json.loads(arguments) if arguments.strip() else {}
        except ValueError:
            return True
        if not isinstance(given, dict) or offered and name not in offered:
            return True
    return False


def sign_of(raw, body):
    """which of judge.SIGNS a complete answer shows, the first of them, or "" """
    reply = reply_of(raw)
    if not reply:
        return ""
    found = {"length": reply.cut, "tool": broken(reply.calls.values(), body), "loop": looped("".join(reply.words))}
    return next((s for s in judge.SIGNS if found[s]), "")


def answered(raw):
    """the text of a complete, successful answer as it went over the connection (with its head), or None"""
    reply = reply_of(raw)
    return reply.text().strip() if reply else None


def reply_of(raw):
    """the complete, successful answer in what went over the connection (with its head), as a Reply, or None"""
    head, _, data = raw.partition(b"\r\n\r\n")
    status = head.split(b" ", 2)
    if len(status) < 2 or status[1] != b"200":
        return None
    reply = Reply()
    try:
        if b"text/event-stream" in head.lower():
            for line in data.split(b"\n"):
                if line.startswith(b'data: {"error"') or line.startswith(b"event: error"):
                    return None
                if line.startswith(b"data:") and line[5:].strip().startswith(b"{"):
                    reply.event(json.loads(line[5:]))
        else:
            reply.body(json.loads(data))
    except (ValueError, TypeError, AttributeError, KeyError):
        return None
    return reply if reply.whole else None


class Judge:
    """one per pool (pools.py, up()). say(text, person): a line for the pool's log, never with text of a chat"""

    def __init__(self, say, threads=True):
        self.say, self.waiting, self.checking = say, queue.Queue(8), threading.Lock()
        if threads:
            threading.Thread(target=self.work, daemon=True).start()

    def watch(self, handler, data):
        """before a request is answered. -> what done() takes, or None: this one is not looked at"""
        try:
            cfg = judge.config()
            if not cfg["on"] or handler.path.split("?")[0] not in PATHS:
                return None
            who = origin(handler)
            if judge.may_send(who, cfg, users.load_keys()):
                return None
        except OSError:
            return None
        handler.wfile = Tee(handler.wfile)
        return handler.wfile, who, data

    def done(self, handler, seen):
        tee, who, data = seen
        handler.wfile = tee.out
        record = handler.record
        if not record or not tee.copy or tee.size > MOST or handler.agent and handler.agent[0] in judge.config()["not_agents"].split(","):
            return
        who.update(request=record.number, agent=handler.agent[0] if handler.agent else None, model_local=str(record.asked or record.name)[:80])
        who["own"] = {k: v for k, v in (handler.agent[1] if handler.agent else {}).items() if k in ("judge_also", "judge_every")}
        try:
            self.waiting.put_nowait((who, data, tee.copy))
        except queue.Full:
            pass

    def work(self):
        purged = 0
        while True:
            try:
                got = self.waiting.get(timeout=60)
            except queue.Empty:
                got = None
            try:
                if got:
                    self.take(*got)
                if time.time() - purged > 3600:
                    judge.purge()
                    purged = time.time()
            except Exception as e:  # a fault here must not end the thread, and its words could hold text of a chat
                self.say("judge: an answer was not looked at (%s)" % type(e).__name__, None)

    def take(self, who, data, copy):
        """one finished answer: kept for the button, and every Nth one is checked, and one with a sign that is named in "also\""""
        cfg, who = judge.config(), dict(who)
        own = who.pop("own", {})
        answer = cfg["on"] and answered(b"".join(copy))
        if not answer:
            return
        body = json.loads(data)
        question, context = asked(body)
        if not question:
            return
        parts = judge.excerpt({"question": question, "context": context, "answer": answer}, users.load_keys())
        item = dict(who, id=judge.new_id(), at=time.time(), parts=parts)
        judge.store("candidates", item)
        judge.drop("candidates", judge.CANDIDATES)
        why = occasion(cfg, own, who.get("agent"), b"".join(copy), body)
        if cfg["auto"] and why and self.checking.acquire(blocking=False):
            threading.Thread(target=self.check, args=(item, why), daemon=True).start()

    def check(self, item, occasion="sample"):
        try:
            record, why = ask.call("check", item, occasion)
            self.say("judge: #%s: %s" % (item["request"], line(record, why)), item.get("person"))
        finally:
            self.checking.release()


def occasion(cfg, own, agent, reply, body):
    """counts the answer, and says why it is checked automatically, "" if it is not. own: the agent's "judge_also" and "judge_every", which go before
    "also" and "every" of the settings; an agent with an "every" of its own has a count of its own"""
    state = judge.state()
    if "judge_every" in own:
        counts = dict(state.get("agent_counts", {}))
        count = counts[agent] = counts.get(agent, 0) + 1
        judge.save_state(agent_counts=counts)
    else:
        count = state.get("count", 0) + 1
        judge.save_state(count=count)
    if not cfg["auto"]:
        return ""
    also = own.get("judge_also", cfg["also"].split(","))
    sign = sign_of(reply, body) if any(also) else ""
    if sign and sign in also:
        return sign
    every = int(own.get("judge_every", cfg["every"]))
    return "sample" if every and count % every == 0 else ""


def line(record, why):
    """a check in one line, without text of a chat"""
    if not record:
        return "not checked: %s" % why
    tokens = record.get("tokens")
    used = "tokens in %(input)d, cache write %(cache_write)d, cache read %(cache_read)d, out %(output)d" % dict(
        dict.fromkeys(("input", "cache_write", "cache_read", "output"), 0), **tokens) if tokens is not None else "tokens unknown"
    got = record.get("verdict")
    said = "failed" if record.get("error") else "%s %d/5" % ("ok" if got["ok"] else "not ok", got["note"]) if got else "answered"
    cost = ", %.6f $ by list price" % record["usd"] if record.get("usd") is not None else ""
    return "%s by %s (%s): %s, %s%s" % (record["kind"], record["model"], record["route"], said, used, cost)
