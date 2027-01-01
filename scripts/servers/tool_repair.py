"""The model's tool calls are checked against the tools of the request before the program gets them. What can be mended without guessing is mended; what
cannot, the model is asked for once more; and if that fails too, the program gets what the model said first. Off unless a server uses Reply.

rusting --tool-check (patch 64) holds RustingStrata's Qwen to the names of tools and parameters while it writes. This stands in front of any engine and
does what is left: values of the wrong type, missing parameters, arguments that are no JSON, and calls that the engine left in the text.

Mended: a tool's or parameter's name in another case or with - for _; JSON with a comma too many, a bracket too few, True or None, single quotes; a
number, truth value, list or object that came as a string; a call written as <tool_call> or <function=...> at the end of the answer, outside a code
block. Never: a value that is not there is not made up, a name is not guessed by likeness, and an answer that max_tokens cut off stays as it is.

Streamed, text and thinking go on as they come. Tool calls are held until the answer ends (also a text that begins like one), with a comment line as a
sign of life. The second try is not streamed; of it only the calls are used."""
import ast
import http.client
import json
import math
import re
import select
import time
import uuid

import front

OPEN, XML = "<tool_call>", "<function="
LIMITS = ("max_tokens", "max_completion_tokens")
CUT_OFF = ("length", "content_filter")  # such an answer is not touched
QUIET = 5  # seconds without a byte to the program, then a comment line
AGAIN = "Nothing was run. Send the tool call again, corrected, with all calls that you want run."


def tools_of(body):
    """{name: schema of its parameters}"""
    out = {}
    for tool in body.get("tools") or []:
        f = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(f, dict) and isinstance(f.get("name"), str):
            out[f["name"]] = f.get("parameters") if isinstance(f.get("parameters"), dict) else {}
    return out


def wanted(body):
    """is there something to check in the answer to this chat request?"""
    return isinstance(body, dict) and body.get("tool_choice") != "none" and body.get("n") in (None, 1) and bool(tools_of(body))


# ---- JSON that is nearly JSON

def tidy(text):
    """without commas before a closing bracket, with true/false/null for True/False/None and with the closing brackets that are missing at the end.
    Nothing inside a string is touched, and a string that does not end stays broken"""
    out, closers = [], []
    for token in re.findall(r'"(?:\\.|[^"\\])*"|"|[A-Za-z_]+|\s+|.', text, re.S):
        if token == '"':
            return text
        if token in ("{", "["):
            closers.append("}" if token == "{" else "]")
        elif token in ("}", "]"):
            last = next((i for i in range(len(out) - 1, -1, -1) if not out[i].isspace()), None)
            if last is not None and out[last] == ",":
                del out[last]
            if closers:
                closers.pop()
        out.append({"True": "true", "False": "false", "None": "null"}.get(token, token))
    body = "".join(out).rstrip()
    if closers and body.endswith((",", ":")):
        return text
    return body + "".join(reversed(closers))


def loads(text):
    """the value of a text that means JSON; ValueError if it cannot be told what it means"""
    text = text.strip()
    fenced = re.fullmatch(r"```\w*\n(.*?)\n?```", text, re.S)
    text = fenced.group(1) if fenced else text
    for attempt in (text, tidy(text)):
        try:
            return json.loads(attempt, strict=False)  # strict=False: a line break inside a string
        except (ValueError, RecursionError):
            pass
    try:  # single quotes: a Python literal. literal_eval runs nothing
        value = ast.literal_eval(text)
        return json.loads(json.dumps(value, allow_nan=False))
    except (ValueError, SyntaxError, TypeError, RecursionError, MemoryError):
        raise ValueError("not JSON") from None


# ---- a value and its schema (the part of JSON Schema that tools use; what is not known here is accepted)

def plain(name):
    return re.sub(r"[-_\s]", "", name).lower()


def same_name(name, names):
    """the one name of names that differs only in case, - and _; else None"""
    found = [n for n in names if plain(n) == plain(name)]
    return found[0] if len(found) == 1 else None


def is_type(value, kind):
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    python = {"string": str, "boolean": bool, "array": list, "object": dict, "null": type(None)}.get(kind)
    return python is None or isinstance(value, python)


def convert(value, kind, schema):
    """value as the type that the schema wants, if it says the same; else ValueError"""
    if kind == "string" and isinstance(value, (bool, int, float, dict, list)):
        return json.dumps(value, ensure_ascii=False)
    if kind == "integer" and isinstance(value, float) and value.is_integer():
        return int(value)
    text = value.strip() if isinstance(value, str) else None
    if text is not None:
        if kind == "integer" and re.fullmatch(r"-?\d+", text):
            return int(text)
        if kind == "number" and math.isfinite(float(text)):
            return float(text)
        if kind == "boolean" and text.lower() in ("true", "false"):
            return text.lower() == "true"
        if kind == "null" and text in ("null", "None"):
            return None
        if kind in ("array", "object") and text.startswith(("[", "{")):
            got = loads(text)
            if is_type(got, kind):
                return got
    items = schema.get("items")
    if kind == "array" and isinstance(items, dict) and items.get("type") and is_type(value, items["type"]) and not (text or "").startswith("["):
        return [value]  # one, where a list of them is wanted
    raise ValueError("wrong type")


def fit(value, schema, at="arguments"):
    """(value, mended where needed; None or what is wrong with it)"""
    if not isinstance(schema, dict):
        return value, None
    branches = schema.get("anyOf") or schema.get("oneOf")
    if isinstance(branches, list) and "properties" not in schema:  # beside properties it only adds conditions, which are not checked
        tries = [fit(value, b, at) for b in branches]
        good = [v for v, problem in tries if not problem]
        if good:
            return next((v for v in good if v is value or v == value and type(v) is type(value)), good[0]), None
        return value, tries[0][1] if tries else None
    kinds = schema.get("type") or ("object" if "properties" in schema else [])
    kinds = [kinds] if isinstance(kinds, str) else kinds
    if kinds and not any(is_type(value, k) for k in kinds):
        for kind in kinds:
            try:
                value = convert(value, kind, schema)
                break
            except (ValueError, OverflowError):
                pass
        else:
            return value, "%s must be %s, not %s" % (at, " or ".join(map(str, kinds)), json.dumps(value, ensure_ascii=False)[:80])
    if isinstance(value, dict):
        return fit_object(value, schema, at)
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        done = [fit(v, schema["items"], "%s[%d]" % (at, i)) for i, v in enumerate(value)]
        return [v for v, _ in done], next((p for _, p in done if p), None)
    allowed = schema.get("enum")
    if isinstance(allowed, list) and value not in allowed:
        near = [a for a in allowed if isinstance(a, str) and isinstance(value, str) and a.lower() == value.strip().lower()]
        if len(near) != 1:
            return value, "%s must be one of %s" % (at, json.dumps(allowed, ensure_ascii=False)[:200])
        value = near[0]
    return value, None


def fit_object(value, schema, at):
    known = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    required = schema.get("required") if isinstance(schema.get("required"), list) else []
    out, problems = {}, []
    for key, item in value.items():
        if known and key not in known:
            other = same_name(key, [n for n in known if n not in value])
            if other:
                key = other
            elif schema.get("additionalProperties") is False:
                problems.append("%s has no parameter %s" % (at, key))
        sub = known.get(key, schema.get("additionalProperties"))
        new, problem = fit(item, sub, "%s.%s" % (at, key))
        if item is None and problem and key not in required:
            continue  # "limit": null for a parameter that may be left out
        out[key] = new
        problems += [problem] if problem else []
    problems += ["%s.%s is missing" % (at, n) for n in required if n not in out]
    return out, "; ".join(problems) or None


def check_call(call, tools):
    """(the call, mended where needed; None or what is wrong with it)"""
    function = call.get("function") or {}
    name, raw = str(function.get("name") or ""), function.get("arguments")
    known = name if name in tools else same_name(re.sub(r"^(functions|tools)\.", "", name), tools)
    if not known:
        return call, "there is no tool %s; the tools are %s" % (name[:80] or "(without a name)", ", ".join(tools))
    try:
        value = raw if isinstance(raw, dict) else loads(raw or "{}")
        value = loads(value) if isinstance(value, str) else value  # JSON in a string in JSON
    except (ValueError, TypeError):
        value = None
    if not isinstance(value, dict):
        return call, "the arguments of %s are not a JSON object: %s" % (known, str(raw)[:500])
    new, problem = fit(value, tools[known])
    try:
        unchanged = json.dumps(json.loads(raw), sort_keys=True) == json.dumps(new, sort_keys=True)
    except (ValueError, TypeError):
        unchanged = False
    call = dict(call, id=call.get("id") or "call_" + uuid.uuid4().hex[:24], type="function",
                function=dict(function, name=known, arguments=raw if unchanged else json.dumps(new, ensure_ascii=False)))
    return call, problem and "%s: %s" % (known, problem)


# ---- calls that the engine left in the text

def call_start(content):
    """where a call written as text begins: the first marker outside a code block and not in backquotes; None if there is none"""
    if OPEN not in content and XML not in content:  # asked for every token of a reply
        return None
    for m in re.finditer("%s|%s" % (OPEN, XML), content):
        before, after = content[:m.start()], content[m.end():].lstrip()
        quoted = before.count("```") % 2 or before.endswith("`")
        if not quoted and (m.group() == XML or not after or after[0] in "{<"):
            return m.start()
    return None


# a value ends at the first </parameter>, as in patch 64: with ".*?" a call without </function> would take for ever to be refused
PARAMETER = r"<parameter=([^>\n]+)>((?:(?!</parameter>).)*)</parameter>"
AS_XML = re.compile(r"\s*(?:<tool_call>\s*)?<function=([^>\n]+)>((?:\s*%s)*)\s*</function>(?:\s*</tool_call>)?" % PARAMETER.replace("([^", "(?:[^").replace("((?:", "(?:(?:"), re.S)
AS_JSON = re.compile(r"\s*<tool_call>\s*(\{.*?\})\s*(?:</tool_call>|\Z)", re.S)


def one_written(text, at):
    """(the call that begins at `at`, where it ends) or None"""
    m = AS_XML.match(text, at)
    if m:
        values = {k: re.sub(r"^\n|\n$", "", v) for k, v in re.findall(PARAMETER, m.group(2), re.S)}
        return {"function": {"name": m.group(1).strip(), "arguments": json.dumps(values, ensure_ascii=False)}}, m.end()
    m = AS_JSON.match(text, at)
    if not m:
        return None
    try:
        got = loads(m.group(1))
        return {"function": {"name": got["name"], "arguments": got.get("arguments", got.get("parameters", {}))}}, m.end()
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def written_calls(content):
    """(where they begin, the calls, None) if the answer ends in calls written as text; (where, [], why) if it ends in one that cannot be read;
    None if there is none, which includes a call that is followed by more text: the model speaks about it"""
    start = call_start(content)
    if start is None:
        return None
    text, at, calls = content[start:], 0, []
    while text[at:].strip():
        got = one_written(text, at)
        if not got:
            end = text.rstrip()
            tried = end.endswith(("</tool_call>", "</function>", "</parameter>", "}")) or re.match(r'<tool_call>\s*\{\s*"name"|<function=[^>\n]+>\s*<param', end)
            return (start, [], "a tool call in the text could not be read") if tried and text[at:].lstrip().startswith((OPEN, XML)) else None
        calls.append(got[0])
        at = got[1]
    return (start, calls, None) if calls else None


# ---- one answer

class Verdict:
    """an answer after the check. cut: the text from `head` on was a call and is not for the program"""

    def __init__(self, content, calls):
        self.content, self.calls, self.problems = content, calls, []
        self.head, self.cut, self.broken, self.written, self.mended = content, False, None, False, 0

    @property
    def bad(self):
        return bool(self.broken or any(self.problems))


def examine(tools, content, calls, finish):
    v = Verdict(content or "", list(calls or []))
    if finish in CUT_OFF:
        return v
    found = None if v.calls else written_calls(v.content)
    if found:
        start, written, why = found
        v.head = v.content[:start].rstrip()
        checked = [check_call(c, tools) for c in written]
        why = why or "; ".join(p for _, p in checked if p)
        if why:
            v.broken = why
        else:
            v.calls, v.content, v.cut, v.written = [c for c, _ in checked], v.head, True, True
        return v
    checked = [check_call(c, tools) for c in v.calls]
    v.mended = sum(new.get("function") != old.get("function") for (new, _), old in zip(checked, v.calls))
    v.calls, v.problems = [c for c, _ in checked], [p for _, p in checked]
    return v


def retry_messages(v, thought):
    """what is added to the chat to ask for the call once more"""
    said = {"role": "assistant", "content": v.content}
    if thought:
        said["reasoning_content"] = thought
    if v.broken:
        return [said, {"role": "user", "content": "Your tool call was not accepted: %s. %s" % (v.broken, AGAIN)}]
    said["tool_calls"], results = [], []
    for i, (call, problem) in enumerate(zip(v.calls, v.problems)):
        function = call.get("function") or {}
        try:  # a template reads the arguments of the history: they have to be a JSON object there
            arguments = function.get("arguments") if isinstance(json.loads(function.get("arguments")), dict) else "{}"
        except (ValueError, TypeError):
            arguments = "{}"
        call = {"id": call.get("id") or "call_retry_%d" % i, "type": "function", "function": {"name": str(function.get("name") or ""), "arguments": arguments}}
        said["tool_calls"].append(call)
        why = "Error, invalid tool call: %s. " % problem if problem else "Not run, because another call of this turn was invalid. "
        results.append({"role": "tool", "tool_call_id": call["id"], "content": why + AGAIN})
    return [said] + results


# ---- the reply to the program

class Turn:
    """one streamed answer, as far as it was heard. sent: characters of the text that the program has"""

    def __init__(self):
        self.content, self.thought, self.calls, self.sent = "", "", {}, 0
        self.tokens, self.finish, self.final, self.usage, self.done = 0, None, None, None, False

    def releasable(self):
        """up to where the text can go on now: not into what is, or may become, a call"""
        start = call_start(self.content)
        if start is not None:
            return start
        for n in range(len(OPEN) - 1, 0, -1):
            if self.content.endswith((OPEN[:n], XML[:n])):
                return len(self.content) - n
        return len(self.content)

    def add_call(self, piece):
        c = self.calls.setdefault(piece.get("index", 0), {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
        c["id"] = piece.get("id") or c["id"]
        for key in ("name", "arguments"):
            c["function"][key] += (piece.get("function") or {}).get(key) or ""


class Reply:
    """one reply to the program, made of the model's answer and at most one more. handler: the server's request handler; connect(): a new
    http.client connection to the engine; path, headers: of the request as it goes on; body: the parsed chat request, for which wanted() is true"""

    def __init__(self, handler, connect, path, headers, body):
        self.handler, self.connect, self.path, self.headers, self.body = handler, connect, path, headers, body
        self.tools, self.started, self.up, self.wrote = tools_of(body), False, None, 0.0
        self.prompt, self.spent, self.mended, self.written, self.retried, self.left = 0, 0, 0, 0, 0, 0
        self.limit = next((body[k] for k in ("max_completion_tokens", "max_tokens") if isinstance(body.get(k), int) and body[k] > 0), None)

    def run(self):
        """the prompt's tokens, 0 if unknown. Raises front.NoAnswer if nothing came and nothing was sent"""
        try:
            self.streamed() if self.body.get("stream") else self.whole()
        except (OSError, http.client.HTTPException) as e:
            if not self.started:
                raise front.NoAnswer(str(e)) from e
        finally:
            if self.up:
                self.up.close()
        return self.prompt

    def report(self):
        """a line for the log, None if there is nothing to say. Numbers only, never text of the chat"""
        if not (self.mended or self.written or self.retried or self.left):
            return None
        return "%d calls mended, %d read from the text, %d second tries, %d left invalid" % (self.mended, self.written, self.retried, self.left)

    # ---- the model's side

    def ask(self, body):
        """the engine's response; None: the program hung up"""
        if self.up:
            self.up.close()
        self.up = self.connect()
        self.up.request("POST", self.path, json.dumps(body).encode(), self.headers)
        end = time.monotonic() + (self.up.sock.gettimeout() or 7200)
        while not select.select([self.up.sock], [], [], 1)[0]:
            if front.gone(self.handler.connection):
                return None
            if time.monotonic() > end:
                raise TimeoutError("no answer")
            self.sign()
        return self.up.getresponse()

    def second_try(self, v, thought):
        """the verdict with the calls of another answer, or None if that one is no better"""
        if self.limit is not None and self.spent >= self.limit:
            return None
        self.retried += 1
        body = {k: x for k, x in self.body.items() if k != "stream_options"}
        body.update(stream=False, messages=list(self.body.get("messages") or []) + retry_messages(v, thought))
        if self.limit is not None:
            body.update({k: self.limit - self.spent for k in LIMITS if body.get(k)})
        try:
            r = self.ask(body)
            if not r or r.status != 200:
                return None
            reply = json.loads(r.read())
            choice = reply["choices"][0]
            message = choice["message"]
            self.spent += (reply.get("usage") or {}).get("completion_tokens") or 0
            new = examine(self.tools, message.get("content"), message.get("tool_calls"), choice.get("finish_reason"))
        except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError, AttributeError):
            return None  # the first answer is still there
        if new.bad or not new.calls or choice.get("finish_reason") in CUT_OFF:
            return None
        out = Verdict(v.head if v.broken else v.content, new.calls)
        out.head, out.cut, out.mended, out.written = v.head, bool(v.broken), new.mended, new.written
        return out

    def judge(self, content, thought, calls, finish):
        v = examine(self.tools, content, calls, finish)
        if v.bad:
            v = self.second_try(v, thought) or v
        self.left += sum(map(bool, v.problems)) + bool(v.broken)
        self.mended += v.mended
        self.written += len(v.calls) if v.written else 0
        return v

    def total(self, usage):
        completion = max(self.spent, usage.get("completion_tokens") or 0)
        return dict(usage, completion_tokens=completion, total_tokens=(usage.get("prompt_tokens") or 0) + completion)

    # ---- the program's side

    def head(self, status, kind, length=None):
        h, self.started = self.handler, True
        h.close_connection = True
        h.send_response(status)
        h.send_header("Content-Type", kind)
        if length is not None:
            h.send_header("Content-Length", str(length))
        h.send_header("Connection", "close")
        h.end_headers()

    def write(self, data):
        self.handler.wfile.write(data)
        self.handler.wfile.flush()
        self.wrote = time.monotonic()

    def sign(self):
        """a comment line of the event stream, so that the program does not give up on a held call"""
        if self.started and self.body.get("stream") and time.monotonic() - self.wrote > QUIET:
            self.write(b": tool call\n\n")

    def send_data(self, status, kind, data):
        self.head(status, kind, len(data))
        self.write(data)

    def send(self, chunk, delta, finish=None):
        """an event with the names of the chunk it is made from"""
        chunk = {k: x for k, x in chunk.items() if k not in ("choices", "usage")}
        self.write(b"data: " + json.dumps(dict(chunk, choices=[{"index": 0, "delta": delta, "finish_reason": finish}])).encode() + b"\n\n")

    # ---- not streamed

    def whole(self):
        r = self.ask(self.body)
        if not r:
            return
        data, kind = r.read(), r.getheader("Content-Type", "application/json")
        try:
            reply = json.loads(data)
            choice = reply["choices"][0]
            message, usage = dict(choice["message"]), reply.get("usage") or {}
            calls = message.get("tool_calls") or []
            if r.status != 200:
                raise ValueError
            self.prompt, self.spent = usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0
            finish = choice.get("finish_reason")
            v = self.judge(message.get("content"), message.get("reasoning_content"), calls, finish)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            return self.send_data(r.status, kind, data)  # an error, or something we do not know: as it is
        if v.calls == calls and not v.cut and not self.retried:
            return self.send_data(r.status, kind, data)
        if v.cut:
            message["content"] = v.content or None
        if v.calls:
            message["tool_calls"] = v.calls
        reply["choices"] = [dict(choice, message=message, finish_reason="tool_calls" if v.calls and finish == "stop" else finish)]
        if usage:
            reply["usage"] = self.total(usage)
        self.send_data(200, "application/json", json.dumps(reply).encode())

    # ---- streamed

    def streamed(self):
        r = self.ask(self.body)
        if not r:
            return
        if r.status != 200:
            return self.send_data(r.status, r.getheader("Content-Type", "application/json"), r.read())
        self.head(200, r.getheader("Content-Type", "text/event-stream"))
        turn = self.listen(r)
        if turn:
            self.conclude(turn)

    def listen(self, r):
        """the answer, its text and thinking passed on as they come. None: the program hung up"""
        turn, rest = Turn(), b""
        while True:
            part = r.read1(65536)
            if front.gone(self.handler.connection):
                return None
            lines = (rest + part).split(b"\n")
            rest = lines.pop() if part else b""
            for line in lines:
                self.line(turn, line.rstrip(b"\r"))
                if turn.done:
                    return turn
            if not part:
                return turn

    def line(self, turn, line):
        if not line.startswith(b"data:"):
            if line:
                self.write(line + b"\n\n")
            return
        if line[5:].strip() == b"[DONE]":
            turn.done = True
            return
        try:
            chunk = json.loads(line[5:])
            if not chunk["choices"] and chunk.get("usage"):
                turn.usage = chunk
                return
            self.delta(turn, chunk, chunk["choices"][0])
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            self.write(line + b"\n\n")

    def delta(self, turn, chunk, choice):
        delta, finish = dict(choice.get("delta") or {}), choice.get("finish_reason")
        turn.tokens += any(delta.get(k) for k in ("content", "reasoning_content", "tool_calls"))
        turn.thought += delta.get("reasoning_content") or ""
        for piece in delta.pop("tool_calls", None) or []:
            turn.add_call(piece)
        text = delta.pop("content", None)
        if text:
            turn.content += text
            end = turn.releasable()
            if end > turn.sent:
                delta["content"], turn.sent = turn.content[turn.sent:end], end
        if finish:  # the end is held back until the calls are checked
            turn.finish, turn.final = finish, chunk
        if any(x is not None for x in delta.values()):
            self.send(chunk, delta)
        else:
            self.sign()

    def conclude(self, turn):
        """after the model's answer: what was held, checked, then the end"""
        calls = [turn.calls[i] for i in sorted(turn.calls)]
        usage = (turn.usage or turn.final or {}).get("usage") or {}
        self.prompt, self.spent = usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or turn.tokens
        if turn.finish:
            v = self.judge(turn.content, turn.thought, calls, turn.finish)
        else:
            v = Verdict(turn.content, calls)  # the stream broke off: as it came
        chunk = turn.final or turn.usage or {"object": "chat.completion.chunk"}
        rest = (v.head if v.cut else turn.content)[turn.sent:]
        if rest:
            self.send(chunk, {"content": rest})
        for i, call in enumerate(v.calls):
            self.send(chunk, {"tool_calls": [dict(call, index=i)]})
        if turn.final:
            final = turn.final
            end = "tool_calls" if v.calls and turn.finish == "stop" else turn.finish
            final["choices"] = [dict(final["choices"][0], delta={}, finish_reason=end)]
            if final.get("usage"):
                final["usage"] = self.total(final["usage"])
            self.write(b"data: " + json.dumps(final).encode() + b"\n\n")
        if turn.usage:
            self.write(b"data: " + json.dumps(dict(turn.usage, usage=self.total(turn.usage["usage"]))).encode() + b"\n\n")
        if turn.done:
            self.write(b"data: [DONE]\n\n")
