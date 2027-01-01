"""diet --recall: the model asks for text that the diet left out, the diet answers the call itself and lets the model go on. The program sees one
answer, streamed or not, and nothing of the call. What it is answered with comes from answer(), which diet.py makes from the messages of the request
in hand: nothing of a chat is kept for this, so no request reaches the text of another one.

The program's own calls pass through. If the model calls its tools and recall in one go, the program gets its own calls and recall is dropped: it has to
run them before the model can go on, and the model asks again then."""
import http.client
import json

import front

NAME = "recall"
TIMES = 3  # answers with text that one reply may get; after them one "no more", and a call after that ends the reply
TOOL = {"type": "function", "function": {
    "name": NAME, "description": "Get text of this chat that was left out to save room, word for word. Give either query (words to search for) or message "
    "(the number of a left-out message; part for the further parts of a long one). At most %d times in one reply." % TIMES,
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "message": {"type": "integer"}, "part": {"type": "integer"}}}}}
NO_MORE = "No more recall in this reply. Answer with what you have, or say what is missing."
NO_MORE_OF = "No more calls of %s in this reply. Answer with what you have, or say what is missing."
LIMITS = ("max_tokens", "max_completion_tokens")


def offered(body, name=NAME):
    """may the tool be added to this request? Not where the program rules out a call of it: one answer is wanted of several, another tool or none
    has to be called, the form of the answer is prescribed, or a tool of its own has the name"""
    return (body.get("tool_choice") in (None, "auto") and body.get("n") in (None, 1) and not any(body.get(k) for k in ("functions", "grammar", "json_schema"))
            and (body.get("response_format") or {}).get("type", "text") == "text"
            and all((t.get("function") or {}).get("name") != name for t in body.get("tools") or []))


def with_tool(body, parameters=None):
    """parameters: more of them for recall (diet_trim.PARAMETER: a shortened tool result by its id)"""
    tool = TOOL
    if parameters:
        f = TOOL["function"]
        tool = dict(TOOL, function=dict(f, description=f["description"] + " Or give result (the id of a shortened tool result).",
                                        parameters=dict(f["parameters"], properties=dict(f["parameters"]["properties"], **parameters))))
    return dict(body, tools=list(body.get("tools") or []) + [tool])


class Turn:
    """one answer of the model, as far as it was streamed"""

    def __init__(self):
        self.content, self.thought, self.calls = [], [], {}  # calls: {index: call, "out": the index the program knows it by, None while held back}
        self.shown, self.tokens, self.finish, self.final, self.usage, self.done = 0, 0, None, None, None, False


class Reply:
    """one reply to the program, made of one or more answers of the model. body: the request with the tool, answer(arguments): the text for a call of
    recall, or {name: function of the arguments} for the tools that are answered here (the pool: also math)"""

    def __init__(self, handler, connect, path, headers, body, answer):
        self.handler, self.connect, self.path, self.headers, self.body = handler, connect, path, headers, body
        self.answers = answer if isinstance(answer, dict) else {NAME: answer}
        self.rounds, self.asked, self.refused, self.started, self.first = 0, 0, False, False, None
        self.prompt, self.spent = 0, 0  # tokens of the first prompt, which is the one without recalls; tokens written by all answers
        self.limit = next((body[k] for k in ("max_completion_tokens", "max_tokens") if isinstance(body.get(k), int) and body[k] > 0), None)
        self.up = self.response = None

    def run(self):
        """the prompt's tokens, 0 if unknown. Raises front.NoAnswer if nothing came and nothing was sent"""
        try:
            self.streamed() if self.body.get("stream") else self.whole()
        except (OSError, http.client.HTTPException) as e:
            if not self.started:
                raise front.NoAnswer(str(e)) from e
        finally:
            self.close()
        return self.prompt

    # ---- the model's side

    def ask(self):
        """the model's answer to what there is now; None: the program hung up"""
        self.close()
        self.rounds += 1
        self.up = self.connect()
        self.up.request("POST", self.path, json.dumps(self.body).encode(), self.headers)
        self.response = front.answer_for(self.handler.connection, self.up)
        return self.response

    def close(self):
        for x in (self.response, self.up):
            if x:
                x.close()

    def count(self, usage, tokens=0):
        usage = usage if isinstance(usage, dict) else {}
        if self.rounds == 1:
            self.prompt = usage.get("prompt_tokens") or 0
        self.spent += usage.get("completion_tokens") or tokens

    def total(self, usage):
        return dict(usage, prompt_tokens=self.prompt, completion_tokens=self.spent, total_tokens=self.prompt + self.spent)

    def used_up(self):
        return self.limit is not None and self.spent >= self.limit

    def goes_on(self, mine, theirs, finish):
        """is this answer only a wish for left-out text, and may it be answered?"""
        return bool(mine) and not theirs and finish in ("tool_calls", "stop") and not self.refused and not self.used_up()

    def ends_as(self, mine, theirs, finish):
        """the finish_reason of the reply's last answer"""
        if mine and not theirs:
            return "length" if self.used_up() or finish == "length" else "stop" if finish == "tool_calls" else finish
        return finish

    def take(self, content, thought, mine):
        """the model's calls and our answers go behind what it has read"""
        calls, results = [], []
        for call in mine[:TIMES + 1]:
            self.asked += 1
            self.refused = self.asked > TIMES
            name = call["function"]["name"]
            call = {"id": call.get("id") or "%s_%d" % (name, self.asked), "type": "function",
                    "function": {"name": name, "arguments": call["function"].get("arguments") or "{}"}}
            calls.append(call)
            no = NO_MORE if name == NAME else NO_MORE_OF % name
            results.append({"role": "tool", "tool_call_id": call["id"], "content": no if self.refused else self.answers[name](call["function"]["arguments"])})
        said = {"role": "assistant", "content": content, "tool_calls": calls}
        if thought:
            said["reasoning_content"] = thought
        self.body = dict(self.body, messages=self.body["messages"] + [said] + results)
        if self.limit is not None:
            self.body.update({k: self.limit - self.spent for k in LIMITS if self.body.get(k)})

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

    def send(self, chunk):
        """one event of the stream; all carry the name of the first answer"""
        if self.first is None:
            self.first = {k: chunk[k] for k in ("id", "created") if k in chunk}
        self.write(b"data: " + json.dumps(dict(chunk, **self.first)).encode() + b"\n\n")

    # ---- not streamed

    def whole(self):
        content, thought = [], []
        while r := self.ask():
            data = r.read()
            try:
                reply = json.loads(data)
                choice = reply["choices"][0]
                message = choice["message"]
                calls = message.get("tool_calls") or []
                mine = [c for c in calls if c["function"]["name"] in self.answers]
            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                reply = None
            if reply is None or r.status != 200:  # an error, or something we do not know: as it is
                self.head(r.status, r.getheader("Content-Type", "application/json"), len(data))
                return self.write(data)
            self.count(reply.get("usage"))
            theirs, finish = [c for c in calls if c not in mine], choice.get("finish_reason")
            content.append(message.get("content") or "")
            thought.append(message.get("reasoning_content") or "")
            if self.goes_on(mine, theirs, finish):
                self.take(content[-1], thought[-1], mine)
                continue
            if mine or self.rounds > 1:
                data = self.joined(reply, choice, message, "".join(content), "".join(thought), mine, theirs, finish)
            self.head(200, "application/json", len(data))
            return self.write(data)

    def joined(self, reply, choice, message, content, thought, mine, theirs, finish):
        """the last answer with what the ones before said, and without recall"""
        message = dict(message, content=content or message.get("content"))
        if thought:
            message["reasoning_content"] = thought
        message.pop("tool_calls", None)
        if theirs:
            message["tool_calls"] = theirs
        reply["choices"] = [dict(choice, message=message, finish_reason=self.ends_as(mine, theirs, finish))]
        if reply.get("usage"):
            reply["usage"] = self.total(reply["usage"])
        return json.dumps(reply).encode()

    # ---- streamed

    def streamed(self):
        while r := self.ask():
            if r.status != 200:
                return self.failed(r)
            if not self.started:
                self.head(200, r.getheader("Content-Type", "text/event-stream"))
            turn = self.listen(r)
            if turn is None:
                return
            self.count((turn.usage or turn.final or {}).get("usage"), turn.tokens)
            mine = [c for c in turn.calls.values() if c["out"] is None and c["function"]["name"] in self.answers]
            held = [c for c in turn.calls.values() if c["out"] is None and c not in mine]
            if held:  # a name of its own that begins like "recall"
                chunk = {k: v for k, v in (turn.final or {}).items() if k != "usage"}
                self.send(dict(chunk, choices=[{"index": 0, "finish_reason": None, "delta": {"tool_calls": [self.show(turn, c) for c in held]}}]))
            theirs = turn.shown
            if not self.goes_on(mine, theirs, turn.finish):
                return self.end(turn, self.ends_as(mine, theirs, turn.finish))
            self.take("".join(turn.content), "".join(turn.thought), mine)

    def failed(self, r):
        """the model's server refuses: as it is, or as an event if the stream has begun"""
        data = r.read()
        if not self.started:
            self.head(r.status, r.getheader("Content-Type", "application/json"), len(data))
            return self.write(data)
        try:
            error = json.loads(data)["error"]
        except (ValueError, KeyError, TypeError):
            error = {"message": "the model's server answered %d" % r.status, "type": "server_error"}
        self.write(b"data: " + json.dumps({"error": error}).encode() + b"\n\n")

    def listen(self, r):
        """one answer of the model: passed on as it comes, but for its calls of recall and its end. None: the program hung up"""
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
        turn.tokens += any(delta.get(k) for k in ("content", "reasoning_content", "tool_calls"))  # an engine streams one token at a time
        for key, into in (("content", turn.content), ("reasoning_content", turn.thought)):
            if delta.get(key):
                into.append(delta[key])
        calls = [x for x in [self.call(turn, c) for c in delta.pop("tool_calls", None) or []] if x]
        if calls:
            delta["tool_calls"] = calls
        if self.rounds > 1:
            delta.pop("role", None)
        if finish:  # the end is held back until we know that it is the reply's
            turn.finish, turn.final = finish, dict(chunk, choices=[dict(choice, delta={})])
            chunk, choice = {k: v for k, v in chunk.items() if k != "usage"}, dict(choice, finish_reason=None)
        if any(v is not None for v in delta.values()):
            self.send(dict(chunk, choices=[dict(choice, delta=delta)]))

    def call(self, turn, piece):
        """a piece of a tool call: what of it the program gets now. A call is held back while its name can still become "recall\""""
        function = piece.get("function") or {}
        c = turn.calls.setdefault(piece.get("index", 0), {"id": None, "out": None, "function": {"name": "", "arguments": ""}})
        c["id"] = piece.get("id") or c["id"]
        for k in ("name", "arguments"):
            c["function"][k] += function.get(k) or ""
        if c["out"] is not None:
            return dict(piece, index=c["out"])
        name = c["function"]["name"]
        return self.show(turn, c) if name and not any(n.startswith(name) for n in self.answers) else None

    @staticmethod
    def show(turn, c):
        """a held call of the program's own, from its beginning"""
        c["out"], turn.shown = turn.shown, turn.shown + 1
        return {"index": c["out"], "id": c["id"], "type": "function", "function": dict(c["function"])}

    def end(self, turn, finish):
        if turn.final:
            final = turn.final
            final["choices"][0]["finish_reason"] = finish
            if final.get("usage"):
                final["usage"] = self.total(final["usage"])
            self.send(final)
        if turn.usage:
            self.send(dict(turn.usage, usage=self.total(turn.usage["usage"])))
        if turn.done:
            self.write(b"data: [DONE]\n\n")
