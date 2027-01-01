"""The pool: a reply that the pool makes itself, for an agent with "recall" or "math" (diet_recall.py: the model's calls are answered here) or with
"tool_repair" (tool_repair.py: its calls are checked). A part of pools.py; OpenAI chat requests only. Such a request does not go on with another server
when this one breaks off, as pools_server.relay() does."""
import json

import diet_recall
import front
import tool_repair


def checks(handler, body):
    """are the tool calls of this request's answer checked?"""
    return bool(handler.agent and handler.agent[1].get("tool_repair")) and handler.path.split("?")[0] == "/v1/chat/completions" and tool_repair.wanted(body)


def wanted(handler, body):
    """does the pool make this reply itself?"""
    return bool(handler.loop) or checks(handler, body)


class Through:
    """the pool's handler as a Reply uses one. The head of the answer may be out already (a wait for the model), and what is written is counted"""

    def __init__(self, handler, started):
        self.handler, self.connection, self.record = handler, handler.connection, handler.record
        self.wfile, self.started, self.refused, self.close_connection = self, bool(started), False, True

    def send_response(self, code):
        self.record.status = code
        self.refused = self.started and code != 200
        if not self.started:
            self.handler.close_connection = True
            self.handler.send_response(code)

    def send_header(self, name, value):
        if not self.started:
            self.handler.send_header(name, value)

    def end_headers(self):
        if not self.started:
            self.handler.end_headers()

    def write(self, data):
        if self.refused:  # the program reads a stream already: the engine's refusal as an event
            try:
                error = json.loads(data)["error"]
            except (ValueError, KeyError, TypeError):
                error = {"message": "the model's server refuses", "type": "server_error"}
            data = b"data: " + json.dumps({"error": error}).encode() + b"\n\n"
        self.handler.wfile.write(data)
        self.record.add(data)

    def flush(self):
        self.handler.wfile.flush()


def reply(handler, server, connect, headers, data, started, body, more):
    """as Handler.relay(). data: the request's bytes for that server, headers: with its key. None: done; else what the next server is to do"""
    out = Through(handler, started)
    handler.record.goes(server)
    sent, args = json.loads(data), (out, connect, handler.path, headers)
    made = diet_recall.Reply(*args, sent, handler.loop) if handler.loop else tool_repair.Reply(*args, sent)
    try:
        made.run()
    except front.NoAnswer:
        if more:
            return body, started
        handler.record.done("the server does not answer")
        return handler.fail(started, "the pool %s does not answer yet" % server)
    finally:
        if not handler.loop and (said := made.report()):
            print("repair  : %s" % said, flush=True)
    if handler.loop and made.asked:
        print("context : the model used %d tool calls that the pool answers" % made.asked, flush=True)
    handler.record.done()
    return None
