#!/usr/bin/env python3
"""Check of scripts/servers/tool_repair.py without a model: the engine is a stand-in that says what the script gives it. python3 tests/checks/tool_repair_check.py"""
import http.client
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../../scripts")
import script_folders  # noqa: E402,F401
import tool_repair as R  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "required": ["path"], "additionalProperties": False, "properties": {
    "path": {"type": "string"}, "limit": {"type": "integer"}, "follow": {"type": "boolean"}, "mode": {"enum": ["text", "hex"]},
    "lines": {"type": "array", "items": {"type": "integer"}}, "note": {"anyOf": [{"type": "string"}, {"type": "null"}]}}}}}]
NAMES = R.tools_of({"tools": TOOLS})
failed = []


def check(what, ok, got=None):
    print("%s %s" % ("ok  " if ok else "FAIL", what))
    if not ok:
        failed.append(what)
        print("     got: %.600r" % (got,))


def call(arguments, name="read_file", id="c1"):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


def mended(arguments, name="read_file"):
    got, problem = R.check_call(call(arguments, name), NAMES)
    return got["function"]["name"], json.loads(got["function"]["arguments"]) if not problem else None, problem


def units():
    exact = '{"path":  "a.py"}'
    check("a good call stays as it is, byte for byte", R.check_call(call(exact), NAMES)[0]["function"]["arguments"] == exact)
    for what, text, want in (
            ("a comma too many and a bracket too few", '{"path": "a,}", "limit": 5,', None),
            ("a bracket too few", '{"path": "a", "lines": [1, 2', {"path": "a", "lines": [1, 2]}),
            ("commas too many, True", '{"path": "True,]", "follow": True, "lines": [1,],}', {"path": "True,]", "follow": True, "lines": [1]}),
            ("single quotes", "{'path': 'a'}", {"path": "a"}),
            ("a line break in a string", '{"path": "a\nb"}', {"path": "a\nb"}),
            ("JSON in a string", json.dumps('{"path": "a"}'), {"path": "a"}),
            ("numbers and truth values as strings", '{"path": 7, "limit": "20", "follow": "False", "lines": "[1, \\"2\\"]"}',
             {"path": "7", "limit": 20, "follow": False, "lines": [1, 2]}),
            ("one where a list is wanted, case of a choice", '{"path": "a", "lines": 3, "mode": "HEX"}', {"path": "a", "lines": [3], "mode": "hex"}),
            ("null for what may be left out", '{"path": "a", "limit": null, "note": null}', {"path": "a", "note": None}),
            ("a parameter's name in another case", '{"Path": "a"}', {"path": "a"}),
            ("a string that does not end is not closed", '{"path": "a', None),
            ("a missing parameter is not made up", '{"limit": 1}', None),
            ("an unknown parameter", '{"path": "a", "colour": 1}', None),
            ("a word for a number", '{"path": "a", "limit": "many"}', None)):
        got = mended(text)
        check(what, got[1] == want and bool(got[2]) == (want is None), got)
    check("a tool's name with - and capitals", mended('{"path": "a"}', "functions.Read-File")[0] == "read_file")
    check("a name is not guessed by likeness", "no tool" in (mended('{"path": "a"}', "read")[2] or ""))
    off = [{}, {"tools": []}, {"tools": TOOLS, "tool_choice": "none"}, {"tools": TOOLS, "n": 2}]
    check("nothing to check without tools", not any(map(R.wanted, off)) and R.wanted({"tools": TOOLS}))


XML = "<tool_call>\n<function=read_file>\n<parameter=path>\na </function> b\n</parameter>\n<parameter=limit>\n3\n</parameter>\n</function>\n</tool_call>"
HERMES = '<tool_call>\n{"name": "read_file", "arguments": {"path": "a"}}\n</tool_call>'


def text_units():
    for what, text, want in (("Qwen's form", "I look.\n" + XML, {"path": "a </function> b", "limit": 3}), ("the JSON form", HERMES, {"path": "a"}),
                             ("two of them", HERMES + "\n" + HERMES, {"path": "a"})):
        v = R.examine(NAMES, text, [], "stop")
        check("a call in the text, " + what, v.written and not v.bad and json.loads(v.calls[-1]["function"]["arguments"]) == want and "<" not in v.content, vars(v))
    for what, text in (("in a code block", "Like this:\n```\n" + HERMES), ("in backquotes", "`" + HERMES), ("followed by text", HERMES + "\nThat is the form."),
                       ("only named", "Qwen marks calls with <tool_call> and ends them.")):
        v = R.examine(NAMES, text, [], "stop")
        check("no call %s" % what, not v.calls and not v.bad and v.content == text, vars(v))
    v = R.examine(NAMES, HERMES, [], "length")
    check("a cut-off answer is not touched", v.content == HERMES and not v.calls, vars(v))
    v = R.examine(NAMES, '<tool_call>\n{"name": "read_file", "arguments": {oops}}\n</tool_call>', [], "stop")
    check("a call in the text that cannot be read is invalid", v.broken and not v.calls, vars(v))


script, seen = [], []  # answers that the stand-in engine gives next: (content, calls, finish) or a status


class Engine(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        seen.append(body)
        answer = script.pop(0)
        if isinstance(answer, int):
            self.send_response(answer)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            return self.wfile.write(b'{"error": {"message": "no"}}')
        content, calls, finish = answer
        usage = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream" if body.get("stream") else "application/json")
        self.end_headers()
        if not body.get("stream"):
            message = {"role": "assistant", "content": content, **({"tool_calls": calls} if calls else {})}
            return self.wfile.write(json.dumps({"id": "x", "choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": usage}).encode())
        deltas = [{"role": "assistant"}] + [{"content": content[i:i + 4]} for i in range(0, len(content or ""), 4)]
        for i, c in enumerate(calls):
            args = c["function"]["arguments"]
            deltas.append({"tool_calls": [{"index": i, "id": c["id"], "function": {"name": c["function"]["name"], "arguments": ""}}]})
            deltas += [{"tool_calls": [{"index": i, "function": {"arguments": args[k:k + 5]}}]} for k in range(0, len(args), 5)]
        chunks = [{"id": "x", "choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in deltas]
        chunks += [{"id": "x", "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}, {"id": "x", "choices": [], "usage": usage}]
        for c in chunks:
            self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


class Front(BaseHTTPRequestHandler):
    engine, last = 0, None

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Front.last = R.Reply(self, lambda: http.client.HTTPConnection("127.0.0.1", Front.engine, timeout=10), self.path, {}, body)
        Front.last.run()


def serve(handler):
    s = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s.server_address[1]


def ask(port, streamed, *answers):
    """(status, content, calls, finish, usage) as the program puts it together"""
    script[:], seen[:] = answers, []
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": "go"}], "tools": TOOLS, "stream": streamed}))
    r = c.getresponse()
    data = r.read()
    c.close()
    if r.status != 200:
        return r.status, data, [], None, None
    if not streamed:
        d = json.loads(data)
        choice = d["choices"][0]
        return 200, choice["message"].get("content") or "", choice["message"].get("tool_calls") or [], choice["finish_reason"], d["usage"]
    content, calls, finish, usage = "", {}, None, None
    for line in data.split(b"\n"):
        if line.startswith(b"data: {"):
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            for choice in d["choices"]:
                finish = choice["finish_reason"] or finish
                content += choice["delta"].get("content") or ""
                for p in choice["delta"].get("tool_calls") or []:
                    calls[p["index"]] = p
    return 200, content, [calls[i] for i in sorted(calls)], finish, usage


def args(got):
    return [json.loads(c["function"]["arguments"]) for c in got[2]]


def server_checks(port, streamed):
    how = ", streamed" if streamed else ""
    got = ask(port, streamed, ("Look.", [call('{"path": "a", "limit": "2",}')], "tool_calls"))
    check("mended, no second request" + how, args(got) == [{"path": "a", "limit": 2}] and got[1] == "Look." and got[3] == "tool_calls" and len(seen) == 1, got)
    got = ask(port, streamed, ("Look. <b> <tool\n" + XML, [], "stop"))
    check("read from the text, which is taken out" + how, got[1].rstrip() == "Look. <b> <tool" and got[3] == "tool_calls" and args(got)[0]["limit"] == 3, got)
    got = ask(port, streamed, ("a <tool", [], "stop"))
    check("a text that only begins like a call is whole" + how, got[1] == "a <tool" and not got[2] and got[3] == "stop", got)
    bad, good = call('{"limit": 1}', id="c1"), call('{"path": "b"}', id="c3")
    got = ask(port, streamed, ("Hm.", [call('{"path": "a"}'), dict(bad, id="c2")], "tool_calls"), ("sorry", [good], "tool_calls"))
    asked = seen[-1]["messages"]
    check("asked once more, only the new calls are given" + how, len(seen) == 2 and args(got) == [{"path": "b"}] and got[1] == "Hm." and seen[-1]["stream"] is False
          and got[4]["completion_tokens"] == 20 and got[4]["total_tokens"] == 120, (got, len(seen)))
    check("... with an error for each call" + how, [m["role"] for m in asked[-3:]] == ["assistant", "tool", "tool"] and "path is missing" in asked[-1]["content"]
          and asked[-2]["content"].startswith("Not run") and asked[-1]["tool_call_id"] == "c2", asked)
    for what, second in (("is no better", ("x", [bad], "tool_calls")), ("has no call", ("I give up", [], "stop")), ("fails", 500)):
        got = ask(port, streamed, ("Hm.", [bad], "tool_calls"), second)
        check("the second try %s: the first answer%s" % (what, how), len(seen) == 2 and got[1] == "Hm." and args(got) == [{"limit": 1}] and Front.last.left == 1, got)
    broken = '<tool_call>\n{"name": "read_file", "arguments": {oops}}\n</tool_call>'
    got = ask(port, streamed, (broken, [], "stop"), ("", [good], "tool_calls"))
    check("an unreadable call in the text is asked for again" + how, got[1] == "" and args(got) == [{"path": "b"}] and got[3] == "tool_calls", got)
    got = ask(port, streamed, ("", [call('{"path": "a')], "length"))
    check("cut off: as it is, no second try" + how, len(seen) == 1 and got[2][0]["function"]["arguments"] == '{"path": "a' and got[3] == "length", got)
    got = ask(port, streamed, 400)
    check("an error of the engine goes on" + how, got[0] == 400 and b"no" in got[1], got)


def main():
    t = time.monotonic()
    units()
    text_units()
    Front.engine = serve(Engine)
    port = serve(Front)
    for streamed in (False, True):
        server_checks(port, streamed)
    print("%s (%.1f s)" % ("FAILED: %d" % len(failed) if failed else "all ok", time.monotonic() - t))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
