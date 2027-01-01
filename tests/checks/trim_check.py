#!/usr/bin/env python3
"""Check of scripts/servers/diet_trim.py: shortened tool results in all three APIs. python3 tests/checks/trim_check.py"""
import copy
import json
import os
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE + "/../../scripts/servers")
import diet_trim as T  # noqa: E402


def check(what, ok):
    if not ok:
        raise SystemExit("FAILED: " + what)
    print("ok      : " + what)


WORDS = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta")
LOG = "".join("step %d builds %s of %s\n" % (i, WORDS[i % 7], WORDS[i * 3 % 5]) for i in range(1500))
LOG = LOG.replace("step 700 builds", "src/a.c:7: error: LOST_SEMICOLON\nstep 700 builds").replace("step 900 builds", "ValueError: BAD_NUMBER\nstep 900 builds")


def texts():
    short = "all fine\n" * 5
    check("a short result stays", T.trim_text(short) is short)
    out = T.trim_text(LOG)
    check("a long one gets short", len(out) < T.LIMIT * 1.05 and out.startswith(T.MARK))
    check("the beginning and the end stay", "step 0 builds" in out and out.endswith("step 1499 builds %s of %s\n" % (WORDS[1499 % 7], WORDS[1499 * 3 % 5])))
    check("error lines of the middle stay", "error: LOST_SEMICOLON" in out and "ValueError: BAD_NUMBER" in out)
    check("the gap is told", "characters left out, lines " in out)
    check("the same text gives the same bytes", T.trim_text(LOG) == out)
    check("shortened once only", T.trim_text(out) is out)
    same = "retrying the connection\n" * 2000 + "done\n"
    check("repeats become a count", "the line above 1999 more times" in T.trim_text(same) and len(T.trim_text(same)) < 500)
    alike = "".join("downloaded %d of 5000 files\n" % i for i in range(5000))
    check("lines that differ in numbers only", "4998 more lines like these" in T.trim_text(alike) and "downloaded 4999 of" in T.trim_text(alike))
    trace = '  File "deep.py", line 5, in walk_the_whole_tree\n    return walk_the_whole_tree(node.left_child_of_it)\n' * 500
    check("a block that repeats", "996 lines left out that were above already" in T.trim_text(trace) and len(T.trim_text(trace)) < 1000)
    one = '{"rows": [' + ", ".join('"%s%s"' % (WORDS[i % 7], "x" * (i % 11)) for i in range(5000)) + ', "error: IN_THE_MIDDLE"]}'
    check("one long line", len(T.trim_text(one)) < T.LIMIT * 1.1 and "IN_THE_MIDDLE" in T.trim_text(one))
    many = "".join("error: number %d of %s\n" % (i, WORDS[i % 7]) for i in range(3000))
    check("more errors than room: first and last", len(T.trim_text(many)) < T.LIMIT * 1.4 and "number 0 of" in T.trim_text(many) and "number 2999 of" in T.trim_text(many))
    bar = "".join("\r%d%%" % i for i in range(3000)) + "\ndone\n"
    check("a progress bar shows its last state", "2999%\n" in T.trim_text(bar) and len(T.trim_text(bar)) < 500)


def requests():
    chat = {"messages": [{"role": "user", "content": "build it"},
                         {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run", "arguments": "{}"}}]},
                         {"role": "tool", "tool_call_id": "c1", "content": LOG}]}
    messages = {"messages": [{"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "run", "input": {}}]},
                             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "is_error": True, "cache_control": {"type": "ephemeral"},
                                                           "content": [{"type": "text", "text": LOG}, {"type": "image", "source": {}}]},
                                                          {"type": "text", "text": LOG}]}]}
    responses = {"input": [{"type": "function_call", "call_id": "f1", "name": "run", "arguments": "{}"},
                           {"type": "function_call_output", "call_id": "f1", "output": LOG}]}
    for api, path, body in (("chat", "/v1/chat/completions", chat), ("messages", "/v1/messages?beta=true", messages), ("responses", "/v1/responses", responses)):
        before = copy.deepcopy(body)
        check(api + ": the path", T.api_of(path) == api)
        less, done = T.trim_body(body, api)
        check(api + ": shortened, the request itself unchanged", done["results"] == 1 and done["saved"] > 10000 and body == before and less != body)
        field = "input" if api == "responses" else "messages"
        longer = dict(body, **{field: body[field] + [{"role": "user", "content": "and now?"}]})
        again = T.trim_body(copy.deepcopy(longer), api)[0]
        check(api + ": what was sent stays byte for byte", json.dumps(again[field][:len(less[field])]) == json.dumps(less[field]))
        key = T.key_of(LOG)
        check(api + ": the original can be got", [(k, n) for k, n, _ in T.results(body, api)] == [(key, "run")] and key in json.dumps(less)
              and "".join(T.original(body, api, key, p, 12000).split("\n", 1)[1] for p in range(1, len(LOG) // 12000 + 2)) == LOG)
        check(api + ": kept whole on request", T.trim_body(body, api, keep=T.keys(body, api))[0] is body and T.trim_body(body, api, whole=("run",))[0] is body)
    less = T.trim_body(messages, "messages")[0]["messages"][1]["content"]
    check("pictures, marks and the user's own text stay", less[0]["content"][1] == {"type": "image", "source": {}} and less[0]["cache_control"]
          and less[0]["is_error"] and less[1]["text"] == LOG)
    recall = T.trim_body(chat, "chat", how=T.RECALL)[0]["messages"][2]["content"]
    check("the note names recall", 'recall(result="%s")' % T.key_of(LOG) in recall)
    got = T.recalled(chat, "chat", json.dumps({"result": T.key_of(LOG), "part": 2}))
    check("recall with a result's id", got.split("\n", 1)[1] == LOG[12000:24000] and "no result" in T.recalled(chat, "chat", '{"result": "nope"}'))
    check("other calls of recall are not ours", T.recalled(chat, "chat", '{"query": "x"}') is None and T.recalled(chat, "chat", "[") is None)
    parts = {"messages": [{"role": "tool", "tool_call_id": "x", "content": [{"type": "text", "text": LOG}, {"type": "text", "text": LOG[::-1]}]}]}
    check("several texts share the limit", sum(len(p["text"]) for p in T.trim_body(parts, "chat")[0]["messages"][0]["content"]) < T.LIMIT * 1.2)
    odd = {"messages": [None, {"role": "tool", "content": None}, {"role": "user", "content": LOG}]}
    check("what is not a tool result stays", T.trim_body(odd, "chat")[0] is odd and T.trim_body({"input": "hi"}, "responses")[0] == {"input": "hi"})


def processes():
    code = "import sys; sys.path.insert(0, %r); import diet_trim; sys.stdout.write(diet_trim.trim_text(sys.stdin.read()))" % (HERE + "/../../scripts/servers")
    runs = {subprocess.run([sys.executable, "-B", "-c", code], input=LOG, capture_output=True, text=True, env=dict(os.environ, PYTHONHASHSEED=seed), check=True).stdout
            for seed in ("1", "2")}
    check("the same bytes in another process", runs == {T.trim_text(LOG)})


if __name__ == "__main__":
    texts()
    requests()
    processes()
    print("all good")
