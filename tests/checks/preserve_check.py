#!/usr/bin/env python3
"""scripts/servers/preserve.py: preserved thinking, switched for one chat while it runs. A line in the chat, the command, both in turn, over both APIs, through a real front door
to a stand-in for the engine. No engine and no model: what RustingStrata makes of `preserve_thinking` and of thinking that is left out is tested with the engine itself."""
import contextlib
import io
import json
import os
import sys
import tempfile

from quiet_standin import D, Engine, ask, front_door

import preserve as P  # noqa: E402  (quiet_standin puts scripts/ on the import path)

failed = []
CHAT, MESSAGES = P.CHAT, P.MESSAGES


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)), flush=True)
    if not ok:
        failed.append(name)


def user(text):
    return {"role": "user", "content": text}


def reply(text, thought="hm"):
    return {"role": "assistant", "content": text, "reasoning_content": thought}


def lines_check():
    cut = P.cut
    check("a command is the first or the last line, alone in it", cut("#preserve off") == ("", "off") and cut("/preserve ON \n") == ("", "on") and cut("Go on.\n#preserve auto") == ("Go on.", "auto")
          and cut("#preserve off\n\nGo on.\nNow.") == ("Go on.\nNow.", "off") and cut("#preserve") == ("", ""))
    texts = ("a\n#preserve off\nb", "what does #preserve off do?", "#preserve offline", "#preserved", "preserve off", "# preserve off", "", "\n")
    check("... everything else stays as it is", all(cut(t) == (t, None) for t in texts), [cut(t) for t in texts])
    m = [user("one"), reply("1"), user("#preserve off"), {"role": "assistant", "content": P.SAID + "off."}, user("two\n#preserve on"), reply("2"), user("three")]
    clean, found, alone = P.commands(m)
    check("the model sees neither the lines nor the door's answers", clean == [m[0], m[1], user("two"), m[5], m[6]] and found == ["off", "on"] and not alone and m[4]["content"].endswith("on"), clean)
    m = [user("#preserve off"), reply("What do you mean?"), user("x")]
    check("a line that the model answered, past the door, stays in the chat and sets nothing", P.commands(m) == (m, [], False))
    tool = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1", "content": [{"type": "text", "text": "#preserve off"}]}]}
    note = {"role": "user", "content": [{"type": "text", "text": "<system-reminder>be good</system-reminder>\n#preserve off"}]}
    check("what a tool or the agent itself wrote is no command", P.commands([tool, note, {"role": "tool", "content": "#preserve off"}])[1:] == ([], False))
    said = {"role": "user", "content": [{"type": "text", "text": "<system-reminder>x</system-reminder>"}, {"type": "text", "text": "#preserve off"}]}
    check("... a command beside the agent's own part is one", P.commands([said])[1:] == (["off"], True))
    picture = {"role": "user", "content": [{"type": "text", "text": "#preserve off"}, {"type": "image_url", "image_url": {"url": "data:"}}]}
    check("... beside a picture the message goes on without it", P.commands([picture]) == ([{"role": "user", "content": picture["content"][1:]}], ["off"], False))


def chat_check(e, port):
    def last():
        return e.asked[-1][2]

    turn = [user("Find the bug."), reply("Where?", "a long thought"), user("In a.py.")]
    ask(port, {"messages": turn, "temperature": 0.5})
    check("without a setting a request goes through as it is", last() == {"messages": turn, "temperature": 0.5}, last())
    n = len(e.asked)
    got = ask(port, {"messages": turn + [reply("Found."), user("#preserve off")], "model": "q"})
    text = json.loads(got[2])["choices"][0]["message"]["content"]
    check("\"#preserve off\" alone: the door answers, the engine is not asked", got[0] == 200 and text.startswith(P.SAID + "off.") and len(e.asked) == n, got)
    go = turn + [reply("Found."), user("#preserve off"), {"role": "assistant", "content": text}, user("Fix it.")]
    ask(port, {"messages": go, "chat_template_kwargs": {"enable_thinking": True}})
    want = [turn[0], {"role": "assistant", "content": "Where?"}, turn[2], {"role": "assistant", "content": "Found."}, user("Fix it.")]
    check("... from then on the engine gets the switch, and no earlier thinking", last()["messages"] == want and last()["chat_template_kwargs"] == {"enable_thinking": True, "preserve_thinking": False}, last())
    loop = go + [dict(reply("", "which file?"), tool_calls=[{"id": "1"}]), {"role": "tool", "tool_call_id": "1", "content": "text"}]
    ask(port, {"messages": loop})
    check("... the turn it works on keeps its thinking", last()["messages"] == want + loop[-2:], last())
    ask(port, {"messages": [user("Another chat."), reply("Yes?"), user("Hi")]})
    check("... another chat is not touched", "chat_template_kwargs" not in last() and last()["messages"][1]["reasoning_content"] == "hm", last())
    back = go + [reply("Done.", "new"), user("Now test it.\n#preserve on")]
    ask(port, {"messages": back})
    check("\"#preserve on\" as the last line: on again, with all the thinking that the program still has", last()["chat_template_kwargs"] == {"preserve_thinking": True}
          and [m.get("reasoning_content") for m in last()["messages"]] == [None, "a long thought", None, "hm", None, "new", None] and last()["messages"][-1] == user("Now test it."), last())
    got = ask(port, {"messages": back + [reply("ok"), user("#preserve")]})
    check("\"#preserve\" asks", P.SAID + "on." in json.loads(got[2])["choices"][0]["message"]["content"] and b"longer" not in got[2], got)
    ask(port, {"messages": back + [reply("ok"), user("#preserve auto\nGo.")]})
    check("\"#preserve auto\": as without a setting", "chat_template_kwargs" not in last() and last()["messages"][-1] == user("Go."), last())
    got = ask(port, {"messages": [user("#preserve off")], "stream": True, "stream_options": {"include_usage": True}})
    parts = [json.loads(x[6:]) for x in got[2].decode().split("\n\n") if x.startswith("data: {")]
    check("a stream gets a stream", got[1]["Content-Type"] == "text/event-stream" and got[2].endswith(b"data: [DONE]\n\n") and parts[0]["choices"][0]["delta"]["content"].startswith(P.SAID)
          and parts[1]["choices"][0]["finish_reason"] == "stop" and parts[2]["usage"]["total_tokens"] == 0, got)


def messages_check(e, port):
    def mine(thought, text):
        return {"role": "assistant", "content": [{"type": "thinking", "thinking": thought, "signature": "s"}, {"type": "text", "text": text}]}

    chat = [user("Look."), mine("t1", "I look."), user([{"type": "tool_result", "tool_use_id": "1", "content": "x"}]), mine("t2", "Long."), user([{"type": "text", "text": "Shorten it.\n#preserve off"}]),
            mine("t3", "I do."), user([{"type": "tool_result", "tool_use_id": "2", "content": "y"}])]
    ask(port, {"messages": chat, "max_tokens": 5}, path=MESSAGES)
    got = e.asked[-1]
    kinds = [[p["type"] for p in m["content"]] if isinstance(m["content"], list) else m["content"] for m in got[2]["messages"]]
    check("Messages API: earlier thinking is left out, that of the running turn stays", got[0] == MESSAGES and kinds == ["Look.", ["text"], ["tool_result"], ["text"], ["text"], ["thinking", "text"], ["tool_result"]]
          and got[2]["messages"][4]["content"][0]["text"] == "Shorten it." and "chat_template_kwargs" not in got[2], got)
    n = len(e.asked)
    r = ask(port, {"messages": [user("#preserve off")], "stream": True, "model": "q"}, path=MESSAGES)
    kinds = [json.loads(x.split("data: ")[1])["type"] for x in r[2].decode().split("\n\n") if x]
    check("... the door's answer has its form", kinds == ["message_start", "content_block_start", "content_block_delta", "content_block_stop", "message_delta", "message_stop"] and len(e.asked) == n, r)
    r = json.loads(ask(port, {"messages": [user("#preserve on")]}, path=MESSAGES)[2])
    check("... in one piece too", r["type"] == "message" and r["content"][0]["text"].startswith(P.SAID + "on."), r)
    ask(port, {"messages": [user("#preserve off")]}, path=P.COUNT)
    check("... counting tokens is left to the engine", e.asked[-1][0] == P.COUNT)


def command_check(e, door, port):
    def run(*args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            P.main([*args, "--door", "http://127.0.0.1:%d/v1" % port])
        return out.getvalue()

    def kwargs(messages, **headers):
        ask(port, {"messages": messages}, **headers)
        return e.asked[-1][2].get("chat_template_kwargs")

    chat = [user("Write a poem."), reply("Here."), user("More.")]
    kwargs(chat)
    said = run("off")
    check("the command sets it for the latest chat", "off from the next message on" in said and "Write a poem." in said and kwargs(chat) == {"preserve_thinking": False}, said)
    check("... the list shows it, the latest chat first", run().split("\n")[0].split()[:2] == ["1", "off"] and "Write a poem." in run().split("\n")[0], run())
    with open(P.FILE) as f:
        held = f.read()
    check("... what is written to the disk has no word of the chat, and only you can read it", "poem" not in held and '"off"' in held and os.stat(P.FILE).st_mode & 0o77 == 0, held)
    door.chats = P.Chats(P.FILE)
    check("... it outlives the door", kwargs(chat) == {"preserve_thinking": False})
    longer = chat + [reply("There."), user("#preserve on\nAnd more.")]
    check("a line in the chat after the command counts", kwargs(longer) == {"preserve_thinking": True})
    run("off", "1")
    check("... and a command after that line", kwargs(longer) == {"preserve_thinking": False})
    run("auto")
    check("... \"auto\" too: the older line does not come back", kwargs(longer) is None)
    kwargs([user("Hi")], x_session_id="A")
    run("off")
    check("a program's session number keeps chats with the same first words apart, and one chat together", kwargs([user("Hi")], x_session_id="A") == {"preserve_thinking": False}
          and kwargs([user("Hi")], x_session_id="B") is None and kwargs([user("Summary: ...")], x_session_id="A") == {"preserve_thinking": False})
    try:
        run("off", "99")
        said = ""
    except SystemExit as err:
        said = str(err)
    check("a chat that is not in the list is refused", "no chat 99" in said, said)
    check("a web page of another site gets neither the list nor the switch", ask(port, path="/door/chats", Origin="https://evil.example")[0] == 403
          and ask(port, {"id": "x", "preserve": "on"}, path="/door/chats", Origin="https://evil.example")[0] == 403 and ask(port, {"id": "x"}, path="/door/chats")[0] == 400)
    door.chats = P.Chats(P.FILE, default="off")
    check("start door --preserve off: for every chat without a setting", kwargs([user("New.")]) == {"preserve_thinking": False} and "auto here means: off" in run()
          and kwargs([user("New.\n#preserve on")]) == {"preserve_thinking": True})
    a, b = P.Chats(P.FILE), door.chats
    a.take(CHAT, {}, json.dumps({"messages": [user("secret")]}).encode(), "ann")
    key = a.list("ann")["chats"][0]["id"]
    check("with keys everyone sees and switches the own chats only", not a.list("bob")["chats"] and not a.set(key, "off", "bob") and a.set(key, "off", "ann"))
    odd = [b"", b"[]", b"{}", b'{"messages": 5}', b'{"messages": [5, null, {"role": "user"}, {"role": "user", "content": [7, {"type": "text"}]}]}', b"\xff"]
    check("a body that makes no sense goes to the engine as it is", all(P.Chats(P.FILE).take(CHAT, {}, x) == (x, None) for x in odd) and b is door.chats)


def effort_check():
    chats = P.Chats(P.FILE, keep_effort=True)

    def sent(words="Write.", headers={}, **more):
        data = json.dumps(dict({"messages": [user(words)]}, **more)).encode()
        out = chats.take(CHAT, headers, data)[0]
        return (json.loads(out), out == data)

    got, same = sent(reasoning_effort="high")
    check("--keep-effort: the first request of a chat goes as it came", same)
    got, same = sent(reasoning_effort="low", chat_template_kwargs={"other": 1})
    check("... a later one gets the effort of the first", got["reasoning_effort"] == "high" and got["chat_template_kwargs"] == {"other": 1} and not same, got)
    got, same = sent(chat_template_kwargs={"reasoning_effort": "xhigh"})
    check("... also where it was named among the template's settings", got["reasoning_effort"] == "high" and got["chat_template_kwargs"] == {}, got)
    check("... thinking switched off stays off", all(sent(reasoning_effort=x)[1] for x in ("off", "disabled", "false", 0)) and sent(reasoning_effort="none")[1] and sent(chat_template_kwargs={"enable_thinking": False})[1])
    check("... another chat has its own", sent("Other.", reasoning_effort="low")[1] and sent("Other.", reasoning_effort="low")[1])
    sent("Third.")
    got, same = sent("Third.", reasoning_effort="low")
    check("... a chat that began without one stays without", "reasoning_effort" not in got and not same, got)
    check("without the switch nothing changes", P.Chats(P.FILE).take(CHAT, {}, b'{"messages":[{"role":"user","content":"Write."}],"reasoning_effort":"low"}')[0]
          == b'{"messages":[{"role":"user","content":"Write."}],"reasoning_effort":"low"}')


with tempfile.TemporaryDirectory() as folder:
    P.FILE = folder + "/door/preserve.json"
    P.Chats.__init__.__defaults__ = (P.FILE, "auto", False)
    engine = Engine().up()
    front = front_door(engine)
    lines_check()
    chat_check(engine, front.server_address[1])
    messages_check(engine, front.server_address[1])
    command_check(engine, front, front.server_address[1])
    effort_check()
print("preserve_check: %s" % ("FAILED: " + ", ".join(failed) if failed else "all good"))
sys.exit(bool(failed))
