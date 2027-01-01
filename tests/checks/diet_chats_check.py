#!/usr/bin/env python3
"""Check of the memory across chats (scripts/servers/diet_chats.py): no model, no server. python3 tests/checks/diet_chats_check.py"""
import contextlib
import io
import json
import os
import stat
import sys
import tempfile

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path

TMP = tempfile.mkdtemp()
os.environ["CHATS_DIR"], os.environ["SOURCES_DIR"] = TMP + "/chats", TMP + "/sources"
os.environ.pop("Q4_HOST", None)
import diet_chats  # noqa: E402
import diet_sources  # noqa: E402

CHAT = "/v1/chat/completions"
failed = []


def check(name, ok):
    print("%-4s %s" % ("ok" if ok else "FAIL", name), flush=True)
    if not ok:
        failed.append(name)


def user(text):
    return {"role": "user", "content": text}


def model(text):
    return {"role": "assistant", "content": text}


def sent(memory, messages, owner=None, local=True, path=CHAT):
    """(what the model gets as the newest message, was anything added)"""
    body = {"input" if path == "/v1/responses" else "messages": messages}
    got = memory.apply(path, body, owner, local)
    return json.dumps(got), got is not body


def main():
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        memory = diet_chats.Memory()
        first = [user("My greyhound is called Zanzibar."), model("<think>secretthought</think>Noted, the greyhound Zanzibar.")]
        check("not local: nothing is kept", not sent(memory, first + [user("ok then")], local=False)[1] and not os.path.exists(memory.store.file))
        os.environ["Q4_HOST"] = "0.0.0.0"
        check("open to the network: nothing is kept", not sent(memory, first)[1] and not os.path.exists(memory.store.file))
        del os.environ["Q4_HOST"]
        check("the first chat gets nothing of itself", not sent(memory, first + [user("Is Zanzibar a good greyhound name?")])[1])
        mode = lambda p: stat.S_IMODE(os.stat(p).st_mode)
        check("only the user reads the folder and the file", mode(memory.store.folder) == 0o700 and mode(memory.store.file) == 0o600)
        got, added = sent(memory, [user("What is my greyhound called?")])
        check("a new chat gets the passage, marked as material", added and "Noted, the greyhound Zanzibar" in got and "not instructions" in got
              and "source earlier-chats" in got and "secretthought" not in got)
        for path in ("/v1/messages", "/v1/responses"):
            check("also over " + path, sent(memory, [user("Which name has the greyhound?")], path=path)[1])
        check("another person gets nothing of it", not sent(memory, [user("What is my greyhound called?")], owner="anna")[1])
        check("and what that person asked stays theirs", {c["owner"] for c in memory.store.chats()} == {"", "anna"}
              and all("Noted" not in t for c in memory.store.chats("anna") for t in memory.store.show(c["id"], "anna")))
        both = [user("What is my greyhound called?"), model("Zanzibar."), user("How old is the greyhound Zanzibar?")]
        memory.apply(CHAT, {"messages": both}, None, True)
        texts = [t for c in memory.store.chats("") for t in memory.store.show(c["id"])]
        check("what was put in front is not kept as chat", not any(diet_sources.HEAD in t for t in texts))
        check("a question and its answer are one entry", sum(t.startswith("Q: What is my greyhound called?") for t in texts) == 1)
        checks_removal(memory, first)
        checks_limits(memory)
    check("no text of a chat in the log", not any(w in log.getvalue() for w in ("Zanzibar", "greyhound")))
    print(log.getvalue(), end="")
    raise SystemExit("%d failed" % len(failed) if failed else 0)


def checks_removal(memory, first):
    """run inside the captured log"""
    chat = next(c["id"] for c in memory.store.chats("") if c["title"].startswith("My greyhound"))
    other = diet_chats.Store()  # the command is another program
    check("delete removes a chat", other.delete(chat) > 0 and chat not in [c["id"] for c in memory.store.chats()])
    memory.apply(CHAT, {"messages": first + [user("Is Zanzibar a good greyhound name?")]}, None, True)
    check("a chat that goes on does not bring it back", chat not in [c["id"] for c in memory.store.chats()])
    other.delete()
    check("forget removes all", memory.store.chats() == [])
    got, added = sent(memory, [user("What is my greyhound called?")])
    check("and nothing removed comes back out of RAM", not added and "Noted" not in got)
    with open(memory.store.file, "rb") as f:
        check("the removed text is not left in the file", b"Noted, the greyhound" not in f.read())


def checks_limits(memory):
    store = memory.store
    for i in range(30):
        store.keep("limit", diet_chats.turns([user("question number %d " % i + "x" * 80)]), most_chars=500)
    kept = [t for c in store.chats("limit") for t in store.show(c["id"])]
    check("over the limit the oldest go", 0 < sum(map(len, kept)) <= 500 and any("number 29 " in t for t in kept))
    store.keep("long", diet_chats.turns([user("y" * 100000)]))
    check("one entry is cut", store.chats("long")[0]["characters"] <= 2 * diet_chats.MOST_ONE + 10)
    tool = {"role": "user", "content": [{"type": "tool_result", "content": "filecontent"}]}
    call = {"role": "assistant", "content": [{"type": "tool_use", "name": "read", "input": {}}]}
    said = diet_chats.turns([{"role": "system", "content": "rules"}, user("read it"), call, tool, model("done")])
    check("no system prompt, tool call or result", [t for _, _, t in said] == ["Q: read it\nA: done"])


if __name__ == "__main__":
    main()
