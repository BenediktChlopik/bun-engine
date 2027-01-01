"""What "diet" does on top with a request, each off unless its switch is given: --trim (diet_trim.py), --memory (diet_chats.py), --tool-repair
(tool_repair.py), and the answers of recall with --trim. The handler is diet.py's; the pool has its own way in pools_context.py."""
import sqlite3

import diet_recall
import diet_trim
import front
import tool_repair
import users

ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, sqlite3.Error)


class Extras:
    """trim: characters of a tool result that go whole (0: all do); memory: a diet_chats.Memory or None; repair: check the model's tool calls;
    window: characters of a chat in which the memory does not give the same piece twice"""

    def __init__(self, trim=0, memory=None, repair=False, window=14000):
        self.trim, self.memory, self.repair, self.window = trim, memory, repair, window


def prepared(handler, path, body, offered=False):
    """the request with what the switches add and leave out, before it is shortened: --trim, your sources, --memory. BODY itself if nothing.
    offered: it gets the tool recall, so the note of a shortened result names it"""
    extras = handler.model.extras
    if extras.trim:
        body, done = diet_trim.trim_body(body, diet_trim.api_of(path), extras.trim, diet_trim.RECALL if offered else diet_trim.AGAIN)
        if done["results"]:
            print("trim    : %d tool results shortened, %d characters less" % (done["results"], done["saved"]), flush=True)
    if handler.for_sources():
        try:  # before anything is put in front of a question
            handler.model.sources.keep(path, body)
        except ERRORS as e:
            print("sources : the chat was not written into its context database (%s)" % type(e).__name__, flush=True)
    # --source-window puts a chat's window in after it was shortened (diet.py), so that the shortened beginning stays the same
    if handler.for_sources() and not (handler.model.sources.renew and path.endswith("/chat/completions")):
        try:
            body = handler.model.sources.into(path, body)
        except ERRORS as e:  # a chat goes on without
            print("sources : not used this time (%s)" % type(e).__name__, flush=True)
    if extras.memory:  # apply() catches its own errors, and refuses what is not local
        owner = front.key_name(handler.headers, users.load_keys())
        body = extras.memory.apply(path, body, owner, handler.open_door and front.from_this_pc(handler), extras.window)
    return body


def offers(handler, path, body):
    """may this request get the tool recall?"""
    return bool(handler.model.diet.recall and path == "/v1/chat/completions" and diet_recall.offered(body))


def answers(diet, trim, original, messages, layout):
    """what a call of recall gets: a shortened tool result out of the request as the program sent it, else the messages that were left out"""
    def got(arguments):
        text = diet_trim.recalled(original, "chat", arguments, max(diet.budget // 8, 1024) * 3) if trim else None
        if text is not None:
            return text
        return diet.recalled(messages, layout, arguments) if layout else "No message was left out. recall(result=ID) gets a shortened tool result."
    return got


def repairs(handler, path, body):
    """is the answer to this request checked by --tool-repair?"""
    return handler.model.extras.repair and path == "/v1/chat/completions" and tool_repair.wanted(body)


def repaired(handler, body, sent):
    """the answer with its tool calls checked (tool_repair.py), in place of relay()"""
    model = handler.model
    reply = tool_repair.Reply(handler, model.connect, model.base + handler.path, handler.passed_on(), body)
    try:
        used = reply.run()
        if sent and used:
            model.diet.learn(sent, used)
    except front.NoAnswer as e:
        handler.refuse(502, "no answer from the model at %s (%s)" % (model.url, e))
    if said := reply.report():
        print("repair  : %s" % said, flush=True)
