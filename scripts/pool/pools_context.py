"""The pool: what the chats of an agent get before its model reads them, as the agent's settings say: "trim", long tool results shortened (diet_trim.py),
"sources", the material of your tools that fits the question (diet_sources.py, "jepa" orders it: diet_jepa.py), "memory", what fits from earlier chats
(diet_chats.py), "diet", a long chat shortened (diet.py), "rerank" (rerank.py), and the tools that the pool answers itself (pools_loop.py): "recall" and
"math" (scripts/tools/math_tool.py). A part of pools.py. Unlike "start diet" nothing is read ahead here; vectors come from "start embed" where it runs,
else passages are found by their words."""
import atexit
import json
import os
import resource  # noqa: F401  math_tool.small() imports it between fork and exec: it has to be loaded by then
import sqlite3
import subprocess
import threading
import urllib.request

import diet
import diet_extras
import diet_recall
import diet_sources
import diet_trim
import math_tool
import ports
import embed_models
import rerank

BUDGET = 16384  # tokens of a chat, as "diet" has it
SHARE = 25
SETTINGS = ("diet", "sources", "trim", "memory", "math")  # an agent with one of these gets apply(); "recall" and "rerank" go with them
MATH = {"type": "function", "function": {"name": "math", "description": math_tool.TOOL["description"], "parameters": math_tool.TOOL["inputSchema"]}}


class Context:
    def __init__(self):
        self.lock, self.memory, self.diets, self.sources = threading.Lock(), None, {}, {}
        self.reranker, self.jepa, self.math_lock, self.told = None, None, threading.Lock(), set()

    def once(self, text):
        if text not in self.told:
            self.told.add(text)
            print("context : " + text, flush=True)

    def memory_now(self):
        """the vectors of "diet" (runs/diet/memory.sqlite), made by "start embed" if it answers when they are first wanted"""
        if self.memory is None:
            url = "http://127.0.0.1:%d" % ports.EMBED
            try:
                urllib.request.urlopen(url + "/health", timeout=1).close()
            except OSError:
                url = None
                print("context : no embedding model (bin/bun-engine start embed, then the pool again): found by words only", flush=True)
            self.memory = diet.Memory(os.path.dirname(diet_sources.FOLDER) + "/" + embed_models.memory_db(), url and url + "/v1/embeddings")
        return self.memory

    def reranker_now(self):
        """the reranker, or None without its model: started when first wanted, stopped when the pool ends"""
        if self.reranker is None:
            reranker, process = rerank.setup(ports.RERANK)
            atexit.register(rerank.stop, process)
            self.reranker = reranker or False
        return self.reranker or None

    def diet_for(self, budget, ordered=False):
        with self.lock:
            if (budget, ordered) not in self.diets:
                got = diet.Diet(self.memory_now(), budget, SHARE)
                got.reranker = self.reranker_now() if ordered else None
                self.diets[budget, ordered] = got
            return self.diets[budget, ordered]

    def sources_for(self, names, jepa, budget, ordered=False, window=0):
        with self.lock:
            if (names, jepa, budget, ordered, window) not in self.sources:
                memory = self.memory_now()
                got = diet_sources.Sources(memory.embed if memory.url else None, window or min(diet_sources.TOKENS, budget // 4), chain=diet.chain, window=int(budget / 4 * 3.5), only=set(names))
                got.reranker, got.renew = self.reranker_now() if ordered else None, bool(window)
                if jepa and got.embed:
                    import diet_jepa
                    if diet_jepa.talk.np is None:
                        print("context : jepa needs numpy: the sources keep their order", flush=True)
                    else:
                        got.jepa = diet_jepa.Jepa(got)
                        print("context : jepa %s" % got.jepa.state, flush=True)
                self.sources[names, jepa, budget, ordered, window] = got
            return self.sources[names, jepa, budget, ordered, window]

    def math(self, arguments):
        """what a call of math gets: as the tool server says it (bin/bun-engine math mcp)"""
        try:
            given = math_tool.question(json.loads(arguments or "{}"))
            with self.math_lock:  # one calculation at a time: the proposing process is one
                if self.jepa is None:
                    self.jepa = math_tool.jepa_there() or math_tool.Jepa()
                    if isinstance(self.jepa, math_tool.Jepa):
                        atexit.register(self.jepa.close)
                return math_tool.tell(math_tool.solve(given, self.jepa))
        except (math_tool.Wrong, OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError, subprocess.SubprocessError) as e:  # Recursion: arguments nested too deep
            return "error  : %s" % (e if isinstance(e, math_tool.Wrong) else "not calculated (%s)" % type(e).__name__)

    def math_there(self):
        try:
            return bool(math_tool.python())
        except math_tool.Wrong as e:
            self.once("math is not there: %s" % e)
            return False

    def apply(self, a, path, body, local, person=None, loop=None):
        """the request with what the agent's settings add and leave out; body itself if that is nothing or fails: a chat goes on without.
        local: it comes from a program on this PC (front.from_this_pc) - only those get sources and memory. person: the name of its key.
        loop: a dict that gets {name of a tool: what answers its calls} for the tools that were added here"""
        try:
            original, chat = body, path == "/v1/chat/completions"
            recall = loop is not None and chat and bool(a.get("recall")) and diet_recall.offered(original)
            if a.get("trim"):
                how = diet_trim.RECALL if recall else diet_trim.AGAIN
                body = diet_trim.trim_body(body, diet_trim.api_of(path), a.get("trim_limit", diet_trim.LIMIT), how)[0]
            budget = a.get("diet_budget", BUDGET)
            window, sources = budget * a.get("source_window", 0) // 100, None
            if a.get("sources") and local:
                sources = self.sources_for(tuple(sorted(a["sources"])), bool(a.get("jepa")), budget, bool(a.get("rerank")), window)
                sources.keep(path, original)  # into its context databases, if it has one ticked
                if not (window and path == "/v1/chat/completions"):  # a chat's window goes in after it was shortened, as in "diet"
                    body = sources.into(path, body)
            if a.get("memory"):
                import diet_chats
                body = diet_chats.MEMORY.apply(path, body, person, local, int(budget / 4 * 3.5))
            body = self.shorten(a, budget - (window if sources else 0), path, original, body, recall, loop, sources if window else None)
            if loop is not None and chat and a.get("math") and diet_recall.offered(original, "math") and self.math_there():
                body = dict(body, tools=list(body.get("tools") or []) + [MATH])
                loop["math"] = self.math
        except (OSError, ValueError, TypeError, KeyError, AttributeError, sqlite3.Error) as e:
            print("context : not used this time (%s)" % type(e).__name__, flush=True)
        return body

    def shorten(self, a, budget, path, original, body, recall, loop, window=None):
        """"diet" of the agent, and its "recall": the tool and what answers it"""
        d, messages, layout = None, body.get("messages"), None
        if path != "/v1/chat/completions" or not isinstance(messages, list):
            return body
        less = messages
        if a.get("diet"):
            d = self.diet_for(budget, bool(a.get("rerank")))
            less, what, layout = d.shorten(messages, recall)
            if less is not messages:
                body = dict(body, messages=less)
                print("context : %d messages, %s" % (len(messages), what), flush=True)
            d.memory.want(diet.pieces_of(messages, d.lead(messages)))
        if window:  # the window of the sources, "source_window"
            shown = window.window_into(messages, less)
            if shown is not messages:
                body = dict(body, messages=shown)
        if recall and (less is not messages or a.get("trim")):  # with "trim" every time: the engine keeps what it read
            loop["recall"] = diet_extras.answers(d or self.diet_for(budget), bool(a.get("trim")), original, messages, layout)
            body = diet_recall.with_tool(body, diet_trim.PARAMETER if a.get("trim") else None)
        return body


CONTEXT = Context()
