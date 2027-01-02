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
import diet_area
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
LIMITS = (("share", "source_share"), ("hits", "source_hits"), ("rerank", "source_rerank"), ("least", "source_least"))  # what diet_sources calls them: the agent's settings
SETTINGS = ("diet", "sources", "trim", "memory", "math")  # an agent with one of these gets apply(); "recall" and "rerank" go with them
def sizes(a):
    """(tokens of the chat's budget, of them for passages, for the databases (None: as usual), for the memory (None: as usual)): by the agent's settings,
    and with "vector_share" as "diet --vector-share" sizes them (diet_area.py); without "context_window" the budget stands in for the window"""
    budget = a.get("diet_budget", BUDGET)
    passages = budget * a.get("passage_share", SHARE) // 100
    databases = budget * a.get("source_window", 0) // 100 or a.get("source_tokens")
    if not a.get("vector_share"):
        return budget, passages, databases, None
    window = a.get("context_window", budget)
    present = [p for p, there in (("passages", a.get("diet")), ("databases", a.get("sources")), ("memory", a.get("memory"))) if there]
    fixed = dict({"passages": passages} if "passage_share" in a else {}, **({"databases": databases} if databases else {}))
    parts = diet_area.split(window * a["vector_share"] // 100, present, fixed)
    base = budget - passages
    if "context_window" in a:  # chat and area together never more than the window
        base = min(base, window - window * a["vector_share"] // 100)
    if "passages" in parts:
        passages = parts["passages"] if "passage_share" in a else min(parts["passages"], 3 * base)
        budget = budget if "passage_share" in a else base + passages
    return budget, passages, parts.get("databases", databases), parts.get("memory")


MATH = {"type": "function", "function": {"name": "math", "description": math_tool.TOOL["description"], "parameters": math_tool.TOOL["inputSchema"]}}


class Context:
    def __init__(self):
        self.lock, self.memory, self.plain, self.diets, self.sources = threading.Lock(), None, None, {}, {}
        self.reranker, self.jepa, self.math_lock, self.told = None, None, threading.Lock(), set()

    def once(self, text):
        if text not in self.told:
            self.told.add(text)
            print("context : " + text, flush=True)

    def memory_now(self, words_only=False):
        """the vectors of "diet" (runs/diet/memory.sqlite), made by "start embed" if it answers when they are first wanted. words_only: none at all"""
        if words_only:
            if self.plain is None:
                self.plain = diet.Memory(os.path.dirname(diet_sources.FOLDER) + "/" + embed_models.memory_db(), None)
            return self.plain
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

    def diet_for(self, a, budget):
        """the shortening with the settings of the agent A, for a chat of BUDGET tokens; one for each set of them, as it remembers how it shortened a chat"""
        passages = sizes(a)[1] if a.get("vector_share") else budget * a.get("passage_share", SHARE) // 100
        key = budget, passages, bool(a.get("rerank")), a.get("only_near") == "off", a.get("passage_least"), bool(a.get("no_embed"))
        with self.lock:
            if key not in self.diets:
                got = diet.Diet(self.memory_now(bool(a.get("no_embed"))), budget, SHARE)
                got.share, got.always, got.least = passages, key[3], key[4]
                got.reranker = self.reranker_now() if key[2] else None
                self.diets[key] = got
            return self.diets[key]

    def sources_for(self, a):
        """the databases with the settings of the agent A; one for each set of them"""
        budget, _, tokens, _ = sizes(a)
        names, jepa, ordered = tuple(sorted(a["sources"])), bool(a.get("jepa")), bool(a.get("rerank"))
        renew, no_embed = bool(a.get("source_window") or a.get("vector_share")), bool(a.get("no_embed"))
        least = a.get("source_least", None if a.get("only_near") == "off" else diet_sources.LEAST)
        limits = tuple((word, a[key]) for word, key in LIMITS if key in a)  # as a connection has them (diet_access.py): at most so much of each database
        window_of = a.get("context_window") or (budget if "source_share" in a else 0)  # the window is not asked of the model: the budget stands in
        key = names, jepa, budget, ordered, tokens, renew, no_embed, least, window_of, limits
        with self.lock:
            if key not in self.sources:
                memory = self.memory_now(no_embed)
                got = diet_sources.Sources(memory.embed if memory.url else None, tokens or min(diet_sources.TOKENS, budget // 4), least, chain=diet.chain, window=int(budget / 4 * 3.5), only=set(names))
                got.reranker, got.renew, got.model_window, got.fixed = self.reranker_now() if ordered else None, renew, window_of, dict(limits)
                if jepa and got.embed:
                    self.with_jepa(got)
                self.sources[key] = got
            return self.sources[key]

    @staticmethod
    def with_jepa(sources):
        import diet_jepa
        if diet_jepa.talk.np is None:
            print("context : jepa needs numpy: the sources keep their order", flush=True)
        else:
            sources.jepa = diet_jepa.Jepa(sources)
            print("context : jepa %s" % sources.jepa.state, flush=True)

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

    def apply(self, a, path, body, local, person=None, loop=None, agent=""):
        """the request with what the agent's settings add and leave out; body itself if that is nothing or fails: a chat goes on without.
        local: it comes from a program on this PC (front.from_this_pc) - only those get sources and memory. person: the name of its key. agent: its name.
        loop: a dict that gets {name of a tool: what answers its calls} for the tools that were added here"""
        try:
            original, chat = body, path == "/v1/chat/completions"
            recall = loop is not None and chat and bool(a.get("recall")) and diet_recall.offered(original)
            if a.get("trim"):
                how = diet_trim.RECALL if recall else diet_trim.AGAIN
                body = diet_trim.trim_body(body, diet_trim.api_of(path), a.get("trim_limit", diet_trim.LIMIT), how)[0]
            budget, _, _, recalled = sizes(a)
            window = budget * a.get("source_window", 0) // 100
            sources, later = None, chat and bool(window or a.get("vector_share"))  # a chat's window goes in after it was shortened, as in "diet"
            if a.get("sources") and local:
                sources = self.sources_for(a)
                sources.keep(path, original)  # into its context databases, if it has one ticked
                if not later:
                    body = sources.into(path, body)
            if a.get("memory"):
                owner = "%s/%s" % (person or "", agent) if a.get("memory_own") and agent else person
                body = self.with_memory(a, path, body, owner, local, budget, recalled)
            body = self.shorten(a, budget - (window if sources and not a.get("vector_share") else 0), path, original, body, recall, loop, sources if later else None)
            if loop is not None and chat and a.get("math") and diet_recall.offered(original, "math") and self.math_there():
                body = dict(body, tools=list(body.get("tools") or []) + [MATH])
                loop["math"] = self.math
        except (OSError, ValueError, TypeError, KeyError, AttributeError, sqlite3.Error) as e:
            print("context : not used this time (%s)" % type(e).__name__, flush=True)
        return body

    @staticmethod
    def with_memory(a, path, body, person, local, budget, tokens):
        """what fits from the person's earlier chats, with the agent's settings"""
        import diet_chats
        how = {"always": a.get("only_near") == "off", "renew": bool(a.get("vector_share"))}
        if tokens:
            how["tokens"] = tokens
        return diet_chats.MEMORY.apply(path, body, person, local, int(budget / 4 * 3.5), how=how)

    def shorten(self, a, budget, path, original, body, recall, loop, window=None):
        """"diet" of the agent, and its "recall": the tool and what answers it"""
        d, messages, layout = None, body.get("messages"), None
        if path != "/v1/chat/completions" or not isinstance(messages, list):
            return body
        less = messages
        if a.get("diet"):
            d = self.diet_for(a, budget)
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
            loop["recall"] = diet_extras.answers(d or self.diet_for(a, budget), bool(a.get("trim")), original, messages, layout)
            body = diet_recall.with_tool(body, diet_trim.PARAMETER if a.get("trim") else None)
        return body


CONTEXT = Context()
