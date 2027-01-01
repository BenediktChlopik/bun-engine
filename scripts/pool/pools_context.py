"""The pool: what the chats of an agent get before its model reads them, as the agent's settings say: "sources", the material of your tools that fits the
question (diet_sources.py, "jepa" orders it: diet_jepa.py), and "diet", a long chat shortened (diet.py). A part of pools.py. Unlike "start diet" nothing is
read ahead here and the model cannot ask for left-out text; vectors come from "start embed" where it runs, else passages are found by their words."""
import os
import sqlite3
import threading
import urllib.request

import diet
import diet_sources
import ports

BUDGET = 16384  # tokens of a chat, as "diet" has it
SHARE = 25


class Context:
    def __init__(self):
        self.lock, self.memory, self.diets, self.sources = threading.Lock(), None, {}, {}

    def memory_now(self):
        """the vectors of "diet" (runs/diet/memory.sqlite), made by "start embed" if it answers when they are first wanted"""
        if self.memory is None:
            url = "http://127.0.0.1:%d" % ports.EMBED
            try:
                urllib.request.urlopen(url + "/health", timeout=1).close()
            except OSError:
                url = None
                print("context : no embedding model (bin/bun-engine start embed, then the pool again): found by words only", flush=True)
            self.memory = diet.Memory(os.path.dirname(diet_sources.FOLDER) + "/memory.sqlite", url and url + "/v1/embeddings")
        return self.memory

    def diet_for(self, budget):
        with self.lock:
            if budget not in self.diets:
                self.diets[budget] = diet.Diet(self.memory_now(), budget, SHARE)
            return self.diets[budget]

    def sources_for(self, names, jepa, budget):
        with self.lock:
            if (names, jepa, budget) not in self.sources:
                memory = self.memory_now()
                got = diet_sources.Sources(memory.embed if memory.url else None, min(diet_sources.TOKENS, budget // 4), chain=diet.chain, window=int(budget / 4 * 3.5), only=set(names))
                if jepa and got.embed:
                    import diet_jepa
                    if diet_jepa.talk.np is None:
                        print("context : jepa needs numpy: the sources keep their order", flush=True)
                    else:
                        got.jepa = diet_jepa.Jepa(got)
                        print("context : jepa %s" % got.jepa.state, flush=True)
                self.sources[names, jepa, budget] = got
            return self.sources[names, jepa, budget]

    def apply(self, a, path, body, local):
        """the request with what the agent's settings add and leave out; body itself if that is nothing or fails: a chat goes on without.
        local: it comes from a program on this PC (front.from_this_pc) - only those get sources"""
        budget = a.get("diet_budget", BUDGET)
        try:
            if a.get("sources") and local:
                body = self.sources_for(tuple(sorted(a["sources"])), bool(a.get("jepa")), budget).into(path, body)
            if a.get("diet") and path == "/v1/chat/completions" and isinstance(body.get("messages"), list):
                d, messages = self.diet_for(budget), body["messages"]
                less, what, _ = d.shorten(messages)
                if less is not messages:
                    body = dict(body, messages=less)
                    print("context : %d messages, %s" % (len(messages), what), flush=True)
                d.memory.want(diet.pieces_of(messages, d.lead(messages)))
        except (OSError, ValueError, TypeError, KeyError, AttributeError, sqlite3.Error) as e:
            print("context : not used this time (%s)" % type(e).__name__, flush=True)
        return body


CONTEXT = Context()
