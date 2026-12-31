"""The pool, what an agent may use at most (pools_agents.py): a time for one answer and tokens a day. A part of pools.py; pools_server.py enforces it."""
import json
import os
import socket
import threading
import time

TOO_LONG = "over the agent's time limit"


class Budget:
    """the tokens that each agent has used today for each person, kept in a file so that a restart of the pool forgets nothing"""

    def __init__(self, file=None):
        self.lock, self.file, self.day, self.used = threading.Lock(), file, "", {}
        try:
            with open(file, encoding="utf-8") as f:
                got = json.load(f)
            self.day, self.used = got["day"], {k: int(v) for k, v in got["used"].items()}
        except (TypeError, OSError, ValueError, KeyError, AttributeError):
            pass

    def today(self):
        """the counts start anew at midnight, by this PC's clock"""
        day = time.strftime("%Y-%m-%d")
        if day != self.day:
            self.day, self.used = day, {}

    def of(self, key):
        with self.lock:
            self.today()
            return self.used.get(key, 0)

    def add(self, key, tokens):
        with self.lock:
            self.today()
            self.used[key] = self.used.get(key, 0) + tokens
            if not self.file:
                return
            try:
                with open(self.file + ".new", "w", encoding="utf-8") as f:
                    json.dump({"day": self.day, "used": self.used}, f)
                os.replace(self.file + ".new", self.file)
            except OSError as e:
                print("pool    : the agents' daily tokens cannot be saved: %s" % e, flush=True)


def budget_file():
    """beside what "start pool" says about the running pool; None: a pool that was started by hand keeps the counts in memory"""
    state = os.environ.get("POOLS_STATE")
    return os.path.join(os.path.dirname(state) or ".", "agent-tokens.json") if state else None


BUDGET = Budget(budget_file())


class Clock:
    """ends the connection to the engine when the answer has taken until `deadline`; the engine then stops writing. hit: it did"""

    def __init__(self, deadline, sock):
        self.hit, self.sock, self.timer = False, sock, None
        if deadline and sock:
            self.timer = threading.Timer(max(deadline - time.monotonic(), 0), self.cut)
            self.timer.daemon = True
            self.timer.start()

    def cut(self):
        self.hit = True
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def stop(self):
        if self.timer:
            self.timer.cancel()
