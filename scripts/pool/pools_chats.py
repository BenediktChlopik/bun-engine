"""The pool, several chats at once ("chats" in the pool file, "pool chats"): how many a Qwen4 on RustingStrata takes, and how many of these places are open.
A part of pools.py, which is the file to start and to import.

By itself a model has 2 places on a card of 8 GB or less and up to 4 above, as many as fit the card and the RAM of this PC (issue #59). A chat's window lies in the RAM
and grows with the chat; on the card it only keeps its search index and its state, and the experts have the rest. So the places of a pool follow its models:
three models with 2 each answer six chats, and four when one of them is gone.
At first 2 places are open. When a further chat comes, 4 are, then 6, as long as the PC has the RAM for them; after a while with fewer chats they close again. A
chat that finds no place waits here. With every place open the engine's own queue takes over, which lets short messages go first."""

import threading
import time

import ram
import rusting_options as R

STEPS = 2, 4, 6  # places that are open
SMALL, MOST = 2, 4  # places of a card of 8 GB or less, and above: more than four at once wrote nothing more in total on an RTX 3060 (docs/rusting-research.md)
CALM = 120  # seconds with fewer chats, then a step back
KEEP = 1.0  # GiB of RAM that stay free
COUNTED = 65536  # tokens of a new chat that there has to be RAM for
WEIGHTS, SYSTEM = 16.0, 1.5  # GiB: the usual file of Qwen4, the system itself
WINDOW = 262144
ALONE = ("--bridge", "--specfit", "--draft-min-p", "--draft-skip", "--dflash", "--fast", "--rpc", "--muse", "--deepseek", "--loops", "--jlens")  # what only a single chat can use


def value(args, flag):
    """what stands behind an option, or None"""
    for i, word in enumerate(args):
        if word.startswith(flag + "="):
            return word[len(flag) + 1:]
        if word == flag and i + 1 < len(args):
            return args[i + 1]
    return None


def window(args):
    ctx = value(args, "--ctx") or ""
    return int(ctx) if ctx.isdigit() else WINDOW


def each(ctx, gib):
    """GiB of RAM for the window of a chat of CTX tokens, on a PC with so much RAM"""
    return ctx * R.KV_BYTES["q4" if gib < R.FEW_RAM else "q8"] / 2**30


def by_itself(mib, ctx, gib, alone=True):
    """the places of a model that nobody gave a number. mib: its smallest card, gib: the RAM of this PC, alone: no other big model runs on it"""
    if mib <= R.SMALL or not alone:
        most = SMALL
    else:
        left = gib - SYSTEM - max(WEIGHTS - max(mib / 1024 - R.CARD_REST, 0), 0)
        most = next((n for n in (4, 2) if n <= MOST and n <= left / each(ctx, gib)), SMALL)
    return min(most, R.chats_fit(mib, ctx)) if mib else most


def chats_of(cfg, p, args, gpus, alone=True, gib=0):
    """the places of a model of the pool file. args: its options, gpus: {card: MiB} or None, gib: the RAM of this PC"""
    if p["engine"] != "rusting":
        found = value(args, "--parallel") or value(args, "--users") or ""
        return int(found) if found.isdigit() else 1
    given = value(args, "--parallel") or ""
    if given.isdigit():
        return int(given)
    if any(w.split("=")[0] in ALONE for w in p.get("args", [])):  # the user's own; what a tuning found is changed for several (for_several)
        return 1
    asked = p.get("chats", cfg.get("chats"))
    return asked or by_itself(min(((gpus or {}).get(g, 0) for g in p.get("gpus", [])), default=0), window(args), gib, alone)


def for_several(args, n):
    """options that were tuned for one chat, for N at once: without the drafts that only a single one can use. The draft layer stays for a chat that writes
    alone (patch 33), unless the tuning found it slower"""
    import rusting_tune_tries as T
    import rusting_tune
    config = T.start_config(args)[1]
    drafts = str(config["args"].get("--mtp", 1))
    config = rusting_tune.for_several(config, n)
    config["args"]["--mtp"] = "0" if drafts == "0" else "1"
    return T.command(config)


def beside(args, n):
    """the user's own options, for N chats at once"""
    return ["--parallel", str(n)] + ([] if value(args, "--mtp") is not None or "--plain" in args else ["--mtp", "1"]) + args


class Places:
    """how many places of each model are open now. The address (pools_server.py) asks before it hands on a request"""

    def __init__(self, free=ram.available, say=print):
        self.lock, self.free, self.say = threading.Lock(), free, say
        self.most, self.open, self.need, self.quiet = {}, {}, {}, {}
        self.queue, self.burst, self.remote = {}, {}, set()  # per-model 429 queue/burst from the pool file (None: the default); remote PCs look after themselves

    def follow(self, name, most, ctx=WINDOW, gib=None, queue=None, burst=None):
        """a model starts with so many places. queue/burst: its 429 cap from the pool file (None: the default)"""
        with self.lock:
            self.most[name], self.open[name] = most, min(STEPS[0], most)
            self.need[name] = each(min(ctx, COUNTED), ram.total() if gib is None else gib)
            self.quiet[name] = time.monotonic()
            self.queue[name], self.burst[name] = queue, burst
            self.remote.discard(name)

    def there(self, name, slots):
        """a server on another PC says how many it answers at once: it looks after its places itself"""
        with self.lock:
            self.most[name] = self.open[name] = slots
            self.need[name], self.quiet[name] = 0, time.monotonic()
            self.queue[name] = self.burst[name] = None
            self.remote.add(name)

    def may(self, name, running):
        """does one more chat go to this model now, beside so many? Opens the next places if it takes them and there is RAM"""
        with self.lock:
            most, now = self.most.get(name), self.open.get(name)
            if most is None or running < now or now >= most:
                return True
            step = min(next((n for n in STEPS if n > now), most), most)
            if self.free() < KEEP + (step - now) * self.need[name]:
                return False
            self.open[name], self.quiet[name] = step, time.monotonic()
        self.say("chats   : %s now answers up to %d at once" % (name, step), flush=True)
        return True

    def calm(self, running):
        """closes places that nobody needed for a while. running: {name: chats at work}"""
        now = time.monotonic()
        with self.lock:
            for name, is_open in self.open.items():
                lower = max([n for n in STEPS if n < is_open], default=0)
                if not self.need[name] or not lower or running.get(name, 0) > lower:
                    self.quiet[name] = now
                elif now - self.quiet[name] >= CALM:
                    self.open[name], self.quiet[name] = lower, now

    def full(self, name, running):
        """are all places taken that this model can have?"""
        return running >= self.most.get(name, 1)

    def shown(self, name, running):
        """for "status" and the web page"""
        return {"busy": running, "open": self.open.get(name, 1), "most": self.most.get(name, 1)}
