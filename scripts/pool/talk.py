#!/usr/bin/env python3
"""bin/bun-engine cluster talk TOPIC       two models of the pool talk with each other, and JEPA listens in between

Every message goes to the other model as vectors, one for each token, not as text (RustingStrata with our patch 17; --text: as text). A vector
is half what was said and half what the model expected: its prediction of its own next input vector. That is JEPA's principle (a
joint-embedding predictive architecture predicts vectors, not words), with Qwen4 as predictor and its embedding table as target. The text
is only shown and saved. Before the first talk the vectors are checked, once for each model: are they understood? If not, or if an engine knows
no such vectors, the messages go as text, and you are told. --check: check again.

--task: not a conversation, a result: the first model writes it, the second reviews it, until nothing that matters is left. --continue: the
last talk goes on, --join: you can say something after each message. Ctrl-C: they come to an end, twice: stop.

Between the messages a second, small JEPA listens. A frozen encoder (the pool's "embed" model) gives each whole message one vector, its latent,
and a predictor guesses the latent of the next message from those before it. That guess is used twice:

  before a message   if the expected answer is one that was given already, the speaker is told so before it spends tokens on it
  after a message    how far it is from what was expected and from all that was said: two messages in a row without news get a push, and the
                     next one ends the talk. Two models that agree with each other otherwise go round in circles.

The predictor learns from the talks in runs/talk/ at every start, in a moment and without a GPU (ridge regression). It is checked on talks it
did not learn from, and stays silent until it beats simple guesses there. Until then only what was said counts. Without "embed" the models
talk all the same, without JEPA.

Your sources ("bun-engine sources") that are on are searched with what was said last, and the speaker gets what fits, in front of its turn
(--no-sources: without; --sources-jepa: JEPA's guess moves those pieces up or down).

Do not expect better answers from the vectors: in a benchmark of December 2026 no way of passing latents came up to text (arXiv:2612.03355). An
older paper with vectors much like these found 0.5 to 5 % more right answers in debates (CIPHER, arXiv:2310.06272).
"""
import argparse
import array
import base64
import difflib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import diet_sources  # noqa: E402  "bun-engine sources": your own tools' text
import users  # noqa: E402  the keys of an address that has some

try:
    import numpy as np
except ImportError:
    np = None

FOLDER = os.environ.get("TALK_DIR") or ROOT + "/runs/talk"
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))
SAME = 0.9          # so close (cosine) to an earlier message, or to the expected one, is "nothing new". A guess, not measured with real talks
TALKS, PAIRS = 5, 20  # the predictor is not tried with fewer
MIX = 0.5           # how much of a vector is prediction; 0: only what was said
READS = 0.9         # --check: so much of a message must come back word for word
BETTER = 0.01       # by so much it has to beat the simple guesses (cosine)
KEEP = 2000         # newest messages it learns from
PIECE = 1500        # characters the encoder gets at once; longer messages: the mean of their pieces
ROLES = ("You bring ideas: make concrete proposals and give reasons.",
         "You examine them: ask, look for mistakes and gaps, and add what is missing. Agree only where nothing is left to object.")
RULES = """You are %s, a language model. You talk with %s, another language model. Subject: %s
%s
Write in the language of the subject, at most %d words per message, as in a conversation: no headings, no summary of what was said.
Every message brings something new. When the matter is settled for both of you, write only the word END."""
CIRCLES = "(Note from the moderator: this goes in circles. Bring a new point, a doubt or an example, or write END.)"
AHEAD = "(Note from the moderator: your obvious answer has been given already. Say something else, or write END.)"
WORK_ROLES = ("You do the work. Write the result itself and complete, not a plan. After a review write the whole improved result again, and in one line behind it what you did not follow, and why.",
              "You review the result. Name the mistakes and gaps that matter, the gravest first, each with what to do about it. Do not write the result yourself. "
              "When nothing that matters is left, write only the word END.")
WORK = """You are %s, a language model. You work with %s, another language model, on this task: %s
%s
Write in the language of the task, at most %d words per message."""
RESULT = "The review is over. Write the final result: complete, with every correction that is right, and nothing else."
HUMAN = "(The human who listens says: %s)"
NO_VECTORS = "the engine gives no vectors; RustingStrata does after \"bun-engine rusting build\", with one chat at a time (bun-engine cluster chats 1)"
PAUSE = float(os.environ.get("TALK_PAUSE", 2))  # seconds before a broken answer is asked for again
OUTCOME = "The talk is over. Write its outcome for somebody who did not read it, at most %d words: first what you two agreed on, then what stayed open."


class TalkError(RuntimeError):
    pass


def say(*a, end="\n"):
    print(*a, end=end, flush=True)


def post(url, body, timeout=1800):
    head = {"Content-Type": "application/json"}
    keys = users.load_keys()
    if keys:
        head["Authorization"] = "Bearer " + next(iter(keys))
    try:
        return LOCAL.open(urllib.request.Request(url, json.dumps(body).encode(), head), timeout=timeout)
    except urllib.error.HTTPError as e:
        raise TalkError("%s answers %d: %s" % (url, e.code, e.read(300).decode(errors="replace").strip()))
    except OSError as e:
        raise TalkError("no answer from %s: %s" % (url, e))


# ---- JEPA: a frozen encoder and a predictor between its vectors

class Encoder:
    """text -> unit vector, from an OpenAI embeddings address"""

    def __init__(self, url, model):
        self.url, self.model = url.rstrip("/") + "/embeddings", model

    def __call__(self, text):
        pieces = [text[i:i + PIECE] for i in range(0, len(text), PIECE)] or [" "]
        with post(self.url, {"model": self.model, "input": pieces}, 300) as r:
            try:
                rows = np.array([d["embedding"] for d in json.load(r)["data"]], np.float32)
            except (ValueError, KeyError, TypeError) as e:
                raise TalkError("%s gives no vectors (%s)" % (self.url, type(e).__name__))
        if rows.ndim != 2 or len(rows) != len(pieces) or not np.isfinite(rows).all():
            raise TalkError("%s gives no usable vectors" % self.url)
        return unit(unit(rows).mean(0))


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def context(topic, said):
    """what the predictor sees: the subject, the last two messages and the mean of all"""
    last = said[-1] if said else topic
    return np.concatenate([topic, last, said[-2] if len(said) > 1 else topic, np.mean(said, 0) if said else topic])


class Predictor:
    """latents so far -> latent of the next message. Ridge regression in its kernel form: exact, and small as long as there are few messages"""

    def fit(self, x, y, weight):
        self.x_mean, self.y_mean = x.mean(0), y.mean(0)
        self.x = x - self.x_mean
        k = self.x @ self.x.T
        self.a = np.linalg.solve(k + weight * (np.trace(k) / len(k) + 1e-9) * np.eye(len(k), dtype=k.dtype), y - self.y_mean)
        return self

    def __call__(self, x):
        return unit(self.y_mean + ((x - self.x_mean) @ self.x.T) @ self.a)


def pack(v):
    return base64.b64encode(np.asarray(v, "<f2").tobytes()).decode()


def talks(folder, model, but=""):
    """[(latent of the subject, latents of the messages)] of earlier talks with this encoder, the oldest first"""
    out = []
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if not name.endswith(".json") or name == but:
            continue
        try:
            with open(os.path.join(folder, name)) as f:
                t = json.load(f)
            if t.get("encoder") != model:
                continue
            rows = [np.frombuffer(base64.b64decode(z), "<f2").astype(np.float32) for z in [t["latent"], *(m["latent"] for m in t["messages"])]]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue  # half written, or not ours
        if len(rows) > 1 and len({len(r) for r in rows}) == 1 and np.isfinite(rows).all():
            out.append((rows[0], rows[1:]))
    size = len(out[-1][0]) if out else 0
    return [t for t in out if len(t[0]) == size]


def learn(old):
    """-> (predictor or None, what to say about it)"""
    pairs = [(n, i, context(z, said[:i]), said[i]) for n, (z, said) in enumerate(old) for i in range(len(said))][-KEEP:]
    many = len({p[0] for p in pairs})
    if many < TALKS or len(pairs) < PAIRS:
        return None, "learning (%d of %d talks, %d of %d messages)" % (many, TALKS, len(pairs), PAIRS)
    talk, turn = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    x, y = np.stack([p[2] for p in pairs]), np.stack([p[3] for p in pairs])
    size = y.shape[1]
    part = {t: i % 5 for i, t in enumerate(sorted(set(talk)))}  # whole talks are kept out, or it would know the subject
    part = np.array([part[t] for t in talk])
    cos = lambda guess: float((unit(guess) * y).sum(1).mean())

    def held_out(weight):
        out = np.zeros_like(y)
        for p in range(5):
            out[part == p] = Predictor().fit(x[part != p], y[part != p], weight)(x[part == p])
        return out
    score, weight, guess = max(((cos(g), w, g) for w in (0.01, 0.1, 1.0, 10.0) for g in [held_out(w)]), key=lambda s: s[0])
    mean = np.zeros_like(y)
    for p in range(5):
        mean[part == p] = y[part != p].mean(0)
    # the guess for the same turn of another talk: if that is as good, it knows how messages look and not what comes next
    other = [next((j for j in [*range(i + 1, len(talk)), *range(i)] if talk[j] != talk[i] and turn[j] == turn[i]),
                  next(j for j in [*range(i + 1, len(talk)), *range(i)] if talk[j] != talk[i])) for i in range(len(talk))]
    simple = {"the last message": cos(x[:, size:2 * size]), "the subject": cos(x[:, :size]), "the usual message": cos(mean), "another talk": cos(guess[other])}
    name, best = max(simple.items(), key=lambda s: s[1])
    text = "%.2f against %.2f for \"%s\", on talks kept out" % (score, best, name)
    if score < best + BETTER:
        return None, "not better than a simple guess yet (%s)" % text
    return Predictor().fit(x, y, weight), "at work (%s; %d talks)" % (text, many)


class Listener:
    """what JEPA thinks of a talk while it goes on"""

    def __init__(self, encoder, topic, folder, same=SAME, but=""):
        self.encoder, self.topic, self.said, self.same = encoder, encoder(topic), [], same
        self.predictor, self.state = learn([t for t in talks(folder, encoder.model, but) if len(t[0]) == len(self.topic)])
        self.guess = None

    def ahead(self):
        """before a message: guess it. True if the guess is close to something that was said"""
        self.guess = self.predictor(context(self.topic, self.said)) if self.predictor else None
        return self.guess is not None and bool(self.said) and max(float(self.guess @ z) for z in self.said) >= self.same

    def hear(self, text):
        """after a message -> {"latent", "again": closeness to the nearest earlier message, "expected": closeness to the guess, "news"}"""
        z = self.encoder(text)
        again = max((float(z @ old) for old in self.said), default=None)
        expected = None if self.guess is None else float(self.guess @ z)
        self.said.append(z)
        return {"latent": pack(z), "again": again, "expected": expected, "news": max(again or -1.0, expected or -1.0) < self.same}


# ---- your sources in a talk

class Shelf:
    """before a message the speaker gets what of your sources fits what was said last; neither gets a piece twice. jepa: what the predictor
    guessed before moves the pieces up or down"""

    def __init__(self, encoder, jepa=False):
        embed = (lambda texts, timeout=None: [array.array("f", encoder(t)) for t in texts]) if encoder else None
        self.sources, self.jepa, self.seen = diet_sources.Sources(embed), jepa, [set(), set()]

    def feed(self, who, side, said, guess, show):
        """speaker WHO (0 or 1) hears what fits `said`; it stays in what it has read, so that the engine keeps its cache"""
        hits = self.sources.lookup(said, guess.tolist() if self.jepa and guess is not None else None, skip=self.seen[who])
        if hits:
            self.seen[who] |= {h.key for h in hits}
            side.hear(diet_sources.block(hits))
            show("  [%d pieces of your sources]" % len(hits), end="")


# ---- the talk

def answer(url, model, messages, words, show=lambda text: None, mix=None, warm=0.7):
    """one message of a model, shown while it is written -> (text, the same as vectors: None without `mix` or from an engine that has none)"""
    body = {"model": model, "messages": messages, "stream": True, "temperature": warm, "max_tokens": 4 * words, "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False}}
    if mix is not None:
        body["latent"] = {"mix": mix}
    text, latent = "", None
    with post(url.rstrip("/") + "/chat/completions", body) as r:
        try:
            for line in r:
                line = line.decode(errors="replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                got = json.loads(line[5:])
                if got.get("error"):
                    raise TalkError("%s: %s" % (model, got["error"].get("message", got["error"])))
                delta = (got.get("choices") or [{}])[0].get("delta") or {}
                piece, latent = delta.get("content") or "", delta.get("latent") or latent
                text += piece
                show(piece)
        except (OSError, ValueError, AttributeError) as e:
            raise TalkError("the answer of %s broke off: %s" % (model, e))
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if not text:
        raise TalkError("%s gave an empty answer" % model)
    return text, latent


def part(latent):
    return {"type": "latent", "latent": latent}


class Side:
    """one of the two: what it is, and what it has read"""

    def __init__(self, about, other, topic, words, mix, show, rules):
        self.name, self.url, self.model, self.words, self.mix, self.show = about["name"], about["url"], about["model"], words, mix, show
        self.read = [{"role": "system", "content": rules % (self.name, other["name"], topic, about["role"], words)}]
        self.texts = {}  # {place in read: what stands there as text}, where vectors are

    def hear(self, text, latent=None):
        """what somebody else says. Two in a row become one message: some chat templates take user and assistant only in turns"""
        last, new = self.read[-1], [part(latent)] if latent else text
        if last["role"] != "user":
            self.read.append({"role": "user", "content": new})
            last = self.read[-1]
        elif latent:
            old = last["content"] if isinstance(last["content"], list) else [{"type": "text", "text": last["content"]}]
            last["content"] = old + new
        elif isinstance(last["content"], str):
            last["content"] += "\n\n" + text
        else:
            last["content"].append({"type": "text", "text": text})
        at = len(self.read) - 1
        if at in self.texts or latent:
            before = self.texts.get(at) or "".join(p["text"] for p in last["content"][:-1] if p["type"] == "text")
            self.texts[at] = before + "\n\n" * bool(before) + text

    def said(self, text):
        self.read.append({"role": "assistant", "content": text})

    def speak(self):
        shown = lambda piece: self.show(piece, end="")
        for again in (False, True):
            try:
                return answer(self.url, self.model, self.read, self.words, shown, self.mix)
            except TalkError as e:
                why = str(e)
                if "latent" in why and (self.mix is not None or self.texts):
                    # the engine does not take the vectors (of another model, or with --parallel): the same again as text
                    self.show("(%s takes no vectors: %s) " % (self.name, why.partition(": ")[2][:200]), end="")
                    for i, text in self.texts.items():
                        self.read[i]["content"] = text
                    self.texts, self.mix = {}, None
                elif again or " answers 4" in why:  # 4..: the request is wrong, and stays wrong
                    raise
                else:
                    self.show("\n(%s: once more)" % why, end=" ")
                    time.sleep(PAUSE)
        return answer(self.url, self.model, self.read, self.words, shown, self.mix)


def ended(text):
    return re.sub(r"\W", "", text.strip().split("\n")[-1]) == "END"


def talk(topic, sides, turns, words, listener=None, show=say, save=lambda messages, outcome: None, mix=None, work=False, old=(), note="", join=None, shelf=None):
    """sides: two of {"name", "url", "model", "role"}; mix: vectors with this much prediction, None: text; work: a result in the end, not a conversation; old: messages
    of a talk that goes on; note: what the human has to say to both; join(): asks him after each message; shelf: Shelf. -> (messages, outcome, why)"""
    pair = [Side(s, o, topic, words, mix, show, WORK if work else RULES) for s, o in (sides, sides[::-1])]
    pair[0].hear("Begin.")
    messages, dull, told = list(old), 0, mix is None
    for i, m in enumerate(messages):  # their vectors are not kept: what was said before is read as text
        pair[i % 2].said(m["text"])
        pair[1 - i % 2].hear(m["text"])
        for text in m.get("human", []):
            for side in pair:
                side.hear(HUMAN % text)
    end = len(messages) + turns
    why = "%d messages" % end

    def human(text):
        for side in pair:
            side.hear(HUMAN % text)
        messages[-1:] = [dict(m, human=[*m.get("human", []), text]) for m in messages[-1:]]
    if note:
        human(note)
    try:
        for i in range(len(messages), end):
            me, other = pair[i % 2], pair[1 - i % 2]
            push = CIRCLES if dull >= 2 else AHEAD if listener and listener.ahead() else ""
            if push:  # it stays in what the model has read, so that the engine can keep its cache
                me.hear(push)
            shelf and shelf.feed(i % 2, me, topic + "\n" + (messages[-1]["text"][-1500:] if messages else ""), listener.guess if listener and dull < 2 else None, show)
            show("\n%s:" % me.name, end=" ")
            text, latent = me.speak()
            show("")
            if latent and other.mix is not None:
                show("  [as %d vectors of %d numbers]" % (len(latent["tokens"]), latent["dim"]))
            elif not told:
                told = True
                show("  [as text: %s]" % (NO_VECTORS if not latent else "%s takes no vectors" % other.name))
            latent = latent if other.mix is not None else None
            over = ended(text)
            text = text.rpartition("\n")[0].strip() if over else text
            if not text:
                why = "%s wrote END" % me.name
                break
            m = {"from": me.name, "text": text, "pushed": bool(push), "vectors": len(latent["tokens"]) if latent else 0}
            if listener:
                m.update(listener.hear(text))
                dull = 0 if m["news"] else dull + 1
                show("  [jepa: %s%s%s]" % ("new" if m["news"] else "nothing new",
                                           "" if m["again"] is None else ", %.0f %% like an earlier one" % (100 * max(0, m["again"])),
                                           "" if m["expected"] is None else ", %.0f %% as expected" % (100 * max(0, m["expected"]))))
            messages.append(m)
            me.said(text)
            other.hear(text, latent)
            save(messages, None)
            if over:
                why = "%s wrote END" % me.name
                break
            if dull >= 3:
                why = "nothing new three times, in spite of a push"
                break
            word = join() if join and i + 1 < end else ""
            if word == "END":
                why = "you ended it"
                break
            if word:
                human(word)
    except KeyboardInterrupt:  # once: come to an end; twice: stop
        why = "you ended it"
    if len(messages) == len(old):
        raise TalkError("%s ended the talk before it began" % sides[0]["name"] if why != "you ended it" else "stopped before the first message")
    show("\n%s (%s, %s):" % ("result" if work else "outcome", pair[0].name, why), end=" ")
    if work and len(messages) % 2:  # the review found nothing (more): it stands already
        outcome = messages[-1]["text"]
        show("the last message of %s, unchanged" % pair[0].name)
    else:
        pair[0].hear(RESULT if work else OUTCOME % words)
        pair[0].mix = None  # nobody reads the outcome as vectors
        outcome = pair[0].speak()[0]
        show("")
    save(messages, outcome)
    return messages, outcome, why


# ---- are the vectors understood?

ASKS = ("Write one sentence about a person: a full name, an age and a town.", "Write one sentence with a price, a product and a date.",
        "Write a line of Python that uses three variables.")
NAMES = "Ada Ben Carla Deniz Emil Frida Goran Hanna Igor Jana Kofi Lena Milan Nora Omar Paula".split()
ROUNDS = 5


def check(sides, show=say, seed=1):
    """Does the second model understand what the first one sends as vectors? Two tests, each also as text to compare: it repeats a message word
    for word; and it answers a question that only the message answers, once with the right message and once with one of another round (if
    that is right too, it did not read). -> (the share of prediction that works, None: none does; the numbers)"""
    a, b = sides
    draw = random.Random(seed)
    ask = lambda side, content, mix=None: answer(side["url"], side["model"], [{"role": "user", "content": content}], 60, mix=mix, warm=0)

    def read(content):
        """the answer of the second one; none at all is an answer too: what it got made no sense to it"""
        try:
            return ask(b, content)[0]
        except TalkError as e:
            if "empty answer" not in str(e):
                raise
            return ""
    show("check   : %s sends messages as vectors, %s says what is in them (some minutes, once for each model)" % (a["name"], b["name"]))
    show("          %-28s %14s %8s %16s" % ("", "word for word", "facts", "wrong message"))
    rounds = []
    for _ in range(ROUNDS):
        names, numbers = draw.sample(NAMES, 4), draw.sample(range(101, 999), 4)
        rounds.append((", ".join("%s has %d marbles" % x for x in zip(names, numbers)), names[draw.randrange(4)], dict(zip(names, numbers))))
    result, works = {}, None
    for mix, what in ((None, "as text"), (MIX, "vectors, half prediction"), (0.0, "vectors, only what was said")):
        def said(prompt):
            text, latent = ask(a, prompt, mix)
            if mix is not None and not latent:
                raise TalkError(NO_VECTORS)
            return text, part(latent) if latent else {"type": "text", "text": text}
        same = []
        for prompt in ASKS:
            text, message = said(prompt)
            back = read([{"type": "text", "text": "Repeat the message between the lines word for word, and nothing else.\n---"}, message, {"type": "text", "text": "---"}])
            same.append(difflib.SequenceMatcher(None, text.split(), back.strip("-\n ").split(), autojunk=False).ratio())
        sent = [said("Pass this on to a colleague in one sentence, with all names and numbers: %s." % facts)[1] for facts, _, _ in rounds]
        right = [0, 0]
        for wrong in (0, 1):
            for n, (_, who, facts) in enumerate(rounds):
                back = read([{"type": "text", "text": "A colleague tells you:"}, sent[(n + wrong) % ROUNDS],
                             {"type": "text", "text": "How many marbles does %s have? Answer with the number only." % who}])
                right[wrong] += (re.findall(r"\d+", back) or [""])[0] == str(facts[who])
        result[what] = {"mix": mix, "repeated": sum(same) / len(same), "facts": right[0], "wrong message": right[1]}
        show("          %-28s %12.0f %% %6d/%d %14d/%d" % (what, 100 * result[what]["repeated"], right[0], ROUNDS, right[1], ROUNDS))
        if mix is None:
            text_does = result[what]
            if text_does["facts"] < ROUNDS - 1 or text_does["wrong message"] > 1:
                show("          note: not even text passes this test, so it says little about the vectors")
        elif result[what]["repeated"] >= READS * text_does["repeated"] and right[0] >= text_does["facts"] - 1 and right[1] <= 1:
            works = mix
            break
    show("result  : %s" % ("the vectors are understood" if works is not None else "the vectors are NOT understood well enough, messages go as text; please report these numbers"))
    return works, result


def settle(sides, show=say, anew=False):
    """the share of prediction for the vectors between these two, None: text. Checked once for each model, then remembered"""
    file, known = FOLDER + "/check.json", {}
    try:
        space = (answer(sides[0]["url"], sides[0]["model"], [{"role": "user", "content": "Say: ready"}], 10, mix=MIX, warm=0)[1] or {}).get("space")
    except TalkError as e:
        if "latent" not in str(e):
            raise
        space = None
    if not space:
        show("vectors : none, messages go as text: %s" % NO_VECTORS)
        return None
    try:
        with open(file) as f:
            known = json.load(f)
    except (OSError, ValueError):
        pass
    key = "%s %s" % (space, "one model" if sides[0]["model"] == sides[1]["model"] else "%s to %s" % (sides[0]["model"], sides[1]["model"]))
    if key not in known or anew:
        try:
            works, numbers = check(sides, show)
        except TalkError as e:
            if "latent" not in str(e):
                raise
            works, numbers = None, str(e)[:300]
            show("result  : %s takes no vectors, messages go as text" % sides[1]["name"])
        known[key] = {"mix": works, "numbers": numbers, "when": time.strftime("%Y-%m-%d")}
        os.makedirs(FOLDER, exist_ok=True)
        with open(file + ".tmp", "w") as f:
            json.dump(known, f, indent=1)
        os.replace(file + ".tmp", file)
    mix = known[key]["mix"]
    show("vectors : %s" % ("on, %.0f %% prediction (checked %s)" % (100 * mix, known[key]["when"]) if mix is not None else
                           "off, they were not understood on %s; try again: bun-engine cluster talk --check" % known[key]["when"]))
    return mix


def newest():
    """the talk that was saved last, with its file"""
    names = sorted(n for n in (os.listdir(FOLDER) if os.path.isdir(FOLDER) else []) if re.fullmatch(r"\d{8}-\d{6}-\d+\.json", n))
    if not names:
        raise TalkError("there is no talk to go on with")
    file = FOLDER + "/" + names[-1]
    try:
        with open(file) as f:
            t = json.load(f)
        assert t["topic"] and all(m["text"] for m in t["messages"])
    except (OSError, ValueError, KeyError, TypeError, AssertionError):
        raise TalkError("%s cannot be read" % file)
    return file, t


def join():
    try:
        return input("  you (Enter: they go on, END: come to an end): ").strip()
    except EOFError:
        return ""


def main():
    ap = argparse.ArgumentParser(prog="bin/bun-engine cluster talk", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("topic", nargs="?", default="")
    ap.add_argument("--side", action="append", nargs=3, metavar=("NAME", "URL", "MODEL"), required=True, help="twice")
    ap.add_argument("--role", action="append", default=[], help="what the first model does, then the second")
    ap.add_argument("--encoder", nargs=2, metavar=("URL", "MODEL"))
    ap.add_argument("--turns", type=int)
    ap.add_argument("--words", type=int)
    ap.add_argument("--same", type=float, default=SAME)
    ap.add_argument("--text", action="store_true", help="pass the messages on as text")
    ap.add_argument("--mix", type=float, help="how much of a vector is prediction, 0 to 1 (without it: what the check found)")
    ap.add_argument("--check", action="store_true", help="only check whether the models understand the vectors")
    ap.add_argument("--task", action="store_true", help="the topic is a task: one works, the other reviews, a result in the end")
    ap.add_argument("--continue", dest="go_on", action="store_true", help="the last talk goes on; a topic is then a word to both")
    ap.add_argument("--join", action="store_true", help="you can say something after each message")
    ap.add_argument("--no-sources", action="store_true", help="without your sources (bun-engine sources)")
    ap.add_argument("--sources-jepa", action="store_true", help="what JEPA guesses moves the pieces of your sources up or down")
    a = ap.parse_args()
    if len(a.side) != 2 or not (a.topic.strip() or a.check or a.go_on) or len(a.role) > 2:
        ap.error("a topic and two sides are needed")
    if a.mix is not None and not 0 <= a.mix <= 1 or not 0 < a.same <= 1:
        ap.error("--mix from 0 to 1, --same above 0 up to 1")
    if a.join and not sys.stdin.isatty():
        ap.error("--join needs a terminal")
    try:
        file, old = newest() if a.go_on else ("%s/%s-%d.json" % (FOLDER, time.strftime("%Y%m%d-%H%M%S"), os.getpid()), {"messages": []})
        topic, note, work = old.get("topic") or a.topic, a.topic if a.go_on else "", a.task or old.get("task", False)
        roles, turns, words = WORK_ROLES if work else ROLES, a.turns or (6 if work else 8), a.words or (400 if work else 120)
        if turns < 1 or words < 10:
            ap.error("--turns from 1, --words from 10")
        sides = [{"name": n, "url": u, "model": m, "role": (a.role[i:i + 1] or [""])[0] or old.get("roles", roles)[i]} for i, (n, u, m) in enumerate(a.side)]
        if a.check:
            sys.exit(0 if settle(sides, anew=True) is not None else 1)
        mix = None if a.text else a.mix if a.mix is not None else settle(sides)
        listener = None
        if work:
            say("jepa    : does not listen to a task, there the same result comes again and again on purpose")
        elif a.encoder and np is None:
            say("jepa    : off, it needs numpy (python3-numpy)")
        elif a.encoder:
            listener = Listener(Encoder(*a.encoder), topic, FOLDER, a.same, os.path.basename(file))
            for m in old["messages"]:
                listener.said.append(listener.encoder(m["text"]))
            say("jepa    : %s" % listener.state)
        if a.go_on:
            say("goes on : %s (%d messages so far)" % (topic, len(old["messages"])))
        os.makedirs(FOLDER, exist_ok=True)

        def save(messages, outcome):
            value = {"topic": topic, "task": work, "models": [s["model"] for s in sides], "roles": [s["role"] for s in sides], "messages": messages, "outcome": outcome}
            if listener:
                value.update(encoder=listener.encoder.model, latent=pack(listener.topic))
                for m, z in zip(messages, listener.said):
                    m.setdefault("latent", pack(z))
            with open(file + ".tmp", "w") as f:
                json.dump(value, f, indent=1, ensure_ascii=False)
            os.replace(file + ".tmp", file)
        shelf = None
        if not a.no_sources and (on := diet_sources.switched_on()):
            shelf = Shelf(listener.encoder if listener else None, a.sources_jepa)
            say("sources : %s, found by %s" % (", ".join(sorted(on)), "meaning and words" if listener else "their words"))
        talk(topic, sides, turns, words, listener, say, save, mix, work, old["messages"], note, join if a.join else None, shelf)
        say("\nsaved   : %s   (go on: bun-engine cluster talk --continue)" % os.path.relpath(file, ROOT))
    except TalkError as e:
        raise SystemExit("\ntalk: %s" % e)
    except KeyboardInterrupt:
        say("\nstopped")
        sys.exit(130)


if __name__ == "__main__":
    main()
