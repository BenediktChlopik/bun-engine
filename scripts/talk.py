#!/usr/bin/env python3
"""bin/bun-engine pool talk TOPIC       two models of the pool talk with each other, and JEPA listens in between

Every message goes to the other model as text. Beside it goes its latent: the vector that a frozen encoder (the pool's "embed" model) gives
it. A JEPA predictor (a joint-embedding predictive architecture: it predicts vectors, not words) guesses the latent of the next message from
those before it. That guess is used twice:

  before a message   if the expected answer is one that was given already, the speaker is told so before it spends tokens on it
  after a message    how far it is from what was expected and from all that was said: two messages in a row without news get a push, and the
                     next one ends the talk. Two models that agree with each other otherwise go round in circles.

The predictor learns from the talks in runs/talk/ at every start, in a moment and without a GPU (ridge regression). It is checked on talks it
did not learn from, and stays silent until it beats simple guesses there. Until then only what was said counts. Without "embed" the models
talk all the same, without JEPA.

Why the words stay text: in a benchmark of December 2026 no way of passing latents instead of text came up to text (arXiv:2612.03355).
"""
import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT + "/scripts")
import users  # noqa: E402  the keys of an address that has some

try:
    import numpy as np
except ImportError:
    np = None

FOLDER = os.environ.get("TALK_DIR") or ROOT + "/runs/talk"
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))
SAME = 0.9          # so close (cosine) to an earlier message, or to the expected one, is "nothing new". A guess, not measured with real talks
TALKS, PAIRS = 5, 20  # the predictor is not tried with fewer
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


def talks(folder, model):
    """[(latent of the subject, latents of the messages)] of earlier talks with this encoder, the oldest first"""
    out = []
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if not name.endswith(".json"):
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

    def __init__(self, encoder, topic, folder, same=SAME):
        self.encoder, self.topic, self.said, self.same = encoder, encoder(topic), [], same
        self.predictor, self.state = learn([t for t in talks(folder, encoder.model) if len(t[0]) == len(self.topic)])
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


# ---- the talk

def answer(url, model, messages, words, show=lambda text: None):
    """one message of a model, shown while it is written"""
    body = {"model": model, "messages": messages, "stream": True, "temperature": 0.7, "max_tokens": 4 * words, "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False}}
    text = ""
    with post(url.rstrip("/") + "/chat/completions", body) as r:
        try:
            for line in r:
                line = line.decode(errors="replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                part = json.loads(line[5:])
                if part.get("error"):
                    raise TalkError("%s: %s" % (model, part["error"].get("message", part["error"])))
                piece = ((part.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
                text += piece
                show(piece)
        except (OSError, ValueError, AttributeError) as e:
            raise TalkError("the answer of %s broke off: %s" % (model, e))
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if not text:
        raise TalkError("%s gave an empty answer" % model)
    return text


def ended(text):
    return re.sub(r"\W", "", text.strip().split("\n")[-1]) == "END"


def talk(topic, sides, turns, words, listener=None, show=say, save=lambda messages, outcome: None):
    """sides: two of {"name", "url", "model", "role"}. -> (messages, outcome, why it ended)"""
    heard = [[{"role": "system", "content": RULES % (s["name"], o["name"], topic, s["role"], words)}] for s, o in (sides, sides[::-1])]
    heard[0].append({"role": "user", "content": "Begin."})
    messages, dull, why = [], 0, "%d messages" % turns
    for i in range(turns):
        me, mine = sides[i % 2], heard[i % 2]
        push = CIRCLES if dull >= 2 else AHEAD if listener and listener.ahead() else ""
        if push:  # it stays in what the model has read, so that the engine can keep its cache
            mine[-1]["content"] += "\n\n" + push
        show("\n%s:" % me["name"], end=" ")
        text = answer(me["url"], me["model"], mine, words, lambda piece: show(piece, end=""))
        show("")
        end = ended(text)
        text = text.rpartition("\n")[0].strip() if end else text
        if not text:
            why = "%s wrote END" % me["name"]
            break
        m = {"from": me["name"], "text": text, "pushed": bool(push)}
        if listener:
            m.update(listener.hear(text))
            dull = 0 if m["news"] else dull + 1
            show("  [jepa: %s%s%s]" % ("new" if m["news"] else "nothing new",
                                       "" if m["again"] is None else ", %.0f %% like an earlier one" % (100 * max(0, m["again"])),
                                       "" if m["expected"] is None else ", %.0f %% as expected" % (100 * max(0, m["expected"]))))
        messages.append(m)
        mine.append({"role": "assistant", "content": text})
        heard[1 - i % 2].append({"role": "user", "content": text})
        save(messages, None)
        if end:
            why = "%s wrote END" % me["name"]
            break
        if dull >= 3:
            why = "nothing new three times, in spite of a push"
            break
    if not messages:
        raise TalkError("%s ended the talk before it began" % sides[0]["name"])
    last = heard[0]
    if last[-1]["role"] == "user":
        last[-1]["content"] += "\n\n" + OUTCOME % words
    else:
        last.append({"role": "user", "content": OUTCOME % words})
    show("\noutcome (%s, %s):" % (sides[0]["name"], why), end=" ")
    outcome = answer(sides[0]["url"], sides[0]["model"], last, words, lambda piece: show(piece, end=""))
    show("")
    save(messages, outcome)
    return messages, outcome, why


def main():
    ap = argparse.ArgumentParser(prog="bin/bun-engine pool talk", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("topic")
    ap.add_argument("--side", action="append", nargs=3, metavar=("NAME", "URL", "MODEL"), required=True, help="twice")
    ap.add_argument("--role", action="append", default=[], help="what the first model does, then the second")
    ap.add_argument("--encoder", nargs=2, metavar=("URL", "MODEL"))
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--words", type=int, default=120)
    ap.add_argument("--same", type=float, default=SAME)
    a = ap.parse_args()
    if len(a.side) != 2 or not a.topic.strip() or len(a.role) > 2:
        ap.error("a topic and two sides are needed")
    if a.turns < 2 or a.words < 10 or not 0 < a.same <= 1:
        ap.error("--turns from 2, --words from 10, --same above 0 up to 1")
    sides = [{"name": n, "url": u, "model": m, "role": (a.role[i:i + 1] or [""])[0] or ROLES[i]} for i, (n, u, m) in enumerate(a.side)]
    listener = None
    try:
        if a.encoder and np is None:
            say("jepa    : off, it needs numpy (python3-numpy)")
        elif a.encoder:
            listener = Listener(Encoder(*a.encoder), a.topic, FOLDER, a.same)
            say("jepa    : %s" % listener.state)
        os.makedirs(FOLDER, exist_ok=True)
        file = "%s/%s-%d.json" % (FOLDER, time.strftime("%Y%m%d-%H%M%S"), os.getpid())

        def save(messages, outcome):
            value = {"topic": a.topic, "models": [s["model"] for s in sides], "messages": messages, "outcome": outcome}
            if listener:
                value.update(encoder=listener.encoder.model, latent=pack(listener.topic))
            with open(file + ".tmp", "w") as f:
                json.dump(value, f, indent=1, ensure_ascii=False)
            os.replace(file + ".tmp", file)
        talk(a.topic, sides, a.turns, a.words, listener, say, save)
        say("\nsaved   : %s" % os.path.relpath(file, ROOT))
    except TalkError as e:
        raise SystemExit("\ntalk: %s" % e)
    except KeyboardInterrupt:
        say("\nstopped")
        sys.exit(130)


if __name__ == "__main__":
    main()
