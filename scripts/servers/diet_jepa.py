"""diet --jepa: the listener of "cluster talk" (scripts/pool/talk.py) for a chat with one model.

The construction is the same and as small as there: a frozen encoder (the embedding model) gives every question one vector, and a predictor
(ridge regression, fitted at start without a GPU) guesses the vector of the next question from those before it. It learns from the questions that
went through this diet (chats that open with the same words count as one), keeps only their vectors, and stays silent until it beats simple guesses (such as "like the last question") on chats that
it did not learn from. Its guess is made without the question it guesses. It only moves pieces of your sources that the question found up or
down (diet_sources.Sources.stored).

This is not a trained JEPA: the encoder never learned to predict, the predictor is linear, and whether the order it gives is better for the answers
has not been measured."""
import http.client
import sqlite3

import diet_sources
import talk

TIMEOUT = 3.0  # seconds for the vectors of the questions
MOST_NEW = 8  # so many new ones at once; a long chat that was not seen before is caught up over several requests


class Jepa:
    def __init__(self, sources):
        if talk.np is None:
            raise SystemExit("diet: --jepa needs numpy")
        self.np, self.store, self.sources = talk.np, sources.store, sources
        old = [(self.array(c[0]), [self.array(v) for v in c[1:]]) for c in self.store.chats()]
        size = len(old[-1][0]) if old else 0
        self.predictor, state = talk.learn([c for c in old if len(c[0]) == size])
        self.state = state.replace("talk", "chat").replace("message", "question")

    def array(self, v):
        return self.np.array(v, self.np.float32)

    def guess(self, messages):
        """notes the vectors of the chat's questions -> the guess for the newest one as a list, made from those before it, or None"""
        asks = [diet_sources.plain(m)[-2000:] for m in messages if diet_sources.a_question(m)]
        if not asks or not self.sources.embed:
            return None
        chat = diet_sources.key_of(asks[0])
        try:
            if not self.sources.same_model():
                return None
            have = self.store.questions(chat)
            new = [(n, diet_sources.key_of(t), t) for n, t in enumerate(asks) if have.get(n, (None,))[0] != diet_sources.key_of(t)][:MOST_NEW]
            if new:
                for (n, key, _), v in zip(new, self.sources.embed([t for _, _, t in new], TIMEOUT)):
                    have[n] = (key, v)
                self.store.add_questions(chat, [(n, *have[n]) for n, _, _ in new])
            before = [self.array(have[n][1]) for n in range(len(asks) - 1)]
        except (OSError, ValueError, KeyError, RuntimeError, sqlite3.Error, http.client.HTTPException):
            return None
        if not self.predictor or not before:
            return None
        return self.predictor(talk.context(before[0], before[1:])).tolist()
