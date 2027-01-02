"""The database API of a source for other tools, beside push and removal (diet_sources.py): search it, and the JEPA connector. Both are served by the running diet:

  POST /v1/sources/NAME/search   {"query": "...", "k": 8}
  POST /v1/sources/NAME/jepa     {"texts": ["older", ..., "newest"], "query": "...", "k": 8}

Who may ask is checked before (diet.py: this PC only; diet_sources.Sources.request: the key of the source). Nothing of a request is stored or logged.

The connector is the ridge heuristic of "diet --jepa" (diet_jepa.py), not a trained JEPA: the same predictor, learned from the same chats, that moves what the model gets.
The guess for what follows "texts" is made from them alone. With "query", the search for it is moved by the guess, exactly as for the model's newest question; without,
the hits are the pieces nearest to the guess. docs/vectors.md"""
import http.client
import json
import sqlite3
import threading

import diet_sources
import talk

METHOD = "ridge heuristic, not a trained JEPA"
TEXTS = 64  # of one request to the connector
WAIT = 30.0  # seconds for the vectors of one batch of texts
BROKEN = (OSError, ValueError, KeyError, RuntimeError, sqlite3.Error, http.client.HTTPException)
learning = threading.Lock()


class Wrong(ValueError):
    """a request that cannot be answered: (status, why)"""

    def __init__(self, why, status=400):
        super().__init__(why)
        self.status = status


def find(sources, name, spec, query, k=None, guess=None):
    """("meaning" or "words", hits) of one source, with its own settings; k: other than those say"""
    spec = dict(spec, k=k) if k else spec
    if spec.get("url"):
        return "tool", diet_sources.asked_tool(name, spec, query) if diet_sources.local_url(spec["url"]) else []  # as lookup(): this PC only
    asked = sources.vectors([diet_sources.embed_models.instruct(diet_sources.INSTRUCT) + query[-2000:]])
    least = diet_sources.LEAST if sources.least is None else sources.least  # a tool's search keeps the threshold, also when the model gets the best ones
    hits = sources.stored([name], query, asked, guess, {name: spec}, least).get(name, [])
    if sources.reranker:  # "diet --rerank": the order is the one the model gets
        hits = sources.reranker.order(query[-2000:], hits, lambda h: h.text)
    return "meaning" if asked else "words", hits


def shown(hits):
    return [{"source": h.doc, "text": h.text, "score": round(h.score, 4)} for h in hits]


def wanted_k(body):
    k = body.get("k")
    if k is not None and not (type(k) is int and 1 <= k <= diet_sources.HITS_MOST):
        raise Wrong('"k" is a number from 1 to %d' % diet_sources.HITS_MOST)
    return k


def a_text(value):
    return isinstance(value, str) and bool(value.strip())


def pending(sources, name):
    """pieces of the source that have no vector yet: they are found by their words only"""
    return sum(1 for r in sources.store.rows() if r.source == name and not r.vector)


def search(sources, name, spec, body):
    if not a_text(body.get("query")):
        raise Wrong('wanted: {"query": "...", "k": 8}')
    by, hits = find(sources, name, spec, body["query"], wanted_k(body))
    return {"by": by, "pending": pending(sources, name), "hits": shown(hits)}


def predictor(sources):
    """-> (predictor or None, what to say about it): that of "diet --jepa" if it runs, else the same, learned when it is first asked for"""
    if talk.np is None:
        return None, "needs numpy"
    import diet_jepa
    with learning:
        got = sources.jepa or getattr(sources, "tool_jepa", None)
        if got is None:
            got = sources.tool_jepa = diet_jepa.Jepa(sources)
    return got.predictor, got.state


def embedded(sources, texts):
    """the vectors of the texts, by the model that made the stored ones"""
    if not sources.embed:
        raise Wrong("no embedding model: start the diet without --no-embed", 503)
    try:
        if not sources.same_model():
            raise Wrong("the embedding model is not the one of the stored vectors yet", 503)
        cut = [t[-2000:] for t in texts]
        return [v for i in range(0, len(cut), 8) for v in sources.embed(cut[i:i + 8], WAIT)]
    except Wrong:
        raise
    except BROKEN as e:
        raise Wrong("the embedding model does not answer (%s)" % type(e).__name__, 503)


def nearest(sources, name, spec, guess, k):
    """the pieces nearest to a vector; no threshold, that of the source is meant for questions"""
    rows = [r for r in sources.store.rows() if r.source == name and r.vector and len(r.vector) == len(guess)]
    hits = [diet_sources.Hit(name, r.doc, r.text, r.key, diet_sources.near_to(guess, r.vector)) for r in rows]
    hits.sort(key=lambda h: -h.score)
    return diet_sources.limited(hits[:k or spec.get("k", diet_sources.K)], spec.get("tokens"))


def jepa(sources, name, spec, body):
    texts, query, k = body.get("texts"), body.get("query"), wanted_k(body)
    if not (isinstance(texts, list) and 0 < len(texts) <= TEXTS and all(map(a_text, texts))) or not (query is None or a_text(query)):
        raise Wrong('wanted: {"texts": [1 to %d texts, the newest last], "query": "..." or none, "k": 8}' % TEXTS)
    vectors = embedded(sources, texts)
    predict, state = predictor(sources)
    guess = None
    if predict:
        arrays = [talk.np.array(v, talk.np.float32) for v in vectors]
        if predict.x_mean.shape[0] == 4 * len(arrays[0]):
            guess = predict(talk.context(arrays[0], arrays[1:])).tolist()
        else:
            state = "it learned from another embedding model: restart the diet"
    if query is not None:
        by, hits = find(sources, name, spec, query, k, guess)
    else:
        by, hits = ("guess", nearest(sources, name, spec, guess, k)) if guess else ("none", [])
    return {"method": METHOD, "ready": guess is not None, "state": state, "dim": len(vectors[0]), "next": guess, "by": by, "hits": shown(hits)}


ACTIONS = {"search": search, "jepa": jepa}


def answer(sources, method, name, spec, action, body):
    """-> (status, what to answer). body() reads the request's"""
    if method != "POST" or action not in ACTIONS:
        return 404, {"error": {"message": "there are POST /v1/sources/NAME/search and /v1/sources/NAME/jepa"}}
    try:
        got = json.loads(body())
        if not isinstance(got, dict):
            raise Wrong("the body is a JSON object")
        return 200, ACTIONS[action](sources, name, spec, got)
    except Wrong as e:
        return e.status, {"error": {"message": str(e)}}
    except (json.JSONDecodeError, UnicodeError):
        return 400, {"error": {"message": "the body is a JSON object"}}
    except BROKEN as e:
        return 500, {"error": {"message": "not answered (%s)" % type(e).__name__}}
