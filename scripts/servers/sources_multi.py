"""Multi-vector (late interaction) for a database of sources: "sources set NAME --multi colbert". Each of its pieces gets a vector for every token, from the
ColBERT model's server ("start embed-colbert"), kept beside the pieces as 16-bit numbers; for a question the found pieces are put in order by MaxSim: for
every token of the question the nearest token of the piece, and their mean. What is found stays the same, as with BM25: only the order changes, and no
threshold. Only the best MOST of a database are compared, the others keep their place. Without the server or before a piece has its vectors, the order is as
without this. The running diet makes the vectors. Never run with the real model; how long it takes and whether it finds better is not measured."""
import http.client
import math
import operator
import os
import sqlite3
import struct

import embed_work
import ports

try:
    import numpy as np
except ImportError:  # then MaxSim in plain Python
    np = None

TABLE = "CREATE TABLE IF NOT EXISTS tokens (key BLOB PRIMARY KEY, dim INTEGER, vectors BLOB)"
MOST = 32  # pieces of one database that MaxSim compares for a question. A guess, as the next two
ASKED = 64  # token vectors of a question, its last ones
QUESTION = 1000  # characters of a question, its end
WAIT = 300  # seconds for the token vectors of one stored piece
PROBE = "bun-engine: which multi-vector model made these numbers?"
BROKEN = (OSError, ValueError, KeyError, TypeError, IndexError, sqlite3.Error, http.client.HTTPException)
dot = getattr(math, "sumprod", None) or (lambda a, b: sum(map(operator.mul, a, b)))


def names_of(specs):
    """the databases that have token vectors"""
    return {n for n, s in specs.items() if s.get("multi") and not s.get("url")}


def token_vectors(texts, timeout):
    """[[unit vector of every token], ...] of the texts. One that is too long for the model is cut until it goes in"""
    url, out = "http://127.0.0.1:%d" % ports.EMBED_COLBERT, []
    for text in texts:
        while True:
            try:
                out += embed_work.token_vectors(url, [text], timeout)
                break
            except ValueError as e:
                if len(text) < 200 or not ("too large" in str(e) or "context" in str(e)):
                    raise
                text = text[:len(text) // 2]
    return out


def pack(vectors):
    flat = [x for v in vectors for x in v]
    return struct.pack("<%de" % len(flat), *flat)


def unpack(blob, dim):
    if np is not None:
        return np.frombuffer(blob, dtype="<f2").astype(np.float32).reshape(-1, dim)
    flat = struct.unpack("<%de" % (len(blob) // 2), blob)
    return [flat[i:i + dim] for i in range(0, len(flat), dim)]


def maxsim(query, document):
    if np is not None:
        return float((np.asarray(query, np.float32) @ document.T).max(axis=1).mean())
    return sum(max(dot(q, d) for d in document) for q in query) / len(query)


def close(a, b):
    """are these the token vectors of one text by one model?"""
    return len(a) == len(b) and all(len(x) == len(y) and dot(x, y) > 0.999 for x, y in zip(a, b))


def sizes(store, source):
    """(pieces of the database that have token vectors, their bytes)"""
    with store.lock:
        got = store.open().execute("SELECT count(*), sum(length(vectors)) FROM tokens WHERE key IN (SELECT key FROM piece WHERE source = ?)", (source,)).fetchone()
    return got[0], got[1] or 0


def forget(store, specs):
    """removes the token vectors that no database with "multi" holds any more"""
    names = sorted(names_of(specs))
    with store.lock, store.open() as db:
        db.execute("DELETE FROM tokens WHERE key NOT IN (SELECT key FROM piece WHERE source IN (%s))" % ",".join("?" * len(names)), names)


class Multi:
    """the token vectors of one store. ask(texts, timeout) -> the token vectors of each text"""

    def __init__(self, store, ask=token_vectors):
        self.store, self.ask, self.checked, self.told = store, ask, False, False

    def same_model(self, makes, timeout):
        """is the server's model the one that made the stored vectors? makes: if not, they are dropped and made anew; else they are left alone"""
        if self.checked:
            return True
        with self.store.lock:
            old = self.store.open().execute("SELECT value FROM meta WHERE name = 'tokens-probe'").fetchone()
        if old is None and not makes:
            return False
        now = self.ask([PROBE], timeout)[0]
        same = old is not None and len(old[0]) == 2 * len(now) * len(now[0]) and close(unpack(old[0], len(now[0])), now)
        if not same and makes:
            with self.store.lock, self.store.open() as db:
                db.execute("DELETE FROM tokens")
                db.execute("INSERT OR REPLACE INTO meta VALUES ('tokens-probe', ?)", (pack(now),))
        self.checked = same or makes
        return self.checked

    def pending(self, names, most):
        """[(key, text)] of pieces of these databases without token vectors"""
        with self.store.lock:
            return self.store.open().execute("SELECT p.key, p.text FROM piece p LEFT JOIN tokens t ON t.key = p.key WHERE t.key IS NULL AND p.source IN (%s) "
                                             "GROUP BY p.key LIMIT ?" % ",".join("?" * len(names)), (*names, most)).fetchall()

    def index(self, specs):
        """the diet's thread: token vectors for every piece that lacks them. A server that does not answer is said once; asked again at the next call"""
        names = sorted(names_of(specs))
        if not names or not os.path.isfile(self.store.file):
            return
        try:
            if not self.same_model(True, WAIT):
                return
            while rows := self.pending(names, 2):
                got = self.ask([text for _, text in rows], WAIT)
                with self.store.lock, self.store.open() as db:
                    for (key, _), vectors in zip(rows, got):  # not for a piece that was removed meanwhile
                        db.execute("INSERT OR REPLACE INTO tokens SELECT ?, ?, ? WHERE EXISTS (SELECT 1 FROM piece WHERE key = ?)",
                                   (key, len(vectors[0]), pack(vectors), key))
            self.told = False
        except BROKEN as e:
            self.checked = False
            if not self.told:
                print("sources : no token vectors now (%s); \"bun-engine start embed-colbert\"" % type(e).__name__, flush=True)
                self.told = True

    def asked(self, query, timeout):
        """the token vectors of a question, or None: not now"""
        try:
            if not self.same_model(False, timeout):
                return None
            return self.ask([query[-QUESTION:]], timeout)[0][-ASKED:]
        except BROKEN:
            return None

    def order(self, asked, hits):
        """HITS of one database, best first: those of the first MOST that have token vectors change places among themselves by MaxSim"""
        if not asked:
            return hits
        head = [h.key for h in hits[:MOST]]
        try:
            with self.store.lock:
                rows = self.store.open().execute("SELECT key, dim, vectors FROM tokens WHERE key IN (%s)" % ",".join("?" * len(head)), head).fetchall()
            got = {key: maxsim(asked, unpack(blob, dim)) for key, dim, blob in rows if dim == len(asked[0])}
        except BROKEN:
            return hits
        best = iter(sorted((h for h in hits[:MOST] if h.key in got), key=lambda h: -got[h.key]))
        return [next(best) if h.key in got else h for h in hits[:MOST]] + hits[MOST:]  # "score" stays that of the search
