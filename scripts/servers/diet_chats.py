#!/usr/bin/env python3
"""Memory across chats: what fits a question from earlier chats goes in front of it, through the same way as your sources (diet_sources.py).
Off unless a caller switches it on.

  bin/bun-engine sources chats list [--json] | show ID | delete ID | forget

The text of your questions and of the answers is kept on this PC in runs/diet/chats/chats.sqlite (CHATS_DIR). IT IS NOT ENCRYPTED: only your user may
read the file (0600), but root, a backup or a copy of the disk shows it, passwords that you typed into a chat included. Kept are the words of the user
and of the assistant; not system prompts, thinking, tool calls or their results, not pictures. The last answer of a chat is only kept if the program
sends it back with a next message. Of each person at most MOST_CHARS characters, the oldest go first.

Only for programs on this PC: off while Q4_HOST opens the server to the network. With keys every person has their own; without keys all programs that
reach the server share one. "delete" and "forget" keep a checksum of each removed question, so that a chat that goes on does not bring it back; the
same question after the same answer is therefore not kept again. Found by words only, no vectors."""
import json
import os
import re
import sqlite3
import sys
import threading
import time

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on
import diet_sources  # noqa: E402

FOLDER = os.environ.get("CHATS_DIR") or os.path.join(os.path.dirname(diet_sources.FOLDER), "chats")
NAME = "earlier-chats"  # the source's name, as the model reads it in front of each piece
MOST_CHARS = 2_000_000  # kept of one person
MOST_TURNS = 4000  # questions kept of one person
MOST_ONE = 4000  # characters of one question, and of one answer
MOST_GONE = 20000  # checksums of removed questions
TOKENS = 600  # of found material in front of one question
LOOPBACK = ("", "127.0.0.1", "localhost", "::1")
THINK = re.compile(r"<think>.*?(</think>|\Z)", re.S)
# words that say nothing about what is asked; without vectors they would outweigh the ones that do
FILLER = set("""about and any are but can could did does for from had has have her his how its let may not our out please she should some than that the
their them then there these they this those was were what when where which who why will with would you your
aber alle als also auch auf aus bei bin bist bitte dann das dass dein deine dem den der des die dies diese doch dort durch ein eine einem einen einer
für gibt hab habe haben hat ich ihr ist kann kannst mal mein meine meinem meinen meiner mich mir mit nach nicht noch nun nur oder sein sich sie sind
und uns unter von vor war warum was weil welche welcher welches wenn wer werden wie wieder wir wird wurde zum zur über""".split())
ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, sqlite3.Error)


def enabled(local):
    """local: the request comes from a program on this PC (front.from_this_pc). Never while the server is open to the network"""
    return bool(local) and os.environ.get("Q4_HOST", "").strip() in LOOPBACK


# ---- what a chat said

def words_of(message):
    """the text a person or the model wrote: without material that was put in front, thinking, tool calls and pictures"""
    content = message.get("content")
    if isinstance(content, list):
        content = "\n".join(str(p.get("text") or "") for p in content
                            if isinstance(p, dict) and p.get("type") in ("text", "input_text", "output_text"))
    if not isinstance(content, str):
        return ""
    while content.startswith(diet_sources.HEAD):  # also the block of your sources, behind ours
        content = diet_sources.own_words(content)
    return THINK.sub("", content).strip()


def turns(messages):
    """[(stem, id, text)] of each question of a chat with its answer, as far as there is one. stem: the question after what was said before it"""
    out, asked, answers, before = [], None, [], ""

    def close():
        answer = "\n".join(answers)[:MOST_ONE]
        text = "Q: " + asked[:MOST_ONE] + ("\nA: " + answer if answer else "")
        stem = diet_sources.key_of(before + "\0" + asked[:MOST_ONE])
        out.append((stem, diet_sources.key_of(stem.hex() + text), text))
        return answer

    for m in messages:
        if not isinstance(m, dict):
            continue
        said = words_of(m)
        if m.get("role") == "user" and diet_sources.a_question(m) and said:
            before = close() if asked is not None else ""
            asked, answers = said, []
        elif m.get("role") == "assistant" and asked is not None and said:
            answers.append(said)
    if asked is not None:
        close()
    return out


# ---- what is kept

class Store:
    """one row for each question and its answer, in a database that only its owner reads"""

    def __init__(self, folder=None):
        self.folder = folder or FOLDER
        self.file, self.lock, self.db = self.folder + "/chats.sqlite", threading.RLock(), None

    def open(self):
        if self.db is None:
            diet_sources.private_folder(self.folder)
            os.close(os.open(self.file, os.O_WRONLY | os.O_CREAT, 0o600))
            os.chmod(self.file, 0o600)
            db = sqlite3.connect(self.file, timeout=30, check_same_thread=False)
            db.execute("PRAGMA secure_delete = ON")  # removed text does not stay in the file
            db.execute("CREATE TABLE IF NOT EXISTS turn (owner TEXT, id BLOB, stem BLOB, chat TEXT, at REAL, text TEXT, PRIMARY KEY (owner, id))")
            db.execute("CREATE INDEX IF NOT EXISTS turn_stem ON turn (owner, stem)")
            db.execute("CREATE TABLE IF NOT EXISTS gone (owner TEXT, stem BLOB, PRIMARY KEY (owner, stem))")
            db.execute("CREATE TABLE IF NOT EXISTS meta (name TEXT PRIMARY KEY, value INTEGER)")
            self.db = db
        return self.db

    def keep(self, owner, said, most_chars=MOST_CHARS, most_turns=MOST_TURNS):
        """said: turns() of one chat. A longer answer takes the place of the shorter one of the same question"""
        if not said:
            return
        chat = diet_sources.key_of(owner + "\0" + said[0][2].split("\nA: ")[0]).hex()[:12]
        with self.lock, self.open() as db:
            new = False
            for stem, id_, text in said:
                if db.execute("SELECT 1 FROM gone WHERE owner = ? AND stem = ?", (owner, stem)).fetchone():
                    continue
                if db.execute("SELECT 1 FROM turn WHERE owner = ? AND stem = ? AND substr(text, 1, ?) = ?", (owner, stem, len(text), text)).fetchone():
                    continue  # there already, or with more of the answer
                db.execute("DELETE FROM turn WHERE owner = ? AND stem = ? AND substr(?, 1, length(text)) = text", (owner, stem, text))
                db.execute("INSERT OR IGNORE INTO turn VALUES (?, ?, ?, ?, ?, ?)", (owner, id_, stem, chat, time.time(), text))
                new = True
            if new:
                self.trim(db, owner, most_chars, most_turns)

    @staticmethod
    def trim(db, owner, most_chars, most_turns):
        size, old = 0, []
        for n, (id_, length) in enumerate(db.execute("SELECT id, length(text) FROM turn WHERE owner = ? ORDER BY at DESC, rowid DESC", (owner,))):
            size += length
            if n >= most_turns or size > most_chars:
                old.append((owner, id_))
        db.executemany("DELETE FROM turn WHERE owner = ? AND id = ?", old)

    def read(self, sql, values=()):
        if not os.path.isfile(self.file):
            return []
        with self.lock:
            return self.open().execute(sql, values).fetchall()

    def rows(self, owner, without=()):
        """the pieces that diet_sources.Sources.stored() searches, newest chats first"""
        out = []
        for id_, at, text in self.read("SELECT id, at, text FROM turn WHERE owner = ? ORDER BY at DESC, rowid DESC", (owner,)):
            if bytes(id_) not in without:
                day = time.strftime("%Y-%m-%d", time.localtime(at))
                out += [diet_sources.Row(NAME, day, diet_sources.key_of(part), part, None) for part in diet_sources.split(text)]
        return out

    def chats(self, owner=None):
        """[{id, owner, first, last, turns, characters, title}], the newest first. owner None: everybody's (for the owner of the PC)"""
        where, values = ("", ()) if owner is None else (" WHERE owner = ?", (owner,))
        got = {}
        for who, chat, at, text in self.read("SELECT owner, chat, at, text FROM turn%s ORDER BY at, rowid" % where, values):
            c = got.setdefault((who, chat), {"id": chat, "owner": who, "first": int(at), "last": 0, "turns": 0, "characters": 0,
                                             "title": " ".join(text[3:].split("\nA: ")[0].split())[:60]})
            c["owner"], _, c["agent"] = who.partition("/")  # "PERSON/AGENT": the memory of an agent of its own ("memory_own")
            c["last"], c["turns"], c["characters"] = int(at), c["turns"] + 1, c["characters"] + len(text)
        return sorted(got.values(), key=lambda c: -c["last"])

    def show(self, chat, owner=None):
        where, values = ("", (chat,)) if owner is None else (" AND owner = ?", (chat, owner))
        return [t for t, in self.read("SELECT text FROM turn WHERE chat = ?%s ORDER BY at, rowid" % where, values)]

    def delete(self, chat=None, owner=None):
        """removes a chat; chat None: all of them. -> how many questions"""
        if not os.path.isfile(self.file):
            return 0
        where, values = [], []
        for column, value in (("chat", chat), ("owner", owner)):
            if value is not None:
                where.append(column + " = ?")
                values.append(value)
        where = " WHERE " + " AND ".join(where) if where else ""
        with self.lock, self.open() as db:
            db.execute("INSERT OR IGNORE INTO gone SELECT owner, stem FROM turn" + where, values)
            count = db.execute("DELETE FROM turn" + where, values).rowcount
            db.execute("DELETE FROM gone WHERE rowid IN (SELECT rowid FROM gone ORDER BY rowid DESC LIMIT -1 OFFSET ?)", (MOST_GONE,))
            db.execute("INSERT INTO meta VALUES ('erased', 1) ON CONFLICT(name) DO UPDATE SET value = value + 1")
        return count

    def erased(self):
        """changes with every removal, also one by another program"""
        got = self.read("SELECT value FROM meta WHERE name = 'erased'")
        return got[0][0] if got else 0


# ---- the memory as a source

class Source(diet_sources.Sources):
    """the memory of one person, plugged in where diet_sources.Sources is: into(), add() and what earlier questions got are inherited"""

    def __init__(self, store, owner, tokens=TOKENS, window=14000, least=diet_sources.LEAST):
        super().__init__(None, tokens, least, chain=chain, window=window)
        self.store, self.owner = Rows(store, owner), owner

    def on(self):
        return {NAME}

    def found(self, messages, recent, said_before="", have=""):
        """what the newest question gets from other chats, or None"""
        said = [{"role": m.get("role"), "content": words_of(m)} for m in messages if m.get("role") in ("user", "assistant") and diet_sources.plain(m).strip()]
        said = [m for m in said if m["content"]]
        if not any(m["role"] == "user" for m in said):
            return None
        self.store.without = {id_ for _, id_, _ in turns(messages)}  # what is in the request already
        query = " ".join(w for w in diet_sources.WORD.findall(diet_sources.searched(said).lower()) if w not in FILLER)
        hits = self.stored([NAME], query, [], specs={})  # no settings of a source of yours that is named alike
        hits = diet_sources.fit(diet_sources.new_to([h for h in hits.get(NAME, []) if h.key not in recent], have), self.tokens)
        return diet_sources.Had(diet_sources.block(hits), {h.key for h in hits}, {NAME}) if hits else None


class Rows:
    """the store as stored() wants it: one person's rows"""

    def __init__(self, store, owner):
        self.all, self.owner, self.without, self.file = store, owner, set(), store.file

    def rows(self):
        return self.all.rows(self.owner, self.without)


def chain(messages):
    import diet  # late: diet.py may import this file
    return diet.chain(messages)


class Memory:
    def __init__(self, folder=None, tokens=TOKENS):
        self.store, self.tokens = Store(folder), tokens
        self.lock, self.people, self.erased = threading.RLock(), {}, None
        self.always = False  # diet: the best ones, without a threshold
        self.renew = False  # diet --vector-share: one window on the newest question, filled anew

    def source(self, owner, window, how=None):
        """how: {"tokens", "always", "renew"} of one request, in place of those of the memory"""
        erased = self.store.erased()
        if erased != self.erased:  # what was removed must not come back out of RAM
            self.people, self.erased = {}, erased
        if owner not in self.people:
            self.people[owner] = Source(self.store, owner, self.tokens, window)
        got = self.people[owner]
        how = how or {}
        got.tokens, got.renew = how.get("tokens", self.tokens), how.get("renew", self.renew)
        got.least = None if how.get("always", self.always) else diet_sources.LEAST
        return got

    def apply(self, path, body, owner, local, window=14000, whole=0, keep_only=False, how=None):
        """keeps what the request's chat says and returns the request with what fits from other chats; body itself if there is nothing, if this is
        not allowed (enabled) or if it fails: a chat goes on without. path: of any of the three APIs. owner: the person of the key, None without"""
        if not enabled(local) or path not in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
            return body
        try:
            given = body.get("input" if path == "/v1/responses" else "messages")
            messages = [{"role": "user", "content": given}] if isinstance(given, str) else given
            if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
                return body
            owner = owner or ""
            with self.lock:  # one at a time: "without" of the rows belongs to one request
                source = self.source(owner, window, how)
                self.store.keep(owner, turns(messages))
                source.whole = whole
                return body if keep_only else source.into(path, body)
        except ERRORS as e:  # the type only: a message may hold text of a chat
            print("chats   : not used this time (%s)" % type(e).__name__, flush=True)
            return body


    def window_into(self, messages, shown, owner, local, window=14000):
        """renew: SHOWN, the chat of MESSAGES as the model gets it, with the memory's window; SHOWN itself if not allowed or if it fails"""
        if not enabled(local):
            return shown
        try:
            with self.lock:
                return self.source(owner or "", window).window_into(messages, shown)
        except ERRORS as e:
            print("chats   : not used this time (%s)" % type(e).__name__, flush=True)
            return shown


MEMORY = Memory()


def main(argv):
    store = Store()
    if argv[:1] in ([], ["list"]):
        got = store.chats()
        if argv[1:] == ["--json"]:
            return print(json.dumps(got))
        for c in got:
            who = (c["owner"] or "-") + (" (agent %s)" % c["agent"] if c["agent"] else "")
            print("%s  %s  %-10s %3d questions  %s" % (c["id"], time.strftime("%Y-%m-%d %H:%M", time.localtime(c["last"])), who, c["turns"],
                                                      c["title"].encode("unicode_escape").decode() if not c["title"].isprintable() else c["title"]))
        return print("kept    : %d chats in %s, not encrypted" % (len(got), store.file))
    if len(argv) == 2 and argv[0] == "show":
        text = "\n\n".join(store.show(argv[1])) or "no chat " + argv[1]
        return print("".join(c if c.isprintable() or c in "\n\t" else "?" for c in text))  # a chat cannot steer the terminal
    if len(argv) == 2 and argv[0] == "delete":
        return print("removed : %d questions of chat %s" % (store.delete(argv[1]), argv[1]))
    if argv == ["forget"]:
        return print("removed : %d questions, all chats" % store.delete())
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
