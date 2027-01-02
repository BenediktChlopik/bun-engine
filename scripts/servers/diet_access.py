"""Connections: a program or tool with a key of its own and the databases that it may use, any number of both ("bin/bun-engine sources access-set",
the web page "Embeddings"). It sees the databases named for it and no other: a new database is added to none, a removed one is taken out of all.
The key works for HTTP (/v1/sources/NAME, for the databases of the connection) and for chats through the diet (Authorization: Bearer KEY or
x-api-key: only those databases go to the model). A request without such a key is as before. Kept in runs/diet/sources/access.json, for its owner only."""
import json
import os
import re
import secrets

import diet_sources
import front

PREFIX = "con-"  # a key that begins like this and matches no connection gets no database at all


def registry():
    try:
        with open(diet_sources.FOLDER + "/access.json") as f:
            return {n: c for n, c in json.load(f).items() if isinstance(c, dict) and c.get("key")}
    except (OSError, ValueError, AttributeError):
        return {}


def save(connections):
    diet_sources.private_folder(diet_sources.FOLDER)
    tmp = diet_sources.FOLDER + "/access.json.new"
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        json.dump(connections, f, indent=1)
    os.replace(tmp, diet_sources.FOLDER + "/access.json")


SETTINGS = {"tokens": (int, 100, 8000), "share": (int, 1, 60), "least": (float, -1.0, 2.0), "hits": (int, 1, diet_sources.HITS_MOST)}  # of a connection
RERANK = ("on", "off")


def change(connection, options):
    """the settings of a connection out of {name: value}; "default" takes one back"""
    for name, value in options.items():
        if value == "default":
            connection.pop(name, None)
            continue
        if name == "rerank":
            if value not in RERANK:
                diet_sources.die("--rerank is on or off")
        else:
            kind, low, high = SETTINGS[name]
            try:
                value = kind(value)
            except ValueError:
                value = None
            if value is None or not low <= value <= high:
                diet_sources.die("--%s is a number from %g to %g, or \"default\"" % (name, low, high))
        connection[name] = value


def may(headers, name):
    """does the request carry the key of a connection that has the database NAME?"""
    return any(name in c.get("sources", []) and front.key_name(headers, {c["key"]: n}) is not None for n, c in registry().items())


def connection_keys(headers):
    """{name of the header: key} of the headers that hold a connection's key, as front.given_key reads them. They are never for the model's server"""
    keys = {k: re.sub(r"^Bearer\s+", "", v, flags=re.I).strip() for k, v in headers.items() if k.lower() in ("authorization", "x-api-key")}
    return {k: v for k, v in keys.items() if v.startswith(PREFIX)}


def of_chat(headers):
    """(the databases this chat request is limited to, or None: not limited; the connection's settings)"""
    keys = connection_keys(headers)
    if not keys:
        return None, {}
    known = {c["key"]: c for c in registry().values()}
    found = [known[v] for v in keys.values() if v in known]
    return {s for c in found for s in c.get("sources", [])}, found[0] if found else {}


def forget(database):
    connections = registry()
    if any(database in c.get("sources", []) for c in connections.values()):
        for c in connections.values():
            c["sources"] = [s for s in c.get("sources", []) if s != database]
        save(connections)


def main(argv):
    """access [--json] | access-set NAME [--sources=A,B] [--tokens N] [--share PCT] [--least X] [--hits N] [--rerank on|off] | access-key NAME | access-renew NAME | access-remove NAME"""
    word, rest, connections = argv[0], argv[1:], registry()
    if word == "access":
        out = [dict({k: c.get(k) for k in (*SETTINGS, "rerank")}, name=n, sources=c.get("sources", [])) for n, c in sorted(connections.items())]  # never a key
        if rest == ["--json"]:
            return print(json.dumps(out))
        for c in out:
            print("%-20s %s" % (c["name"], ", ".join(c["sources"]) or "(no database)"))
        return None if out else print("no connection yet: bin/bun-engine sources access-set NAME --sources a,b")
    if not rest:
        diet_sources.die(main.__doc__)
    name, options = rest[0], {}
    for given in rest[1:]:
        option, eq, value = given.removeprefix("--").partition("=")
        if not given.startswith("--") or not eq or option not in (*SETTINGS, "sources", "rerank"):
            diet_sources.die(main.__doc__)
        options[option] = value
    if word == "access-set":
        if not re.fullmatch(r"[\w.-]{1,40}", name):
            diet_sources.die(name + " is not a plain name")
        new = name not in connections
        connection = connections.get(name) or {"key": PREFIX + secrets.token_urlsafe(24), "sources": []}
        given = options.pop("sources", None)
        wanted = connection["sources"] if given is None else [s for s in re.split(r"[,\s]+", given) if s]
        unknown = [s for s in wanted if s not in diet_sources.registry()]
        if unknown:
            diet_sources.die("no source " + ", ".join(unknown))
        change(connection, options)
        connection["sources"] = sorted(set(wanted))
        connections[name] = connection
        save(connections)
        return print("%s: %s%s" % (name, ", ".join(sorted(set(wanted))) or "no database", "\nkey     : bin/bun-engine sources access-key " + name if new else ""))
    if name not in connections:
        diet_sources.die("no connection " + name)
    if word == "access-remove":
        del connections[name]
        save(connections)
        return print(name + ": removed, its key no longer works")
    if word == "access-renew":
        connections[name]["key"] = PREFIX + secrets.token_urlsafe(24)
        save(connections)
    print("key     : " + connections[name]["key"])
