#!/usr/bin/env python3
"""bin/bun-engine swarm TASK               several small models of the pool instead of one: a router names the roles, their models answer, a judge makes one answer

Off until the pool file has a "swarm" part (docs/swarm.md); this command never writes that file. Nothing is split into parts: every worker gets the
whole task and nothing else, the judge gets the task and the answers. Task, answers and times are kept in runs/swarm/.
Whether this is better or faster than one large model is not measured.
"""
import argparse
import concurrent.futures
import json
import os
import re
import sys
import time

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import talk  # noqa: E402  post(): a request with the key of an address that has one

FOLDER = os.environ.get("SWARM_DIR") or ROOT + "/runs/swarm"
NAME = re.compile(r"[a-z0-9][a-z0-9_-]*$")
ROUTER = """You send a task to specialists. These are they:
%s
Answer with the names of those that are needed, as few as possible, separated by commas, and with nothing else.

The task:
%s"""
JUDGE = """Specialists have answered a task. Check their answers: they can be wrong, and they can contradict each other. Write one answer to the task,
in its language, for somebody who did not see theirs.

The task:
%s

%s"""


class SwarmError(RuntimeError):
    pass


def setup(cfg):
    """the "swarm" part of the pool file, checked -> {"roles": {name: {"model", "about", "system"}}, "router": model or None, "judge": model or None}"""
    part = cfg.get("swarm")
    if not isinstance(part, dict):
        raise SwarmError("the swarm is off: the pool file has no \"swarm\" part (docs/swarm.md shows one)")
    unknown = set(part) - {"router", "judge", "roles"}
    roles = part.get("roles")
    if unknown or not isinstance(roles, dict) or not roles:
        raise SwarmError("\"swarm\" takes \"roles\" (at least one), \"router\" and \"judge\"%s" % (", not " + ", ".join(sorted(unknown)) if unknown else ""))
    out = {}
    for name, role in roles.items():
        if not NAME.match(name):
            raise SwarmError("role \"%s\": small letters, digits, - and _ only" % name)
        if not isinstance(role, dict) or set(role) - {"model", "about", "system"} or not all(isinstance(v, str) for v in role.values()) or not role.get("model"):
            raise SwarmError("role \"%s\" takes \"model\" (needed), \"about\" and \"system\", each a text" % name)
        out[name] = {"model": role["model"], "about": role.get("about", name), "system": role.get("system", "")}
    models = cfg.get("pools", {})
    for model in [r["model"] for r in out.values()] + [part[k] for k in ("router", "judge") if k in part]:
        if not isinstance(model, str) or model not in models:
            raise SwarmError("\"swarm\" names the model \"%s\", which is not in the pool file" % (model,))
    return {"roles": out, "router": part.get("router"), "judge": part.get("judge")}


def ask(url, model, text, system="", tokens=None, plain=False):
    """one whole answer of a model of the pool. plain: no thinking and no chance, for the router"""
    body = {"model": model, "messages": ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]}
    if tokens:
        body["max_tokens"] = tokens
    if plain:
        body.update(temperature=0, reasoning_effort="none", chat_template_kwargs={"enable_thinking": False})
    try:
        with talk.post(url.rstrip("/") + "/chat/completions", body) as r:
            reply = json.load(r)["choices"][0]["message"]["content"] or ""
    except talk.TalkError as e:
        raise SwarmError(str(e))
    except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
        raise SwarmError("%s gave no answer that can be read (%s)" % (model, type(e).__name__))
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.S).strip()
    if not reply:
        raise SwarmError("%s gave an empty answer" % model)
    return reply


def route(url, swarm, task, asked=()):
    """the roles for a task: those asked for, else what the router names. A reply with anything but names of roles counts for nothing"""
    roles = swarm["roles"]
    if asked:
        wrong = [n for n in asked if n not in roles]
        if wrong:
            raise SwarmError("no role \"%s\" (there: %s)" % (", ".join(wrong), ", ".join(roles)))
        return list(dict.fromkeys(asked))
    if not swarm["router"]:
        raise SwarmError("\"swarm\" has no \"router\": say who with --role %s" % ",".join(roles))
    reply = ask(url, swarm["router"], ROUTER % ("\n".join("%s: %s" % (n, r["about"]) for n, r in roles.items()), task), tokens=50, plain=True)
    names = [w.strip(" .\"'`*") for w in re.split(r"[,\n]", reply.lower())]
    names = [w for w in names if w]
    if not names or any(w not in roles for w in names):
        raise SwarmError("the router \"%s\" named no role, it said: %s\nsay who with --role %s" % (swarm["router"], reply[:200], ",".join(roles)))
    return list(dict.fromkeys(names))


def work(url, swarm, task, names, tokens=None):
    """the workers, all at once (the pool makes them wait where it has to) -> [{"role", "model", "answer" or "error", "seconds"}]"""
    def one(name):
        role, start = swarm["roles"][name], time.time()
        row = {"role": name, "model": role["model"]}
        try:
            row["answer"] = ask(url, role["model"], task, role["system"], tokens)
        except SwarmError as e:
            row["error"] = str(e)
        return dict(row, seconds=round(time.time() - start, 2))

    with concurrent.futures.ThreadPoolExecutor(len(names)) as pool:
        return list(pool.map(one, names))


def run(url, swarm, task, asked=(), tokens=None, show=print):
    """-> what is kept of the run. SwarmError: no answer at all"""
    start = time.time()
    names = route(url, swarm, task, asked)
    show("roles   : %s%s" % (", ".join(names), "" if asked else " (the router \"%s\")" % swarm["router"]))
    got = {"task": task, "router": None if asked else swarm["router"], "judge": swarm["judge"], "workers": work(url, swarm, task, names, tokens)}
    for row in got["workers"]:
        show("%-8s: %s, %.0f s%s" % (row["role"], row["model"], row["seconds"], ", failed: " + row["error"] if "error" in row else ""))
    answered = [r for r in got["workers"] if "answer" in r]
    if not answered:
        raise SwarmError("no worker answered")
    if swarm["judge"]:
        try:
            got["answer"] = ask(url, swarm["judge"], JUDGE % (task, "\n\n".join("Answer of \"%s\":\n%s" % (r["role"], r["answer"]) for r in answered)), tokens=tokens)
        except SwarmError as e:
            got["error"] = str(e)
            show("judge   : failed: %s" % e)
    if "answer" in got:
        show("judge   : %s\n\n%s" % (swarm["judge"], got["answer"]))
    else:  # no judge, or it failed: what the workers said is not lost
        show("\n\n".join("--- %s\n%s" % (r["role"], r["answer"]) for r in answered))
    got["seconds"] = round(time.time() - start, 2)
    return got


def keep(got, folder=FOLDER):
    os.makedirs(folder, exist_ok=True)
    stem, n = os.path.join(folder, time.strftime("%Y%m%d-%H%M%S")), 1
    while True:
        file = stem + ("-%d" % n if n > 1 else "") + ".json"
        try:
            with open(file, "x") as f:
                json.dump(got, f, indent=2)
            return file
        except FileExistsError:
            n += 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True, help="the pool's address, with /v1")
    ap.add_argument("--pools", required=True, help="the pool file")
    ap.add_argument("--role", default="", help="these roles instead of asking the router: a,b")
    ap.add_argument("--tokens", type=int, help="max_tokens of every worker and of the judge")
    ap.add_argument("task")
    a = ap.parse_args(argv)
    try:
        with open(a.pools) as f:
            cfg = json.load(f)
        got = run(a.url, setup(cfg), a.task, [n for n in a.role.split(",") if n], a.tokens)
    except (SwarmError, OSError, ValueError) as e:
        raise SystemExit("swarm: %s" % e)
    except KeyboardInterrupt:
        raise SystemExit("swarm: stopped")
    file = keep(got)
    print("\nkept    : %s (%.0f s in all)" % (os.path.relpath(file, ROOT), got["seconds"]))
    if "error" in got:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
