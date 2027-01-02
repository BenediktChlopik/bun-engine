"""bin/bun-engine: the table of commands, and what reads it: the parser, the usage line, "help --json" for the web page."""

import glob
import hashlib

import cli_voice
from cli_base import die, FRONT, pools_module, ROOT, SERVERS, TOOL
from cli_qwen4 import qwen4_table
from cli_cluster_start import cluster_start_table

COMMANDS = []


def arg(name, source=None, required=True, many=False, hint="", web=True):
    """a word of a command; source: the web page offers the "servers", "models" or "gpu_pools" there are; hint: example in its field;
    web: False = the web page must not pass it (a file of this PC)"""
    return {"name": name, "from": source, "required": required, "many": many, "hint": hint, "web": web}


def opt(name, value=None, label="", short=None, choices=None, required=False, web=True, button=None, needs=None, hint="", long=False):
    """--name. value: what it takes (None: a flag); choices: a list, "engines" or "gpu_pools"; web: False = not on the web page;
    button: the web page shows it as a button of its own; needs: only for servers that have this entry in SERVERS; hint: example;
    long: a text of many lines"""
    return {"name": name, "value": value, "label": label, "short": short, "choices": choices, "required": required, "web": web,
            "button": button, "needs": needs, "hint": hint, "long": long}


def command(words, help, args=(), options=(), extra=None, label=None, confirm=None, danger=False, when=None, reads=False, web=True,
            pick=False, own=False):
    """puts the function below into the table. extra: "server" (unknown words go to the server), "engine" (words behind "--") or
    "all" (every word, unread).
    For the web page: label of the button, question before it runs ({0}: the name), danger: a red button, when the button works
    ("stopped", "started" for a server; "loaded", "unloaded" for a model), pick: a form with a list to choose several from, reads: it only shows something and its output goes to the
    Log section, web: False = not on the page at all, own: the page has a place of its own for it (Qwen4), no button or form made from this table"""
    def add(run):
        COMMANDS.append({"words": words.split(), "help": help, "args": list(args), "options": list(options), "extra": extra,
                         "label": label or words.split()[-1].capitalize(), "confirm": confirm, "danger": danger, "when": when,
                         "reads": reads, "web": web, "pick": pick, "own": own, "run": run})
        return run
    return add


NO_WAIT = opt("no-wait", label="return without waiting", web=False)
SHORTHANDS = {("pool", "list"): ["pool"], ("pool", "status"): ["pool"], ("pool", "start"): ["start", "pool"],
              ("pool", "stop"): ["stop", "pool"], ("pool", "logs"): ["logs", "pool"]}


def shown_words(words):
    """the words as help and hints show them: the commands of the pool are those of "cluster" ("pool" stays as another name)"""
    return ["cluster"] + words[1:] if words[:1] == ["pool"] else words


def cluster_alias(argv):
    """"cluster add" is "pool add", and "cluster" alone "pool". "cluster run" and "cluster --..." start one model over several cards or PCs, as before"""
    if argv[:1] != ["cluster"]:
        return argv
    under = {c["words"][1] for c in COMMANDS if c["words"][:1] == ["pool"] and len(c["words"]) > 1} | {s[1] for s in SHORTHANDS}
    if len(argv) == 1 or argv[1] in under:
        return ["pool"] + argv[1:]
    return ["cluster", "run"] + argv[1:] if argv[1].startswith("-") else argv


def usage(c):
    text = ["bun-engine"] + shown_words(c["words"])
    for a in c["args"]:
        shown = ("|".join(SERVERS) if a["from"] == "servers" else a["name"]) + ("..." if a["many"] else "")
        text.append(shown if a["required"] else "[%s]" % shown)
    for o in c["options"]:
        flag = ("-" + o["short"] if o["short"] else "--" + o["name"]) + (" " + o["value"] if o["value"] else "")
        text.append(flag if o["required"] else "[%s]" % flag)
    if c["extra"]:
        text.append({"server": "[options]", "engine": "[-- options of the engine]", "all": "[...]"}[c["extra"]])
    return " ".join(text)


def parse(c, args):
    """(names, {option: value}, further words), as the table says for the command"""
    if c["extra"] == "all":  # the words go to the script as they are, in their order
        return [], {}, list(args)
    known = {"--" + o["name"]: o for o in c["options"]}
    known.update({"-" + o["short"]: o for o in c["options"] if o["short"]})
    passes = c["extra"] == "server"
    names, got, extra, i = [], {}, [], 0
    while i < len(args):
        word = args[i]
        if word == "--" and c["extra"]:
            extra += args[i:] if passes else args[i + 1:]
            break
        key, eq, value = word.partition("=") if word.startswith("--") else (word, "", "")
        if key in known:
            if known[key]["value"] is None:
                if eq:
                    die("%s takes no value" % key)
                value = True
            elif not eq:
                i += 1
                if i >= len(args):
                    die("%s wants a value" % key)
                value = args[i]
            got[known[key]["name"]] = value
        elif passes and (names or word.startswith("-")):
            extra.append(word)
        elif word.startswith("-") and len(word) > 1:
            die("unknown option %s%s" % (word, " (options of the engine go behind \"--\")" if c["extra"] else ""))
        else:
            names.append(word)
        i += 1
    first = c["args"][0] if c["args"] else None
    if first and first["from"] == "servers":
        names = ["pool" if n == "pools" else n for n in names]
        if (first["required"] and not names) or len(names) > 1 or any(n not in SERVERS for n in names):
            die("%s what? %s%s" % (c["words"][0], ", ".join(SERVERS), "" if first["required"] else ", or nothing"))
    elif not first and names:
        more = [x["words"][1] for x in COMMANDS if x["words"][:1] == c["words"][:1] and len(x["words"]) == 2]
        die("%s what? %s" % (c["words"][0], ", ".join(more)) if more else "usage: " + usage(c))
    elif first and (len(names) < sum(a["required"] for a in c["args"]) or (len(names) > len(c["args"]) and not c["args"][-1]["many"])):  # only the last name may be several
        die("usage: " + usage(c))
    if any(o["required"] and o["name"] not in got for o in c["options"]):
        die("usage: " + usage(c))
    return names, got, extra


def version():
    """changes whenever the tool or its web page does; an open page then loads itself again"""
    digest = hashlib.sha1()
    for file in [TOOL] + sorted(glob.glob(ROOT + "/scripts/cli/*.py") + glob.glob(ROOT + "/scripts/pool/pools*.py") + glob.glob(ROOT + "/scripts/page/*")) + [ROOT + "/scripts/web.py", ROOT + "/scripts/web.html", ROOT + "/scripts/pool/remote.py", ROOT + "/scripts/servers/share.py", ROOT + "/scripts/servers/web_service.py", ROOT + "/scripts/servers/live.py"]:
        with open(file, "rb") as f:
            digest.update(f.read())
    return digest.hexdigest()[:12]


def table():
    """the servers and commands as the web page reads them: help --json"""
    engines = list(pools_module().ENGINES)
    commands = [dict({k: v for k, v in c.items() if k != "run"},
                     options=[dict(o, choices=engines) if o["choices"] == "engines" else o for o in c["options"]]) for c in COMMANDS]
    return {"version": version(), "servers": SERVERS, "commands": commands, "qwen4": qwen4_table(), "cluster_start": cluster_start_table(), "voice": cli_voice.table(),
            "agents": {"fields": pools_module().pools_agents.FIELDS, "kinds": pools_module().pools_agents.KINDS, "front": FRONT,
                       "own_only": pools_module().pools_agents.OWN_ONLY, "disable": pools_module().pools_agents.DISABLE}}


def terminal(words, help, work):
    """a command that hands all further words to work()"""
    def run(names, got, extra):
        work(extra)
    command(words, help, extra="all", web=False)(run)
