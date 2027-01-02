"""bin/bun-engine: the agents of the pool (scripts/pool/pools_agents.py): names at its address that answer with settings of their own."""

import json
import re
import secrets
import shlex
from urllib.parse import urlsplit

import pools_judge
import ports
from cli_base import ROOT, die, pools_module, say
from cli_pool import apply, base_of, checked, config, mode_of, pool_info, url_of
from cli_table import arg, command, NO_WAIT, opt

CODE = {"system-place": "system_place", "thinking-budget": "thinking_budget", "max-tokens": "max_tokens", "top-p": "top_p", "top-k": "top_k", "min-p": "min_p", "repeat-penalty": "repeat_penalty",
        "presence-penalty": "presence_penalty", "frequency-penalty": "frequency_penalty", "no-tools": "no_tools", "allowed-tools": "allowed_tools", "penalty-last-n": "penalty_last_n", "passage-share": "passage_share", "passage-least": "passage_least", "source-tokens": "source_tokens", "source-least": "source_least",
        "only-near": "only_near", "source-share": "source_share", "source-hits": "source_hits", "source-rerank": "source_rerank", "memory-own": "memory_own", "judge-also": "judge_also", "judge-every": "judge_every", "vector-share": "vector_share", "context-window": "context_window", "no-embed": "no_embed", "logit-bias": "logit_bias", "parallel-tool-calls": "parallel_tool_calls", "max-seconds": "max_seconds", "day-tokens": "day_tokens", "source-window": "source_window", "diet-budget": "diet_budget", "trim-limit": "trim_limit", "tool-repair": "tool_repair", "chat-mode": "chat_mode",
        "think-temperature": "think_temperature", "answer-temperature": "answer_temperature", "count-multiplier": "count_multiplier", "dry-multiplier": "dry_multiplier", "dry-base": "dry_base", "dry-allowed-length": "dry_allowed_length"}  # option: setting, where they differ


def first_model(cfg):
    """the model an agent gets if none is named: the first one that writes text, loaded ones first"""
    pools = cfg["pools"]
    writes = [n for n in pools if pools[base_of(cfg, n)].get("engine") not in pools_module().SMALL and "external" not in pools[base_of(cfg, n)]]  # never the internet unasked
    return next((n for n in writes if not pools[n].get("off")), writes[0] if writes else None) or die("no model in the pool yet: bun-engine cluster add qwen")


def about_people(cfg, people):
    """what to say about the keys of the people whose agents these are"""
    known = set(pools_module().users.load_keys().values())
    missing = sorted(set(people) - known)
    if known and missing:
        say("note    : no key yet for %s, so nobody can use these agents: bun-engine users add %s" % (", ".join(missing), missing[0]))
    elif missing:
        say("note    : this pool asks for no key, so every program on this PC can use every agent. To tell people apart: bun-engine users add %s, and start the pool again" % missing[0])


def read_instructions(got):
    """--system-file as "system\""""
    if "system-file" in got:
        try:
            with open(got["system-file"], encoding="utf-8") as f:
                got["system"] = f.read().strip()
        except (OSError, UnicodeDecodeError) as e:
            die(str(e))


def changed(a, got):
    """the settings A with what the options say; "--without" takes a setting away (the default counts again), "--disable" switches it off"""
    agents_module = pools_module().pools_agents
    read_instructions(got)
    fields = {f["name"] for f in agents_module.FIELDS}
    try:
        for option, value in got.items():
            key = CODE.get(option, option)
            if key in fields:
                a[key] = value if value is True else agents_module.typed(key, value)
    except agents_module.Wrong as e:
        die(str(e))
    listed = lambda word: [k.strip().replace("-", "_") for k in got.get(word, "").split(",") if k.strip()]
    for key in listed("without"):
        if key not in fields:
            die("--without: no setting %s" % key)
        a.pop(key, None)
    said, off = {CODE.get(o, o) for o in got}, listed("disable")
    for key in off:
        if key not in agents_module.DISABLE:
            die("--disable is of %s" % ", ".join(agents_module.DISABLE))
        a[key] = False if key in agents_module.FLAGS else []
    return {k: v for k, v in a.items() if k in off or v is not False and v not in ("", {}, []) or k in agents_module.DISABLE and k not in said}  # 0 stays: a temperature of 0 is one


SETTINGS = [
    opt("system", "TEXT", "Instructions", long=True), opt("system-file", "FILE", "Instructions from a file", web=False), opt("system-place", "WHERE", "If the program sends its own", hint="before, instead or missing"),
    opt("thinking", "HOW", "Thinking", hint="off, on, low, medium, high or xhigh"), opt("thinking-budget", "TOKENS", "Thinking at most"), opt("preserve", "HOW", "Preserve thinking", hint="on or off"), opt("max-tokens", "TOKENS", "Answer at most"),
    opt("temperature", "X", "Temperature"), opt("top-p", "X", "Top P"), opt("top-k", "N", "Top K"), opt("min-p", "X", "Min P"), opt("repeat-penalty", "X", "Repeat penalty"),
    opt("presence-penalty", "X", "Presence penalty"), opt("frequency-penalty", "X", "Frequency penalty"), opt("seed", "N", "Seed"), opt("penalty-last-n", "N", "Window of the penalties"), opt("logit-bias", "JSON", "Token bias", long=True), opt("grammar", "GBNF", "Grammar of the reply", long=True), opt("parallel-tool-calls", "HOW", "Several tool calls at once", hint="on or off"), opt("more", "JSON", "Further request fields", long=True),
    opt("language", "NAME", "Answer in", hint="German"), opt("format", "HOW", "Form of the answer", hint="text or json"), opt("stop", "WORDS", "Stop words, one per line", long=True), opt("loop", "HOW", "When it goes in circles", hint="off, log, act, redraw, note or end"),
    opt("allowed-tools", "A,B", "Only these tools", long=True), opt("images", "HOW", "Pictures", hint="off"), opt("max-seconds", "N", "Time for one answer at most"), opt("day-tokens", "N", "Tokens a day at most"), opt("start", "JSON", "Settings of the page Settings, for this agent", long=True), opt("chat-mode", "MODE", "Chat mode", hint="normal, endless or daily"),
    opt("think-temperature", "X", "Temperature while thinking"), opt("answer-temperature", "X", "Temperature of the answer"), opt("count-multiplier", "X", "Against loops of short lines"),
    opt("dry-multiplier", "X", "Against repeated passages (DRY)"), opt("dry-base", "X", "DRY: how fast the penalty grows"), opt("dry-allowed-length", "N", "DRY: repeats that stay free"),
    opt("diet", label="shorten long chats"), opt("diet-budget", "TOKENS", "Budget of the diet"), opt("sources", "A,B", "Sources", long=True), opt("source-window", "PERCENT", "Part of the budget kept for the sources", hint="25"), opt("jepa", label="JEPA orders the sources"), opt("passage-share", "PERCENT", "Part of the budget for passages", hint="25"), opt("passage-least", "X", "Passage of the chat from score"), opt("source-tokens", "N", "Database text per question"), opt("source-least", "X", "Database text from score"), opt("source-share", "PERCENT", "Of the window, per database"), opt("source-hits", "N", "Hits per database"), opt("source-rerank", "HOW", "Rerank database hits", hint="on or off"), opt("memory-own", label="a memory of its own"),
    opt("judge-also", "A,B", "Claude checks also on", hint="length,tool,loop"), opt("judge-every", "N", "Claude checks every Nth answer"),
    opt("only-near", "HOW", "Only what is near enough", hint="on or off"), opt("vector-share", "PERCENT", "Vector area of the context window"), opt("context-window", "N", "Context window of the model"), opt("no-embed", label="find by words only"), opt("jlens", "LAYERS", "J-Space: layers that a J-Lens reads", hint="20,30 top 5"),
    opt("recall", label="the model can ask for left-out text"), opt("trim", label="shorten long tool results"), opt("trim-limit", "CHARS", "Tool results go whole up to"),
    opt("memory", label="memory across chats, kept unencrypted on this PC"), opt("rerank", label="rerank what was found"), opt("math", label="checked mathematics"), opt("tool-repair", label="check and mend tool calls"),
    opt("fixed", label="these settings win over the program's"), opt("no-tools", label="leave out the tools a program offers"), opt("priority", label="its requests go first"),
    opt("without", "A,B", "Settings to remove", hint="temperature,fixed"), opt("disable", "A,B", "Switch off though the defaults have it on", hint="diet,sources"), opt("anew", label="forget its earlier settings")]


def forget(name):
    """a removed agent is also taken off the list of those that Claude never looks at ("cluster judge skip"): a new one of the name starts like any other"""
    listed = pools_judge.config()["not_agents"].split(",")
    if name in listed:
        pools_judge.save_config(not_agents=",".join(n for n in listed if n != name))


def switched_on(route):
    """a route that names a provider of FreeLLM: only one that the user has switched on"""
    import freellm
    provider = route.partition("/")[0]
    if "/" in route and provider not in freellm.consented():
        die("--route: the provider %s is not switched on (bin/bun-engine freellm on %s)" % (provider, provider) if provider in freellm.PROVIDERS else
            "--route: no such provider; there are: %s" % ", ".join(freellm.PROVIDERS))


@command("pool agent", "an agent: a name at the pool's address that answers with settings of its own (instructions, thinking, sampling), also at an address of its own. Adds it or changes what is named",
         args=[arg("NAME", hint="anna-coder")],
         options=[opt("model", "NAME", "Model", hint="qwen"), opt("kind", "KIND", "Start from", hint="coder, chat or translator"), opt("user", "PERSON", "Belongs to", hint="everybody"), opt("about", "TEXT", "What it is for"), opt("route", "WORD", "FreeLLM route", hint="coding or PROVIDER/MODEL"),
                  *SETTINGS, opt("usual", label="for everything this person asks"), opt("off", label="keep it, but nobody can use it"), opt("remove", label="remove the agent"), NO_WAIT], own=True)
def pool_agent(names, got, extra):
    agents_module, cfg, name = pools_module().pools_agents, config(), names[0]
    agents, there = cfg.setdefault("agents", {}), name in cfg.get("agents", {})
    if "remove" in got:
        if not there:
            die("no agent \"%s\" (there: %s)" % (name, ", ".join(agents) or "none"))
        del agents[name]
        forget(name)
        say("removed : agent %s" % name)
        return apply(cfg, waits=False)
    a = {} if "anew" in got else dict(agents.get(name, {}))
    if "kind" in got:
        a.update(agents_module.KINDS.get(got["kind"]) or die("--kind is one of %s" % ", ".join(agents_module.KINDS)))
    a = changed(a, got)
    if "route" in got:
        switched_on(got["route"])
    a.setdefault("model", first_model(cfg))
    agents[name] = a
    checked(cfg)
    if "jlens" in agents_module.merged(cfg, a) and {"jlens", "model"} & set(got) and (why := pools_module().no_jlens(cfg, a["model"])):
        die("J-Space: %s. Nothing was changed; without it: --disable jlens or --without jlens" % why)
    say("%s: agent %s, answered by %s%s" % ("changed " if there else "added   ", name, a["model"], ", for " + a["user"] if a.get("user") else ""))
    apply(cfg, waits=False)
    say("use     : \"model\": \"%s\" at %s/v1, or the address %s/agents/%s/v1" % (name, url_of(cfg), url_of(cfg), name))
    about_people(cfg, [a["user"]] if a.get("user") else [])


@command("pool defaults", "what every agent of the pool gets unless it says otherwise (\"agent_defaults\" of the pool file). Without options: shows them",
         options=[*SETTINGS, NO_WAIT], own=True)
def pool_defaults(names, got, extra):
    cfg = config()
    if not set(got) - {"no-wait"}:
        say(json.dumps(cfg.get("agent_defaults", {}), indent=2))
        return None
    defaults = changed({} if "anew" in got else dict(cfg.get("agent_defaults", {})), got)
    if defaults:
        cfg["agent_defaults"] = defaults
    else:
        cfg.pop("agent_defaults", None)
    checked(cfg)
    say("saved   : the defaults of the agents, %d settings" % len(defaults))
    apply(cfg, waits=False)


@command("pool agents", "the agents of the pool. --for anna,ben: adds profiles for these people, a \"chat\" and a \"coder\" for each",
         options=[opt("for", "PEOPLE", "For whom", hint="anna,ben"), opt("kinds", "KINDS", "Profiles for each", hint="chat,coder"), opt("model", "NAME", "Model", hint="qwen"), NO_WAIT], own=True)
def pool_agents(names, got, extra):
    agents_module, cfg = pools_module().pools_agents, config()
    if "for" not in got:
        found = pool_info()["agents"]
        for a in found:
            say("%-18s %-10s %-12s %-22s %s" % (a["name"], a["set"]["model"], a["set"].get("user") or "everybody", a["state"], a["url"]))
        return found or say("no agents yet: bun-engine cluster agents --for anna,ben   or: bun-engine cluster agent NAME --kind coder")
    people = list(dict.fromkeys(p.strip() for p in got["for"].split(",") if p.strip())) or die("--for wants names: --for anna,ben")
    kinds = [k.strip() for k in got.get("kinds", "chat,coder").split(",") if k.strip()]
    for k in kinds:
        if k not in agents_module.KINDS:
            die("--kinds are of %s" % ", ".join(agents_module.KINDS))
    model, agents = got.get("model") or first_model(cfg), cfg.setdefault("agents", {})
    new = {n: a for n, a in agents_module.profiles(people, model, kinds).items() if n not in agents}  # what somebody changed stays
    agents.update(new)
    checked(cfg)
    say("added   : %s" % (", ".join(new) or "nothing, they are all there"))
    apply(cfg, waits=False)
    for n in new:
        say("          %s/agents/%s/v1" % (url_of(cfg), n))
    if len(people) > 1 and 1 in (cfg.get("chats"), cfg["pools"].get(base_of(cfg, model), {}).get("chats")):
        say("note    : %s answers one chat at a time now; for two people at once: bun-engine cluster chats auto" % model)
    about_people(cfg, people)


MODES = {"normal": [], "endless": ["--endless"], "daily": ["--smooth"]}  # the chat modes of a Qwen4 on RustingStrata: what "rusting run" gets for each


@command("pool chatmode", "the chat mode of a Qwen4 of the pool: normal; endless = chats may grow longer than the window; daily = \"All-day mode\", endless and chats are kept on the SSD. "
         "Holds for the model and every agent of it; the model starts anew",
         args=[arg("MODE", hint="normal, endless or daily"), arg("NAME", "models")],
         options=[opt("trim-loops", "HOW", "Thinking that looped: on = hide it (the usual), off = show it", hint="on or off"), NO_WAIT], own=True, label="Set chat mode")
def pool_chatmode(names, got, extra):
    mode, cfg = names[0], config()
    name = base_of(cfg, names[1])
    m = cfg["pools"].get(name) or die("no model \"%s\" (there: %s)" % (names[1], ", ".join(cfg["pools"]) or "none"))
    if mode not in MODES:
        die("the chat mode is one of %s" % ", ".join(MODES))
    if mode_of(m) is None:
        die("chat modes are for Qwen4 on RustingStrata")
    if mode == "daily" and (pools_module().split(cfg, m) or "--dflash" in m.get("args", [])):
        die("\"daily\" is for a model on one PC without --dflash; over several PCs there is \"endless\"")
    trim = got.get("trim-loops")
    if trim not in (None, "on", "off"):
        die("--trim-loops is on or off")
    args = m.get("args", [])
    cut = args.index("--") if "--" in args else len(args)
    head = [x for x in args[:cut] if x not in ("--endless", "--smooth")]
    if trim:
        head = [x for i, x in enumerate(head) if x != "--trim-loops" and not x.startswith("--trim-loops=") and not (i and head[i - 1] == "--trim-loops")]
        head += ["--trim-loops", "off"] if trim == "off" else []
    m["args"] = head + MODES[mode] + args[cut:]
    if not m["args"]:
        del m["args"]
    say("chat    : %s is in the mode %s now%s" % (name, mode, ", thinking that looped is %s" % ("shown again" if trim == "off" else "hidden") if trim else ""))
    apply(cfg, waits="no-wait" not in got)


@command("pool key", "the API key of a person for the pool: without KEY one is made, else KEY is saved. It replaces the person's earlier keys. --remove: no key any more",
         args=[arg("PERSON", hint="anna"), arg("KEY", hint="made for you", required=False)], options=[opt("remove", label="remove this person's key")], own=True, label="Save key")
def pool_key(names, got, extra):
    users, person = pools_module().users, names[0]
    if not re.fullmatch(r"[\w.-]{1,40}", person):
        die("a person's name has 1 to 40 letters, digits, . _ or -")
    keys = users.load_keys()
    kept = {k: n for k, n in keys.items() if n != person}
    if "remove" not in got:
        key = names[1] if len(names) > 1 else "tf-" + secrets.token_urlsafe(24)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._~+=-]{11,199}", key):
            die("a key has 12 to 200 letters, digits or . _ ~ + = -")
        if key in kept:
            die("that key belongs to somebody else")
        kept[key] = person
    users.save_keys(kept)
    say("%s: the key of %s" % ("removed " if "remove" in got else "saved   ", person))
    if bool(keys) != bool(kept):
        say("note    : the pool %s from its next start on: bun-engine stop pool, then bun-engine start pool" % ("asks for a key" if kept else "asks for no key"))


@command("pool connect", "what a program needs to use an agent or a model: addresses, name, API key, and lines to copy for Claude Code, opencode and others",
         args=[arg("NAME", hint="anna-coder")], options=[opt("key", "KEY", "Write this API key into the lines", hint="the saved one")], reads=True, own=True, label="Connect")
def pool_connect(names, got, extra):
    cfg, name = config(), names[0]
    agent = cfg.get("agents", {}).get(name)
    if not agent and name not in cfg["pools"]:
        die("no agent or model \"%s\"" % name)
    person, keys = (agent or {}).get("user", ""), pools_module().users.load_keys()
    of = next((k for k, n in keys.items() if n == person or not person), None)
    key = got.get("key") or of or ("<your key>" if keys else "local")
    note = "" if got.get("key") else "  (%s's)" % keys[of] if of else "  (none saved for %s: bun-engine cluster key %s)" % (person, person) if keys else "  (this cluster asks for none; any text will do)"
    say(connect_text(url_of(cfg) + ("/agents/%s" % name if agent else ""), name, key, note, bool(pools_module().pools_agents.merged(cfg, agent).get("sources")) if agent else False))


def from_home(root, sources):
    """the lines for a PC in another network, for a cluster that listens on this PC only"""
    at = urlsplit(root)
    if at.hostname not in ("127.0.0.1", "localhost"):
        return []
    carried = [at.port or ports.POOL] + ([ports.DIET, ports.EMBED] if sources else [])
    return ["", "# From another network (SSH): run this on your PC at home, then the addresses above work there, too" + (" (%d and %d: to fill its sources)" % (ports.DIET, ports.EMBED) if sources else ""),
            "ssh -N %s USER@SERVER" % " ".join("-L %d:127.0.0.1:%d" % (p, p) for p in carried)]


def connect_text(root, name, key, note, sources=False):
    """root: the address without /v1"""
    provider = {"name": "bun-engine", "package": "@opencode/ai/providers/openai-compatible", "settings": {"baseURL": root + "/v1", "apiKey": key}, "models": {name: {"name": name}}}
    ask = json.dumps({"model": name, "messages": [{"role": "user", "content": "Hi"}]})
    return "\n".join([
        "Model           : " + name,
        "API key         : " + key + note,
        "OpenAI address  : " + root + "/v1",
        "Anthropic address: " + root,
        "", "# Claude Code (in the terminal that starts it)",
        "export ANTHROPIC_BASE_URL=" + root,
        "export ANTHROPIC_AUTH_TOKEN=" + shlex.quote(key),
        "export ANTHROPIC_MODEL=" + name,
        "export ANTHROPIC_DEFAULT_HAIKU_MODEL=" + name,
        "", "# Programs for the OpenAI API (Aider, Continue, Open WebUI, ...)",
        "export OPENAI_BASE_URL=%s/v1" % root,
        "export OPENAI_API_KEY=" + shlex.quote(key),
        "", "# opencode (version 2): ~/.config/opencode/opencode.jsonc",
        json.dumps({"$schema": "https://opencode.ai/config.json", "providers": {"bun-engine": provider}}, indent=2),
        "", "# Try it",
        "curl %s/v1/chat/completions -H %s -H 'Content-Type: application/json' -d %s" % (root, shlex.quote("Authorization: Bearer " + key), shlex.quote(ask)),
    ] + ["", "# Sub-agents as MCP tools, in the style of Claude's (on this PC; from elsewhere: ssh USER@SERVER before the path)",
         "claude mcp add subagents -- %s/bin/bun-engine subagents mcp" % shlex.quote(ROOT)] + from_home(root, sources))
