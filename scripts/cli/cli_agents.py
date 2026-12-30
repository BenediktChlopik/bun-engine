"""bin/bun-engine: the agents of the pool (scripts/pool/pools_agents.py): names at its address that answer with settings of their own."""

from cli_base import die, pools_module, say
from cli_pool import apply, base_of, checked, config, pool_info, url_of
from cli_table import arg, command, NO_WAIT, opt

CODE = {"system-place": "system_place", "thinking-budget": "thinking_budget", "max-tokens": "max_tokens", "top-p": "top_p", "top-k": "top_k", "min-p": "min_p", "repeat-penalty": "repeat_penalty",
        "presence-penalty": "presence_penalty", "frequency-penalty": "frequency_penalty", "no-tools": "no_tools"}  # option: setting, where they differ


def first_model(cfg):
    """the model an agent gets if none is named: the first one that writes text, loaded ones first"""
    pools = cfg["pools"]
    writes = [n for n in pools if pools[base_of(cfg, n)].get("engine") not in pools_module().SMALL]
    return next((n for n in writes if not pools[n].get("off")), writes[0] if writes else None) or die("no model in the pool yet: bun-engine cluster add qwen")


def about_people(cfg, people):
    """what to say about the keys of the people whose agents these are"""
    known = set(pools_module().users.load_keys().values())
    missing = sorted(set(people) - known)
    if known and missing:
        say("note    : no key yet for %s, so nobody can use these agents: bun-engine users add %s" % (", ".join(missing), missing[0]))
    elif missing:
        say("note    : this pool asks for no key, so every program on this PC can use every agent. To tell people apart: bun-engine users add %s, and start the pool again" % missing[0])


@command("pool agent", "an agent: a name at the pool's address that answers with settings of its own (instructions, thinking, sampling), also at an address of its own. Adds it or changes what is named",
         args=[arg("NAME", hint="anna-coder")],
         options=[opt("model", "NAME", "Model", hint="qwen"), opt("kind", "KIND", "Start from", hint="coder, chat or translator"), opt("user", "PERSON", "Belongs to", hint="everybody"), opt("about", "TEXT", "What it is for"),
                  opt("system", "TEXT", "Instructions", long=True), opt("system-file", "FILE", "Instructions from a file", web=False), opt("system-place", "WHERE", "If the program sends its own", hint="before, instead or missing"),
                  opt("thinking", "HOW", "Thinking", hint="off, on, low, high or xhigh"), opt("thinking-budget", "TOKENS", "Thinking at most"), opt("max-tokens", "TOKENS", "Answer at most"),
                  opt("temperature", "X", "Temperature"), opt("top-p", "X", "Top P"), opt("top-k", "N", "Top K"), opt("min-p", "X", "Min P"), opt("repeat-penalty", "X", "Repeat penalty"),
                  opt("presence-penalty", "X", "Presence penalty"), opt("frequency-penalty", "X", "Frequency penalty"), opt("seed", "N", "Seed"), opt("more", "JSON", "Further request fields", long=True), opt("start", "JSON", "Settings of the page Settings, for this agent", long=True),
                  opt("fixed", label="these settings win over the program's"), opt("no-tools", label="leave out the tools a program offers"), opt("usual", label="for everything this person asks"), opt("off", label="keep it, but nobody can use it"),
                  opt("without", "A,B", "Settings to remove", hint="temperature,fixed"), opt("anew", label="forget its earlier settings"), opt("remove", label="remove the agent"), NO_WAIT], own=True)
def pool_agent(names, got, extra):
    agents_module, cfg, name = pools_module().pools_agents, config(), names[0]
    agents, there = cfg.setdefault("agents", {}), name in cfg.get("agents", {})
    if "remove" in got:
        if not there:
            die("no agent \"%s\" (there: %s)" % (name, ", ".join(agents) or "none"))
        del agents[name]
        say("removed : agent %s" % name)
        return apply(cfg, waits=False)
    a = {} if "anew" in got else dict(agents.get(name, {}))
    if "kind" in got:
        a.update(agents_module.KINDS.get(got["kind"]) or die("--kind is one of %s" % ", ".join(agents_module.KINDS)))
    if "system-file" in got:
        try:
            with open(got["system-file"], encoding="utf-8") as f:
                got["system"] = f.read().strip()
        except (OSError, UnicodeDecodeError) as e:
            die(str(e))
    fields = {f["name"] for f in agents_module.FIELDS}
    try:
        for option, value in got.items():
            key = CODE.get(option, option)
            if key in fields:
                a[key] = value if value is True else agents_module.typed(key, value)
    except agents_module.Wrong as e:
        die(str(e))
    for key in [k.strip().replace("-", "_") for k in got.get("without", "").split(",") if k.strip()]:
        if key not in fields:
            die("--without: no setting %s" % key)
        a.pop(key, None)
    a = {k: v for k, v in a.items() if v not in ("", False, {})}
    a.setdefault("model", first_model(cfg))
    agents[name] = a
    checked(cfg)
    say("%s: agent %s, answered by %s%s" % ("changed " if there else "added   ", name, a["model"], ", for " + a["user"] if a.get("user") else ""))
    apply(cfg, waits=False)
    say("use     : \"model\": \"%s\" at %s/v1, or the address %s/agents/%s/v1" % (name, url_of(cfg), url_of(cfg), name))
    about_people(cfg, [a["user"]] if a.get("user") else [])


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
