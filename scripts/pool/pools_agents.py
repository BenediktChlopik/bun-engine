"""The pool, its agents: names at the pool's address that answer with settings of their own. An agent is a model of the pool plus instructions, thinking,
sampling and limits, kept in the pool file and changed on the web page. No second model is loaded for it, and nothing restarts when it changes.

A program reaches an agent in two ways: by its name as the "model", or by an address of its own, http://127.0.0.1:8000/agents/NAME/v1, where whatever
model the program names is ignored. An agent can belong to a person (a name of "bun-engine users"): with keys only that person sees and uses it, and one of
them can hold for everything that person asks. A part of pools.py; it knows no server and imports none.

  "agents": {"anna-coder": {"model": "qwen", "user": "anna", "system": "You write code ...", "thinking": "high", "temperature": 0.6}}
  "agent_defaults": {"thinking": "low", "diet": true}   (every agent gets them; what it says itself wins, also false: "diet": false)"""
import json
import re

TEXT = ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses")  # an agent writes text
THINKING = ("off", "on", "low", "medium", "high", "xhigh")
PLACES = ("before", "instead", "missing")
PRESERVE = ("on", "off")
NUMBERS = {  # name: (least, most, whole numbers only)
    "temperature": (0, 2, False), "top_p": (0, 1, False), "top_k": (0, 1000, True), "min_p": (0, 1, False), "presence_penalty": (-2, 2, False), "frequency_penalty": (-2, 2, False),
    "repeat_penalty": (0.5, 2, False), "count_multiplier": (0, 5, False), "dry_multiplier": (0, 5, False), "dry_base": (1.01, 4, False), "dry_allowed_length": (1, 1000, True),
    "think_temperature": (0, 2, False), "answer_temperature": (0, 2, False), "max_tokens": (1, 262144, True), "thinking_budget": (0, 262144, True), "seed": (0, 2**31 - 1, True),
    "max_seconds": (1, 86400, True), "day_tokens": (1, 10**9, True), "diet_budget": (2048, 262144, True), "trim_limit": (1000, 1000000, True),
    "source_window": (5, 60, True), "penalty_last_n": (-1, 262144, True),
    "passage_share": (0, 75, True), "passage_least": (0, 2, False), "source_tokens": (200, 4096, True), "source_least": (0, 2, False), "vector_share": (1, 60, True),
    "context_window": (2048, 10**7, True), "source_share": (1, 100, True), "source_hits": (1, 50, True), "judge_every": (0, 100000, True)}
NOT_SAMPLING = ("max_tokens", "thinking_budget", "max_seconds", "day_tokens", "diet_budget", "trim_limit", "source_window", "passage_share", "passage_least", "source_tokens", "source_least",
                "vector_share", "context_window", "source_share", "source_hits", "judge_every")
SAMPLING = [n for n in NUMBERS if n not in NOT_SAMPLING]  # these go to the engine under their names
CHAT_MODES = ("normal", "endless", "daily")
RUSTING_ONLY = ("chat_mode", "think_temperature", "answer_temperature", "count_multiplier", "dry_multiplier", "dry_base", "dry_allowed_length")  # and "loop": "redraw"
CHOICES = {"chat_mode": CHAT_MODES, "parallel_tool_calls": ("on", "off"), "only_near": ("on", "off"), "source_rerank": ("on", "off"), "format": ("text", "json"), "loop": ("off", "log", "act", "redraw", "note", "end"), "images": ("off",)}
SIGNS = ("length", "tool", "loop")  # "judge_also": the signs of pools_judge.py
LENS = {"layers": 8, "top": 50}  # "jlens" of the API (docs/rustingstrata.md, rusting-jlens): at most so many layers, and tokens of each
LOOPS = {"off": False, "log": "log", "act": "act", "redraw": "redraw", "note": "act,note", "end": "act,note,end"}  # what the engine gets as "loop_guard"
NO_PICTURE = "[a picture was left out: this agent takes no pictures]"
FLAGS = ("no_tools", "fixed", "usual", "off", "priority", "diet", "jepa", "trim", "recall", "tool_repair", "memory", "rerank", "math", "no_embed", "memory_own")
LONGEST = 20000  # characters of the instructions, and of a grammar
OWN_ONLY = ("model", "user", "usual", "off", "about", "start", "route")  # never from "agent_defaults": each agent's own
DISABLE = FLAGS + ("stop", "allowed_tools", "sources", "judge_also")  # what an agent can switch off though "agent_defaults" has it: false, or an empty list
PRIVATE = ("sources", "memory")  # text of this PC: the defaults alone never send it to the internet (FreeLLM)
OWN = ("model", "messages", "input", "prompt", "system", "instructions", "stream", "tools")  # what "more" may not touch
TOOLS = ("tools", "tool_choice", "parallel_tool_calls", "functions", "function_call")

# what the web page and "pool agents --for" start from; every setting can be changed afterwards
KINDS = {
    "chat": {"about": "Answers questions, without thinking first", "thinking": "off", "temperature": 0.7, "top_p": 0.8, "top_k": 20,
             "system": "You are a helpful assistant. Answer in the language of the question, clearly and briefly. Say so when you are not sure."},
    "coder": {"about": "Writes and reviews code, thinks first", "thinking": "high", "temperature": 0.6, "top_p": 0.95, "top_k": 20,
              "system": "You are a careful software developer. Read what is there before you change it, keep changes small, and say what you did not test."},
    "translator": {"about": "Translates and changes nothing else", "thinking": "off", "temperature": 0.3, "no_tools": True,
                   "system": "Translate what the user sends: into English if it is in another language, else into German. Give the translation only."},
}
ENGINE_ONLY = "Qwen4 on RustingStrata only. Changes answers; not measured here. OpenAI chat requests: the engine does not take it over the Messages API (Claude Code)."
# the settings of an agent, in the order of the page: name, its sub-tab of Settings ("group"), label, how it is typed, what it does
FIELDS = [
    {"name": "about", "group": "behaviour", "label": "What it is for", "kind": "text", "help": "Only for you; the model does not see it."},
    {"name": "model", "group": "behaviour", "label": "Model", "kind": "model", "help": "Which model of the cluster answers."},
    {"name": "route", "group": "behaviour", "label": "FreeLLM route", "kind": "text", "help": "Only for an agent whose model is FreeLLM (the internet): the proxy's word, such as coding or PROVIDER/MODEL. Empty: as the program asks. Only providers that you switched on answer."},
    {"name": "user", "group": "behaviour", "label": "Belongs to", "kind": "user", "help": "Empty: everybody. With keys, only this person sees and uses it."},
    {"name": "judge_also", "group": "behaviour", "label": "Claude checks it also on", "kind": "names", "help": "length, tool, loop, by commas. Instead of \"Check also on\" of the page Claude. Only with automatic checks on (API)."},
    {"name": "judge_every", "group": "behaviour", "label": "Claude checks every Nth answer", "kind": "number", "unit": "", "help": "Instead of the number of the page Claude, counted for this agent alone. 0: none by number. Only with automatic checks on (API)."},
    {"name": "priority", "group": "limits", "label": "Priority connection", "kind": "flag", "help": "Its requests go first: when every place of the model is taken, the others wait and this one gets the next free place. A running answer is never cut off."},
    {"name": "system", "group": "behaviour", "label": "Instructions", "kind": "long", "help": "What the model is told before every chat (the system prompt)."},
    {"name": "system_place", "group": "behaviour", "label": "If the program sends its own", "kind": "choice", "choices": [["", "Both, these first"], ["instead", "Only these"], ["missing", "Only the program's"]], "help": ""},
    {"name": "thinking", "group": "behaviour", "label": "Thinking", "kind": "choice", "choices": [["", "As the program asks"], ["off", "Off"], ["on", "On"], ["low", "Low"], ["medium", "Medium"], ["high", "High"], ["xhigh", "Highest"]], "help": ""},
    {"name": "chat_mode", "group": "behaviour", "label": "Chat mode", "kind": "choice", "choices": [["", "As the model"], ["normal", "Normal"], ["endless", "Endless"], ["daily", "Daily (all day)"]],
     "help": "Qwen4 on RustingStrata. Normal: a chat ends when the window is full. Endless: the least used passages are dropped. Daily: endless, and the chat is also kept on the SSD, unencrypted (not over several PCs). The first mode, and the first \"daily\", start the model anew. Never run on a card."},
    {"name": "thinking_budget", "group": "behaviour", "label": "Thinking at most", "kind": "number", "unit": "tokens", "help": ""},
    {"name": "loop", "group": "behaviour", "label": "When it goes in circles", "kind": "choice", "choices": [["", "As Qwen4 was started"], ["off", "Do nothing"], ["log", "Only write it to the log"], ["act", "Stop the repeating"], ["redraw", "Start the thought again"], ["note", "Stop it and tell the model"],
     ["end", "Stop it, tell the model, then end the turn"]], "help": "For thinking and tool calls that repeat. Qwen4 on RustingStrata, OpenAI chat requests."},
    {"name": "preserve", "group": "behaviour", "label": "Preserve thinking", "kind": "choice", "choices": [["", "As the program asks"], ["on", "On: earlier thinking stays"], ["off", "Off: earlier thinking is dropped"]],
     "help": "Whether the model sees again what it thought before. Off saves window. On cannot bring back what a program does not send."},
    {"name": "language", "group": "behaviour", "label": "Answer in", "kind": "text", "help": "A language, such as German. It is added to the instructions. Empty: as the model likes."},
    {"name": "format", "group": "behaviour", "label": "Form of the answer", "kind": "choice", "choices": [["", "As the program asks"], ["text", "Text"], ["json", "JSON object"]], "help": "OpenAI chat requests. With JSON the model does not think first."},
    {"name": "stop", "group": "behaviour", "label": "Stop words", "kind": "lines", "help": "One per line, at most 16. The answer ends before one of them."},
    {"name": "max_tokens", "group": "limits", "label": "Answer at most", "kind": "number", "unit": "tokens", "help": ""},
    {"name": "max_seconds", "group": "limits", "label": "Time for one answer at most", "kind": "number", "unit": "seconds", "help": "Then the answer is cut off."},
    {"name": "day_tokens", "group": "limits", "label": "Tokens a day at most", "kind": "number", "unit": "tokens", "help": "Read and written, for each person, counted by the cluster. The answer that crosses it is finished."},
    {"name": "temperature", "group": "sampling", "label": "Temperature", "kind": "number", "unit": "0 to 2", "help": "Low: predictable. High: varied."},
    {"name": "top_p", "group": "sampling", "label": "Top P", "kind": "number", "unit": "0 to 1", "more": True, "help": ""},
    {"name": "top_k", "group": "sampling", "label": "Top K", "kind": "number", "unit": "tokens", "more": True, "help": ""},
    {"name": "min_p", "group": "sampling", "label": "Min P", "kind": "number", "unit": "0 to 1", "more": True, "help": ""},
    {"name": "repeat_penalty", "group": "sampling", "label": "Repeat penalty", "kind": "number", "unit": "0.5 to 2", "more": True, "help": ""},
    {"name": "presence_penalty", "group": "sampling", "label": "Presence penalty", "kind": "number", "unit": "-2 to 2", "more": True, "help": ""},
    {"name": "frequency_penalty", "group": "sampling", "label": "Frequency penalty", "kind": "number", "unit": "-2 to 2", "more": True, "help": ""},
    {"name": "think_temperature", "group": "sampling", "label": "Temperature while thinking", "kind": "number", "unit": "0 to 2", "more": True, "help": ENGINE_ONLY},
    {"name": "answer_temperature", "group": "sampling", "label": "Temperature of the answer", "kind": "number", "unit": "0 to 2", "more": True, "help": ENGINE_ONLY},
    {"name": "count_multiplier", "group": "sampling", "label": "Against loops of short lines", "kind": "number", "unit": "0 to 5", "more": True, "help": "A penalty; 1 is a guess. " + ENGINE_ONLY},
    {"name": "dry_multiplier", "group": "sampling", "label": "Against repeated passages (DRY)", "kind": "number", "unit": "0 to 5", "more": True, "help": "0: off. " + ENGINE_ONLY},
    {"name": "dry_base", "group": "sampling", "label": "DRY: how fast the penalty grows", "kind": "number", "unit": "above 1, to 4", "more": True, "help": ""},
    {"name": "dry_allowed_length", "group": "sampling", "label": "DRY: repeats that stay free", "kind": "number", "unit": "tokens", "more": True, "help": ""},
    {"name": "penalty_last_n", "group": "sampling", "label": "Window of the penalties", "kind": "number", "unit": "tokens", "more": True, "help": "How far back the repeat, presence and frequency penalties look. 0: they are off. -1: as far as the engine can. Empty: the model's own."},
    {"name": "logit_bias", "group": "sampling", "label": "Token bias (logit_bias, JSON)", "kind": "json", "more": True, "help": "Such as {\"1234\": -100}, or [[\"text\", -5]] (llama.cpp's form). OpenAI chat and completion requests. The engine then writes without guessing ahead."},
    {"name": "grammar", "group": "sampling", "label": "Grammar (GBNF)", "kind": "long", "more": True, "help": "The reply has to follow it. OpenAI chat and completion requests. The engine then writes without guessing ahead. Never run through an agent with a real model."},
    {"name": "seed", "group": "sampling", "label": "Seed", "kind": "number", "unit": "", "more": True, "help": ""},
    {"name": "more", "group": "sampling", "label": "Further request fields (JSON)", "kind": "json", "more": True, "help": "Passed to the engine as they are, such as {\"dry_multiplier\": 0.5}."},
    {"name": "fixed", "group": "sampling", "label": "These settings win over the program's", "kind": "flag", "help": "Without it they count only where the program sets nothing. Many programs send a temperature of their own."},
    {"name": "no_tools", "group": "rights", "label": "No tools", "kind": "flag", "help": "The tools that the program offers are left out."},
    {"name": "allowed_tools", "group": "rights", "label": "Only these tools", "kind": "names", "help": "Names with commas. Other tools that the program offers are left out. Empty: all."},
    {"name": "math", "group": "rights", "label": "Checked mathematics", "kind": "flag", "help": "The model gets the tool math, and the cluster runs it on this PC (once: bun-engine math setup). OpenAI chat requests; not with a time limit. Only tried with stand-ins."},
    {"name": "tool_repair", "group": "rights", "label": "Check and mend tool calls", "kind": "flag", "help": "What can be mended without guessing is mended, else the model is asked once more. OpenAI chat requests; not with a time limit, and not for a request whose recall or math the cluster answers. Only tried with stand-ins."},
    {"name": "parallel_tool_calls", "group": "rights", "label": "Several tool calls at once", "kind": "choice", "choices": [["", "As the program asks"], ["on", "Allowed"], ["off", "One at a time"]], "help": "OpenAI requests with tools. An engine that does not know the field passes over it; RustingStrata is one."},
    {"name": "images", "group": "rights", "label": "Pictures", "kind": "choice", "choices": [["", "Allowed"], ["off", "Left out"]], "help": "Left out: the model gets a note in place of each picture."},
    {"name": "usual", "group": "rights", "label": "For everything this person asks", "kind": "flag", "help": "Needs a person with a key: every request with that key gets these settings, unless it names another agent."},
    {"name": "diet", "group": "context", "label": "Shorten long chats (diet)", "kind": "flag", "help": "Of a chat longer than the budget the model gets the latest messages and older passages that fit the question; the rest it does not see. OpenAI chat requests. Nothing is read ahead. Only tried with stand-ins."},
    {"name": "diet_budget", "group": "context", "label": "Budget of the diet", "kind": "number", "unit": "tokens", "help": "Empty: 16384."},
    {"name": "recall", "group": "context", "label": "The model can ask for left-out text (recall)", "kind": "flag", "help": "Needs the diet or shorter tool results. The cluster answers the calls itself. OpenAI chat requests; not with a time limit; no other PC takes over if the answer breaks off. Only tried with stand-ins."},
    {"name": "trim", "group": "context", "label": "Shorten long tool results", "kind": "flag", "help": "Repeats and the middle go, lines with errors stay. With recall the model can ask for the whole result. Only tried with stand-ins."},
    {"name": "trim_limit", "group": "context", "label": "Tool results go whole up to", "kind": "number", "unit": "characters", "help": "Empty: 8000."},
    {"name": "memory", "group": "context", "label": "Memory across chats", "kind": "flag", "help": "What fits a question from earlier chats goes in front of it. The text of questions and answers is kept on this PC, NOT ENCRYPTED (bun-engine sources chats). Only for programs on this PC; off while the cluster is open to the network. Only tried with stand-ins."},
    {"name": "memory_own", "group": "context", "label": "A memory of its own", "kind": "flag", "help": "Needs the memory. Its chats are kept and found apart from the person's other chats. Off: one memory for each person."},
    {"name": "rerank", "group": "context", "label": "Rerank what was found", "kind": "flag", "help": "A small model on the processor puts the best passages and source pieces first. Once: bun-engine download rerank. Needs the diet or sources. Only tried with stand-ins."},
    {"name": "passage_share", "group": "context", "label": "Part of the budget for passages of the older chat", "kind": "number", "unit": "per cent", "help": "0 to 75, needs the diet. Empty: 25."},
    {"name": "passage_least", "group": "context", "label": "Passage of the chat from score", "kind": "number", "unit": "0 to 2", "help": "For passages added to later questions of a shortened chat. Empty: 0.55 (by words only 0.2)."},
    {"name": "only_near", "group": "context", "label": "What goes along", "kind": "choice", "choices": [["", "Only what is near enough"], ["on", "Only what is near enough"], ["off", "The best hits, near or not"]], "help": "For passages, databases and memory. A database's own score always holds."},
    {"name": "vector_share", "group": "context", "label": "Vector area", "kind": "number", "unit": "per cent of the context window", "help": "1 to 60: databases, passages and memory share it 2:2:1; a part that you set above keeps its size. Databases and memory are then filled anew with every question. Empty: off."},
    {"name": "context_window", "group": "context", "label": "Context window of the model", "kind": "number", "unit": "tokens", "help": "Only for the vector area. The cluster does not ask the model: empty, the budget stands in."},
    {"name": "no_embed", "group": "context", "label": "Without the embedding model", "kind": "flag", "help": "Passages and database pieces are found by their words only."},
    {"name": "sources", "group": "context", "label": "Sources", "kind": "sources", "help": "Your tools' text (bun-engine sources): what fits a question goes in front of it. None ticked: none. Only for programs on this PC; off while the cluster is open to the network. Only tried with stand-ins."},
    {"name": "source_window", "group": "context", "label": "Part of the budget kept for the sources", "kind": "number", "unit": "per cent", "help": "5 to 60, needs sources ticked: one window of that size, filled anew with every question from what was asked and answered; old pieces drop out. Of \"Budget of the diet\". Empty: pieces add up in front of each question. Never run with a real model."},
    {"name": "source_tokens", "group": "context", "label": "Database text per question, at most", "kind": "number", "unit": "tokens", "help": "200 to 4096. Empty: 1000, or a quarter of the budget if that is less. Not with a part of the budget kept for the sources."},
    {"name": "source_least", "group": "context", "label": "Database text from score", "kind": "number", "unit": "0 to 2", "help": "Filled: no database gives a piece below it; a database's own higher score still holds. Empty: 0.55 where only what is near enough goes along, else none."},
    {"name": "source_share", "group": "context", "label": "Of the window, per database at most", "kind": "number", "unit": "per cent", "help": "1 to 100, of \"Context window of the model\", else of the budget."},
    {"name": "source_hits", "group": "context", "label": "Hits per database at most", "kind": "number", "unit": "", "help": "1 to 50. A database with fewer keeps its own number."},
    {"name": "source_rerank", "group": "context", "label": "Rerank the database hits", "kind": "choice", "choices": [["", "Where reranking is on"], ["on", "Where reranking is on"], ["off", "No"]], "help": "Off: their order stays as found, also with \"Rerank what was found\"."},
    {"name": "jepa", "group": "jepa", "label": "JEPA orders the sources", "kind": "flag", "help": "A small predictor guesses what your next question is about and moves the found pieces by it. A heuristic, not a trained JEPA; silent until it has learned from your chats; needs numpy. Only tried with stand-ins: better answers are not measured."},
    {"name": "jlens", "group": "jepa", "label": "J-Space: layers to read", "kind": "jlens", "help": "Such as 20,30 top 5. The log gets numbers on what a J-Lens read there. It only shows, and is slow. OpenAI chat requests. Never run with a real model or lens."},
    {"name": "start", "label": "Settings of the Settings page", "kind": "json", "hidden": True, "help": "Set on the page Settings: pick the agent as the profile."},
    {"name": "off", "label": "Switched off", "kind": "flag", "help": "It stays here, and nobody can use it."},
]


class Wrong(ValueError):
    """what is wrong with an agent, in words"""


def number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def lens_ok(v):
    """is this what "jlens" of a request may be?"""
    whole = lambda x, least, most: isinstance(x, int) and not isinstance(x, bool) and least <= x <= most
    return (isinstance(v, dict) and set(v) <= set(LENS) and isinstance(v.get("layers"), list) and 1 <= len(v["layers"]) <= LENS["layers"]
            and all(whole(x, 0, 2**32 - 1) for x in v["layers"]) and whole(v.get("top", 1), 1, LENS["top"]))


def merged(cfg, a):
    """an agent with what "agent_defaults" of the pool file gives every agent; what the agent says itself wins, also false and an empty list"""
    got = {**cfg.get("agent_defaults", {}), **a}
    if "external" not in cfg.get("pools", {}).get(a.get("model"), {}):
        return got
    got = without_private(got, set(got) - set(a))  # its answers come from the internet: only what the agent says itself goes there
    if "rerank" not in a and not (got.get("diet") or got.get("sources")):
        got.pop("rerank", None)
    return got


def without_private(a, keys):
    """A without those of KEYS that are text of this PC; "jepa" of KEYS goes with the sources it orders"""
    drop = set(keys) & set(PRIVATE)
    if "sources" in drop or not a.get("sources"):
        drop |= set(keys) & {"jepa"}
    return {k: v for k, v in a.items() if k not in drop}


def no_agent(name, text):
    raise Wrong("agent %s: %s" % (name, text))


def check_values(name, a):
    """Wrong if a setting of an agent, or of the defaults, has a value that cannot be used"""
    def no(text):
        no_agent(name, text)

    unknown = set(a) - {f["name"] for f in FIELDS}
    if unknown:
        no("unknown setting %s" % ", ".join(sorted(unknown)))
    for key in ("model", "user", "about", "system"):
        if not isinstance(a.get(key, ""), str) or len(a.get(key, "")) > (LONGEST if key == "system" else 200):
            no('"%s" is a text of at most %d characters' % (key, LONGEST if key == "system" else 200))
    if a.get("system_place", "before") not in PLACES or a.get("thinking", "on") not in THINKING:
        no('"system_place" is one of %s, "thinking" one of %s' % (", ".join(PLACES), ", ".join(THINKING)))
    if a.get("preserve", "on") not in PRESERVE:
        no('"preserve" is one of %s' % ", ".join(PRESERVE))
    for key, allowed in CHOICES.items():
        if key in a and a[key] not in allowed:
            no('"%s" is one of %s' % (key, ", ".join(allowed)))
    for key, many, long in (("stop", 16, 256), ("allowed_tools", 64, 200), ("sources", 100000, 40), ("judge_also", 3, 10)):
        v = a.get(key, [])
        if not isinstance(v, list) or len(v) > many or not all(isinstance(x, str) and x and len(x.encode()) <= long for x in v):
            no('"%s" is a list of at most %d texts of 1 to %d bytes' % (key, many, long))
    if set(a.get("judge_also", [])) - set(SIGNS):
        no('"judge_also" is of %s' % ", ".join(SIGNS))
    if not isinstance(a.get("route", ""), str) or a.get("route") and not re.fullmatch(r"[\w./:@-]{1,100}", a["route"]):
        no('"route" is a word of the FreeLLM proxy, such as coding or PROVIDER/MODEL')
    if not isinstance(a.get("language", ""), str) or len(a.get("language", "")) > 60 or "\n" in a.get("language", ""):
        no('"language" is the name of a language')
    for key, (least, most, whole) in NUMBERS.items():
        if key in a and (not number(a[key]) or not least <= a[key] <= most or whole and a[key] != int(a[key])):
            no('"%s" is a %snumber from %s to %s' % (key, "whole " if whole else "", least, most))
    for key in FLAGS:
        if not isinstance(a.get(key, False), bool):
            no('"%s" is true or false' % key)
    bias = a.get("logit_bias", {})
    if not isinstance(bias, (dict, list)) or len(json.dumps(bias)) > LONGEST or not (all(number(v) for v in bias.values()) if isinstance(bias, dict) else all(isinstance(x, list) and len(x) == 2 for x in bias)):
        no('"logit_bias" is {"token id": bias} or [[id or text, bias or false], ...]')
    if not isinstance(a.get("grammar", ""), str) or len(a.get("grammar", "")) > LONGEST:
        no('"grammar" is a text of at most %d characters' % LONGEST)
    if not isinstance(a.get("more", {}), dict) or set(a.get("more", {})) & set(OWN):
        no('"more" is an object of further request fields, without %s' % ", ".join(OWN))
    start = a.get("start", {})
    if not isinstance(start, dict) or set(start) - {"chosen", "model", "further"} or not isinstance(start.get("chosen", {}), dict) or len(json.dumps(start)) > 20000 \
            or not all(isinstance(v, (str, bool)) for v in start.get("chosen", {}).values()) or not all(isinstance(start.get(k, ""), str) for k in ("model", "further")):
        no('"start" holds the settings of the page Settings: {"chosen": {"effort": "low", ...}, "model": "", "further": ""}')
    if "jlens" in a and not lens_ok(a["jlens"]):
        no('"jlens" is {"layers": [1 to %d layer numbers], "top": 1 to %d}' % (LENS["layers"], LENS["top"]))


def check_one(name, a):
    """Wrong if the settings of an agent, with the defaults in them, cannot be used"""
    def no(text):
        no_agent(name, text)

    if not re.fullmatch(r"[^\s/:?#%,]{1,64}", str(name)) or name.startswith("-"):
        raise Wrong('"%s": the name of an agent has 1 to 64 characters, no space and none of / : ? # %% ,' % name)
    if not isinstance(a, dict):
        no("its settings are an object")
    check_values(name, a)
    if not a.get("model"):
        no('"model" says which model of the pool answers')
    if a.get("recall") and not (a.get("diet") or a.get("trim")):
        no('"recall" gets what was left out: it needs "diet" or "trim"')
    if a.get("rerank") and not (a.get("diet") or a.get("sources")):
        no('"rerank" orders what was found: it needs "diet" or "sources"')
    if "max_seconds" in a and (a.get("recall") or a.get("math") or a.get("tool_repair")):
        no('"recall", "math" and "tool_repair" are replies that the pool makes itself: they do not go with "max_seconds"')
    if "jlens" in a and (a.get("recall") or a.get("math") or a.get("tool_repair")):
        no('"recall", "math" and "tool_repair" are replies that the pool makes itself: they do not go with "jlens"')
    if a.get("jepa") and not a.get("sources"):
        no('"jepa" orders sources: it needs "sources"')
    if a.get("usual") and not a.get("user"):
        no('"usual" needs a "user": it counts for everything that person asks')


def check_defaults(cfg):
    """Wrong if "agent_defaults" of the pool file cannot be used; how they go together is checked for each agent"""
    defaults = cfg.get("agent_defaults", {})
    if not isinstance(defaults, dict):
        raise Wrong('"agent_defaults" is an object of settings that every agent gets: {"thinking": "low", ...}')
    own = set(defaults) & set(OWN_ONLY)
    if own:
        raise Wrong('"agent_defaults" cannot set %s: each agent has its own' % ", ".join(sorted(own)))
    check_values("defaults", defaults)


def check(cfg):
    """Wrong if the agents of a pool file cannot be used; else what to say about them"""
    agents, notes, usual = cfg.get("agents", {}), [], {}
    if not isinstance(agents, dict):
        raise Wrong('"agents" is an object: {"NAME": {"model": "qwen", ...}}')
    check_defaults(cfg)
    for name, own in agents.items():
        a = merged(cfg, own) if isinstance(own, dict) else own
        check_one(name, a)
        if name in cfg["pools"]:
            raise Wrong("%s is a model of the pool: an agent needs a name of its own" % name)
        if a.get("usual") and not a.get("off") and "external" in cfg["pools"].get(a["model"], {}):
            raise Wrong("%s: its model %s is on the internet, so it cannot be \"usual\": what is asked without naming it must stay here" % (name, a["model"]))
        if a.get("usual") and not a.get("off"):
            if a["user"] in usual:
                raise Wrong("%s and %s are both for everything that %s asks: only one can be" % (usual[a["user"]], name, a["user"]))
            usual[a["user"]] = name
        if a.get("route") and "external" not in cfg["pools"].get(a["model"], {"external": 1}):
            raise Wrong('%s: "route" is for an agent whose model is FreeLLM, and %s is none' % (name, a["model"]))
        note(cfg, name, a, notes)
    return notes


def note(cfg, name, a, notes):
    """what to say about an agent that can be used"""
    if a["model"] not in cfg["pools"]:
        notes.append("agent %s: its model %s is not in the pool" % (name, a["model"]))
        return
    if "chat_mode" in a and not takes_modes(cfg["pools"].get(cfg["pools"][a["model"]].get("like"), cfg["pools"][a["model"]])):
        notes.append("agent %s: chat modes are for Qwen4 on RustingStrata without --plain, --dflash, --stages or --hand-over; %s answers as it is" % (name, a["model"]))
    if on_another_engine(cfg, a["model"]) and set(rusting_only(a)) - {"chat_mode"}:
        notes.append("agent %s: %s is not on RustingStrata, so it does not get %s" % (name, a["model"], ", ".join(sorted(set(rusting_only(a)) - {"chat_mode"}))))


def takes_modes(p):
    """whether the server of this model of the pool file can give each request a chat mode of its own (patch 77). A copy with "url" or "among" has none"""
    flags = {x.split("=")[0] for x in p.get("args", [])}
    refused = {"--muse", "--deepseek", "--plain", "--dflash", "--stages", "--hand-over", "--hand-over-always", "--other"}
    return p.get("engine") == "rusting" and "url" not in p and "among" not in p and not flags & refused


def modes(cfg, name):
    """what the server of the model "name" has to be able to do for its agents: None if no agent names a chat mode, else (the model's own mode,
    whether one of them wants "daily")"""
    of_model = lambda n: cfg["pools"].get(n, {}).get("like", n)
    asked = {a["chat_mode"] for a in of(cfg).values() if "chat_mode" in a and of_model(a["model"]) == name}
    p = cfg["pools"].get(name, {})
    if not asked or not takes_modes(p):
        return None
    args = p.get("args", [])
    return "daily" if "--smooth" in args else "endless" if "--endless" in args else "normal", "daily" in asked


def on_another_engine(cfg, model):
    """does the pool file say that this model runs on another engine than RustingStrata? A server elsewhere ("url") and a group say nothing"""
    p = cfg.get("pools", {}).get(model, {})
    return cfg.get("pools", {}).get(p.get("like"), p).get("engine") not in (None, "rusting")


def rusting_only(a):
    """the settings of an agent that only RustingStrata gets"""
    return [k for k in a if k in RUSTING_ONLY or k == "loop" and a[k] == "redraw"]


def of(cfg):
    """{name: its settings, with the defaults in them} of the agents that can be used; without what their model's engine is not to get"""
    all_of = {n: merged(cfg, a) for n, a in cfg.get("agents", {}).items() if not a.get("off")}
    for n, a in all_of.items():  # for a "usual" agent whose person names FreeLLM (pools_server.with_agent)
        if given := (set(a) - set(cfg["agents"][n])) & {*PRIVATE, "jepa"}:
            a["from_defaults"] = sorted(given)
    return {n: {k: v for k, v in a.items() if not (on_another_engine(cfg, a.get("model")) and k in rusting_only(a))} for n, a in all_of.items()}


def may(a, person):
    """may this person use the agent? person: the name of the key; None: this pool asks for no key, so nobody can tell people apart"""
    return person is None or a.get("user", "") in ("", person)


def pick(agents, name, person, own=None):
    """(the agent that a request gets, its settings), or None. own: the agent whose address was asked. KeyError: there is none of that name for this person"""
    if own is not None:
        if own not in agents or not may(agents[own], person):
            raise KeyError(own)
        return own, agents[own]
    if name in agents and may(agents[name], person):
        return name, agents[name]
    return next(((n, a) for n, a in agents.items() if person is not None and a.get("usual") and a.get("user") == person), None)


# ---- the settings go into the request

def joined(first, then):
    """instructions of ours in front of those of the program: a text, or a list of parts"""
    if isinstance(then, list):
        return [{"type": "text", "text": first}] + then
    return first + "\n\n" + then if then else first


def with_system(a, path, body):
    """the instructions: in front of the program's, instead of them, or only where it sends none"""
    text, place = a.get("system"), a.get("system_place", "before")
    if not text or path == "/v1/completions":  # that one is plain text without roles
        return
    if path == "/v1/chat/completions":
        chat = list(body.get("messages") or [])
        n = 0
        while n < len(chat) and isinstance(chat[n], dict) and chat[n].get("role") in ("system", "developer"):
            n += 1
        if n and place == "missing":
            return
        if n and place == "before":  # Qwen4's template takes one system message, at the start
            body["messages"] = [dict(chat[0], content=joined(text, chat[0].get("content")))] + chat[1:]
        else:
            body["messages"] = [{"role": "system", "content": text}] + chat[n:]
        return
    key = "system" if path == "/v1/messages" else "instructions"
    if not body.get(key) or place == "instead":
        body[key] = text
    elif place == "before":
        body[key] = joined(text, body[key])


def asks_to_think(path, body):
    """does the program say itself whether and how much to think?"""
    if path == "/v1/chat/completions":
        inside = body.get("chat_template_kwargs")
        return any(k in body for k in ("reasoning_effort", "enable_thinking", "reasoning", "thinking")) or isinstance(inside, dict) and bool({"enable_thinking", "reasoning_effort"} & set(inside))
    return ("thinking" if path == "/v1/messages" else "reasoning") in body


def with_thinking(a, path, body):
    how, most, fixed = a.get("thinking"), a.get("thinking_budget"), a.get("fixed")
    if path == "/v1/completions" or (how is None and most is None):
        return
    theirs = asks_to_think(path, body)
    if how and (fixed or not theirs):
        if path == "/v1/chat/completions":
            for k in ("reasoning_effort", "enable_thinking", "reasoning", "thinking"):
                body.pop(k, None)
            inside = dict(body.get("chat_template_kwargs") or {}, enable_thinking=how != "off")
            inside.pop("reasoning_effort", None)
            body["chat_template_kwargs"] = inside
            if how not in ("on", "off"):
                body["reasoning_effort"] = how
        elif path == "/v1/messages":
            body["thinking"] = {"type": "disabled"} if how == "off" else {"type": "enabled"}
            if how not in ("on", "off"):
                body["reasoning_effort"] = how
        else:
            body["reasoning"] = {"effort": {"off": "none", "on": "high"}.get(how, how)}
    if most is None or how == "off":
        return
    if path == "/v1/messages":
        now = body.get("thinking")
        if isinstance(now, dict) and now.get("type") == "enabled" and (fixed or "budget_tokens" not in now):
            body["thinking"] = dict(now, budget_tokens=most)
    elif fixed or "thinking_budget" not in body:
        body["thinking_budget"] = most


def with_preserve(a, path, body):
    """the switch of Qwen4's template; the Messages API has none, there the pool server takes the thinking out itself"""
    if "preserve" not in a or path != "/v1/chat/completions":
        return
    inside = dict(body.get("chat_template_kwargs") or {})
    if a.get("fixed") or "preserve_thinking" not in inside:
        body["chat_template_kwargs"] = dict(inside, preserve_thinking=a["preserve"] == "on")


def with_language(a, path, body):
    """one more line of instructions, after the agent's and the program's"""
    if not a.get("language") or path == "/v1/completions":
        return
    line = "Answer in %s." % a["language"]
    add = lambda text: text + [{"type": "text", "text": line}] if isinstance(text, list) else text + "\n\n" + line if text else line
    if path != "/v1/chat/completions":
        key = "system" if path == "/v1/messages" else "instructions"
        body[key] = add(body.get(key))
        return
    chat = list(body.get("messages") or [])
    if chat and isinstance(chat[0], dict) and chat[0].get("role") in ("system", "developer"):
        body["messages"] = [dict(chat[0], content=add(chat[0].get("content")))] + chat[1:]
    else:
        body["messages"] = [{"role": "system", "content": line}] + chat


def with_answer(a, path, body):
    """stop words, the form of the answer and what the engine does when it goes in circles"""
    fixed, chat = a.get("fixed"), path == "/v1/chat/completions"
    wanted = {}
    if a.get("stop") and path != "/v1/responses":
        wanted["stop_sequences" if path == "/v1/messages" else "stop"] = list(a["stop"])
    if chat and a.get("format"):
        wanted["response_format"] = {"type": "json_object" if a["format"] == "json" else "text"}
    if chat and a.get("loop"):
        wanted["loop_guard"] = LOOPS[a["loop"]]
    for key, value in wanted.items():
        if fixed or body.get(key) is None:
            body[key] = value


def with_fields(a, path, body):
    """further fields of OpenAI's and llama.cpp's requests"""
    fixed, wanted = a.get("fixed"), {}
    if path in ("/v1/chat/completions", "/v1/completions"):
        wanted = {k: a[k] for k in ("logit_bias", "grammar") if a.get(k)}
    if "penalty_last_n" in a:  # llama-server calls it repeat_last_n; each engine passes over the other's name
        wanted["repeat_last_n"] = a["penalty_last_n"]
    if "parallel_tool_calls" in a and body.get("tools") and path in ("/v1/chat/completions", "/v1/responses"):
        wanted["parallel_tool_calls"] = a["parallel_tool_calls"] == "on"
    for key, value in wanted.items():
        if fixed or body.get(key) is None:
            body[key] = value


def tool_name(tool):
    """of a tool, or of a "tool_choice", in any of the three APIs; a built-in tool has only its type"""
    if not isinstance(tool, dict):
        return None
    inside = tool.get("function")
    return inside.get("name") if isinstance(inside, dict) else tool.get("name") or tool.get("type")


def only_tools(allowed, body):
    for key, choice in (("tools", "tool_choice"), ("functions", "function_call")):
        if not isinstance(body.get(key), list):
            continue
        body[key] = [t for t in body[key] if tool_name(t) in allowed]
        picked = body.get(choice)
        if isinstance(picked, dict) and (picked.get("name") or (picked.get("function") or {}).get("name")) not in (None, *allowed):
            body.pop(choice)
        if not body[key]:
            for k in (key, choice, "parallel_tool_calls"):
                body.pop(k, None)


def without_pictures(part):
    """a part of a message, or a list of them, with a note where a picture was"""
    if isinstance(part, list):
        return [without_pictures(p) for p in part]
    if not isinstance(part, dict):
        return part
    kind = part.get("type")
    if kind in ("image_url", "image", "input_image"):
        return {"type": "input_text" if kind == "input_image" else "text", "text": NO_PICTURE}
    return dict(part, **{k: without_pictures(part[k]) for k in ("content", "output") if isinstance(part.get(k), list)})


def settle(a, path, body, model):
    """the request as the model gets it: with the agent's settings, for the model behind it. The program's request stays as it is"""
    out, fixed = dict(body, model=model), a.get("fixed")
    if "chat_mode" in a:  # the engine reads it (patch 77); one without the patch, or without modes, does not look at it
        out["chat_mode"] = a["chat_mode"]
    if a.get("route") and model.split(":")[0] == a["model"]:  # only where the agent's own model, FreeLLM, answers: "freellm:ROUTE" (pools_server.for_server)
        out["model"] = "%s:%s" % (a["model"], a["route"])
    with_system(a, path, out)
    with_language(a, path, out)
    with_answer(a, path, out)
    with_fields(a, path, out)
    with_thinking(a, path, out)
    with_preserve(a, path, out)
    for key, value in [(k, a[k]) for k in SAMPLING if k in a] + list(a.get("more", {}).items()):
        if fixed or out.get(key) is None:
            out[key] = value
    if "max_tokens" in a:
        names = ("max_output_tokens",) if path == "/v1/responses" else ("max_tokens", "max_completion_tokens")
        if fixed or all(out.get(n) is None for n in names):
            for n in names:
                out.pop(n, None)
            out[names[0]] = a["max_tokens"]
    if "jlens" in a and path == "/v1/chat/completions" and (fixed or out.get("jlens") is None):  # the engine reads only there
        out["jlens"] = dict(a["jlens"])
    if a.get("no_tools"):
        for key in TOOLS:
            out.pop(key, None)
    elif a.get("allowed_tools"):
        only_tools(a["allowed_tools"], out)
    if a.get("images") == "off":
        for key in ("messages", "input"):
            if isinstance(out.get(key), list):
                out[key] = without_pictures(out[key])
    return out


# ---- what is typed: on the command line, and in the form of the web page

def typed(key, text):
    """the value of a setting from the text that was typed for it"""
    if key in NUMBERS:
        try:
            value = float(text)
        except ValueError:
            raise Wrong("%s: %s is no number" % (key, text))
        return int(value) if value == int(value) else value
    if key in ("stop", "allowed_tools", "sources", "judge_also"):  # a list: as JSON, else one per line (tools and sources: with commas, too)
        try:
            value = json.loads(text) if text.startswith("[") else None
        except ValueError:
            value = None
        parts = value if isinstance(value, list) else text.split("\n") if key == "stop" else text.replace("\n", ",").split(",")
        return [x for x in ((p.strip() if key != "stop" and isinstance(p, str) else p) for p in parts) if x != ""]
    if key == "jlens":  # "20,30", "20,30 top 5", or the API's field as JSON
        m = re.fullmatch(r"\s*(\d+(?:\s*,\s*\d+)*)(?:\s+top\s+(\d+))?\s*", text)
        if m:
            return dict({"layers": [int(x) for x in m[1].split(",")]}, **({"top": int(m[2])} if m[2] else {}))
        try:
            return json.loads(text)
        except ValueError:
            raise Wrong('jlens: layers as 20,30 or 20,30 top 5, not "%s"' % text)
    if key in ("more", "start", "logit_bias"):
        try:
            return json.loads(text)
        except ValueError as e:
            raise Wrong("%s is JSON, such as %s: %s" % (key, "{\"dry_multiplier\": 0.5}" if key == "more" else "{\"1234\": -100}" if key == "logit_bias" else "{\"chosen\": {\"effort\": \"low\"}}", e))
    return text


def profiles(people, model, kinds):
    """{name: settings}: one agent of each kind for each person"""
    return {"%s-%s" % (p, k): {"model": model, "user": p, **KINDS[k]} for p in people for k in kinds}
