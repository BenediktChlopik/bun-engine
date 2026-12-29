"""bin/bun-engine: everything about JEPA in this repository in one place ("jepa", and the web page's section of that name).

JEPA learns to predict vectors instead of words or pixels. PARTS are the things here that use it, each with what is there on this PC. The rest is read
from the documents (CHAPTERS), so numbers and reasons have one place: change them there, and the page follows."""

import glob
import importlib.util
import json
import os
import posixpath
import re

from cli_base import ROOT, RUSTING, say

SITE = "https://github.com/BenediktChlopik/bun-engine/blob/main/"
ARM = ROOT + "/runs/jepa_vla"
TALKS = os.environ.get("TALK_DIR") or ROOT + "/runs/talk"
STEPS = RUSTING + "/tune-jepa.json"
IN_SHORT = "JEPA learns to predict vectors instead of words or pixels. It is made for seeing. We found no way in which it makes Qwen4 faster, and nothing here was measured on our cards."
# "proof": how far a part has been tried. "actions": jobs (cli_jobs.py); ask: what their field is for, words: options for them
PARTS = [
    {"id": "talk", "label": "Two Qwen4 talk in vectors", "proof": "with stand-ins only, never with a real Qwen4",
     "help": "Two models of the pool discuss a subject and pass on vectors instead of text: half what was said, half what the model expected. Do not expect better answers from it.",
     "actions": [{"job": "talk", "label": "Let them talk", "ask": "Subject", "hint": "Tea or coffee for the office?"}, {"job": "talk", "label": "Give them a task", "ask": "Task", "hint": "Write a script that backs up my home folder", "words": ["--task"]},
                 {"job": "talkcheck", "label": "Check whether the vectors are understood"}]},
    {"id": "listener", "label": "The small JEPA that listens to them", "proof": "with stand-ins only",
     "help": "Guesses the next message as a vector and notices when a talk goes round in circles. It learns from your talks, on the processor, and stays silent until it beats simple guesses.",
     "actions": [{"job": "download", "name": "embed", "label": "Get its encoder (640 MB)", "until": "ear"}]},
    {"id": "formulas", "label": "Formulas: Func-JEPA", "proof": "the checking half for real, Func-JEPA itself never",
     "help": "Proposes a formula where the calculator (SymPy) gets no further. Every proposal is checked, so a wrong one is never shown as right. Qwen4 can call it as a tool.",
     "actions": [{"job": "math", "label": "Set it up (483 MB of weights, 1.5 GB of programs)", "until": "formulas"}, {"job": "formula", "label": "Integrate", "ask": "Formula", "hint": "x*cos(3x)", "after": "formulas"},
                 {"job": "mathbench", "label": "Does it help Qwen4?", "after": "formulas"}]},
    {"id": "steps", "label": "Thinking in vectors: StepJEPA", "proof": "measured on a tiny model, no advantage so far",
     "help": "Replaces written thinking with vectors. The comparison trains a tiny model of its own 12 times on the processor. It takes hours and changes nothing in Qwen4.",
     "actions": [{"job": "jepasteps", "label": "Run the comparison"}]},
    {"id": "arm", "label": "Seeing and moving: a simulated arm", "proof": "measured in a simulation, with a tiny JEPA of our own",
     "help": "A frozen JEPA looks at a camera picture, small adapters and a policy move the arm to the named block. Never tried: the real V-JEPA 2, a real robot, a graphics card.",
     "actions": [{"job": "arm", "label": "Run it (about 75 minutes on two cores)"}]},
]
PLAN, TALK, EXTRA, STEP, VLA = "docs/plan.md", "docs/pools.md", "docs/extras.md", "research_notes/stepjepa/README.md", "research_notes/jepa_vla/README.md"
# (label, [(file, title of a chapter)])
CHAPTERS = [
    ("What JEPA can bring here, and what not", [(PLAN, "What JEPA can bring here and what not (researched on 29 December 2026)")]),
    ("Still open: seeing and robots", [(PLAN, "0. Knowledge handoff: JEPA (embeddings & A2A) for robotics and VLA")]),
    ("Still open: thinking in vectors", [(PLAN, "8. StepJEPA")]),
    ("Numbers: thinking in vectors", [(STEP, "29 December: a fault found"), (STEP, "Three seeds"), (STEP, "What others report (read, not checked)")]),
    ("Numbers: the simulated arm", [(VLA, "First run"), (VLA, "Bringing the arm to a picture")]),
    ("How two Qwen4 talk in vectors", [(TALK, "Two Qwen4 talk with each other")]),
    ("How formulas are checked", [(EXTRA, "Mathematics that is checked")]),
    ("JEPA, embeddings and better answers", [(EXTRA, "Better work from the model: what embeddings bring, and what JEPA does not")]),
    ("Plan for a robot", [(PLAN, "The core: embeddings & A2A"), (PLAN, "Target architecture (hybrid VLA)"), (PLAN, "Critical checks and failure modes"), (PLAN, "Addition: a VLA architecture of our own on JEPA")]),
    ("What we took from jepa.cpp", [(VLA, "What we took from jepa.cpp"), (VLA, "What went wrong first, and why")]),
    ("Papers", [(PLAN, "Papers: shared representations (Platonic Representation Hypothesis)")]),
]


# ---- a chapter of a document as blocks: {"p": text}, {"h": title}, {"code": text}, {"table": rows}, {"list": items}, {"steps": items}, {"tasks": [[done, text]]}

def absolute(text, file):
    """links to other documents as addresses of the repository"""
    def link(m):
        url = m[2].strip("<>")
        if not re.match(r"https?://", url):
            where, _, mark = url.partition("#")
            url = SITE + (posixpath.normpath(posixpath.join(posixpath.dirname(file), where)) if where else file).replace(" ", "%20") + ("#" + mark if mark else "")
        return "[%s](%s)" % (m[1], url)
    return re.sub(r"\[((?:[^\[\]]|\[[^\]]*\])*)\]\((<[^>]*>|[^)\s]*)\)", link, text)


def lines_of(file, title):
    """the lines under a title, up to the next one of the same rank; chapters inside it that have a place of their own in CHAPTERS are left out"""
    own = {t for _, parts in CHAPTERS for f, t in parts if f == file} - {title}
    with open(ROOT + "/" + file, encoding="utf-8") as f:
        text = f.read().splitlines()
    out, rank, skip, code = [], 0, 0, False
    for line in text:
        code ^= line.startswith("```")
        m = None if code else re.match(r"(#+) (.*)", line)
        if m:
            level = len(m[1])
            if rank and level <= rank:
                break
            if not rank and m[2].strip() == title:
                rank = level
                continue
            skip = level if rank and m[2].strip() in own else 0 if level <= skip else skip
        if rank and not skip:
            out.append(line)
    if not rank:
        raise KeyError("%s has no chapter \"%s\"" % (file, title))
    return out


def blocks(lines, file):
    out, code = [], None

    def grow(kind, item):
        if out and kind in out[-1]:
            out[-1][kind].append(item)
        else:
            out.append({kind: [item]})

    fresh = True  # after an empty line a text begins anew
    for line in lines:
        text = re.sub(r"<a id=[^>]*></a>", "", line).strip()
        if line.startswith("```"):
            if code is None:
                code = []
            else:
                out.append({"code": "\n".join(code)})
                code = None
            continue
        if code is not None:
            code.append(line)
            continue
        if not text or text.startswith("!["):
            fresh = True
            continue
        text = absolute(text, file)
        if m := re.match(r"#+ (.*)", text):
            out.append({"h": m[1]})
        elif text.startswith("|"):
            cells = [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", text.strip("|"))]
            if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                grow("table", cells)
        elif m := re.match(r"- \[([ x])\] (.*)", text):
            grow("tasks", [m[1] == "x", m[2]])
        elif m := re.match(r"(?:[-*] )(.*)", text):
            grow("list", m[1])
        elif m := re.match(r"\d+\. (.*)", text):
            grow("steps", m[1])
        elif out and not fresh and (kind := next(iter(out[-1]))) in ("tasks", "list", "steps", "p"):  # a line that goes on
            last = out[-1][kind]
            if kind == "p":
                out[-1]["p"] = last + " " + text
            elif kind == "tasks":
                last[-1][1] += " " + text
            else:
                last[-1] += " " + text
        else:
            out.append({"p": text})
        fresh = False
    return out


def chapters():
    return [{"label": label, "url": SITE + parts[0][0], "blocks": [b for f, t in parts for b in ([{"h": t}] if len(parts) > 1 else []) + blocks(lines_of(f, t), f)]} for label, parts in CHAPTERS]


# ---- what is there on this PC

def read(file):
    try:
        with open(file) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def talk_state():
    checked = [v for v in (read(TALKS + "/check.json") or {}).values() if isinstance(v, dict)]
    many = len([f for f in glob.glob(glob.escape(TALKS) + "/*.json") if re.fullmatch(r"\d{8}-\d{6}-\d+\.json", os.path.basename(f))])
    said = "vectors not checked yet" if not checked else "the vectors are understood, %d %% prediction" % (100 * checked[-1]["mix"]) if checked[-1].get("mix") is not None else "the vectors were not understood, messages go as text"
    return many, "%s; %s" % ("no talk yet" if not many else "%d talk%s" % (many, "" if many == 1 else "s"), said)


def steps_state():
    """(what is to say, the table of accuracies or None) of the comparison on this PC"""
    whole = read(STEPS)
    if whole and whole.get("runs"):
        by, depths = {}, sorted({int(d) for r in whole["runs"] for d in r["depth"]})
        for r in whole["runs"]:
            by.setdefault(r["method"], []).append(r["depth"])
        rows = [[m] + ["%.0f" % (100 * sum(d[str(n)]["accuracy"] for d in runs) / len(runs)) for n in depths] for m, runs in by.items()]
        return "finished on this PC, %d trainings" % len(whole["runs"]), [["Method, % right with ... steps"] + [str(n) for n in depths]] + rows
    some = len([f for f in glob.glob(glob.escape(STEPS) + ".*.json") if (read(f) or {}).get("runs")])
    if some:
        return "%d of 12 trainings done, the same button goes on" % some, None
    lacks = [m for m in ("torch", "transformers") if not importlib.util.find_spec(m)]
    return "not run yet%s" % (", it needs Python with %s" % " and ".join(lacks) if lacks else ""), None


def arm_state():
    got = read(ARM + "/report.json") or {}
    act = got.get("act") or {}
    if "success" in act:
        return "on this PC the arm reached the named block in %.0f %% of the scenes" % (100 * act["success"])
    lacks = [m for m in ("numpy", "torch", "transformers") if not importlib.util.find_spec(m)]
    begun = "begun, the same button goes on" if os.path.isdir(ARM + "/encoder") else "not run yet"
    return begun + (", it needs Python with %s" % " and ".join(lacks) if lacks else "")


def jepa_info():
    """{part: {"text", "ready": its button for setting up is not needed any more, "table"}}"""
    import math_tool
    many, said = talk_state()
    ear = os.path.isfile(os.environ.get("EMBED_MODEL") or ROOT + "/models/embed/Qwen3-Embedding-0.6B-Q8_0.gguf")
    lacks = math_tool.jepa_there()
    sympy = os.path.isfile(math_tool.VENV + "/bin/python")
    text, table = steps_state()
    return {"talk": {"text": said}, "listener": {"text": ("%d of 5 talks, then it can learn" % many if many < 5 else "learns from %d talks" % many) + ("" if ear else "; its encoder is missing"), "ready": ear},
            "formulas": {"text": "ready" if not lacks else "the calculator is ready, Func-JEPA is missing" if sympy else "not set up", "ready": not lacks},
            "steps": {"text": text, "table": table}, "arm": {"text": arm_state()}}


def jepa_overview(as_json=False):
    info = jepa_info()
    if as_json:
        return print(json.dumps({"short": IN_SHORT, "parts": [dict(p, **{"now": info[p["id"]]}) for p in PARTS], "chapters": chapters()}))
    say(IN_SHORT)
    for p in PARTS:
        say("\n%s\n  %s\n  tried   : %s\n  this PC : %s" % (p["label"], p["help"], p["proof"], info[p["id"]]["text"]))
        for a in p["actions"]:
            say("  %-8s: bin/bun-engine job start %s%s%s" % ("start", a["job"], " " + a["name"] if "name" in a else " \"%s\"" % a["hint"] if "ask" in a else "", " -- " + " ".join(a["words"]) if a.get("words") else ""))
    say("\nMore: docs/plan.md (0 and 8), research_notes/stepjepa, research_notes/jepa_vla, reports/JEPA Nutzen für bun engine.md (German)")
