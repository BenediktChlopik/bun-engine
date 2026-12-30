"""bin/bun-engine: what the web page takes from "rusting run" itself, so that nothing is kept twice (cli_qwen4.py holds the page's own words).

  Options that no entry of that table uses show up by themselves, in the tab "More options", with the text of "rusting run -h" (the table of the
  options: scripts/launchers/rusting_table.py).
  What does not go together is asked of the launcher: its start_refusals() looks at every pair of settings, and what it turns away gets "no"."""

import contextlib
import copy
import io
import itertools

from cli_qwen4_switches import choice, pick, switch, value

FORMS = {int: (r"\d{1,9}", "1"), float: (r"\d{1,9}(\.\d+)?", "1")}  # of a value of this type: what is allowed, and an example
MANY_CARDS = "cards:many"  # the list of cards is made by the page; this stands for two or more of them


def used(groups):
    """the options that the page's entries set, by their words"""
    rows = [i for g in groups for i in g["items"]]
    words = [w for i in rows for c in [i, *i.get("choices", [])] for w in [c.get("flag"), *c.get("words", [])]]
    return {w for w in words if w and w.startswith("--")}


def about(option, text):
    """what "rusting run -h" says about an option, as one short line"""
    said = " ".join((text or "").split()).removeprefix(option["form"]).strip()
    return said if len(said) <= 400 else said[:400].rsplit(" ", 1)[0] + " …"


def entry(option, text):
    """the page's entry for an option that nobody wrote one for"""
    flag, arg, id = option["flag"], option["arg"], "new-" + option["flag"].lstrip("-")
    if arg.get("action") == "store_true":
        return switch(id, flag, about(option, text), flag)
    if arg.get("choices"):
        return pick(id, flag, about(option, text), choice("", "Off"), *(choice(str(x), str(x), "", [flag, str(x)]) for x in arg["choices"]))
    form, hint = FORMS.get(arg.get("type"), (r"[^\s].{0,300}", option["form"].partition(" ")[2] or "text"))
    return value(id, flag, about(option, text), flag, form, hint)


def new_options(groups, rows):
    """the entries for the options that have none; rows: rusting_table.ROWS"""
    there = used(groups)
    return [entry(o, r["text"]) for r in rows for o in r["opts"] if not (o["off"] or o["hidden"] or o["flag"] in there)]


def words_of(groups):
    """every setting that becomes options of "rusting run": (its name, the entry, the dict that takes "no", its words)"""
    out = []
    for i in (i for g in groups for i in g["items"]):
        if i.get("head") or i.get("fixed") or i.get("after") or i.get("server") or i.get("sets") or i["id"] == "engine":
            continue  # not options of "rusting run" that could be refused (--set NAME=VALUE: the check looks at those as well)
        if i.get("source") == "cards":
            out.append((MANY_CARDS, i, None, ["--cards", "0,1"]))
        elif "choices" in i:
            out += [(i["id"] + ":" + c["id"], i, c, c["words"]) for c in i["choices"] if c["words"]]
        else:
            out.append((i["id"], i, i, i["words"] if "words" in i else [i["flag"], i.get("prefix", "") + i["hint"]]))
    return out


def refuser():
    """does "rusting run" turn these words away, before it looks at the PC?"""
    import rusting
    parser = rusting.run_parser("run")

    def refused(words):
        words = ["--parallel" if w == "--users" else w for w in words]  # "start" turns --users into --parallel
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                r = rusting.Run()
                r.a, r.argv, r.cut, r.what = parser.parse_args(words), words, len(words), "run"
                rusting.start_refusals(r)
            return False
        except SystemExit:
            return True
    return refused


def with_exclusions(groups):
    """a copy of the groups in which "no" names what does not go together"""
    groups, refused = copy.deepcopy(groups), refuser()
    for (a, item, holds, words), (b, other, holds_b, words_b) in itertools.combinations(words_of(groups), 2):
        if item is other or not refused(words + words_b):
            continue
        if holds is None:  # the cards: said on the other side
            holds_b.setdefault("no", []).append(a)
        else:
            holds.setdefault("no", []).append(b)
    return groups


def page_groups(groups, before="engine"):
    """the groups as the page gets them"""
    from rusting_table import ROWS
    groups = list(groups)
    new = new_options(groups, ROWS)
    if new:
        at = next(n for n, g in enumerate(groups) if g["id"] == before)
        groups.insert(at, {"id": "new", "label": "More options", "items": new})
    return with_exclusions(groups)
