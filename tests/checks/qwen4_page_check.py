#!/usr/bin/env python3
"""Check of the tables behind the web page: Qwen4 (scripts/cli/cli_qwen4.py) and JEPA (cli_jepa.py). Qwen4 against the launcher that gets its words: every option exists, and two settings that
"rusting run" refuses together are refused by the page as well, and only those. Takes a second; no engine, no card."""
import contextlib
import io
import itertools
import os
import re
import sys
import tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/scripts")
import script_folders  # noqa: E402,F401

import cli_jepa as J  # noqa: E402
import cli_jspace as S  # noqa: E402
import cli_qwen4 as Q  # noqa: E402
import rusting  # noqa: E402
from cli_table import COMMANDS  # noqa: E402
import cli_job_commands  # noqa: E402,F401
from cli_base import SERVERS  # noqa: E402
from cli_jobs import JOBS  # noqa: E402
from rusting_tune_tries import start_config  # noqa: E402

bad = 0


def check(what, ok, more=""):
    global bad
    bad += not ok
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "   " + str(more)[:900]))


def settings(items):
    """{id: (item, choice or None, words)} of everything that can be set; an example stands for a value"""
    out = {}
    for i in items:
        if i.get("fixed"):
            continue
        if "choices" in i:
            out.update({i["id"] + ":" + c["id"]: (i, c, c["words"]) for c in i["choices"] if c["words"]})
        else:
            out[i["id"]] = (i, None, i["words"] if "words" in i else [i["flag"], i.get("prefix", "") + i["hint"]])
    return out


def refused(words):
    """does "rusting run" turn these words away before it looks at the PC?"""
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            r = rusting.Run()
            r.a, r.argv, r.cut, r.what = rusting.run_parser("run").parse_args(words), words, len(words), "run"
            rusting.start_refusals(r)
        return ""
    except SystemExit as e:
        return str(e) or "refused"


def names(id, item):
    """what "no" may call a setting: "drafts:text" and "drafts" """
    return {id, item["id"]}


def told(a, b, every):
    """does the table say that these two do not go together?"""
    says = lambda x, y: bool(set((every[x][1] or {}).get("no") or every[x][0].get("no") or []) & names(y, every[y][0]))
    return says(a, b) or says(b, a)


def patch_switches(every):
    """every switch of our patches for RustingStrata is on the page, by its name or by the option that sets it"""
    by_option = {"BOARDS": "--boards", "COUNT_TERM": "--count-term", "DRAFTBRIDGE": "--bridge", "DRAFT_MIN_P": "--draft-min-p", "DRAFT_SKIP": "--draft-skip", "RPC_HANDOVER": "--hand-over",
                 "ENDLESS": "--endless", "LOOP_GUARD": "--loop-guard", "SHELF": "--shelf", "SPECFIT": "--specfit", "TRIM_LOOPS": "--trim-loops", "TOOL_CHECK": "--tool-check", "PF_PARK_MB": "--set",
                 "CHAT_MODES": "--chat-modes", "SHELF_ONLY_DAILY": "--chat-modes",  # the second: the pool sets it beside the first, not a person
                 "EXPERT_MAP": "--plain"}  # only counts, for the page "Inside" (121): on with Qwen4 by itself, off with --plain
    with open(rusting.ROOT + "/patches/rustingstrata/README.md") as f:
        names = set(re.findall(r"STRATA_([A-Z0-9_]+[A-Z0-9])", f.read()))
    words = [w for _, _, row in every.values() for w in row]
    missing = sorted(n for n in names if not any(w.startswith("STRATA_%s=" % n) for w in words) and by_option.get(n) not in words)
    check("all %d switches of our patches are on the page" % len(names), not missing, missing)


def main():
    items = [i for g in Q.qwen4_table()["groups"] for i in g["items"]]  # as "help --json" hands it out, with "no"
    every = settings(items)
    every["cards:many"] = (next(i for i in items if i["id"] == "cards"), {"id": "many", "no": []}, ["--cards", "0,1"])
    patch_switches(every)
    ids = [i["id"] for i in items]
    check("every feature has a name of its own", len(ids) == len(set(ids)), ids)
    known = {x for i in items for x in [i["id"]] + [i["id"] + ":" + c["id"] for c in i.get("choices", [])]} | {"cards:many"}
    named = {n for i in items for c in [i, *i.get("choices", [])] for n in c.get("no") or []} | {i["wants"] for i in items if "wants" in i}
    check("what is named under \"no\" and \"wants\" exists", named <= known, named - known)
    check("each needed file is in EXTRAS, and its job exists", all(c.get("needs") in (None, *Q.EXTRAS) for i in items for c in [i, *i.get("choices", [])]) and all(e["job"][0] in JOBS for e in Q.EXTRAS.values()))
    check("... and the programs beside it exist", all(b.get("server") in (None, *SERVERS) and b.get("job") in (None, *JOBS) for b in Q.BESIDE))
    check("every example of a value fits its own rule", all(re.fullmatch(i["form"], i["hint"]) for i in items + Q.TUNE if "form" in i))
    with tempfile.NamedTemporaryFile() as model:
        os.environ["DFLASH_MODEL"] = model.name
        start = {k: v for k, v in every.items() if not v[0].get("after") and not v[0].get("server") and v[0]["id"] != "engine"}
        words = {k: ["--parallel" if w == "--users" else w for w in v[2]] for k, v in start.items()}  # "start" turns --users into --parallel
        alone = {k: why for k in start if (why := refused(words[k]))}
        check("each setting alone is taken by \"rusting run\"", not alone, alone)
        wrong = []
        for a, b in itertools.combinations(start, 2):
            if start[a][0]["id"] == start[b][0]["id"]:
                continue  # one list: only one of them can be set
            if bool(refused(words[a] + words[b])) != told(a, b, start):
                wrong.append("%s + %s: %s" % (a, b, refused(words[a] + words[b]) or "goes together, but the page says no"))
        check("of %d pairs the page refuses exactly those that \"rusting run\" refuses" % (len(start) * (len(start) - 1) // 2), not wrong, "\n     ".join(wrong))
    engine = open(rusting.ROOT + "/third_party/rustingstrata/src/main.rs").read() if os.path.isfile(rusting.ROOT + "/third_party/rustingstrata/src/main.rs") else ""
    after = [v[2][0] for v in every.values() if v[0].get("after")]
    check("the words behind \"--\" are options of the engine" + ("" if engine else " (not checked: no source here)"), not engine or all(re.search(r"^    %s:" % w[2:].replace("-", "_"), engine, re.M) for w in after), after)
    check("two PCs: \"cluster --rusting\" knows the options", all(any(w in text for w in v[2][:1]) for k, v in every.items() if v[0].get("pc") for text in [open(rusting.ROOT + "/scripts/launchers/rusting_cluster.py").read()]),
          [v[2] for v in every.values() if v[0].get("pc")])
    wrong = []
    for k, (item, _, words) in {**settings(Q.TUNE), **{k: v for k, v in every.items() if v[0].get("tune")}}.items():
        if words[0] in ("--report", "--math"):  # words of their own, read before the options
            continue
        try:
            with contextlib.redirect_stderr(io.StringIO()) as why:
                start_config(words)
        except SystemExit:
            wrong.append((k, why.getvalue()[-200:]))
    check("the tuner knows its settings", not wrong, wrong)
    try:
        read = J.chapters()
        check("JEPA: every chapter is found in its document and has something in it", all(len(c["blocks"]) > 1 for c in read), [c["label"] for c in read if len(c["blocks"]) < 2])
        text = str(read)
        check("... no link is left that only works inside the repository", not re.search(r"\]\((?!https?://)", text), re.findall(r"\]\((?!https?://).{40}", text))
    except (KeyError, OSError) as e:
        check("JEPA: every chapter is found in its document", False, e)
    check("JEPA: each button starts a job that exists, and each part knows its state", all(a["job"] in JOBS and ("ask" not in a or JOBS[a["job"]].get("name")) for p in J.PARTS for a in p["actions"])
          and set(J.jepa_info()) == {p["id"] for p in J.PARTS})
    check("J-Space: each button starts a job that takes its text, and each part knows its state", all(JOBS[a["job"]].get("name") for p in S.PARTS for a in p.get("actions", []))
          and set(S.jspace_info()) == {p["id"] for p in S.PARTS})
    mine = [c for c in COMMANDS if c["words"][0] in ("job", "hf", "jepa", "jspace") and c["words"][:2] not in (["jspace", "convert"], ["jspace", "read"])]
    check("the commands behind the page's own buttons are marked as such", all(c["own"] for c in mine if c["web"]) and {" ".join(c["words"]) for c in mine if c["web"]} == {"job start", "job stop", "job log", "hf"})
    print("all passed" if not bad else "%d failed" % bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
