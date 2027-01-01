#!/usr/bin/env python3
"""The one table of "rusting run"'s options (scripts/launchers/rusting_table.py) and what comes from it: the parser, "-h", the list of all flags in
docs/commands.md (--write: brought up to date) and the web page, where an option without an entry of its own shows up by itself.

usage: python3 tests/checks/options_check.py [--write]"""

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401

import cli_qwen4 as Q  # noqa: E402
import cli_qwen4_rules as rules  # noqa: E402
import rusting  # noqa: E402
import rusting_table as T  # noqa: E402

FLAGS = ROOT + "/docs/commands.md"  # the list of all flags (until 1 January 2027 in README.md)
ENTRY = re.compile(r"^rusting run .*\n(?: {10,}.*\n)*", re.M)  # "rusting run" and the lines that go on from it
failed = []


def check(what, ok, shown=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok or not shown else "   %s" % (shown,)))
    if not ok:
        failed.append(what)


def main():
    with open(FLAGS) as f:
        readme = f.read()
    want = T.readme_lines() + "\n"
    if sys.argv[1:] == ["--write"] and ENTRY.search(readme):
        readme = ENTRY.sub(lambda _: want, readme, count=1)
        with open(FLAGS, "w") as f:
            f.write(readme)
    found = ENTRY.search(readme)
    check('docs/commands.md lists the flags of "rusting run" as the table has them (--write mends it)', found and found[0] == want)
    check("every flag stands in the table once", len({o["flag"] for o in T.OPTIONS}) == len(T.OPTIONS))
    takes = {a.option_strings[0] for a in T.run_parser("run")._actions} - {"-h"}
    check('"rusting run" takes what the table has', takes == {o["flag"] for o in T.OPTIONS}, takes ^ {o["flag"] for o in T.OPTIONS})
    silent = [o["flag"] for r in T.ROWS for o in r["opts"] if not o["hidden"] and o["flag"] != "--model" and o["flag"] not in rusting.__doc__]
    check('... and "rusting -h" names each of them', not silent, silent)

    groups = Q.qwen4_table()["groups"]
    bare = [i["label"] for g in groups if g["id"] == "new" for i in g["items"]]
    if bare:
        print("note: on the page without words of its own (cli_qwen4.py): %s" % ", ".join(bare))
    # a row that nobody wrote a page entry for, as a new option would be
    row = T.row("--new-thing N   does something new; not with --bridge", T.opt("--new-thing N", type=int))
    T.ROWS.append(row)
    T.OPTIONS.append(row["opts"][0])
    refusals = rusting.start_refusals
    rusting.start_refusals = lambda r: rusting.die("no") if r.a.new_thing and r.a.bridge else refusals(r)
    try:
        page = {i["id"]: i for g in rules.page_groups(Q.GROUPS) for i in g["items"]}
    finally:
        rusting.start_refusals = refusals
        T.ROWS.remove(row)
        T.OPTIONS.remove(row["opts"][0])
    new = page.get("new-new-thing", {})
    check("a new option shows up on the page by itself, with its text", new.get("flag") == "--new-thing" and new.get("help") == "does something new; not with --bridge", new)
    said = new.get("no", []) + next(c for c in page["drafts"]["choices"] if c["id"] == "text").get("no", [])
    check("... and a refusal in the launcher reaches the page without a second list", "drafts:text" in said or "new-new-thing" in said, said)
    sys.exit("%d failed" % len(failed) if failed else 0)


if __name__ == "__main__":
    main()
