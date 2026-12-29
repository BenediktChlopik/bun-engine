# Refactoring of 29 December 2026: handoff for the second half

This folder is temporary. It holds the handoff for a second agent and the helpers that were used. Whoever finishes last deletes it
([When you are done](#when-you-are-done)).

Read [`AGENTS.md`](../AGENTS.md) first: it holds the rules of this repository. This file only adds what the refactoring needs.

## What the user asked for

"refactor die repo". Asked twice what that means, the user chose all of: split big files, shorten long functions, put folders and names in
order, remove old things. What a user sees must not change, with one exception that is already done: the old command words are gone.
Nothing else is deleted (no engine, no prototype, no Docker image).

The user is a German speaker and reads on a phone. Answer in German, short, the result first. Say plainly what was only checked with
stand-ins: nothing in this repository has run on a real graphics card or a real FPGA board by us.

## What is done (all on `main`)

1. **The old words are gone:** `build`, `build-fast`, `build-host`, `build-glimmer15`, `tune`, `check`, `board`, `start host`, `model ...`.
   Whoever types one is told what it is now (`GONE` in `scripts/cli/cli_engines.py`).
2. **`tests/bantam` is `tests/checks`.**
3. **`scripts/` has a folder per theme:** `cli/`, `launchers/`, `servers/`, `pool/`, `tools/` ([`scripts/README.md`](../scripts/README.md)).
   The scripts still import each other by their plain names (`import ports`); `scripts/script_folders.py` puts the folders on the import
   path. So every module name is there once, whatever folder it is in.
4. **`bin/bun-engine` is 18 lines.** Its 2,800 lines are in `scripts/cli/`, 14 files, each only using the ones before it
   (the list is the docstring of `scripts/cli/cli_base.py`). They were cut with `split.py` of this folder; `plan_cli.py` is the plan.

## Rules of this refactoring

- **Nothing a user sees changes:** commands, options, help texts, outputs, file formats, ports, the files in `runs/`.
  `refactor/snapshot.sh` and `refactor/compare.py` show it in seconds (below).
- **No patch file is touched** (`patches/*/*.patch`). A changed patch changes the hash of its engine, and then every PC builds and tunes
  again. That is why a few comments in patches still say `tests/bantam`.
- **These keep their path**, because something outside this checkout calls them by it: `scripts/web.py` and `web.html` (the user's systemd
  unit), `scripts/engines.py` (a git hook in every clone), `scripts/update_engine.py` (the GitHub job), `scripts/binaries.py` (another PC,
  through SSH), the shell scripts and the `.service` file in `scripts/`.
- **A file that is started by its path stays the entry** with its name: `python3 scripts/pool/pools.py up ...` must go on working, and so
  must `import pools` with every name the others take from it. The parts go beside it, named after it (`pools_plan.py`, ...), because
  module names must stay unique over all folders.
- **A script in a folder of `scripts/` starts with** the two lines that the docstring of `scripts/script_folders.py` shows, before its first
  import of another script. A part that is only imported by its entry needs none.
- Checks are not weakened to make them pass. If one fails, the change is wrong or the check names an old place: fix the right one.
- Commits: one logical change each, prefixes as in `AGENTS.md`, no attribution lines. Before a push:
  `git fetch -q origin && git rebase origin/main`, then `git push origin HEAD:main`. No new branches on GitHub.

## Traps that were found

- **Names that are replaced from outside.** Tests and scripts set names in a module: `pools.ram_gib = lambda: 15.6`,
  `pools.rusting_tuned = ...`, `pools.connect = ...`, `pools.users.answer_for = ...`, `T.pools.this_pc = ...`, `muse.Plan.spare = ...`,
  `remote.KEYS = ...`, `D.users.KEYS = ...`. After `from pools_x import ram_gib` in another file, such a replacement no longer reaches the
  callers. So a name like that stays in one module with everything that calls it, or the callers read it through the module
  (`pools.ram_gib()`). Find them first: `git grep -nE "\b[A-Za-z_]+\.[A-Za-z_.]+ = " -- tests scripts benchmarks`.
- **`from X import NAME` copies the value.** A module-level variable that is set again later (`global NAME`) must stay with the code that
  sets and reads it. `python3 refactor/deps.py FILE` lists them.
- **Help texts come from docstrings.** Many scripts print `__doc__`; `bin/bun-engine help` printed the first line of its own. Keep the
  docstring where it is printed.
- **The web page loads itself again when the tool changes.** `version()` in `scripts/cli/cli_table.py` and `table_from()` in
  `scripts/web.py` name the files that count. A new part of `pools.py` whose change must reach the page goes into both lists.
- **`help --json` feeds the web page.** The order of the commands in it is the order in which they are registered
  (`cli_main.py` imports the five command files in that order). Do not reorder.
- `python3 -m py_compile` leaves `__pycache__` folders: use `ruff` or `ast.parse` for syntax, or delete them afterwards.
- Other places name scripts by path: `tests/checks/*_check.py` (`SCRIPTS + "/pool/pools.py"`), `scripts/README.md`, `AGENTS.md`, `docs/`.

## The helpers

```bash
refactor/snapshot.sh /tmp/before                 # what the tool and all 65 scripts say: help, help --json, status (15 s, starts nothing)
# ... change something ...
refactor/snapshot.sh /tmp/after
python3 refactor/compare.py /tmp/before /tmp/after   # "all equal", or where a text differs
ruff check --select F bin scripts                # F821: a name is missing. F401: an import too many. Both must be clean in what you touched
python3 refactor/long_functions.py               # the functions with more than 80 lines
python3 refactor/deps.py scripts/pool/pools.py   # top-level names, and the ones set with "global"
python3 refactor/split.py PLAN.py [--write]      # cut a file by a plan; without --write: sizes, who needs whom, problems
```

`split.py` keeps the text of every statement and writes the imports each part needs. It does not see the traps above. Its plan format is
in its docstring; `plan_cli.py` is a full example. You do not have to use it.

## The two halves

So that nobody edits a file of the other: **each half owns its files.**

### Half A: the first agent (do not touch these)

- `scripts/launchers/rusting.py`, `rusting_tune.py`, `rusting_cluster.py`, `strata.py`, `strata_tune.py`, `strata_lookup.py`, `tries.py`,
  and the parts they are cut into (`rusting_*.py`, `strata_*.py`)
- their checks: `tests/checks/rusting_check.py`, `rusting_cluster_check.py`, `rusting_kernels_check.py`, `strata_check.py`,
  `lookup_check.py`, `tune_ram_check.py`, `night_check.py`
- Work: cut `rusting.py` (about 1,000 lines) and `rusting_tune.py` (about 1,400); shorten `start` (245 lines) in `rusting.py`,
  `tries` (156) in `rusting_tune.py`, `tries` (168) and `tune_prompt` (126) in `strata_tune.py`.

### Half B: you

1. **Cut `scripts/pool/pools.py`** (1,100 lines) into parts of at most about 400 lines. `pools.py` stays the entry.
   Names that others take from it today, all of which must still be there as `pools.NAME`:
   `ENGINES`, `STANDARD`, `SMALL`, `EXAMPLE`, `Spread`, `Desk`, `plan`, `this_pc`, `on_llama`, `servers_of`, `is_muse`, `llama_args`,
   `dual`, `remote`, `users`, `end`, `gate`, `group`, `proc_stat`, `show`, `connect`, `plain_http`, `ram_gib`, `rusting_tuned`, `stays`.
   Who takes them: `scripts/cli/cli_base.py` (`pools_module()`), `cli_pool.py`, `cli_pool_commands.py`, `cli_table.py`,
   `scripts/servers/share.py`, `scripts/launchers/rusting_tune.py`, `tests/checks/pools_check.py`, `share_check.py`, `rusting_check.py`.
   `pools_check.py` replaces `rusting_tuned`, `ram_gib`, `connect` and `users.answer_for` in it: see the first trap.
2. **Shorten these functions** to 80 lines or fewer, by taking named steps out of them. No change in what they do:

   | Lines | Where | Function |
   |---|---|---|
   | 165 | `scripts/servers/diet.py` | `server` |
   | 102 | `scripts/launchers/muse.py` | `main` |
   | 98 | `scripts/cli/cli_pool_commands.py` | `model_add` |
   | 96 | `scripts/launchers/tune.py` | `main` |
   | 92 | `scripts/web.py` | `handler` |
   | 89 | `scripts/servers/speak.py` | `handler` |
   | 88 | `scripts/cli/cli_run.py` | `llama_run` |
   | 86 | `scripts/launchers/dual.py` | `main` |
   | 84 | `scripts/tools/lora_train.py` | `main` |
   | 84 | `scripts/servers/share.py` | `run` |
   | 82 | `scripts/cli/cli_fetch.py` | `download` |

   Several of these define functions inside themselves that share its local variables (`handler`, `server`): taking a step out then means
   passing what it needs, or a small class. Keep the words of every message and the order of what happens.
3. **Your files:** everything in `scripts/pool/`, `scripts/servers/`, `scripts/tools/`, `scripts/cli/`, `scripts/web.py`, and
   `scripts/launchers/muse.py`, `tune.py`, `dual.py`; the checks of those. Small unused imports that `ruff check --select F401 scripts`
   names in your files can go as well.
4. **Check.** After each change the snapshot comparison and `ruff`. Before the push, the checks of what you touched, then all of them once
   (the loop in [`tests/README.md`](../tests/README.md#run-them); about 15 minutes; they need no card and no model). The ones nearest to
   your work: `pools`, `share`, `cli`, `talk`, `diet`, `speak`, `users`, `muse_plan`, `tune`, `spec_matrix`, `dual`, `lora`, `ports`, `door`.
5. **Write it down:** new files get a row in `scripts/README.md`; `AGENTS.md` only if a rule changes; one line in `CHANGELOG.md`.
   Both halves add lines to these three files: add yours, do not reorder the rest, and a conflict at the rebase is solved by keeping both.

## When you are done

Push to `main` as above. Then tick your half here, in the same commit as your last change:

- [ ] Half A is on `main`
- [ ] Half B is on `main`

If both are ticked after your tick, delete this folder (`git rm -r refactor`) in that commit: nothing else in the repository names it.
Then tell the user in German what you did, what was only checked with stand-ins, and anything you left undone.
