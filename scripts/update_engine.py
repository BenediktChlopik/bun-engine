#!/usr/bin/env python3
"""Move an engine to a newer version of its repository and keep our patches.

  update_engine.py                      recorded and newest commit of every engine
  update_engine.py NAME [--to REF]      move third_party/NAME to REF (default: the newest commit of its branch in .gitmodules, or
                                        the newest release where it says "follow = releases"):
                                        merge our patches into it, build and test, then record the commit
                        [--no-build]    only merge and record, run nothing of the engine
  update_engine.py NAME --test          build and test what is recorded now (after --no-build)
  update_engine.py --matrix             the engines that are behind, as JSON (for the GitHub job); not those with "follow = off"

Exit status 2: the new version does not fit (a patch clashes, or build or tests fail). Nothing is changed then.
A patch that no longer applies as it is, but merges without a clash, is written anew. Commit and push stay yours.
"""
import json
import os
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import engines  # noqa: E402

ROOT = engines.ROOT
git = engines.git
word = engines.word


VERSION = re.compile(r"refs/tags/v?(\d+)\.(\d+)(?:\.(\d+))?(\^\{\})?$")  # no release candidates


class Blocked(Exception):
    pass


def known():
    return [name for name in engines.ENGINES if engines.setting(name, "url")]


def release(name):
    """the commit of the highest version among the tags"""
    found = []
    for line in word(ROOT, "ls-remote", "--tags", engines.setting(name, "url")).split("\n"):
        commit, _, tag = line.partition("\t")
        m = VERSION.fullmatch(tag)
        if m:  # an annotated tag comes twice; the line with ^{} is the commit
            found.append((tuple(int(x or 0) for x in m.groups()[:3]), bool(m[4]), commit))
    return max(found)[2] if found else engines.die("%s has no version tag" % engines.setting(name, "url"))


def newest(name, ref=""):
    """the commit of the branch, tag or hash ref in the engine's repository; without ref what .gitmodules follows"""
    if not ref and engines.setting(name, "follow") == "releases":
        return release(name)
    if len(ref) == 40 and all(c in "0123456789abcdef" for c in ref):
        return ref
    ref = ref or engines.setting(name, "branch") or "HEAD"
    found = word(ROOT, "ls-remote", engines.setting(name, "url"), ref, ref + "^{}").split("\n")
    lines = [line.split("\t") for line in found if line]
    for wanted in ("refs/tags/%s^{}" % ref, "refs/heads/" + ref, "refs/tags/" + ref, ref):
        for commit, full in lines:
            if full == wanted:
                return commit
    engines.die("%s has no %s" % (engines.setting(name, "url"), ref))


def split(file):
    """(the text above the first change, the file) of a patch"""
    with open(file, "rb") as f:
        text = f.read()
    start = 0 if text.startswith(b"diff --git ") else text.find(b"\ndiff --git ") + 1
    return text[:start], text


def tree_with(folder, tree, file):
    """the tree with the patch file on it, None if it does not apply as it is"""
    index = engines.gitdir(folder) + "/bun-engine-update-index"
    git(folder, "read-tree", tree, index=index)
    if git(folder, "apply", "--cached", file, check=False, index=index).returncode:
        return None
    return word(folder, "write-tree", index=index)


def commit_of(folder, tree):
    """a throw-away commit that holds the tree: what "git merge-tree" takes"""
    env = dict(os.environ, GIT_AUTHOR_NAME="bun-engine", GIT_AUTHOR_EMAIL="bun-engine@localhost",
               GIT_COMMITTER_NAME="bun-engine", GIT_COMMITTER_EMAIL="bun-engine@localhost")
    for name in engines.HOOK_VARIABLES:
        env.pop(name, None)
    r = subprocess.run(["git", "-C", folder, "commit-tree", tree, "-m", "merge"], env=env, capture_output=True, text=True, check=True)
    return r.stdout.strip()


def merged(folder, base, ours, theirs):
    """the three-way merge of the trees; (tree, []) or (None, files with a clash)"""
    r = git(folder, "merge-tree", "--write-tree", "--name-only", "--no-messages", "--merge-base=" + commit_of(folder, base),
            commit_of(folder, ours), commit_of(folder, theirs), check=False)
    lines = r.stdout.decode().split("\n")
    if r.returncode == 0:
        return lines[0], []
    if r.returncode == 1:
        return None, [x for x in lines[1:] if x]
    engines.die("git merge-tree failed (git 2.40 or newer is needed):\n" + r.stderr.decode(errors="replace").strip())


def move_patches(name, old, new):
    """our patches, merged from the old version onto the new one. Returns {file: new contents, None = not needed any more}"""
    folder = ROOT + "/runs/update/" + name
    url = engines.setting(name, "url")
    engines.fetch(folder, url, old)
    engines.fetch(folder, url, new)
    before = word(folder, "rev-parse", old + "^{tree}")
    target = word(folder, "rev-parse", new + "^{tree}")
    changes = {}
    for file in engines.patches(name):
        label = os.path.relpath(file, ROOT)
        after = tree_with(folder, before, file)
        if after is None:
            raise Blocked("%s does not apply to the recorded version %s" % (label, old[:10]))
        result, clashes = merged(folder, before, target, after)
        if result is None:
            raise Blocked("%s clashes with %s %s in:\n  %s" % (label, name, new[:10], "\n  ".join(clashes)))
        if result == target:
            changes[file] = None  # the new version holds the change already
        elif tree_with(folder, target, file) != result:
            changes[file] = split(file)[0] + engines.difference(folder, target, result)
        before, target = after, result
    return changes


def record(name, commit):
    subprocess.run(["git", "update-index", "--cacheinfo", "160000,%s,%s" % (commit, engines.path(name))], cwd=ROOT, check=True)


def tests(name):
    """the commands that show that the engine as recorded builds and still does what we need"""
    tool, python = ROOT + "/bin/bun-engine", sys.executable
    nvcc = shutil.which("nvcc")
    if name == "llama.cpp":
        return [[python, tool, "llama", "build"] + ([] if nvcc else ["-DGGML_CUDA=OFF"])]
    if name == "strata":
        checks = [[python, ROOT + "/tests/checks/" + x] for x in ("strata_check.py", "lookup_check.py", "strata_drafts_check.py")]
        if not nvcc:
            engines.say("no nvcc: of Strata itself only the draft sources are compiled here")
            return checks
        return checks + [[python, tool, "strata", "build"]]
    if name == "rustingstrata":
        return [[python, ROOT + "/tests/checks/rusting_check.py"]] + ([[python, tool, "rusting", "build"]] if shutil.which("cargo") else [])
    if name == "tritfabric":
        return [[python, tool, "fpga", "build"], [python, tool, "fpga", "check"]]
    if name == "freellm-proxy":
        return [[python, tool, "freellm", "build"], [python, ROOT + "/tests/checks/freellm_check.py"]]
    return [[python, ROOT + "/tests/checks/cli_check.py"]]


def test(name):
    env = dict(os.environ, BUN_ENGINE_SYNC="0", PYTHONDONTWRITEBYTECODE="1")  # third_party/ stays as it is
    for command in tests(name):
        engines.say("test: " + " ".join(os.path.relpath(x, ROOT) if x.startswith(ROOT) else x for x in command[1:]))
        if subprocess.run(command, cwd=ROOT, env=env).returncode:
            raise Blocked("%s: the test failed: %s" % (name, " ".join(command)))


def update(name, ref="", build=True):
    old = engines.pin(name)
    new = newest(name, ref)
    if new == old:
        print("%s: already at %s" % (name, old[:10]))
        return
    changes = move_patches(name, old, new)
    kept = {}
    try:
        for file, text in changes.items():
            with open(file, "rb") as f:
                kept[file] = f.read()
            if text is None:
                os.remove(file)
            else:
                with open(file, "wb") as f:
                    f.write(text)
        record(name, new)
        if build:
            test(name)
    except BaseException:
        record(name, old)
        for file, text in kept.items():
            with open(file, "wb") as f:
                f.write(text)
        raise
    print("%s: %s -> %s" % (name, old[:10], new[:10]))
    for file, text in changes.items():
        print("  %s %s" % (os.path.relpath(file, ROOT), "removed: the new version holds it" if text is None else "written anew"))
    print('now: git add patches third_party && git commit -m "chore: %s %s"' % (name, new[:10]))


def main(argv):
    if argv == ["--matrix"]:
        print(json.dumps([name for name in known() if engines.setting(name, "follow") != "off" and newest(name) != engines.pin(name)]))
        return
    if not argv:
        for name in known():
            old, new = engines.pin(name), newest(name)
            print("%-14s recorded %s  newest %s  %s%s" % (name, old[:10], new[:10], "up to date" if old == new else "behind",
                                                          " (the daily job leaves it alone)" if engines.setting(name, "follow") == "off" else ""))
        return
    name, rest = argv[0], argv[1:]
    ref, build, only_test = "", True, False
    while rest:
        word_ = rest.pop(0)
        if word_ == "--to" and rest:
            ref = rest.pop(0)
        elif word_ == "--no-build":
            build = False
        elif word_ == "--test":
            only_test = True
        else:
            raise SystemExit(__doc__)
    if name not in known():
        raise SystemExit(__doc__)
    try:
        if only_test:
            test(name)
        else:
            update(name, ref, build)
    except Blocked as problem:
        print("blocked: %s" % problem, file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
