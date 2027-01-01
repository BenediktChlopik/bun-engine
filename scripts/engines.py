#!/usr/bin/env python3
"""The engines that come from other repositories: fetched, patched and saved without anyone doing it by hand.

third_party/<engine> is a git submodule. The commit it records is the only place a version is written down, and our changes are the
patch files in patches/<engine>/. Change the files in third_party/<engine> as you like. Every build calls

  ready()      downloads that folder at the recorded commit and puts the patches on it,
               saves what was edited there to patches/<engine>/zz-local.patch,
               patches it anew after "git pull" brought another commit or other patches, keeping the edits,
  checkout()   makes the copy below runs/ that is compiled: the recorded commit with all patches.

The first build also installs a git pre-commit hook, so that a commit holds the edits made up to then.

  engines.py            the engines: recorded commit, patches, edits not saved yet
  engines.py commit     what the hook runs: save the edits and add them to the commit
"""
import hashlib
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
ENGINES = ("llama.cpp", "strata", "rustingstrata", "tritfabric", "bantam", "freellm-proxy")  # third_party/<name>
PATCHED = ("llama.cpp", "strata", "rustingstrata", "tritfabric", "freellm-proxy")  # bantam: only its launcher and downloads are used, its engine changes are patches/llama.cpp/*-bantam-*
LOCAL = "zz-local.patch"  # the edits; the name sorts behind every numbered patch
LOCAL_HEADER = b"bun-engine: edits made in third_party/%s, saved by scripts/engines.py.\n\n"
HOOK = "# bun-engine: a commit holds the edits made in third_party/ (scripts/engines.py)"
# git sets these for its hooks; with them, -C would not mean the folder that is named
HOOK_VARIABLES = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_PREFIX", "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY")


def die(text):
    raise SystemExit("engines: " + text)


def say(text):
    print("engines: " + text, file=sys.stderr, flush=True)


def git(folder, *args, check=True, data=None, index=None):
    env = {k: v for k, v in os.environ.items() if k not in HOOK_VARIABLES}
    if index:
        env["GIT_INDEX_FILE"] = index
    r = subprocess.run(["git", "-C", folder, *args], env=env, input=data, capture_output=True)
    if check and r.returncode:
        die("git %s failed in %s:\n%s" % (" ".join(args), folder, r.stderr.decode(errors="replace").strip()))
    return r


def word(folder, *args, **kwargs):
    return git(folder, *args, **kwargs).stdout.decode().strip()


# ---- what the repository says

def path(name):
    return "third_party/" + name


def pin(name):
    """the commit third_party/<name> records. BUN_ENGINE_PIN="name=commit ..." overrides it: update_engine.py tries a newer one so"""
    for entry in os.environ.get("BUN_ENGINE_PIN", "").split():
        if entry.startswith(name + "="):
            return entry.partition("=")[2]
    found = git(ROOT, "ls-files", "-s", "--", path(name), check=False)
    fields = found.stdout.split()
    if found.returncode or fields[:1] != [b"160000"]:
        die("no recorded commit for %s: this needs a git clone of bun-engine (not a downloaded archive)" % name)
    return fields[1].decode()


def setting(name, key):
    """url or branch out of .gitmodules"""
    return word(ROOT, "config", "-f", ".gitmodules", "submodule.%s.%s" % (path(name), key), check=False)


def order(file):
    """where a patch stands: by its number (100 behind 99, not behind 10), and what has none (zz-local) behind them all"""
    name = os.path.basename(file)
    number = re.match(r"\d+", name)
    return (int(number[0]) if number else float("inf"), name)


def patches(name, local=True):
    folder = ROOT + "/patches/" + name
    if not os.path.isdir(folder):
        return []
    return [folder + "/" + x for x in sorted(os.listdir(folder), key=order) if x.endswith(".patch") and (local or x != LOCAL)]


def digest(name):
    """changes when a patch of this engine does"""
    total = hashlib.sha256()
    for file in patches(name):
        with open(file, "rb") as f:
            total.update(os.path.basename(file).encode() + b"\0" + f.read() + b"\0")
    return total.hexdigest()


def pin_at(name, commit):
    """the commit that this repository at COMMIT records for third_party/<name>; "": none"""
    fields = git(ROOT, "ls-tree", commit, "--", path(name)).stdout.decode().split()
    return fields[2] if fields[:2] == ["160000", "commit"] else ""


def digest_at(name, commit):
    """digest() of the patches as this repository holds them at COMMIT, without checking it out"""
    total = hashlib.sha256()
    listed = git(ROOT, "ls-tree", "--name-only", commit, "--", "patches/%s/" % name).stdout.decode().split("\n")
    for file in sorted((x for x in listed if x.endswith(".patch")), key=order):
        total.update(os.path.basename(file).encode() + b"\0" + git(ROOT, "cat-file", "blob", "%s:%s" % (commit, file)).stdout + b"\0")
    return total.hexdigest()


# ---- copies of an engine

def fetch(folder, url, commit):
    """folder is a git repository that holds this commit"""
    if not os.path.exists(folder + "/.git"):
        os.makedirs(folder, exist_ok=True)
        git(folder, "init", "-q")
    if git(folder, "cat-file", "-e", commit + "^{commit}", check=False).returncode:
        say("fetching %s %s" % (url, commit[:10]))
        if git(folder, "remote", "set-url", "origin", url, check=False).returncode:
            git(folder, "remote", "add", "origin", url)
        git(folder, "fetch", "-q", "--depth", "1", "origin", commit)


def apply(folder, files):
    for file in files:
        r = git(folder, "apply", file, check=False)
        if r.returncode:
            die("%s does not apply to %s:\n%s" % (os.path.relpath(file, ROOT), folder, r.stderr.decode(errors="replace").strip()))


def merge(folder, *args, data=None):
    """"git apply --3way" on top of what the folder holds now. A clash leaves <<<<<<< marks there; the index is HEAD again afterwards"""
    git(folder, "add", "-A")
    r = git(folder, "apply", "--3way", *args, data=data, check=False)
    git(folder, "reset", "-q")
    return r


def gitdir(folder):
    return word(folder, "rev-parse", "--absolute-git-dir")


def checkout(name, folder, commit=None, url=None, clean=".", patched=True):
    """folder: our own copy of the engine at the recorded commit with all patches, ready to compile. Only touched when one of the
    two changed, so that an unchanged engine is not compiled again. clean: from where untracked files of the last patches go"""
    commit = commit or pin(name)
    want = commit + " " + (digest(name) if patched else "")
    if os.path.exists(folder + "/.git") and git(folder, "rev-parse", "--git-dir", check=False).returncode == 0:
        marker = gitdir(folder) + "/bun-engine-copy"
        if os.path.exists(marker) and open(marker).read() == want and word(folder, "rev-parse", "HEAD", check=False) == commit:
            return
    if not url:
        mirror = ROOT + "/" + path(name)  # third_party/<name> may hold the commit already: no second download
        have = os.path.exists(mirror + "/.git") and git(mirror, "cat-file", "-e", commit + "^{commit}", check=False).returncode == 0
        url = mirror if have else setting(name, "url")
    fetch(folder, url, commit)
    marker = gitdir(folder) + "/bun-engine-copy"
    if os.path.exists(marker):
        os.remove(marker)
    git(folder, "checkout", "-q", "--force", "--detach", commit)
    git(folder, "clean", "-qfd", "--", clean)
    if patched:
        apply(folder, patches(name))
    with open(marker, "w") as f:
        f.write(want)


# ---- third_party/<engine>, the copy that may be edited

def patched_tree(folder, commit, files):
    """the git tree of the commit with those patches; the files of the folder are not touched"""
    index = gitdir(folder) + "/bun-engine-index"
    git(folder, "read-tree", commit, index=index)
    for file in files:
        r = git(folder, "apply", "--cached", file, index=index, check=False)
        if r.returncode:
            die("%s does not apply to %s:\n%s" % (os.path.relpath(file, ROOT), commit[:10], r.stderr.decode(errors="replace").strip()))
    return word(folder, "write-tree", index=index)


def held_tree(folder, known):
    """the git tree of what the folder holds now. known: the tree it was last seen with"""
    index = gitdir(folder) + "/bun-engine-index"
    git(folder, "read-tree", known, index=index)
    git(folder, "add", "-u", index=index)
    new = []
    for file in git(folder, "ls-files", "-z", "--others", "--exclude-standard", index=index).stdout.split(b"\0"):
        if not file:
            continue
        with open(os.path.join(folder.encode(), file), "rb") as f:
            start = f.read(1 << 20)
        if b"\0" in start or len(start) == 1 << 20:  # a program or a data file that the engine's .gitignore does not name
            say("not saved (binary or over 1 MB): %s/%s" % (os.path.relpath(folder, ROOT), file.decode(errors="replace")))
        else:
            new.append(file)
    if new:
        git(folder, "add", "--pathspec-from-file=-", "--pathspec-file-nul", data=b"\0".join(new), index=index)
    return word(folder, "write-tree", index=index)


def difference(folder, a, b):
    return git(folder, "diff-tree", "-r", "-p", "--binary", "--full-index", "--no-renames", "--src-prefix=a/", "--dst-prefix=b/", a, b).stdout


def state_of(folder):
    try:
        with open(gitdir(folder) + "/bun-engine-state.json") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def remember(name, folder, commit, base, tree):
    with open(gitdir(folder) + "/bun-engine-state.json", "w") as f:
        json.dump({"pin": commit, "patches": digest(name), "base": base, "tree": tree}, f)
    for ref, value in (("base", base), ("tree", tree)):  # so that git's cleanup keeps them
        git(folder, "update-ref", "refs/bun-engine/" + ref, value)


def put(name, folder, commit):
    """the folder anew: that commit with all patches. Returns the state's base (without the edits) and tree"""
    fetch(folder, setting(name, "url"), commit)
    git(folder, "checkout", "-q", "--force", "--detach", commit)
    git(folder, "clean", "-qfd")
    numbered = patches(name, local=False)
    apply(folder, numbered)
    base = tree = patched_tree(folder, commit, numbered)
    local = ROOT + "/patches/%s/%s" % (name, LOCAL)
    if os.path.exists(local):  # merged, not just applied: a newer engine may have changed the same file
        r = merge(folder, local)
        if r.returncode:
            remember(name, folder, commit, base, base)  # what stands there now counts as your edits
            die("your saved edits (patches/%s/%s) clash with %s:\n%s\nResolve the <<<<<<< marks in %s, then build again."
                % (name, LOCAL, commit[:10], r.stderr.decode(errors="replace").strip(), path(name)))
        tree = held_tree(folder, base)
    remember(name, folder, commit, base, tree)
    return base, tree


def save(name, folder, commit, base, tree):
    """patches/<name>/zz-local.patch = what the folder holds beyond the other patches"""
    for file in git(folder, "diff-tree", "-r", "-z", "--name-only", "--diff-filter=AM", base, tree).stdout.split(b"\0"):
        if file and b"\n<<<<<<< " in git(folder, "cat-file", "blob", tree + ":" + file.decode()).stdout:
            die("%s/%s still has <<<<<<< marks: resolve them, then build again" % (path(name), file.decode()))
    target = ROOT + "/patches/%s/%s" % (name, LOCAL)
    edits = difference(folder, base, tree)
    if edits:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "wb") as f:
            f.write(LOCAL_HEADER % name.encode() + edits)
        say("saved your edits of %s to patches/%s/%s (%d files)" % (path(name), name, LOCAL, edits.count(b"\ndiff --git ") + 1))
    elif os.path.exists(target):
        os.remove(target)
        say("no edits left in %s: patches/%s/%s removed" % (path(name), name, LOCAL))
    remember(name, folder, commit, base, tree)


def sync(name):
    """save the edits in third_party/<name>, and patch it anew if the recorded commit or the patches changed"""
    folder = ROOT + "/" + path(name)
    if not os.path.exists(folder + "/.git"):
        return
    commit, state = pin(name), state_of(folder)
    if state is None:
        if git(folder, "status", "--porcelain").stdout.strip():
            die("%s was changed before the patches were put on it: set the changes aside (git -C %s stash), build, then make them again"
                % (path(name), path(name)))
        put(name, folder, commit)
        return
    now = held_tree(folder, state["tree"])
    edited = now != state["tree"]
    if (commit, digest(name)) == (state["pin"], state["patches"]):
        if edited:
            save(name, folder, commit, state["base"], now)
        return
    # "git pull" or an update brought something new: patch anew, then put the edits on top
    edits = difference(folder, state["tree"], now) if edited else b""
    backup = gitdir(folder) + "/bun-engine-edits.patch"
    if edits:
        with open(backup, "wb") as f:
            f.write(edits)
    say("patching %s anew (%s)" % (path(name), commit[:10]))
    base, tree = put(name, folder, commit)
    if edits:
        r = merge(folder, "-", data=edits)
        if r.returncode:
            die("your edits in %s clash with what is new:\n%s\nResolve the <<<<<<< marks there, then build again. The edits alone: %s"
                % (path(name), r.stderr.decode(errors="replace").strip(), backup))
        save(name, folder, commit, base, held_tree(folder, tree))


def hook():
    """a pre-commit hook that runs "engines.py commit", unless the repository already has its own hooks"""
    if word(ROOT, "config", "--get", "core.hooksPath", check=False):
        return
    file = os.path.join(ROOT, word(ROOT, "rev-parse", "--git-path", "hooks/pre-commit"))
    if os.path.exists(file):
        return
    os.makedirs(os.path.dirname(file), exist_ok=True)
    with open(file, "w") as f:
        f.write("#!/bin/sh\n%s\n[ -f scripts/engines.py ] || exit 0\nexec python3 scripts/engines.py commit\n" % HOOK)
    os.chmod(file, 0o755)
    say("installed a git pre-commit hook: commits now hold your edits in third_party/")


def ready(name):
    """called by every build. BUN_ENGINE_SYNC=0 leaves third_party/ alone (tests, the GitHub job)"""
    if os.environ.get("BUN_ENGINE_SYNC") == "0" or not os.path.exists(ROOT + "/.git"):
        return
    folder = ROOT + "/" + path(name)
    if not os.path.exists(folder + "/.git"):
        say("downloading %s (to read and to edit)" % path(name))
        git(ROOT, "submodule", "update", "-q", "--init", "--depth", "1", "--", path(name))
    sync(name)
    hook()


def commit():
    """the pre-commit hook: save, then add the saved edits to the commit that is being made"""
    for name in PATCHED:
        folder = ROOT + "/" + path(name)
        state = state_of(folder) if os.path.exists(folder + "/.git") else None
        # "git commit -a" between "git pull" and the next build would take the folder's old version: keep the recorded one
        staged = subprocess.run(["git", "ls-files", "-s", "--", path(name)], cwd=ROOT, capture_output=True, text=True).stdout.split()
        if state and staged[1:2] == [state["pin"]] != [pin(name)]:
            subprocess.run(["git", "update-index", "--cacheinfo", "160000,%s,%s" % (pin(name), path(name))], cwd=ROOT, check=True)
        sync(name)
        file = "patches/%s/%s" % (name, LOCAL)
        # with the environment as git set it: the index of this commit is meant
        if os.path.exists(ROOT + "/" + file) or subprocess.run(["git", "ls-files", "--error-unmatch", file], cwd=ROOT,
                                                               capture_output=True).returncode == 0:
            subprocess.run(["git", "add", "-A", "--", file], cwd=ROOT, check=True)


def listing():
    for name in ENGINES:
        if not setting(name, "url"):
            continue
        folder, note = ROOT + "/" + path(name), ""
        if name in PATCHED and os.path.exists(folder + "/.git"):
            state = state_of(folder)
            if state and held_tree(folder, state["tree"]) != state["tree"]:
                note = "   edited, not saved yet (the next build or commit saves it)"
        local = " + your edits" if any(x.endswith("/" + LOCAL) for x in patches(name)) else ""
        print("%-14s %s  %2d patches%s%s" % (name, pin(name)[:10], len(patches(name, local=False)), local, note))


if __name__ == "__main__":
    if sys.argv[1:] == []:
        listing()
    elif sys.argv[1:] == ["commit"]:
        commit()
    else:
        raise SystemExit(__doc__)
