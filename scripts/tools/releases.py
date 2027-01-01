"""RustingStrata from a GitHub release of this repository instead of compiling it (.github/workflows/release.yml makes one only after the checks passed).

Off until "bin/bun-engine releases on" (BUN_ENGINE_RELEASES=1 or 0 says otherwise for one command). GitHub is asked through "gh" with that program's own
login: bun-engine keeps no token. A PC with such a login downloads, and hands the program to your other PCs through SSH as it does with one that it
compiled (scripts/binaries.py). Taken is only a release that the workflow itself published, with its tag and files, of a commit on origin/main, made of the same engine commit and
patches as this repository asks for, with the checksum that the release names, and only if the program starts here. The checksum comes from the same
release: it finds a broken download, not a changed one. The program is for x86-64-v3, not for this PC's own CPU; what that does to tok/s is not measured."""
import hashlib
import json
import os
import platform
import re
import subprocess
import tempfile

import binaries
import engines

ROOT = engines.ROOT
SWITCH = (os.environ.get("BUN_ENGINE_STATE") or ROOT + "/runs/cli") + "/releases.on"
ARCHIVE = "rustingstrata-linux-x86-64-v3.tar.gz"
PUBLISHER = "github-actions[bot]"  # a release made by hand has not passed the checks


def on():
    wanted = os.environ.get("BUN_ENGINE_RELEASES")
    return wanted == "1" if wanted else os.path.exists(SWITCH)


def switch(yes):
    if yes:
        os.makedirs(os.path.dirname(SWITCH), exist_ok=True)
        open(SWITCH, "w").close()
    elif os.path.exists(SWITCH):
        os.remove(SWITCH)


def gh(*args, into=None, timeout=60):
    """what "gh api" answers (into: into that open file); None: no gh, no login, no network or no such thing"""
    try:
        r = subprocess.run(["gh", "api", *args], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=into or subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return (b"" if into else r.stdout) if r.returncode == 0 else None


def checked():
    """[(release, commit)] of the releases that count, newest first"""
    try:
        found = [(r, r["target_commitish"]) for r in json.loads(gh("repos/{owner}/{repo}/releases?per_page=30"))
                 if r["tag_name"].startswith("nightly-") and not r["draft"] and r["author"]["login"] == PUBLISHER
                 and r["tag_name"].endswith("-" + r["target_commitish"][:10])  # the workflow names it so: another commit was put in by hand
                 and all(a["uploader"]["login"] == PUBLISHER for a in r["assets"])]  # a file put in by hand has not passed the checks either
        found.sort(key=lambda x: x[0]["published_at"], reverse=True)
    except (TypeError, ValueError, KeyError, AttributeError):
        return []
    return [(r, c) for r, c in found if re.fullmatch(r"[0-9a-f]{40}", c)
            and engines.git(ROOT, "merge-base", "--is-ancestor", c, "origin/main", check=False).returncode == 0]


def newest():
    """the commit of the newest release that counts; None: none is known here"""
    return next((commit for _, commit in checked()), None)


def download(release, name, file):
    asset = next((a for a in release.get("assets", []) if a.get("name") == name), None)
    if not asset:
        return False
    with open(file, "wb") as f:
        return gh("-H", "Accept: application/octet-stream", "repos/{owner}/{repo}/releases/assets/%d" % asset["id"], into=f, timeout=900) is not None


def verified(release, folder):
    """the downloaded archive, if its SHA256 is the one that the release names; else None"""
    archive, sums = folder + "/" + ARCHIVE, folder + "/SHA256SUMS"
    if not download(release, "SHA256SUMS", sums) or not download(release, ARCHIVE, archive):
        return None
    with open(sums, errors="replace") as f:
        named = next((x.split()[0] for x in f if x.split()[1:] in ([ARCHIVE], ["*" + ARCHIVE])), "")
    return archive if named == binaries.sha(archive) else None


def fetch(name, take):
    """take RustingStrata from a release made of this source (take: binaries.take); false if that is off or there is none"""
    if name != "rusting" or not on() or platform.machine() != "x86_64":
        return False
    want = binaries.wanted(name)
    for release, commit in checked():
        if binaries.key_at(name, commit) != want:
            continue
        with tempfile.TemporaryDirectory() as folder:
            archive = verified(release, folder)
            if not archive:
                binaries.say("release : %s: not downloaded whole, or not what its SHA256SUMS names; not taken" % release["tag_name"])
                continue
            try:
                with open(archive, "rb") as f:
                    take(name, f)
            except SystemExit as error:
                binaries.say("release : %s" % error)
                return False
        binaries.say("release : %s (%s): taken, nothing compiled" % (release["tag_name"], commit[:10]))
        return True
    binaries.say("release : none of this source could be taken (none yet, or gh is missing or not logged in), so it is compiled")
    return False
