#!/usr/bin/env python3
"""A model from a link of Hugging Face (issue #58): "bin/bun-engine hf LINK" shows what is there, "bin/bun-engine get LINK [--file NAME]" fetches it.

A link is the address of a model's page, of a folder or a file in it, or just OWNER/REPO (also OWNER/REPO:NAME, as llama.cpp writes it).
Only huggingface.co is asked, never another place that a link names. Every file is checked against the SHA-256 that Hugging Face gives for it.

Qwen4 files have a second part, the n-gram table of 11.5 GB, which is the same for most builds: if it is on this PC already, it is linked, not fetched.
Files go to models/hf/OWNER--REPO/NAME, those of Unsloth to the place where the rest of this tool looks for them.
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)

import qwen4_files  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SITE = os.environ.get("HF_ENDPOINT") or "https://huggingface.co"  # the checks: a stand-in on this PC
HOSTS = ("huggingface.co", "www.huggingface.co", "hf.co")
STORE = os.environ.get("BUN_ENGINE_HF") or ROOT + "/models/hf"
UNSLOTH = "unsloth/Qwen4-35B-A3B-GGUF"
USUAL = "UD-IQ3_XXS"  # the build this project is made for
QWEN4 = "qwen4exp"  # how a GGUF file names the architecture of Qwen4-35B-A3B
NOTE = "bun-engine.json"  # beside the files: where they came from and that they were checked
PART = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf$")
HELPERS = re.compile(r"(^|/)(mmproj|mtp|dflash|imatrix)[^/]*$", re.I)  # beside a model, not a model


def die(text):
    raise SystemExit("bun-engine: " + text)


def parse(link):
    """(OWNER/REPO, revision, path in it or "", NAME behind a colon or "")"""
    text = link.strip().rstrip("/")
    bare = re.sub(r"^https?://", "", text)
    first = bare.split("/")[0].lower()
    if "://" in text or first in HOSTS or first == urllib.parse.urlsplit(SITE).netloc:
        if first not in HOSTS and first != urllib.parse.urlsplit(SITE).netloc:
            die("that is not a link of huggingface.co: %s" % link)
        text = urllib.parse.unquote(re.split(r"[?#]", bare)[0]).partition("/")[2].strip("/")
    text, _, name = text.partition(":")
    words = text.split("/")
    if words[0] in ("datasets", "spaces", "collections", "papers", "docs"):
        die("that is a page of %s. A model's page has the form huggingface.co/OWNER/MODEL" % words[0])
    if len(words) < 2 or not all(re.fullmatch(r"[\w.-]+", w) and w.strip(".") for w in words[:2]):
        die("a link of a model has the form https://huggingface.co/OWNER/MODEL")
    rest = words[2:]
    if rest and rest[0] in ("tree", "blob", "resolve", "raw") and len(rest) > 1:
        revision, path = rest[1], "/".join(rest[2:])
    else:
        revision, path = "main", ""
    if ".." in path.split("/") or not re.fullmatch(r"[\w.-]+", revision):
        die("this link cannot be read: %s" % link)
    return "/".join(words[:2]), revision, path, name


def ask(repo, revision):
    """what Hugging Face says about a model: its files with sizes and checksums, the commit, the architecture"""
    url = "%s/api/models/%s/revision/%s?blobs=true" % (SITE, repo, revision)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "bun-engine"}), timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        die({401: "Hugging Face has no such model, or it is private: %s", 403: "Hugging Face does not show this model without a login: %s",
             404: "Hugging Face has no such model: %s"}.get(e.code, "Hugging Face answers with error " + str(e.code) + ": %s") % repo)
    except (OSError, ValueError) as e:
        die("Hugging Face does not answer: %s" % getattr(e, "reason", e))


def labels(paths):
    """short names for builds: their folders if each has one of its own, else what the file names do not have in common"""
    folders, names = [os.path.basename(os.path.dirname(p)) for p in paths], [os.path.basename(p) for p in paths]
    if all(folders) and len(set(folders)) == len(folders):
        return folders
    common = os.path.commonprefix(names) if len(names) > 1 else ""
    cut = max(common.rfind("-"), common.rfind(".")) + 1
    return [n[cut:] or n for n in names]


def builds(files):
    """the models among a repository's files: [{"name", "files": [{"path", "bytes", "sha256"}], "parts": how many there have to be}]"""
    groups = {}
    for f in files:
        path = f["rfilename"]
        if not path.endswith(".gguf") or HELPERS.search(path) or ".." in path.split("/"):
            continue
        part = PART.match(path)
        key, parts = (part[1], int(part[3])) if part else (path[:-5], 1)
        groups.setdefault((key, parts), []).append({"path": path, "bytes": f.get("size") or 0, "sha256": (f.get("lfs") or {}).get("sha256", "")})
    short = labels([key for key, _ in groups])
    return [{"name": name, "files": sorted(got, key=lambda f: f["path"]), "parts": parts} for name, ((_, parts), got) in zip(short, groups.items())]


def table_here():
    """the n-gram table of Unsloth's builds, if this PC has it"""
    return next((f for f in qwen4_files.tables() if os.path.getsize(f) == qwen4_files.TABLE[2]), None)


def place(repo, name):
    """the folder of a build"""
    if repo == UNSLOTH:
        return "%s/%s" % (os.environ.get("Q4_MODELS") or qwen4_files.BANTAM + "/models/unsloth", name)
    return "%s/%s/%s" % (STORE, repo.replace("/", "--"), re.sub(r"[^\w.-]", "_", name))


def free(folder):
    """bytes that are free where a folder is, or will be"""
    if os.environ.get("BUN_ENGINE_FREE_GIB"):  # the checks: another PC's disk
        return float(os.environ["BUN_ENGINE_FREE_GIB"]) * 2**30
    while not os.path.isdir(folder):
        folder = os.path.dirname(folder)
    return shutil.disk_usage(folder).free


def written(path):
    """bytes of a file that are on the disk; a running download leaves holes"""
    try:
        return min(os.stat(path).st_blocks * 512, os.path.getsize(path))
    except OSError:
        return 0


def look(link):
    """{"repo", "commit", "architecture", "qwen4", "login", "free", "builds": [{"name", "bytes", "fetch": bytes still missing here, "here", "best"}]}"""
    repo, revision, path, wanted = parse(link)
    got = ask(repo, revision)
    arch = (got.get("gguf") or {}).get("architecture") or ""
    out = [b for b in builds(got.get("siblings") or []) if not path or any(f["path"] == path or f["path"].startswith(path + "/") for f in b["files"])]
    if wanted:
        out = [b for b in out if b["name"].lower() == wanted.lower()] or out
    table = table_here()
    for b in out:
        folder = place(repo, b["name"])
        there = [folder + "/" + os.path.basename(f["path"]) for f in b["files"]]
        b["bytes"] = sum(f["bytes"] for f in b["files"])
        lacks = arch == QWEN4 and b["parts"] == 2 and len(b["files"]) == 1  # only the first part: the table is Unsloth's
        b["table"] = lacks
        b["bytes"] += qwen4_files.TABLE[2] if lacks else 0
        b["fetch"] = sum(max(f["bytes"] - written(t), 0) for f, t in zip(b["files"], there) if not qwen4_files.whole(t) and not (table and f["sha256"] == qwen4_files.TABLE[3]))
        b["fetch"] += qwen4_files.TABLE[2] if lacks and not table else 0
        b["here"] = all(qwen4_files.whole(t) for t in there)
        b["best"] = b["name"] == USUAL
    return {"repo": repo, "commit": got.get("sha") or revision, "architecture": arch, "qwen4": arch == QWEN4, "login": bool(got.get("gated")),
            "free": free(place(repo, "x")), "builds": sorted(out, key=lambda b: b["bytes"])}


def pick(found, name):
    """the one build that is meant"""
    every = found["builds"]
    if not every:
        die("no GGUF file there: this tool runs GGUF files, look for a repository with \"GGUF\" in its name")
    if name:
        return next((b for b in every if name.lower() in (b["name"].lower(), *(os.path.basename(f["path"]).lower() for f in b["files"]))), None) or die(
            "no \"%s\" there, but: %s" % (name, ", ".join(b["name"] for b in every)))
    if len(every) == 1:
        return every[0]
    return next((b for b in every if b["best"]), None) or die("which one? --file NAME, one of: %s" % ", ".join(b["name"] for b in every))


def fetch(url, file, size):
    """one file with aria2c, which goes on where a stopped download was; says how far it is"""
    command = ["aria2c", "-x16", "-s16", "-k4M", "--file-allocation=none", "--console-log-level=error", "--summary-interval=0", "--show-console-readout=false",
               "--auto-file-renaming=false", "--continue=true", "-d", os.path.dirname(file), "-o", os.path.basename(file), url]
    p, began, first = subprocess.Popen(command, stdin=subprocess.DEVNULL), time.time(), written(file)
    try:
        while p.poll() is None:
            now, took = written(file), time.time() - began
            speed = (now - first) / took if took > 4 else 0
            print("\r[%.2f/%.2f GB%s] %s   " % (now / 1e9, size / 1e9, ", about %d min left" % ((size - now) / speed / 60 + 1) if speed > 0 else "", os.path.basename(file)), end="", flush=True)
            time.sleep(float(os.environ.get("BUN_ENGINE_LOOK", 2)))
    finally:
        if p.poll() is None:
            p.terminate()
            p.wait()
        print(flush=True)
    if p.returncode:
        die("the download stopped (aria2c, code %d). The same command goes on from here" % p.returncode)


def add_part(f, repo, commit, folder, table):
    """one part of a build: linked if it is the n-gram table that is here already, else fetched and checked"""
    file = folder + "/" + os.path.basename(f["path"])
    if os.path.islink(file) and not os.path.exists(file):  # a link to a table that is gone
        os.remove(file)
    if qwen4_files.whole(file) and (os.path.islink(file) or os.path.getsize(file) == f["bytes"]):
        return print("here    : " + os.path.basename(file), flush=True)
    if table and f["sha256"] == qwen4_files.TABLE[3]:
        qwen4_files.link(table, file)
        return print("n-gram table: the one that is here already, %s" % table, flush=True)
    fetch("%s/%s/resolve/%s/%s" % (SITE, repo, commit, urllib.parse.quote(f["path"])), file, f["bytes"])
    if f["sha256"]:
        print("checking: " + os.path.basename(file), flush=True)
        if qwen4_files.sha256(file) != f["sha256"]:
            die("wrong checksum: delete %s and download it again" % file)
        print("checksum ok: " + os.path.basename(file), flush=True)


def get(link, name=""):
    """fetches a build; returns its first file"""
    if not shutil.which("aria2c"):
        die("install aria2c, it does the downloads")
    found = look(link)
    b = pick(found, name)
    repo, folder = found["repo"], place(found["repo"], b["name"])
    if found["login"]:
        die("the owner of %s wants a login first. Fetch it yourself (https://huggingface.co/%s), then: bin/bun-engine start qwen --model FILE" % (repo, repo))
    if b["fetch"] > found["free"]:
        die("%s needs %.1f GB more in %s, only %.1f GB are free there" % (b["name"], b["fetch"] / 1e9, folder, found["free"] / 1e9))
    if len(b["files"]) < b["parts"] and not b["table"]:
        die("%s has only %d of its %d parts there" % (b["name"], len(b["files"]), b["parts"]))
    os.makedirs(folder, exist_ok=True)
    for f in b["files"]:
        add_part(f, repo, found["commit"], folder, table_here())
    first = folder + "/" + os.path.basename(b["files"][0]["path"])
    if b["table"]:
        source, path, size, sha = qwen4_files.TABLE
        second = first.replace("-00001-of-", "-00002-of-")
        if not os.path.exists(second):
            table = table_here()
            if not table:  # fetched under its own name, so that a stopped download is found again
                add_part({"path": path, "bytes": size, "sha256": sha}, source, "main", folder, None)
                os.replace(folder + "/" + os.path.basename(path), second)
            else:
                add_part({"path": os.path.basename(second), "bytes": size, "sha256": sha}, source, "main", folder, table)
    with open(folder + "/" + NOTE, "w") as f:
        json.dump({"repo": repo, "commit": found["commit"], "name": b["name"], "architecture": found["architecture"], "first": os.path.basename(first), "bytes": b["bytes"]}, f, indent=1)
    if found["qwen4"]:
        print("ready   : bin/bun-engine start qwen --model %s" % (b["name"] if repo == UNSLOTH else first))
    else:
        print("ready   : %s\nnote    : it is no Qwen4 but \"%s\". To try it on llama.cpp: bin/bun-engine start %s" % (first, found["architecture"] or "unknown", first))
    return first


def here():
    """the Qwen4 files on this PC: [{"name", "model": the word for --model, "bytes", "whole", "from", "qwen4"}]"""
    out, seen = [], set()

    def add(name, model, first, source, qwen4=True):
        if os.path.realpath(first) in seen or not os.path.isfile(first):
            return
        seen.add(os.path.realpath(first))
        parts = glob.glob(glob.escape(first).replace("-00001-of-", "-0*-of-"))
        out.append({"name": name, "model": model, "bytes": sum(os.path.getsize(p) for p in parts), "from": source, "qwen4": qwen4,
                    "whole": all(qwen4_files.whole(p) for p in parts) and (len(parts) > 1 or "-00001-of-" not in first)})

    usual = os.path.dirname(place(UNSLOTH, "x"))
    known = {f[0]: name for name, f in qwen4_files.FILES.items()}
    for folder in dict.fromkeys((usual, ROOT + "/models/qwen4-abliterated")):
        for first in sorted(glob.glob(glob.escape(folder) + "/**/" + qwen4_files.NAME % ("*", 1), recursive=True)):
            quant = os.path.basename(first)[len("Qwen4-35B-A3B-"):-len("-00001-of-00002.gguf")]
            add(known.get(quant, quant), known.get(quant, quant), first, "SC117" if quant in known else "Unsloth")
    for note in sorted(glob.glob(glob.escape(STORE) + "/*/*/" + NOTE)):
        try:
            with open(note) as f:
                n = json.load(f)
            add(n["name"], os.path.dirname(note) + "/" + n["first"], os.path.dirname(note) + "/" + n["first"], n["repo"], n["architecture"] == QWEN4)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


def show(link, as_json=False):
    """"bun-engine hf LINK" """
    found = look(link)
    if as_json:
        return print(json.dumps(found))
    print("model   : %s   (%s)" % (found["repo"], "Qwen4, runs with \"start qwen\"" if found["qwen4"] else "architecture %s, no Qwen4" % (found["architecture"] or "unknown")))
    for b in found["builds"]:
        print("%-34s %6.1f GB   %s" % (b["name"], b["bytes"] / 1e9, "here" if b["here"] else "%.1f GB to fetch" % (b["fetch"] / 1e9)))
    print("free    : %.0f GB\nfetch   : bin/bun-engine get %s --file NAME" % (found["free"] / 1e9, found["repo"]) if found["builds"] else "no GGUF file there")
