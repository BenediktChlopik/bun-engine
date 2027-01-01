#!/usr/bin/env python3
"""A model from a link of Hugging Face (issue #58): "bin/bun-engine hf LINK" shows what is there, "bin/bun-engine get LINK [--file NAME]" fetches it.

A link is the address of a model's page, of a folder or a file in it, or just OWNER/REPO (also OWNER/REPO:NAME, as llama.cpp writes it).
Only huggingface.co is asked, never another place that a link names. Every file is checked against the SHA-256 that Hugging Face gives for it.
Public files need no login. A model with terms or a private one is asked with the user's own token (hf_login.py).

Qwen4 files have a second part, the n-gram table of 11.5 GB, which is the same for most builds: if it is on this PC already, it is linked, not fetched.
Files go to models/hf/OWNER--REPO/NAME, those of Unsloth to the place where the rest of this tool looks for them.
"""
import glob
import http.client
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)

import hf_login  # noqa: E402
import qwen4_files  # noqa: E402
from launchlib import model_places  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SITE = os.environ.get("HF_ENDPOINT") or "https://huggingface.co"  # the checks: a stand-in on this PC
HOSTS = ("huggingface.co", "www.huggingface.co", "hf.co")
STORE = os.environ.get("BUN_ENGINE_HF") or ROOT + "/models/hf"
UNSLOTH = "unsloth/Qwen4-35B-A3B-GGUF"
USUAL = "UD-IQ3_XXS"  # the build this project is made for
PINNED = UNSLOTH + "/tree/" + qwen4_files.REVISION  # the link of Unsloth's files as this project keeps them; without "/tree/..." a link takes the newest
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
        with hf_login.urlopen(url, timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        die(hf_login.why(e.code, e.headers, repo))
    except (OSError, ValueError) as e:
        die("Hugging Face does not answer: %s" % getattr(e, "reason", e))


def first_value(data):
    """the architecture out of the first bytes of a GGUF file, "" if it is not among them. It is the first entry of nearly every file"""
    plain = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}  # bytes of the types that are one number
    try:
        magic, _, _, entries = struct.unpack_from("<4sIQQ", data)
        at = 24
        for _ in range(entries if magic == b"GGUF" else 0):
            size, = struct.unpack_from("<Q", data, at)
            key, at = data[at + 8:at + 8 + size], at + 8 + size
            kind, = struct.unpack_from("<I", data, at)
            at += 4
            if kind == 8:
                size, = struct.unpack_from("<Q", data, at)
                if key == b"general.architecture" and at + 8 + size <= len(data):
                    return data[at + 8:at + 8 + size].decode(errors="replace")
                at += 8 + size
            elif kind in plain:
                at += plain[kind]
            else:  # a list: what comes before it is all that this looks at
                break
    except struct.error:
        pass
    return ""


def architecture(repo, commit, got, every):
    """what kind of model it is. Hugging Face does not say it for every repository; then the beginning of the file does, and if that cannot be read, its name"""
    said = (got.get("gguf") or {}).get("architecture")
    if said or not every:
        return said or ""
    path = every[0]["files"][0]["path"]
    try:
        url = "%s/%s/resolve/%s/%s" % (SITE, repo, commit, urllib.parse.quote(path))
        with hf_login.urlopen(url, {"Range": "bytes=0-65535"}, 30) as r:
            said = first_value(r.read(65536))
    except (OSError, http.client.HTTPException):
        said = ""
    return said or (QWEN4 if re.search(r"qwen4-35b-a3b", path, re.I) else "")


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


def home(repo, b):
    """(the folder of a build, the word for "--model" that starts it from there)"""
    first = os.path.basename(b["files"][0]["path"])
    if repo == UNSLOTH:
        return place(repo, b["name"]), b["name"]
    name = next((n for n, f in qwen4_files.FILES.items() if first == qwen4_files.NAME % (f[0], 1) and repo == qwen4_files.source(n)[0]), None)
    if name:  # where "download abliterated" puts it, and where a second PC looks for it
        return qwen4_files.folder(name), name
    return place(repo, b["name"]), place(repo, b["name"]) + "/" + first


def free(folder):
    """bytes that are free where a folder is, or will be"""
    if os.environ.get("BUN_ENGINE_FREE_GIB"):  # the checks: another PC's disk
        return float(os.environ["BUN_ENGINE_FREE_GIB"]) * 2**30
    while not os.path.isdir(folder):
        folder = os.path.dirname(folder)
    return shutil.disk_usage(folder).free


def written(path):
    """bytes of a file that are on the disk; a running download leaves holes, or is still called .part"""
    path = path if os.path.exists(path) else path + ".part"
    try:
        return min(os.stat(path).st_blocks * 512, os.path.getsize(path))
    except OSError:
        return 0


def replaced(file, f):
    """is a whole file here that has another size than the one there now? Unsloth did that to the Qwen4 files on 29 December 2026"""
    return qwen4_files.whole(file) and not os.path.islink(file) and os.path.getsize(file) != f["bytes"] > 0


def look(link):
    """{"repo", "commit", "architecture", "qwen4", "login", "free", "builds": [{"name", "model": the word for --model, "bytes", "fetch": bytes still missing here, "here",
    "newer": here, but its maker has another version now, "best"}]}"""
    repo, revision, path, wanted = parse(link)
    got = ask(repo, revision)
    every = builds(got.get("siblings") or [])
    arch = architecture(repo, got.get("sha") or revision, got, every)
    out = [b for b in every if not path or any(f["path"] == path or f["path"].startswith(path + "/") for f in b["files"])]
    if wanted:
        out = [b for b in out if b["name"].lower() == wanted.lower()] or out
    table = table_here()
    for b in out:
        folder, b["model"] = home(repo, b)
        there = [folder + "/" + os.path.basename(f["path"]) for f in b["files"]]
        b["bytes"] = sum(f["bytes"] for f in b["files"])
        lacks = arch == QWEN4 and b["parts"] == 2 and len(b["files"]) == 1  # only the first part: the table is Unsloth's
        b["table"] = lacks
        b["bytes"] += qwen4_files.TABLE[2] if lacks else 0
        b["fetch"] = sum(max(f["bytes"] - written(t), 0) for f, t in zip(b["files"], there) if not qwen4_files.whole(t) and not (table and f["sha256"] == qwen4_files.TABLE[3]))
        b["fetch"] += qwen4_files.TABLE[2] if lacks and not table else 0
        b["here"] = all(qwen4_files.whole(t) for t in there) and (not lacks or os.path.exists(there[0].replace("-00001-of-", "-00002-of-")))
        b["newer"] = b["here"] and any(replaced(t, f) for f, t in zip(b["files"], there))  # its maker has changed the file since
        b["fetch"] = sum(f["bytes"] for f, t in zip(b["files"], there) if replaced(t, f)) if b["here"] else b["fetch"]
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


def far(now, size, speed, file):
    """how far a download is, in the form that a job reads (cli_jobs.py)"""
    print("\r[%.2f/%.2f GB%s] %s   " % (now / 1e9, size / 1e9, ", about %d min left" % ((size - now) / speed / 60 + 1) if speed > 0 else "", os.path.basename(file)), end="", flush=True)


def fetch_plain(url, file, size=0):
    """one file without aria2c, over one connection: goes on where a stopped download was, and tries again when the line breaks"""
    part, fails, began, looked = file + ".part", 0, time.time(), 0
    first = have = os.path.getsize(part) if os.path.exists(part) else 0
    while not size or have < size:
        before = have
        try:
            with hf_login.urlopen(url, {"Range": "bytes=%d-" % have}) as r:
                if r.status != 206:  # this server only sends whole files
                    have = 0
                size = size or have + int(r.headers.get("Content-Length") or 0)
                with open(part, "r+b" if have else "wb") as f:
                    f.seek(have)
                    while block := r.read(1 << 20):
                        f.write(block)
                        have += len(block)
                        if time.time() - looked > 2:
                            looked = time.time()
                            far(have, size, max(have - first, 0) / max(looked - began, 1), file)
            if have >= size:
                break
        except urllib.error.HTTPError as e:
            if e.code == 416 and have:  # nothing is left to send
                break
            if e.code < 500 and e.code != 429:
                die(hf_login.why(e.code, e.headers, "/".join(urllib.parse.urlsplit(url).path.split("/")[1:3])))
        except (OSError, http.client.HTTPException):
            pass
        fails = 0 if have > before else fails + 1
        if fails > 6:
            die("the download stopped, Hugging Face does not answer any more. The same command goes on from here")
        time.sleep(min(2 ** fails, 30) * float(os.environ.get("BUN_ENGINE_LOOK", 2)) / 2)
    far(have, size, 0, file)
    print(flush=True)
    os.replace(part, file)


def fetch(url, file, size, login=False):
    """one file with aria2c, which goes on where a stopped download was; says how far it is. Without aria2c: fetch_plain.
    login: it wants the user's token, which aria2c would show in the process list and send on to other servers"""
    if login or not shutil.which("aria2c") or os.path.exists(file + ".part"):
        print("note    : " + ("this one wants your login: over one connection" if login else "without aria2c, over one connection; with it downloads are faster"), flush=True)
        return fetch_plain(url, file, size)
    command = ["aria2c", "-x16", "-s16", "-k4M", "--file-allocation=none", "--console-log-level=error", "--summary-interval=0", "--show-console-readout=false",
               "--auto-file-renaming=false", "--continue=true", "-d", os.path.dirname(file), "-o", os.path.basename(file), url]
    p, began, first = subprocess.Popen(command, stdin=subprocess.DEVNULL), time.time(), written(file)
    try:
        while p.poll() is None:
            now, took = written(file), time.time() - began
            speed = (now - first) / took if took > 4 else 0
            far(now, size, speed, file)
            time.sleep(float(os.environ.get("BUN_ENGINE_LOOK", 2)))
    finally:
        if p.poll() is None:
            p.terminate()
            p.wait()
        print(flush=True)
    if p.returncode:
        die("the download stopped (aria2c, code %d). The same command goes on from here" % p.returncode)


def verify(file, size, sha, fetched):
    """ends if FILE has not this size and SHA-256. fetched: by this run, then it is put aside; else it was here before and stays as it is"""
    real = os.path.getsize(file)
    if real == size:
        print("checking: " + os.path.basename(file), flush=True)
        if qwen4_files.sha256(file) == sha:
            return print("checksum ok: " + os.path.basename(file), flush=True)
    wrong = "it has %d bytes instead of %d" % (real, size) if real != size else "wrong checksum (SHA-256)"
    if fetched:
        os.replace(file, file + ".wrong")  # so that nothing starts it
        die("%s: the download is not the expected file, %s. It is now called %s.wrong; delete it and run the command again" % (file, wrong, file))
    die("%s is not the file that \"download\" keeps: %s. It was not changed. It may be Unsloth's newer or older one, damaged, or changed by \"heads off\" "
        "(\"heads on\" undoes that). To replace it, move it away and run the command again" % (file, wrong))


def pinned(quant, verify_only=False, top=None):
    """"bun-engine download UD-...": Unsloth's quant at the revision that qwen4_files keeps, checked by size and SHA-256. A file that is here is never written over.
    top: the folder of the quants' folders, if not the usual one"""
    size, sha = qwen4_files.QUANTS[quant]
    folder = "%s/%s" % (top, quant) if top else place(UNSLOTH, quant)
    first, second = (folder + "/" + qwen4_files.NAME % (quant, n) for n in (1, 2))
    base = "%s/%s/resolve/%s/" % (SITE, UNSLOTH, qwen4_files.REVISION)
    _, table_path, table_size, table_sha = qwen4_files.TABLE
    if os.path.islink(second) and not os.path.exists(second):  # a link to a table that is gone
        os.remove(second)
    table = None if os.path.exists(second) else table_here()
    fetched = not qwen4_files.whole(first)
    if verify_only:
        for file in (first, second):
            if not qwen4_files.whole(file):
                die("no such file, or only a part of it: %s (bin/bun-engine download %s fetches it)" % (file, quant))
    else:
        os.makedirs(folder, exist_ok=True)
        need = (max(size - written(first), 0) if fetched else 0) + (0 if os.path.exists(second) or table else table_size)
        if need > free(folder):
            die("%s needs %.1f GB more in %s, only %.1f GB are free there" % (quant, need / 1e9, folder, free(folder) / 1e9))
    if fetched:
        fetch(base + "%s/%s" % (quant, os.path.basename(first)), first, size)
    verify(first, size, sha, fetched)
    if os.path.exists(second):
        own = qwen4_files.BANTAM + "/models/unsloth/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"  # made by Bantam's script, with another header
        if not (os.path.exists(own) and os.path.samefile(own, second)):
            verify(second, table_size, table_sha, False)
    elif table:
        qwen4_files.link(table, second)
        print("n-gram table: the one that is here already, %s" % table, flush=True)
    else:  # under its own name until it is checked, so that a stopped download is found again
        got = folder + "/" + os.path.basename(table_path)
        new = not qwen4_files.whole(got)
        if new:
            fetch(base + table_path, got, table_size)
        verify(got, table_size, table_sha, new)
        os.replace(got, second)
    print("ready   : bin/bun-engine start qwen --model %s" % quant)
    return first


def add_part(f, repo, commit, folder, table, new=False, login=False):
    """one part of a build: linked if it is the n-gram table that is here already, else fetched and checked. A whole file of another size is an earlier version:
    it stays, or with NEW the one of today takes its place once it is here and checked. Never goes on writing at its end"""
    file = folder + "/" + os.path.basename(f["path"])
    if os.path.islink(file) and not os.path.exists(file):  # a link to a table that is gone
        os.remove(file)
    old = replaced(file, f)
    if qwen4_files.whole(file) and not (old and new):
        return print("here    : %s%s" % (os.path.basename(file), ", %.2f GB. Its maker has another version now, %.2f GB. To replace it: the same command with --new" % (
            os.path.getsize(file) / 1e9, f["bytes"] / 1e9) if old else ""), flush=True)
    to = file
    if old:
        file += ".new"
    if table and f["sha256"] == qwen4_files.TABLE[3]:
        qwen4_files.link(table, file)
        return print("n-gram table: the one that is here already, %s" % table, flush=True)
    fetch("%s/%s/resolve/%s/%s" % (SITE, repo, commit, urllib.parse.quote(f["path"])), file, f["bytes"], login)
    if f["sha256"]:
        print("checking: " + os.path.basename(file), flush=True)
        if qwen4_files.sha256(file) != f["sha256"]:
            os.replace(file, file + ".wrong")  # so that nothing starts it
            die("wrong checksum: the file is now called %s.wrong. Delete it and download it again" % file)
        print("checksum ok: " + os.path.basename(file), flush=True)
    if old:
        os.replace(file, to)
        print("replaced: the earlier version of it. What still runs with that one keeps it until it is started again", flush=True)


def get(link, name="", new=False):
    """fetches a build; returns its first file. new: also where an earlier version of it is here"""
    found = look(link)
    b = pick(found, name)
    repo, (folder, word) = found["repo"], home(found["repo"], b)
    if repo == UNSLOTH and found["commit"] == qwen4_files.REVISION and b["name"] in qwen4_files.QUANTS:  # the kept files: our numbers count, not the site's
        b["files"][0]["bytes"], b["files"][0]["sha256"] = qwen4_files.QUANTS[b["name"]]
    if found["login"] and b["files"]:  # its owner wants terms accepted: with the user's own token, or a plain word on what is missing
        if hf_login.origin(SITE) != hf_login.origin(hf_login.SITE):
            die("%s wants your login, and your token goes to huggingface.co only: unset HF_ENDPOINT" % repo)
        reason = hf_login.refused(repo, b["files"][0]["path"], found["commit"])
        if reason:
            die(reason)
    if b["fetch"] > found["free"] and (new or not b["newer"]):
        die("%s needs %.1f GB more in %s, only %.1f GB are free there" % (b["name"], b["fetch"] / 1e9, folder, found["free"] / 1e9))
    if len(b["files"]) < b["parts"] and not b["table"]:
        die("%s has only %d of its %d parts there" % (b["name"], len(b["files"]), b["parts"]))
    os.makedirs(folder, exist_ok=True)
    first = folder + "/" + os.path.basename(b["files"][0]["path"])
    if word == first:  # written before the download, so that a stopped one is on the list too
        with open(folder + "/" + NOTE, "w") as f:
            json.dump({"repo": repo, "commit": found["commit"], "name": b["name"], "architecture": found["architecture"], "first": os.path.basename(first), "bytes": b["bytes"]}, f, indent=1)
    for f in b["files"]:
        add_part(f, repo, found["commit"], folder, table_here(), new, found["login"])
    if b["table"]:
        source, path, size, sha = qwen4_files.TABLE
        second = first.replace("-00001-of-", "-00002-of-")
        if not os.path.exists(second):
            table = table_here()
            if not table:  # fetched under its own name, so that a stopped download is found again
                add_part({"path": path, "bytes": size, "sha256": sha}, source, qwen4_files.REVISION, folder, None)
                os.replace(folder + "/" + os.path.basename(path), second)
            else:
                add_part({"path": os.path.basename(second), "bytes": size, "sha256": sha}, source, qwen4_files.REVISION, folder, table)
    if found["qwen4"]:
        print("ready   : bin/bun-engine start qwen --model %s" % word)
    else:
        print("ready   : %s\nnote    : it is no Qwen4 but \"%s\". To try it on llama.cpp: bin/bun-engine start %s" % (first, found["architecture"] or "unknown", first))
    return first


def elsewhere():
    """first parts of Qwen4 files in the other folders where "start" looks for them (launchlib.model_places). Looked up once a minute: "status" asks
    every two seconds, and such a folder can hold a lot"""
    note = (os.environ.get("BUN_ENGINE_STATE") or ROOT + "/runs/cli") + "/models-elsewhere.json"
    places = [p for p in model_places() if os.path.realpath(p) not in (ROOT, ROOT + "/models", os.path.realpath(os.path.dirname(place(UNSLOTH, "x"))))]
    try:
        with open(note) as f:
            known = json.load(f)
        if time.time() - known["time"] < 60 and known["places"] == places:
            return known["files"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    found = []
    for top in places:
        for folder, inside, files in os.walk(top):  # Hugging Face's cache: hub/models--OWNER--REPO/snapshots/COMMIT/UD-IQ3_XXS
            deep = os.path.relpath(folder, top).count(os.sep)
            inside[:] = [d for d in inside if deep < 5 and not d.startswith(".") and d not in ("node_modules", "target", "blobs")]
            found += [folder + "/" + f for f in files if re.fullmatch(r"Qwen4-35B-A3B-.+-00001-of-00002\.gguf", f)]
    try:
        os.makedirs(os.path.dirname(note), exist_ok=True)
        with open(note, "w") as f:
            json.dump({"time": time.time(), "places": places, "files": sorted(found)}, f)
    except OSError:
        pass
    return sorted(found)


def here():
    """the Qwen4 files on this PC: [{"name", "model": the word for --model, "bytes", "whole", "from", "qwen4", "link", "file": what "get" takes to go on}]"""
    out, seen = [], set()

    def add(name, model, first, source, qwen4=True, link="", file="", arch=""):
        if os.path.realpath(first) in seen or not os.path.isfile(first):
            return
        seen.add(os.path.realpath(first))
        parts = glob.glob(glob.escape(first).replace("-00001-of-", "-0*-of-"))
        out.append({"name": name, "model": model, "bytes": sum(os.path.getsize(p) for p in parts if os.path.isfile(p)), "from": source, "qwen4": qwen4, "link": link, "file": file, "arch": arch,
                    "whole": all(qwen4_files.whole(p) for p in parts) and (len(parts) > 1 or "-00001-of-" not in first)})

    usual = os.path.dirname(place(UNSLOTH, "x"))
    known = {f[0]: name for name, f in qwen4_files.FILES.items()}
    quant = lambda first: os.path.basename(first)[len("Qwen4-35B-A3B-"):-len("-00001-of-00002.gguf")]
    for folder in dict.fromkeys((usual, ROOT + "/models/qwen4-abliterated", ROOT + "/models/qwen4-gsq-rco")):
        for first in sorted(glob.glob(glob.escape(folder) + "/**/" + qwen4_files.NAME % ("*", 1), recursive=True)):
            q = quant(first)
            if q in known:
                repo, _, maker = qwen4_files.source(known[q])
                add(known[q], known[q] if os.path.dirname(first) == qwen4_files.folder(known[q]) else first, first, maker, link=repo, file=os.path.basename(first))
            else:
                add(q, q, first, "Unsloth", link=PINNED if q in qwen4_files.QUANTS else UNSLOTH, file=q)  # "Go on" must not mix two versions
    for note in sorted(glob.glob(glob.escape(STORE) + "/*/*/" + NOTE)):
        try:
            with open(note) as f:
                n = json.load(f)
            add(n["name"], os.path.dirname(note) + "/" + n["first"], os.path.dirname(note) + "/" + n["first"], n["repo"], n["architecture"] == QWEN4, n["repo"], n["first"], n["architecture"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
    for first in elsewhere():
        add(known.get(quant(first), quant(first)), first, first, os.path.dirname(first))
    return out


def offers():
    """Qwen4 files that the page offers without a link: [{"name", "model", "bytes" with the n-gram table, "about", "link", "file"}]"""
    out = [{"name": USUAL, "model": USUAL, "bytes": qwen4_files.QUANTS[USUAL][0] + qwen4_files.TABLE[2], "about": "Unsloth, made for small cards", "link": PINNED, "file": USUAL}]
    about = {"abliterated": "refuses less, 3 bits", "abliterated-iq3s": "refuses less, 3 bits, larger", "abliterated-iq2s": "refuses less, 2 bits",
             "gsq-rco": "weights unchanged, 3 bits"}
    return out + [{"name": n, "model": n, "bytes": size + qwen4_files.TABLE[2], "about": "%s, %s" % (qwen4_files.source(n)[2], about.get(n, q)),
                   "link": qwen4_files.source(n)[0], "file": qwen4_files.NAME % (q, 1)} for n, (q, size, _) in qwen4_files.FILES.items()]


def show(link, as_json=False):
    """"bun-engine hf LINK" """
    found = look(link)
    if as_json:
        return print(json.dumps(found))
    print("model   : %s   (%s)" % (found["repo"], "Qwen4, runs with \"start qwen\"" if found["qwen4"] else "architecture %s, no Qwen4" % (found["architecture"] or "unknown")))
    for b in found["builds"]:
        print("%-34s %6.1f GB   %s" % (b["name"], b["bytes"] / 1e9, "here" if b["here"] else "%.1f GB to fetch" % (b["fetch"] / 1e9)))
    print("free    : %.0f GB\nfetch   : bin/bun-engine get %s --file NAME" % (found["free"] / 1e9, found["repo"]) if found["builds"] else "no GGUF file there")
