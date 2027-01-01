#!/usr/bin/env python3
"""scripts/launchers/qwen4_files.py with made-up files in place of the downloads: where a file goes, the n-gram table beside it, the checksums, the
room on the disk. No network: the fetch() here writes a small file. And that "rusting model NAME" finds what was put there."""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path
import qwen4_files as Q  # noqa: E402

failed = []


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)))
    if not ok:
        failed.append(name)


class Stop(Exception):
    pass


def die(text):
    raise Stop(text)


real = dict(Q.FILES)
check("the files of the model are known, each with a checksum of 64 hex digits", sorted(real) == ["abliterated", "abliterated-iq2s", "abliterated-iq3s", "gsq-rco"]
      and all(len(f[2]) == 64 and set(f[2]) <= set("0123456789abcdef") for f in real.values()) and len(Q.TABLE[3]) == 64, real)
check("the names fit the files of the repository", Q.NAME % (real["abliterated"][0], 1) == "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf"
      and Q.quant("UD-IQ2_S") == "UD-IQ2_S" and Q.asked_as("GSQ-RCO-IQ3_S-abliterated") == "abliterated-iq3s" and Q.asked_as("UD-IQ3_XXS") == "UD-IQ3_XXS")

with tempfile.TemporaryDirectory() as d:
    model, table = b"the model", b"the n-gram table"
    content = {Q.REPO: model, Q.TABLE[0]: table}
    said, fetched = [], []

    def fetch(repo, file, folder, version=None):
        assert repo != Q.TABLE[0] or version == Q.REVISION  # the table comes from the kept revision
        fetched.append(file)
        with open(folder + "/" + os.path.basename(file), "wb") as f:
            f.write(content[repo])

    def get(name, **how):
        said.clear()
        fetched.clear()
        try:
            return Q.download(name, fetch, said.append, die, **how)
        except Stop as e:
            return "stopped: %s" % e

    # this PC, made up: an empty repository, files of a few bytes with their real checksums
    Q.ROOT, Q.BANTAM = d + "/repo", d + "/repo/third_party/bantam"
    Q.FILES = {k: (q, len(model), hashlib.sha256(model).hexdigest()) for k, (q, _, _) in real.items()}
    Q.TABLE = Q.TABLE[:2] + (len(table), hashlib.sha256(table).hexdigest())
    tables = Q.tables
    Q.tables = lambda: [f for f in tables.__globals__["glob"].glob(d + "/repo/**/*", recursive=True) if os.path.isfile(f) and open(f, "rb").read() == table][:1]  # of any size
    os.environ.pop("Q4_MODELS", None)
    folder = d + "/repo/models/qwen4-abliterated"
    first, second = (folder + "/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-0000%d-of-00002.gguf" % i for i in (1, 2))

    got = get("abliterated")
    check("a PC without any of it: the model and the n-gram table are fetched, the table lies beside the model as its second file", got == first and len(fetched) == 2
          and open(first, "rb").read() == model and open(second, "rb").read() == table and sorted(os.listdir(folder)) == sorted(map(os.path.basename, (first, second)))
          and any("checksum ok" in x for x in said) and any("start rusting --model abliterated" in x and "cluster --rusting" in x for x in said), "%s %s %s" % (got, fetched, said))
    got = get("abliterated")
    check("once more: nothing is fetched again", got == first and not fetched, "%s %s" % (got, fetched))
    got = get("abliterated-iq2s")
    other = folder + "/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-abliterated-00002-of-00002.gguf"
    check("another quant: only its model is fetched, the table that is here is linked, as the file itself", len(fetched) == 1 and "IQ2_S" in fetched[0]
          and os.stat(other).st_ino == os.stat(second).st_ino and any("here already" in x for x in said), "%s %s" % (fetched, said))
    open(first + ".aria2", "w").close()
    got = get("abliterated")
    check("a download that was cut off goes on", len(fetched) == 1 and "IQ3_XXS" in fetched[0], fetched)
    os.remove(first + ".aria2")
    os.remove(second)
    os.symlink(d + "/gone", second)
    os.remove(other)
    got = get("abliterated")
    check("a link to a table that is gone is replaced", got == first and open(second, "rb").read() == table and not os.path.islink(second), "%s %s" % (got, fetched))
    with open(first, "wb") as f:
        f.write(b"something else")
    got = get("abliterated")
    check("a file with another checksum is refused, and it says what to do", got.startswith("stopped: wrong checksum: delete " + first) and "SHA256SUMS.txt" in got, got)
    shutil.rmtree(folder)
    usage = shutil.disk_usage
    shutil.disk_usage = lambda path: usage(path)._replace(free=len(model) + 3)
    got = get("abliterated")
    shutil.disk_usage = usage
    check("too little room for the model and the table: said before anything is fetched", got.startswith("stopped: abliterated needs") and not fetched, "%s %s" % (got, fetched))
    got = get("abliterated", verify_only=True)
    check("--verify-only fetches nothing", got.startswith("stopped: no such file") and not fetched, got)

    # the other layout: all quants in one folder of their own (Q4_MODELS), and Bantam's copy of the table
    os.makedirs(Q.BANTAM + "/models/unsloth/engram")
    engram = Q.BANTAM + "/models/unsloth/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"
    with open(engram, "wb") as f:
        f.write(table)
    os.environ["Q4_MODELS"] = d + "/q4"
    got = get("abliterated")
    there = d + "/q4/GSQ-RCO-IQ3_XXS-abliterated/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-0000%d-of-00002.gguf"
    check("with Q4_MODELS the file goes beside the other quants, and Bantam's table is taken", got == there % 1 and len(fetched) == 1
          and os.path.samefile(there % 2, engram), "%s %s" % (got, fetched))
    r = subprocess.run([sys.executable, ROOT + "/scripts/launchers/rusting.py", "model", "abliterated"], capture_output=True, text=True,
                       env=dict(os.environ, RUSTING_DIR=d + "/state", RUSTING_MODEL="/other/file.gguf"))
    check("\"rusting model abliterated\" names that file, also where RUSTING_MODEL names another", r.stdout.strip() == there % 1, r.stdout + r.stderr)
    Q.tables = tables
    check("the tables on a real PC: files of more than 1 GiB only", Q.tables() == [], Q.tables())

print("%d failed" % len(failed))
sys.exit(1 if failed else 0)
