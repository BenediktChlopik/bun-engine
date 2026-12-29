"""Files of Qwen4-35B-A3B that are not Unsloth's quants: where they come from, their checksums, and the n-gram table they need beside them.

"bin/bun-engine download NAME" fetches one, "rusting run --model NAME" and "cluster --rusting OTHER_PC --model NAME" run it (RustingStrata).
A file of this model has two parts: the model itself (-00001-of-00002.gguf) and the n-gram table, which is the same for every build of the
model. RustingStrata takes the table from the file that lies beside the first part as -00002-of-00002.gguf, so that is where it goes:
as a link to a table that is here already, else downloaded (Unsloth's, the smallest).
"""
import glob
import hashlib
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BANTAM = ROOT + "/third_party/bantam"
# NAME: (the quant in the file's name, about so many bytes, SHA-256). From SHA256SUMS.txt of the repository, read on 29 December 2026.
# "abliterated": its maker, SC117, changed a part of the weights so that the model refuses less (Apache 2.0, made from ISTA-DASLab's GSQ-RCO
# files; refusals in his own test of 40 prompts with the IQ3_S file: 5, and 1 with high reasoning effort). The files are his, the answers too.
REPO = "SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF"
FILES = {"abliterated": ("GSQ-RCO-IQ3_XXS-abliterated", 15.54e9, "8c10000e08a4c97def0fdddf0aeda3bb9c801c832eb256d56aee03c0b5e4b4f3"),
         "abliterated-iq3s": ("GSQ-RCO-IQ3_S-abliterated", 16.61e9, "a1f258fcbb23f8e8aa598e2d42a90fb83268501a7403e4d9c245b5c8d96f8cda"),
         "abliterated-iq2s": ("GSQ-RCO-IQ2_S-abliterated", 13.39e9, "e3a5937bda38d3fed42c6897b32abb40c56faf837e9403c5be98881319bd0c38")}
# The n-gram table in 4 bits (IQ4_NL): the second file of every UD quant up to UD-Q4_K_XL. Size and checksum as third_party/strata records them
TABLE = ("unsloth/Qwen4-35B-A3B-GGUF", "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", 11_520_258_240,
         "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")
NAME = "Qwen4-35B-A3B-%s-0000%d-of-00002.gguf"


def quant(name):
    """the quant that "--model NAME" means: one of FILES, else NAME itself (an Unsloth quant such as UD-IQ2_S)"""
    return FILES[name][0] if name in FILES else name


def asked_as(q):
    """the NAME for "download" that gives this quant"""
    return next((name for name, f in FILES.items() if f[0] == q), q)


def folder(name):
    """where the files of NAME go: beside the other quants if Q4_MODELS names their place, else models/qwen4-abliterated"""
    return "%s/%s" % (os.environ["Q4_MODELS"], quant(name)) if os.environ.get("Q4_MODELS") else ROOT + "/models/qwen4-abliterated"


def tables():
    """files on this PC that hold the n-gram table: Bantam's own copy, then the second file of any quant"""
    places = [os.environ.get("Q4_MODELS"), BANTAM + "/models/unsloth", ROOT + "/models"]
    found = [BANTAM + "/models/unsloth/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"]
    for place in places:
        found += sorted(glob.glob(glob.escape(place) + "/*/" + NAME % ("*", 2))) if place else []
    found += sorted(glob.glob(glob.escape(os.environ.get("BUN_ENGINE_HF") or ROOT + "/models/hf") + "/*/*/" + NAME % ("*", 2)))  # from a link (hugging_face.py)
    real = [os.path.realpath(f) for f in found if os.path.isfile(f) and os.path.getsize(f) > 1 << 30]  # a link that leads nowhere is no file
    return list(dict.fromkeys(real))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def whole(path):
    """is the file there and not a download that was cut off?"""
    return os.path.isfile(path) and not os.path.exists(path + ".aria2")


def link(table, second):
    """puts a table that is here already beside a first part: a hard link where it can be one, because then the folder holds the file itself, also for
    another PC that mounts it"""
    try:
        os.link(table, second)
    except OSError:
        os.symlink(table, second)


def download(name, fetch, say, die, verify_only=False):
    """fetch(repository, file in it, folder): one file from Hugging Face.   verify_only: nothing is fetched, what is there is checked"""
    q, size, wanted = FILES[name]
    to = folder(name)
    first, second = to + "/" + NAME % (q, 1), to + "/" + NAME % (q, 2)
    have = tables()
    if not verify_only:
        os.makedirs(to, exist_ok=True)
        need = (0 if whole(first) else size - (os.path.getsize(first) if os.path.isfile(first) else 0)) + (0 if os.path.exists(second) or have else TABLE[2])
        free = float(os.environ["BUN_ENGINE_FREE_GIB"]) * 2**30 if os.environ.get("BUN_ENGINE_FREE_GIB") else shutil.disk_usage(to).free  # the tests: another PC's disk
        if need > free:
            die("%s needs %.1f GB more in %s, only %.1f GB are free there" % (name, need / 1e9, to, free / 1e9))
        if not whole(first):
            fetch(REPO, NAME % (q, 1), to)
    if not os.path.isfile(first):
        die("no such file: %s (bin/bun-engine download %s)" % (first, name))
    if sha256(first) != wanted:
        die("wrong checksum: delete %s and download it again. If it is wrong again, its maker has changed the file: see %s/blob/main/SHA256SUMS.txt" % (first, "https://huggingface.co/" + REPO))
    say("checksum ok: " + first)
    if os.path.islink(second) and not os.path.exists(second):  # a link to a table that is gone
        os.remove(second)
    if not os.path.exists(second):
        if have:
            link(have[0], second)
            say("n-gram table: the one that is here already, %s" % have[0])
        elif verify_only:
            die("no n-gram table beside it: %s (bin/bun-engine download %s fetches it, 11.5 GB)" % (second, name))
        else:
            fetch(TABLE[0], TABLE[1], to)
            got = to + "/" + os.path.basename(TABLE[1])
            if not os.path.isfile(got) or sha256(got) != TABLE[3]:
                die("wrong checksum: delete %s and download it again" % got)
            os.replace(got, second)
            say("n-gram table: Unsloth's in 4 bits, checksum ok")
    say("ready   : bin/bun-engine start rusting --model %s\n          on two PCs, typed on the other one: bin/bun-engine cluster --rusting [USER@]THIS_PC --model %s" % (name, name))
    return first
