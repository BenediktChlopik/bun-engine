"""Files of Qwen4-35B-A3B that are not Unsloth's quants: where they come from, their checksums, and the n-gram table they need beside them.

"bin/bun-engine download NAME" fetches one, "rusting run --model NAME" and "cluster --rusting OTHER_PC --model NAME" run it (RustingStrata).
A file of this model has two parts: the model itself (-00001-of-00002.gguf) and the n-gram table, which is the same for every build of the
model. RustingStrata takes the table from the file that lies beside the first part as -00002-of-00002.gguf, so that is where it goes:
as a link to a table that is here already, else downloaded (Unsloth's, the smallest).
"""
import glob
import os
import shutil

from file_hash import sha256

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BANTAM = ROOT + "/third_party/bantam"
# NAME: (the quant in the file's name, about so many bytes, SHA-256). From SHA256SUMS.txt of the repository, read on 29 December 2026.
# "abliterated": its maker, SC117, changed a part of the weights so that the model refuses less (Apache 2.0, made from ISTA-DASLab's GSQ-RCO
# files; refusals in his own test of 40 prompts with the IQ3_S file: 5, and 1 with high reasoning effort). The files are his, the answers too.
REPO = "SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF"
FILES = {"abliterated": ("GSQ-RCO-IQ3_XXS-abliterated", 15.54e9, "8c10000e08a4c97def0fdddf0aeda3bb9c801c832eb256d56aee03c0b5e4b4f3"),
         "abliterated-iq3s": ("GSQ-RCO-IQ3_S-abliterated", 16.61e9, "a1f258fcbb23f8e8aa598e2d42a90fb83268501a7403e4d9c245b5c8d96f8cda"),
         "abliterated-iq2s": ("GSQ-RCO-IQ2_S-abliterated", 13.39e9, "e3a5937bda38d3fed42c6897b32abb40c56faf837e9403c5be98881319bd0c38"),
         "gsq-rco": ("GSQ-RCO-IQ3_XXS", 15.54e9, "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033")}
# "gsq-rco": ISTA-DASLab's own file, the weights as its makers quantized them (Apache 2.0), from which SC117's are made. Taken at a fixed revision; its
# size and SHA-256 are what Hugging Face named there on 1 January 2027. Never loaded here
ORIGINAL = ("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "5b8788d17dd22efd7ba0b78c05ac2d02ce35a121")
# The n-gram table in 4 bits (IQ4_NL): the second file of every UD quant up to UD-Q4_K_XL. Size and checksum as third_party/strata records them
TABLE = ("unsloth/Qwen4-35B-A3B-GGUF", "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", 11_520_258_240,
         "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")
NAME = "Qwen4-35B-A3B-%s-0000%d-of-00002.gguf"
# Unsloth replaced most of its quants on 28 December 2026 under the same names (issue #114). "download UD-..." and the page's setup take this
# revision from before, not "main": whether our engines load the newer files is not checked. Size and SHA-256 of each first part at that revision,
# as third_party/strata records them (terminal/data/qwen4-builds.json). The second part is TABLE, the same bytes before and after
# On 1 January 2027 the sizes and SHA-256 here (QUANTS, TABLE at REVISION, FILES and REPO) were all as Hugging Face names them; on "main" only the
# first parts of UD-IQ2_S, UD-IQ2_M and UD-IQ4_XS were still these
REVISION = "252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c"
QUANTS = {"UD-IQ2_XXS": (11_876_524_128, "a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b"),
          "UD-IQ2_S": (14_020_075_616, "b3564a9210e118b22a3062d741ab28a8e1038f6a94ae9b8e0ae3217cb368f8c4"),
          "UD-IQ2_M": (15_092_736_096, "8d1e8959bfc6d8311ddb67caf71b3334fccff0d74550abccf89b92babd1327cd"),
          "UD-Q2_K_XL": (16_161_538_144, "f24fad17c2c44302e95b501338790ab60b71da283e91460c4222a420cf01d406"),
          "UD-IQ3_XXS": (17_214_963_808, "baf836c679dd4613b4a91948a70e9aa7ca7ce4f5195083f9e46b60b6c0cd9f30"),
          "UD-IQ3_S": (18_288_935_008, "f90fbe8b2910dab37fb5302320f68282c760370834011f3b914f07641f02380b"),
          "UD-Q3_K_XL": (19_360_743_520, "8f74f0d5a9dda914c5dc2046249002d529cdbb84155559514921779d68b61810"),
          "UD-IQ4_XS": (20_516_282_464, "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832"),
          "UD-Q4_K_XL": (24_719_106_144, "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6")}


def quant(name):
    """the quant that "--model NAME" means: one of FILES, else NAME itself (an Unsloth quant such as UD-IQ2_S)"""
    return FILES[name][0] if name in FILES else name


def asked_as(q):
    """the NAME for "download" that gives this quant"""
    return next((name for name, f in FILES.items() if f[0] == q), q)


def source(name):
    """(repository, revision of it or None for the newest, who made the file) of one of FILES"""
    return (*ORIGINAL, "ISTA-DASLab") if name == "gsq-rco" else (REPO, None, "SC117")


def folder(name):
    """where the files of NAME go: beside the other quants if Q4_MODELS names their place, else models/qwen4-abliterated (gsq-rco: models/qwen4-gsq-rco)"""
    own = "gsq-rco" if name == "gsq-rco" else "abliterated"
    return "%s/%s" % (os.environ["Q4_MODELS"], quant(name)) if os.environ.get("Q4_MODELS") else ROOT + "/models/qwen4-" + own


def tables():
    """files on this PC that hold the n-gram table: Bantam's own copy, then the second file of any quant"""
    places = [os.environ.get("Q4_MODELS"), BANTAM + "/models/unsloth", ROOT + "/models"]
    found = [BANTAM + "/models/unsloth/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"]
    for place in places:
        found += sorted(glob.glob(glob.escape(place) + "/*/" + NAME % ("*", 2))) if place else []
    found += sorted(glob.glob(glob.escape(os.environ.get("BUN_ENGINE_HF") or ROOT + "/models/hf") + "/*/*/" + NAME % ("*", 2)))  # from a link (hugging_face.py)
    real = [os.path.realpath(f) for f in found if os.path.isfile(f) and os.path.getsize(f) > 1 << 30]  # a link that leads nowhere is no file
    return list(dict.fromkeys(real))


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
    repo, revision, _ = source(name)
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
            fetch(repo, NAME % (q, 1), to, revision)
    if not os.path.isfile(first):
        die("no such file: %s (bin/bun-engine download %s)" % (first, name))
    if sha256(first) != wanted:
        die("wrong checksum: delete %s and download it again. If it is wrong again, its maker has changed the file: see %s" % (first, "https://huggingface.co/" + repo + ("" if revision else "/blob/main/SHA256SUMS.txt")))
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
            fetch(TABLE[0], TABLE[1], to, REVISION)
            got = to + "/" + os.path.basename(TABLE[1])
            if not os.path.isfile(got) or sha256(got) != TABLE[3]:
                die("wrong checksum: delete %s and download it again" % got)
            os.replace(got, second)
            say("n-gram table: Unsloth's in 4 bits, checksum ok")
    say("ready   : bin/bun-engine start rusting --model %s\n          on two PCs, typed on the other one: bin/bun-engine cluster --rusting [USER@]THIS_PC --model %s" % (name, name))
    return first
