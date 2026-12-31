#!/usr/bin/env python3
"""cluster --rusting takes over what "rusting tune" found on each PC (scripts/launchers/rusting_tuned.py, #116): which settings go where, and that the
start says so. Only the commands are made; nothing is started, no network, no GPU, no model."""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT + "/scripts", ROOT + "/scripts/launchers"]
failed = []


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)))
    if not ok:
        failed.append(name)


FILE = "#!/usr/bin/env bash\n# written by bin/bun-engine rusting tune: x   (card: NVIDIA GeForce %s)   (patches up to 60)\n exec /x/bin/bun-engine rusting run %s \"$@\"\n"
# as issue #116 has it, with two of the kernel settings
GAMING = "--chunk dynamic --mtp 2 --bridge --set STRATA_PF_LEND=0 --set STRATA_LEND_PREFILL=1 --set STRATA_CARD_KV_GROW=1 --set STRATA_ROWS_IQ3=1 --set STRATA_NEW=3"

with tempfile.TemporaryDirectory() as d:
    for k in [k for k in os.environ if k.startswith("STRATA_")]:
        del os.environ[k]
    os.environ.update(RUSTING_DIR=d, POOL_PCS=d + "/pcs.json", RUSTING_RAM_GIB="16", CLUSTER_DOCKER=d + "/docker.json")
    import rusting_cluster as C
    import rusting_tune_tables as T
    import rusting_tuned as R

    with open(T.START, "w") as f:
        f.write(FILE % ("GTX 1660", "--set STRATA_HC_FUSE=0 --set STRATA_MTP_ADAPT=0"))
    os.makedirs(d + "/bin")
    with open(d + "/bin/nvidia-smi", "w") as f:
        f.write("#!/bin/sh\necho \"0, NVIDIA GeForce ${CARD:-GTX 1660}, 6144\"\n")
    os.chmod(d + "/bin/nvidia-smi", 0o755)
    said = lambda card: subprocess.run([sys.executable, ROOT + "/scripts/launchers/rusting_tuned.py"], env=dict(os.environ, PATH=d + "/bin:" + os.environ["PATH"], CARD=card),
                                       stdout=subprocess.PIPE, text=True).stdout
    check("another PC says what was found for its card", said("GTX 1660") == 'tuned=["--set", "STRATA_HC_FUSE=0", "--set", "STRATA_MTP_ADAPT=0"]\n', said("GTX 1660"))
    check("... and nothing if the file is another card's", said("RTX 2060") == "", said("RTX 2060"))

    sources = {"me@gaming": ("NVIDIA GeForce RTX 3060", 12288, GAMING), "me@laptop": ("NVIDIA GeForce RTX 2060", 6144, None)}

    def ask(x):
        card, mib, words = sources[x.other]
        return dict({"model": "/m/" + os.path.basename(C.rusting.model()), "have": "1", "commit": C.commit(), "card": card, "mib": mib, "ram": 16}, **({"tuned": json.dumps(words.split())} if words else {}))

    C.ask = ask

    def commands(*argv):
        a = C.parser(False).parse_args(argv)
        a.more, out = [], io.StringIO()
        with contextlib.redirect_stdout(out):
            p = C.qwen(a, [(0, "NVIDIA GeForce GTX 1660", 6144)])
        return p, p["ssh"][-1], out.getvalue()

    main = ("me@gaming", "--helper", "me@laptop", "--hand-over")
    p, there, out = commands(*main, "--users", "1")
    check("hand-over, one chat: the PC that writes drafts as tuned and lends its buffer", all(x in there for x in (
        "--mtp 2", "--set STRATA_LEND_PREFILL=1", "--set STRATA_CARD_KV_GROW=1", "--set STRATA_ROWS_IQ3=1")), there)
    check("... but not the size of the pieces, nor what nobody checked", "dynamic" not in there and "--chunk 512" in there and "STRATA_PF_LEND" not in there and "STRATA_NEW" not in there
          and "not --chunk dynamic STRATA_PF_LEND=0: all PCs read" in out and "not STRATA_NEW=3: never checked" in out, there + out)
    check("this PC takes its own kernels, no drafts", p["env"].get("STRATA_HC_FUSE") == "0" and "STRATA_MTP_ADAPT" not in p["env"] and "not STRATA_MTP_ADAPT=0: only on the PC that writes" in out, str(p["env"]) + out)
    check("a PC that was never tuned is named", "tuned   : me@laptop: nothing found for its card" in out, out)
    p, there, out = commands(*main)
    check("two chats: only what each PC computes by itself", "--set STRATA_ROWS_IQ3=1" in there and not any(x in there for x in ("--mtp", "--bridge", "LEND_PREFILL")) and "only with --users 1" in out, there + out)
    p, there, out = commands("me@gaming", "--users", "1")
    check("one model over both, one chat: drafts, without --bridge", "--mtp 2" in there and "--bridge" not in there and "not --bridge: does not work" in out, there + out)
    run = there[there.index("rusting run"):].split("'")[0].split()[2:]
    r = subprocess.run([sys.executable, ROOT + "/scripts/launchers/rusting.py", "run", *run, "--dry-run"], env=dict(os.environ, RUSTING_BIN="/bin/true", RUSTING_MODEL=os.path.abspath(__file__),
                       PATH=d + "/bin:" + os.environ["PATH"]), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    check("\"rusting run\" there takes all of these options together", r.returncode == 0 and "--mtp 2" in r.stdout and "STRATA_LEND_PREFILL=1" in r.stdout, r.stdout)
    p, there, out = commands("me@laptop", "--helper", "me@gaming", "--users", "1")
    helper = p["helpers"][0][1][-1]
    check("a helper takes its kernels, not its drafts", "STRATA_ROWS_IQ3=1" in helper and "LEND_PREFILL" not in helper and "--mtp" not in helper and "STRATA_ROWS_IQ3" not in there, helper)
    os.environ["STRATA_HC_FUSE"] = "1"
    p, there, out = commands(*main)
    check("what is set by hand on this PC counts more", "STRATA_HC_FUSE" not in p["env"], p["env"])
    del os.environ["STRATA_HC_FUSE"]
    p, there, out = commands(*main, "--users", "1", "--tuned", "off")
    check("--tuned off: as before", "tuned" not in out and "--mtp" not in there and p["env"].get("STRATA_HC_FUSE") == "1", there + out)
    # "tune --lossy": a PC's start file names the settings with which answers can differ
    sources["me@gaming"] = ("NVIDIA GeForce RTX 3060", 12288, "--set STRATA_SK=4 --set STRATA_ROWS_IQ3=1")
    plain = ask
    C.ask = lambda x: dict(plain(x), **({"lossy": '["STRATA_SK=4"]'} if x.other == "me@gaming" else {}))
    p, there, out = commands("me@gaming", "--users", "1")
    check("a PC's settings of \"tune --lossy\" are taken at a start, which warns, as does the run that writes", "--set STRATA_SK=4" in there
          and "warning : answers can differ from the usual ones (found with --lossy): STRATA_SK=4" in out and "BUN_ENGINE_LOSSY=STRATA_SK=4" in there, there + out)
    os.environ[R.SAME] = "1"
    p, there, out = commands("me@gaming", "--users", "1")
    check("... not in the starts of a \"cluster tune\" without --lossy", "STRATA_SK" not in there and "--set STRATA_ROWS_IQ3=1" in there and "answers can differ" not in out, there + out)
    p, there, out = commands("me@gaming", "--users", "1", "--lossy-set", "STRATA_MMQ=none")
    check("--lossy-set: a switch for every PC, over what its own tuning says, with the warning", "--set STRATA_MMQ=none" in there and p["env"].get("STRATA_MMQ") == "none"
          and "STRATA_MMQ=none" in out.split("warning : ")[-1], there + str(p["env"]) + out)
    del os.environ[R.SAME]
    C.ask = plain
    with open(T.START, "w") as f:
        f.write(FILE.replace("\n exec", "\nBUN_ENGINE_LOSSY='STRATA_SK=4; --tail-skip 6' exec") % ("GTX 1660", "--set STRATA_SK=4 --tail-skip 6 --mtp 1"))
    check("another PC also says which of them change answers", said("GTX 1660").splitlines()[1] == 'lossy=["STRATA_SK=4", "--tail-skip 6"]', said("GTX 1660"))
    words = "--set STRATA_SK=4 --tail-skip 6 --mtp 1 --kv q4 -- --set STRATA_SK=4".split()
    check("taking them out leaves the others and what stands behind --", R.without(words, R.marks_of(T.START)) == "--mtp 1 --kv q4 -- --set STRATA_SK=4".split(), R.without(words, R.marks_of(T.START)))
    tried = {k for group in (T.SWITCHES, T.OURS, T.PROMPTS, T.SYSTEM, T.KERNELS, T.KERNELS_ROUND, T.HOST_KV, T.SEARCH) for x in group for k in x[1]}
    check("every setting named here is one that the tuner tries or \"rusting run\" sets", not (R.EVERY - tried - {x[1] for x in T.SET} - {
        "STRATA_HA_Q8_FAST", "STRATA_QSA_PAR", "STRATA_QSA_TC", "STRATA_CUDA_QSA_GATHER", "STRATA_TURING_I8", "STRATA_GEMM_FMA"}), R.EVERY - tried)
print("rusting_tuned_check: %s" % ("%d failed" % len(failed) if failed else "all passed"))
sys.exit(bool(failed))
