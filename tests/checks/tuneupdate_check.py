#!/usr/bin/env python3
"""bin/bun-engine tuneupdate (scripts/launchers/tuneupdate.py, scripts/tools/tune_values.py): which values are taken, which are refused, and "back".
The measurements and the values file are stand-ins, nvidia-smi too: no engine is started. No GPU, no model."""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TMP = tempfile.mkdtemp(prefix="tuneupdate-")
STATE, RUSTING = TMP + "/cli", TMP + "/rusting"
os.environ.update(BUN_ENGINE_STATE=STATE, RUSTING_DIR=RUSTING, BUN_ENGINE_AUTOUPDATE="0", PATH=TMP + "/bin:" + os.environ["PATH"])
for name in ("QUANT_NAME", "RUSTING_MODEL", "STRATA_MOE_PREFETCH"):
    os.environ.pop(name, None)
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401
import tune_values  # noqa: E402
import tuneupdate as U  # noqa: E402

CARD = "NVIDIA GeForce GTX 1660"
failed = []


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)))
    if not ok:
        failed.append(name)


def entry(options=None, **other):
    e = {"card": CARD, "vram_mib": [5800, 6400], "ram_gib": [0, 4096], "model": "UD-IQ3_XXS", "engine": U.telemetry.engine_commit(),
         "patches": U.newest_patch(), "options": options or {"--chunk": "1024", "STRATA_MOE_PREFETCH": "1"}, "pcs": 3}
    return dict(e, **other)


def engine(gain=1.2, answers=("same", "same", "same"), error="", raises=None):
    """the stand-in for one start"""
    asked = []

    def measure(a, label, config, ask=False, fill=0):
        if raises:
            raise raises
        if error and config["args"].get("--chunk") == "1024":
            return {"error": error}
        if ask:
            asked.append(label)
            return {"answers": [answers[len(asked) - 1]]}
        speed = gain if config["args"].get("--chunk") == "1024" else 1.0
        return {"gen": 20 * speed, "prompt": 300 * speed}

    return measure


def run(entries, forced=True, held=lambda: "", **how):
    U.fetch = lambda: json.dumps({"format": 1, "entries": entries})
    U.measure = engine(**how)
    U.run(forced=forced, held=held)
    return tune_values.notes().get("note", "")


def start_file():
    try:
        with open(U.START) as f:
            return f.read()
    except OSError:
        return None


def values():
    ok, bad = tune_values.load(json.dumps({"format": 1, "entries": [entry(), entry({"--set": "x"}), entry({"--chunk": "999"}), entry({"STRATA_SK": "4"}),
                                                                   entry({"--chunk": "1024; rm"}), dict(entry(), command="x")]}))
    check("unknown options, values out of range and unknown fields are refused", len(ok) == 1 and len(bad) == 5, bad)
    check("a file of another format is refused", tune_values.load("[]")[0] == [] and tune_values.load("x")[1])
    report = lambda n, chunk: {"id": "%032x" % n, "hardware": {"gpus": [{"name": CARD, "mib": 6144}], "ram_gib": 16},
                               "state": {"model": "UD-IQ3_XXS", "engine": "a" * 12, "patches": 70, "tuned": {"--chunk": chunk, "--boards": "4"}}}
    made = tune_values.generate([report(1, "1024"), report(2, "1024"), report(3, "4096")])["entries"]
    check("too few PCs agree: no entry", made == [], made)
    made = tune_values.generate([report(n, "1024") for n in (1, 2, 3)] + [report(4, "4096")])["entries"]
    check("what three PCs of four have counts, the outlier does not", len(made) == 1 and made[0]["options"] == {"--chunk": "1024"} and made[0]["pcs"] == 4, made)
    check("one PC twice is one PC", tune_values.generate([report(1, "1024")] * 5)["entries"] == [])


def refusals():
    for name, entries, how, word in (
            ("another card", [entry(card="NVIDIA GeForce RTX 3060")], {}, "no recommended values"),
            ("another engine", [entry(engine="0" * 12)], {}, "no recommended values"),
            ("an unknown option", [entry({"--boards": "4"})], {}, "no recommended values"),
            ("other answers", [entry()], {"answers": ("same", "same", "other")}, "answers differ"),
            ("answers that do not repeat", [entry()], {"answers": ("one", "two", "two")}, "does not repeat"),
            ("not faster", [entry()], {"gain": 1.01}, "not faster"),
            ("slower", [entry()], {"gain": 0.8}, "slower"),
            ("values with which it does not start", [entry()], {"error": "out of video memory"}, "does not start"),
            ("a game", [entry()], {"held": lambda: "a game runs"}, "stopped")):
        note = run(entries, **how)
        check("%s: nothing is written" % name, word in note and start_file() is None, note)
    try:
        run([entry()], raises=KeyboardInterrupt())
    except KeyboardInterrupt:
        pass
    check("ended in the middle of a try: nothing is written", start_file() is None)


def taken():
    note = run([entry()])
    text = start_file() or ""
    check("faster with the same answers: taken, your own options still come last", "--chunk 1024" in text and "STRATA_MOE_PREFETCH=1" in text
          and '"$@"' in text, note + text)
    U.back()
    check("back: the file that came with the values is gone", start_file() is None)
    check("values taken back are not tried again by themselves", "tried already" in run([entry()], forced=False) and start_file() is None)
    before = "#!/usr/bin/env bash\n# written by bin/bun-engine rusting tune: before   (card: %s)\n QUANT_NAME=UD-IQ3_XXS exec x rusting run --vram-margin 256 \"$@\"\n" % CARD
    with open(U.START, "w") as f:
        f.write(before)
    run([entry()])
    text = start_file()
    check("what was tuned before stays in the new file", "--vram-margin 256" in text and "--chunk 1024" in text and "QUANT_NAME=UD-IQ3_XXS" in text, text)
    U.back()
    check("back: the earlier file is there again", start_file() == before, start_file())
    os.environ["STRATA_MOE_PREFETCH"] = "0"
    new = U.candidate({"args": {}, "set": {}, "extra": []}, entry()["options"])
    check("a variable that you set yourself is not overruled", new["set"] == {} and new["args"] == {"--chunk": "1024"}, new)
    del os.environ["STRATA_MOE_PREFETCH"]


def command():
    cli = lambda *w: subprocess.run([sys.executable, ROOT + "/bin/bun-engine", "tuneupdate", *w], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
    tune_values.keep(on=False, note="")
    r = cli()
    check("the command: off", r.returncode == 0 and "tuneupdate: off" in r.stdout, r.stdout + r.stderr)
    r = cli("auto")
    check("off: \"auto\" does nothing", r.returncode == 0 and not os.path.exists(STATE + "/job-update.json"), r.stdout + r.stderr)
    r = cli("on")
    check("on", r.returncode == 0 and "tuneupdate: on" in r.stdout, r.stdout + r.stderr)
    cli("off")
    check("off again", not tune_values.info()["on"])


def main():
    for folder in (STATE, RUSTING, TMP + "/bin"):
        os.makedirs(folder)
    with open(TMP + "/bin/nvidia-smi", "w") as f:
        f.write("#!/bin/sh\necho '0, %s, 6144'\n" % CARD)
    os.chmod(TMP + "/bin/nvidia-smi", 0o755)
    values()
    refusals()
    taken()
    command()
    print("\n%d failed" % len(failed) if failed else "\nall passed")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
