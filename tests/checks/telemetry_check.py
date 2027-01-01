#!/usr/bin/env python3
"""bin/bun-engine telemetry (scripts/tools/telemetry.py): off unless switched on, and a package holds nothing of the made-up secrets in made-up logs.
No GPU, no model; nvidia-smi is a stand-in."""
import json
import os
import subprocess
import sys
import tarfile
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TMP = tempfile.mkdtemp(prefix="telemetry-")
STATE, RUSTING = TMP + "/cli", TMP + "/rusting"
os.environ.update(BUN_ENGINE_STATE=STATE, RUSTING_DIR=RUSTING, BUN_ENGINE_AUTOUPDATE="0", BUN_ENGINE_BUILD_TIMES=TMP + "/build-times.jsonl",
                  PATH=TMP + "/bin:" + os.environ["PATH"])
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401
import telemetry  # noqa: E402

LOG = """phone : https://192.168.1.5:8443/#SECRETKEY
[12:00:01] request 1: done: key=anna model=/home/anna/private.gguf prompt=1000 tok (900 cached) -> 300 tok in 8.00 s, decode 37.5 tok/s, prefill 200.0 tok/s, experts 68% on the card, finish=stop
user said: SECRETCHAT about 2001:db8::1 on annas-pc
thread 'main' panicked at /home/anna/.cargo/registry/src/index.crates.io-1/dep-1.0/src/lib.rs:12:5: SECRETPANIC
warning : without anna@gaming: no route to host 8.8.8.8
the client left: 10 of 200 prompt tokens read
Error: CUDA_ERROR_OUT_OF_MEMORY while reading /home/anna/file.txt
   Compiling serde v1.0.1 (/home/anna/serde)
"""
SECRETS = ("SECRET", "anna", "192.168", "8.8.8.8", "2001:db8", "/home/", "gaming", "private", "MyModel")
failed = []


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)))
    if not ok:
        failed.append(name)


def cli(*words):
    return subprocess.run([sys.executable, ROOT + "/bin/bun-engine", *words], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)


def contents(path):
    with tarfile.open(path) as tar:
        return {m.name: (m, tar.extractfile(m).read().decode()) for m in tar.getmembers()}


def setup():
    for folder in (STATE, RUSTING, TMP + "/bin"):
        os.makedirs(folder)
    with open(TMP + "/bin/nvidia-smi", "w") as f:
        f.write("#!/bin/sh\nexit 1\n")
    os.chmod(TMP + "/bin/nvidia-smi", 0o755)
    for name in ("qwen.log", "pool-MyModel.log", "web.log"):
        with open(STATE + "/" + name, "w") as f:
            f.write(LOG)


def main():
    setup()
    r = cli("telemetry")
    check("both switches are off by themselves", r.returncode == 0 and "metrics: off" in r.stdout and "logs   : off" in r.stdout, r.stdout + r.stderr)
    r = cli("telemetry", "export")
    check("switched off, nothing is written", r.returncode != 0 and not os.path.exists(STATE + "/telemetry"), r.stdout + r.stderr)
    telemetry.keep_before_overwrite("qwen", STATE + "/qwen.log")
    check("switched off, nothing is kept of a log", not os.path.exists(telemetry.HISTORY))
    r = cli("telemetry", "metrics", "on")
    path = telemetry.export(["qwen"])
    got = contents(path)
    check("only metrics: no log lines", r.returncode == 0 and list(got) == ["telemetry/metrics.json"], list(got))
    telemetry.keep_before_overwrite("qwen", STATE + "/qwen.log")
    cli("telemetry", "logs", "on")
    r = cli("telemetry", "export")
    written = r.stdout.split("written : ")[-1].split("\n")[0]
    got = contents(written)
    everything = "".join(text for _, text in got.values()) + cli("telemetry", "show").stdout
    check("no secret of the logs is in the package or the preview", r.returncode == 0 and not [s for s in SECRETS if s in everything], [s for s in SECRETS if s in everything])
    metrics = json.loads(got["telemetry/metrics.json"][1])
    made = subprocess.run([sys.executable, ROOT + "/scripts/tools/tune_values.py", written, TMP + "/none.tar.gz"], capture_output=True, text=True)
    check("the values file is made from packages; one PC alone gives no entry", made.returncode == 0 and json.loads(made.stdout)["entries"] == [], made.stderr)
    numbers = metrics["logs"]["qwen"]
    check("the numbers of a request are there", numbers["requests"][0]["prompt"] == 1000 and numbers["requests"][0]["experts_on_card_pct"] == 68
          and numbers["requests"][0]["finish"] == "stop" and numbers["client_left"] == 1 and numbers["panics"] == ["src/lib.rs:12:5"]
          and numbers["faults"] == {"CUDA_ERROR_OUT_OF_MEMORY": 1, "a helper was left out": 1}, numbers)
    check("the log kept before a start is there, pool models have no names", metrics["earlier_starts"][0]["server"] == "qwen" and "pool-model-1" in metrics["logs"]
          and "web" not in metrics["logs"] and "telemetry/logs/qwen.log" in got, list(got))
    check("no user or group names in the package", all(m.uname == "" and m.gname == "" and m.uid == 0 for m, _ in got.values()))
    r = cli("status", "--json")
    state = json.loads(r.stdout)
    check("status says the switches", state["telemetry metrics"]["on"] and state["telemetry logs"]["on"] and not state["tuneupdate"]["on"], r.stderr)
    cli("telemetry", "metrics", "off")
    cli("telemetry", "logs", "off")
    check("switched off again, nothing is exported", telemetry.export(["qwen"]) is None)
    print("\n%d failed" % len(failed) if failed else "\nall passed")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
