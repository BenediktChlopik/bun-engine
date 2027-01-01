#!/usr/bin/env python3
"""Parts of the cluster (one model over several PCs, and the pool in front of it; issue #127) by calling their functions: no server, no engine, no SSH.

usage: python3 tests/checks/cluster_parts_check.py"""
import io
import os
import sys
import urllib.error

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401

import pools_server  # noqa: E402
import rusting_cluster as C  # noqa: E402

failed = []


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)))
    if not ok:
        failed.append(name)


def ready_only_when_loaded():
    asked = []

    def answer(url, timeout=None):
        asked.append(url)
        if isinstance(told, Exception):
            raise told
        return io.BytesIO(told)
    real, C.urllib.request.urlopen = C.urllib.request.urlopen, answer
    try:
        seen = []
        for told in (urllib.error.HTTPError("u", 503, "loading", None, None), b'{"status":"loading"}', b'{"status":"ok","loaded":false}', b"<html>",
                     b'{"status":"ok"}', b"{}"):
            seen.append(C.loaded("http://127.0.0.1:1/v1"))
    finally:
        C.urllib.request.urlopen = real
    check("cluster: \"ready\" only once /health says the model is loaded", seen == [False, False, False, False, True, True]
          and set(asked) == {"http://127.0.0.1:1/health"}, (seen, asked))
    far = type("Far", (), {"state": "ready"})()
    alive = {"split": True, "one": True, "laptop": True, "gone": False, "shared": True}
    ports = {"split": 1, "one": 2, "laptop": (False, "laptop", 3, "", ""), "gone": 4, "shared": 5}
    desk = pools_server.Desk(ports, alive, set(), {"copy": "split"}, {"shared": far}, {"one"}, {}, {"all": ["split", "one"], "big": ["split"]}, None)
    got = desk.loaded()
    check("pool /health: a model that still loads is not ready, nor is its copy or a name for it alone", got == {
        "split": False, "one": True, "laptop": True, "gone": False, "shared": True, "copy": False, "all": True, "big": False}, got)
    check("... while answering() stays: it runs", desk.answering()["split"] and desk.answering()["big"])
    desk.ready.add("split")
    check("... and once the engine said so, it is ready", desk.loaded()["split"] and desk.loaded()["copy"] and desk.loaded()["big"])


ready_only_when_loaded()
sys.exit(1 if failed else 0)
