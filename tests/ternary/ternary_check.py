#!/usr/bin/env python3
"""Checks scripts/launchers/ternary.py on tiny made-up GGUF files and a stub hub. No network, no model, no build needed.
usage: python3 tests/ternary/ternary_check.py"""
import contextlib
import hashlib
import io
import os
import struct
import sys
import tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path
import ternary  # noqa: E402


def s(x):
    return struct.pack("<Q", len(x)) + x.encode()


def gguf(kv, types, data=b"\x01\x02\x03\x04" * 8):
    out = b"GGUF" + struct.pack("<IQQ", 3, len(types), len(kv))
    for k, v in kv:
        out += s(k) + (struct.pack("<I", 8) + s(v) if isinstance(v, str) else struct.pack("<II", 4, v))
    for i, t in enumerate(types):
        out += s("t%d" % i) + struct.pack("<IQIQ", 1, 128, t, i * 32)
    return out + bytes(-len(out) % 32) + data


def put(path, blob):
    with open(path, "wb") as f:
        f.write(blob)
    return path


def verdict(path):
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        ok = ternary.check(path)
    return ok, text.getvalue()


def main():
    with tempfile.TemporaryDirectory() as d:
        base = [("general.architecture", "qwen4exp")]
        rot = base + [("prism.hadamard.sign_mode", "identity")]
        ok, text = verdict(put(d + "/a.gguf", gguf(rot, [143, 0])))
        assert ok and "PTQ1_0" in text, text
        ok, text = verdict(put(d + "/b.gguf", gguf(base + [("prism.hadamard.sign_mode", "explicit-post")], [143])))
        assert not ok and "explicit-post" in text, text
        ok, text = verdict(put(d + "/c.gguf", gguf(base, [36])))
        assert not ok and "i2_s" in text, text
        ok, text = verdict(put(d + "/d.gguf", gguf([("general.architecture", "gpt2"), ("prism.hadamard.sign_mode", "identity")], [143])))
        assert not ok and "gpt2" in text, text

        # repeated keys: removed, first value kept, tensor data byte for byte
        data = bytes(range(64))
        src = put(d + "/e.gguf", gguf(base + [("x.y", 1), ("x.y", 2)], [35, 0], data))
        with contextlib.redirect_stdout(io.StringIO()):
            out = ternary.fix(src)
        with open(out, "rb") as f:
            h = ternary.Header(f)
            f.seek(ternary.align(h.size, h.alignment))
            assert f.read() == data
        assert out.endswith("e.fixed.gguf") and not h.duplicates and h.kv["x.y"] == 1
        assert [t[2] for t in h.tensors] == [35, 0]
        assert ternary.fix(out) == out

        # download: resumes a part file, refuses a wrong checksum
        blob = gguf(base, [35])
        good = hashlib.sha256(blob).hexdigest()
        seen = []

        class Reply(io.BytesIO):
            status = 206

        def stub_open(url, start=0):
            seen.append(start)
            return Reply(blob[start:])

        ternary.open_url, ternary.MODELS = stub_open, d + "/models"
        ternary.repo_files = lambda repo: {"m.gguf": (len(blob), good)}
        os.makedirs(d + "/models/o--r")
        put(d + "/models/o--r/m.gguf.part", blob[:10])
        with contextlib.redirect_stdout(io.StringIO()):
            path = ternary.download("o/r:m.gguf")
        assert seen == [10] and open(path, "rb").read() == blob
        os.remove(path)
        ternary.repo_files = lambda repo: {"m.gguf": (len(blob), "0" * 64)}
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                ternary.download("o/r:m.gguf")
            raise AssertionError("wrong checksum accepted")
        except SystemExit as e:
            assert "sha256" in str(e)
        assert not os.path.exists(path)

        # split models: every part is asked for
        files = {"x-00001-of-00002.gguf": (1, "a"), "x-00002-of-00002.gguf": (1, "b"), "mmproj.gguf": (1, "c")}
        assert ternary.pick("o/r", "", files) == ["x-00001-of-00002.gguf", "x-00002-of-00002.gguf"]
    # a repo is checked from the headers alone, over the (stubbed) network
    blob = gguf([("general.architecture", "llama")], [35])
    ternary.open_url = lambda url, start=0: io.BytesIO(blob)
    ternary.repo_files = lambda repo: {"m.gguf": (len(blob), "0" * 64)}
    ok, text = verdict("o/r:m.gguf")
    assert ok and "TQ2_0" in text, text
    print("ternary_check: PASS")


if __name__ == "__main__":
    main()
