#!/usr/bin/env python3
"""Check of a model from a link (scripts/tools/hugging_face.py, issue #58) against a stand-in for Hugging Face and one for aria2c: nothing is fetched from
the internet, and nothing says that the real site answers the same (its form was read on 29 December 2026)."""
import contextlib
import hashlib
import http.server
import io
import json
import os
import sys
import tempfile
import threading

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/scripts")
import script_folders  # noqa: E402,F401

import hugging_face as H  # noqa: E402
import qwen4_files  # noqa: E402

bad = 0
ARIA = """#!%s
import os, sys, urllib.request
a = sys.argv[1:]
out = a[a.index("-d") + 1] + "/" + a[a.index("-o") + 1]
with open(os.environ["ASKED"], "a") as f: f.write(a[-1] + "\\n")
data = urllib.request.build_opener(urllib.request.ProxyHandler({})).open(a[-1]).read()
with open(out, "wb") as f: f.write(data)
""" % sys.executable


def check(what, ok, more=""):
    global bad
    bad += not ok
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "   " + str(more)[:600]))


def ends(f, *args):
    """the reason with which f ends, "" if it does not"""
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            f(*args)
        return ""
    except SystemExit as e:
        return str(e)


def said(f, *args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        got = f(*args)
    return got, out.getvalue()


def links():
    want = ("unsloth/Qwen4-35B-A3B-GGUF", "main", "", "")
    for link in ("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF", "huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/", "hf.co/unsloth/Qwen4-35B-A3B-GGUF?x=1#y", " unsloth/Qwen4-35B-A3B-GGUF ",
                 "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main"):
        check("link: %s" % link.strip(), H.parse(link) == want, H.parse(link))
    check("link of a file", H.parse("https://huggingface.co/a/b/blob/v1.2/dir/x-00001-of-00002.gguf") == ("a/b", "v1.2", "dir/x-00001-of-00002.gguf", ""))
    check("link of a download", H.parse("https://huggingface.co/a/b/resolve/main/x%20y.gguf?download=true")[2] == "x y.gguf")
    check("OWNER/REPO:NAME", H.parse("a/b:Q4_K_M") == ("a/b", "main", "", "Q4_K_M"))
    for link in ("https://evil.example/a/b", "http://huggingface.co.evil.example/a/b", "https://huggingface.co/datasets/a/b", "https://huggingface.co/a", "a/..", "https://huggingface.co/a/b/blob/main/../../x",
                 "file:///etc/passwd", "ftp://hf.co@evil.example/a/b"):
        check("refused: " + link, ends(H.parse, link).startswith("bun-engine: "), H.parse if not ends(H.parse, link) else "")


def main():
    links()
    with tempfile.TemporaryDirectory() as d:
        table, first, other = b"T" * 5000, b"M" * 9000, b"X" * 700
        sha = lambda b: hashlib.sha256(b).hexdigest()
        part = "%s/Qwen4-35B-A3B-%s-0000%d-of-00002.gguf"
        entry = lambda path, data: {"rfilename": path, "size": len(data), "lfs": {"sha256": sha(data), "size": len(data)}}
        repos = {
            "unsloth/Qwen4-35B-A3B-GGUF": ("qwen4exp", False, {part % (q, q, n): b for q in ("UD-IQ3_XXS", "UD-IQ2_S") for n, b in ((1, first + q.encode()), (2, table))} | {"mmproj-F16.gguf": other, "MTP/mtp-x.gguf": other, "README.md": other}),
            "maker/Qwen4-half": ("qwen4exp", False, {"Qwen4-35B-A3B-mine-00001-of-00002.gguf": first}),
            "maker/Llama": ("llama", False, {"llama-Q4.gguf": other, "llama-Q8.gguf": other + other}),
            "maker/closed": ("qwen4exp", "manual", {"x.gguf": other}),
            "maker/broken": ("qwen4exp", False, {"x.gguf": other}),
            "maker/none": ("", False, {"model.safetensors": other}),
        }

        class Site(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                p = self.path.split("?")[0]
                if p.startswith("/api/models/"):
                    repo = p[len("/api/models/"):].split("/revision/")[0]
                    if repo not in repos:
                        return self.send_error(401)
                    arch, gated, files = repos[repo]
                    data = json.dumps({"sha": "c0ffee", "gated": gated, "gguf": {"architecture": arch} if arch else None, "siblings": [entry(k, b) if k != "README.md" else {"rfilename": k} for k, b in files.items()]}).encode()
                else:
                    repo, _, path = p[1:].partition("/resolve/")
                    data = repos[repo][2][path.split("/", 1)[1]] if repo != "maker/broken" else b"not that"
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        site = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Site)
        threading.Thread(target=site.serve_forever, daemon=True).start()
        with open(d + "/aria2c", "w") as f:
            f.write(ARIA)
        os.chmod(d + "/aria2c", 0o755)
        os.environ.update(PATH=d + ":" + os.environ["PATH"], ASKED=d + "/asked", Q4_MODELS=d + "/models", BUN_ENGINE_LOOK="0.05", no_proxy="127.0.0.1")
        H.SITE, H.STORE = "http://127.0.0.1:%d" % site.server_port, d + "/hf"
        qwen4_files.TABLE = ("unsloth/Qwen4-35B-A3B-GGUF", part % ("UD-IQ3_XXS", "UD-IQ3_XXS", 2), len(table), sha(table))
        places = [d + "/models"]
        qwen4_files.tables = lambda: [os.path.join(r, f) for p in places for r, _, names in os.walk(p) for f in names if f.endswith("-00002-of-00002.gguf") and not os.path.islink(os.path.join(r, f))]
        asked = lambda: open(d + "/asked").read().split() if os.path.exists(d + "/asked") else []

        got = H.look(H.UNSLOTH)
        check("the builds of a repository, without the helpers beside them", [b["name"] for b in got["builds"]] == ["UD-IQ2_S", "UD-IQ3_XXS"] and got["qwen4"], got)
        check("... the usual one is marked, sizes and what is missing are right", [b["best"] for b in got["builds"]] == [False, True] and got["builds"][1]["bytes"] == got["builds"][1]["fetch"] == 14010, got["builds"])
        check("a link of one folder shows that build", [b["name"] for b in H.look("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ2_S")["builds"]] == ["UD-IQ2_S"])
        file, text = said(H.get, H.UNSLOTH)
        check("get: without a name the usual build, both parts checked, where the tool looks for them", file == d + "/models/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf" and text.count("checksum ok") == 2
              and "--model UD-IQ3_XXS" in text and "/resolve/c0ffee/" in asked()[0], text)
        check("... it says how far it is", "/0.00 GB" in text, text)
        n = len(asked())
        _, text = said(H.get, H.UNSLOTH, "ud-iq2_s")
        second = d + "/models/UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf"
        check("another build: the n-gram table that is here is linked, not fetched", len(asked()) == n + 1 and os.path.samefile(second, file.replace("-00001-of", "-00002-of")), text)
        said(H.get, H.UNSLOTH)
        check("once more: nothing is fetched", len(asked()) == n + 1, asked())
        half = H.look("maker/Qwen4-half")
        file, text = said(H.get, "https://huggingface.co/maker/Qwen4-half")
        check("a build without its table gets the one that is here", half["builds"][0]["fetch"] == 9000 and os.path.isfile(file.replace("-00001-of", "-00002-of")) and "start qwen --model " + file in text, (half, text))
        keep, places[:] = places[:], []
        os.remove(file.replace("-00001-of", "-00002-of"))
        _, text = said(H.get, "maker/Qwen4-half")
        check("... or Unsloth's, if none is here", os.path.getsize(file.replace("-00001-of", "-00002-of")) == 5000 and sorted(os.listdir(os.path.dirname(file))) == sorted([os.path.basename(file), os.path.basename(file).replace("00001-of", "00002-of"), H.NOTE]), text)
        places[:] = keep
        _, text = said(H.get, "maker/Llama", "Q4")
        check("a model that is no Qwen4 is fetched and named as such", "it is no Qwen4 but \"llama\"" in text, text)
        for why, what, words in (("which build", ("maker/Llama",), "which one?"), ("a build that is not there", ("maker/Llama", "Q9"), "no \"Q9\" there"), ("no such model", ("maker/nobody",), "no such model"),
                                 ("a login", ("maker/closed",), "wants a login"), ("a wrong checksum", ("maker/broken",), "wrong checksum"), ("no GGUF", ("maker/none",), "no GGUF file")):
            check("get ends and says why: " + why, words in ends(H.get, *what), ends(H.get, *what))
        os.environ["BUN_ENGINE_FREE_GIB"] = "0.000001"
        check("... too little room", "GB are free there" in ends(H.get, "maker/Llama", "Q8"), ends(H.get, "maker/Llama", "Q8"))
        os.environ.pop("BUN_ENGINE_FREE_GIB")
        have = H.here()
        check("the list of what is here", [(m["model"], m["whole"], m["qwen4"]) for m in have][:2] == [("UD-IQ2_S", True, True), ("UD-IQ3_XXS", True, True)]
              and {m["from"]: m["qwen4"] for m in have[2:]} == {"maker/Llama": False, "maker/Qwen4-half": True}, have)
        open(d + "/models/UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf.aria2", "w").close()
        check("... one that was cut off counts as unfinished", not H.here()[0]["whole"])
        site.shutdown()
    print("all passed" if not bad else "%d failed" % bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
