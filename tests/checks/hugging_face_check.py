#!/usr/bin/env python3
"""Check of a model from a link (scripts/tools/hugging_face.py, issue #58) against a stand-in for Hugging Face and one for aria2c: nothing is fetched from
the internet, and nothing says that the real site answers the same (its form was read on 29 December 2026)."""
import contextlib
import hashlib
import http.server
import io
import json
import os
import struct
import sys
import tempfile
import threading

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/scripts")
import script_folders  # noqa: E402,F401

import hf_login as L  # noqa: E402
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


def gguf(arch, more=b""):
    """the beginning of a GGUF file as llama.cpp writes it"""
    text = lambda t: struct.pack("<Q", len(t)) + t
    return struct.pack("<4sIQQ", b"GGUF", 3, 0, 2) + text(b"general.type") + struct.pack("<I", 8) + text(b"model") + text(b"general.architecture") + struct.pack("<I", 8) + text(arch) + more


def pins(d, table, repos, part, asked):
    """"download UD-..." and the page's offer: one revision, not "main", size and SHA-256 kept here, nothing written over"""
    real = dict(qwen4_files.QUANTS)
    check("the kept revision is a whole commit, every quant has a size and 64 hex digits", len(qwen4_files.REVISION) == 40 and "UD-IQ3_XXS" in real
          and all(size > 1e9 and len(sha) == 64 and set(sha) <= set("0123456789abcdef") for size, sha in real.values()), real)
    offer = H.offers()[0]
    check("the page's offer is that revision", H.parse(offer["link"])[:2] == (H.UNSLOTH, qwen4_files.REVISION) and offer["bytes"] == real["UD-IQ3_XXS"][0] + qwen4_files.TABLE[2], offer)
    good = b"K" * 8000
    qwen4_files.QUANTS = {"UD-IQ3_XXS": (len(good), hashlib.sha256(good).hexdigest())}
    qwen4_files.BANTAM = d + "/bantam"
    repos[H.UNSLOTH][2][part % ("UD-IQ3_XXS", "UD-IQ3_XXS", 1)] = good
    top = d + "/pinned"
    first = top + "/UD-IQ3_XXS/" + qwen4_files.NAME % ("UD-IQ3_XXS", 1)
    second = first.replace("-00001-of-", "-00002-of-")
    before = len(asked())
    keep, qwen4_files.tables = qwen4_files.tables, lambda: []
    check("--verify-only without the files: says so, fetches nothing", "no such file" in ends(H.pinned, "UD-IQ3_XXS", True, top) and len(asked()) == before)
    _, text = said(H.pinned, "UD-IQ3_XXS", False, top)
    check("download: both parts from the kept revision, checked", text.count("checksum ok") == 2 and open(first, "rb").read() == good and open(second, "rb").read() == table
          and all("/resolve/%s/" % qwen4_files.REVISION in u for u in asked()[before:]) and len(asked()) == before + 2, (text, asked()[before:]))
    for what, data, words in (("another size", b"mine", "4 bytes instead of 8000"), ("the same size", b"Z" * 8000, "wrong checksum (SHA-256)")):
        with open(first, "wb") as f:
            f.write(data)
        why = ends(H.pinned, "UD-IQ3_XXS", False, top)
        check("a file of yours with %s: it says so and leaves it as it is" % what, words in why and "not changed" in why and open(first, "rb").read() == data and len(asked()) == before + 2
              and len(os.listdir(os.path.dirname(first))) == 2, why)
    os.remove(first)
    repos[H.UNSLOTH][2][part % ("UD-IQ3_XXS", "UD-IQ3_XXS", 1)] = b"Z" * 8000
    why = ends(H.pinned, "UD-IQ3_XXS", False, top)
    check("a download with a wrong checksum is put aside", "is not the expected file" in why and not os.path.exists(first) and os.path.exists(first + ".wrong"), why)
    keep2, qwen4_files.REVISION = qwen4_files.REVISION, "c0ffee"  # the commit that the stand-in names
    os.environ["Q4_MODELS"], old = d + "/by-link", os.environ["Q4_MODELS"]  # where nothing is yet
    why = ends(H.get, H.UNSLOTH + "/tree/c0ffee", "UD-IQ3_XXS")
    os.environ["Q4_MODELS"] = old
    check("\"get\" of the kept revision counts our SHA-256, not the site's", "wrong checksum" in why, why)
    qwen4_files.tables, qwen4_files.QUANTS, qwen4_files.REVISION = keep, real, keep2


def main():
    links()
    check("the architecture out of a file's first bytes", H.first_value(gguf(b"qwen4exp")) == "qwen4exp" and H.first_value(gguf(b"qwen4exp")[:60]) == H.first_value(b"") == H.first_value(b"x" * 99) == "")
    with tempfile.TemporaryDirectory() as d:
        table, first, other = b"T" * 5000, b"M" * 9000, b"X" * 700
        sha = lambda b: hashlib.sha256(b).hexdigest()
        part = "%s/Qwen4-35B-A3B-%s-0000%d-of-00002.gguf"
        entry = lambda path, data: {"rfilename": path, "size": len(data), "lfs": {"sha256": sha(data), "size": len(data)}}
        repos = {
            "unsloth/Qwen4-35B-A3B-GGUF": ("qwen4exp", False, {part % (q, q, n): b for q in ("UD-IQ3_XXS", "UD-IQ2_S") for n, b in ((1, first + q.encode()), (2, table))} | {"mmproj-F16.gguf": other, "MTP/mtp-x.gguf": other, "README.md": other}),
            "maker/Qwen4-half": ("qwen4exp", False, {"Qwen4-35B-A3B-mine-00001-of-00002.gguf": first}),
            "maker/Llama": ("llama", False, {"llama-Q4.gguf": other, "llama-Q8.gguf": other + other}),
            # as the repository of issue #58: Hugging Face names no architecture, and the second part is not there
            qwen4_files.REPO: ("", False, {qwen4_files.NAME % ("GSQ-RCO-%s-abliterated" % q, 1): gguf(b"qwen4exp", b"W" * 3000 + q.encode()) for q in ("IQ2_S", "IQ3_XXS")} | {"mtp_patch/IQ2_S-mtp.bin": other}),
            "maker/Silent": ("", False, {"thing-Q4.gguf": gguf(b"llama")}),
            "maker/Named-Qwen4": ("", False, {"Qwen4-35B-A3B-odd.gguf": b"no header" * 9}),
            "maker/closed": ("qwen4exp", "manual", {"x.gguf": other}),
            "maker/broken": ("qwen4exp", False, {"x.gguf": other}),
            "maker/none": ("", False, {"model.safetensors": other}),
        }

        breaks, tokens = [], []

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
                    key = self.headers.get("Authorization")
                    tokens.append((repo, key))
                    if repo == "maker/closed" and key != "Bearer hf_checktoken1":  # gated: no token 401, terms not accepted 403
                        self.send_response(403 if key else 401)
                        self.send_header("X-Error-Code", "GatedRepo")
                        self.send_header("Content-Length", "0")
                        return self.end_headers()
                    data = repos[repo][2][path.split("/", 1)[1]] if repo != "maker/broken" else b"not that"
                start, _, end = (self.headers.get("Range") or "bytes=0-")[6:].partition("-")
                part = data[int(start):int(end) + 1 if end else None]
                self.send_response(206 if "Range" in self.headers else 200)
                self.send_header("Content-Length", str(len(part)))
                self.end_headers()
                self.wfile.write(part[:1500] if breaks and not end else part)  # breaks: the line is cut after so many bytes

        site = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Site)
        threading.Thread(target=site.serve_forever, daemon=True).start()
        with open(d + "/aria2c", "w") as f:
            f.write(ARIA)
        os.chmod(d + "/aria2c", 0o755)
        os.environ.update(PATH=d + ":" + os.environ["PATH"], ASKED=d + "/asked", Q4_MODELS=d + "/models", BUN_ENGINE_LOOK="0.05", no_proxy="127.0.0.1")
        H.SITE, H.STORE = "http://127.0.0.1:%d" % site.server_port, d + "/hf"
        L.SITE = H.SITE  # the token may go to this stand-in
        os.environ.update(HF_TOKEN_PATH=d + "/token")  # never the token of whoever runs this
        os.environ.pop("HF_TOKEN", None), os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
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
        first_file, mine = part.replace("%s/", d + "/models/%s/", 1) % ("UD-IQ3_XXS", "UD-IQ3_XXS", 1), first + b"UD-IQ3_XXS"
        repos[H.UNSLOTH][2][part % ("UD-IQ3_XXS", "UD-IQ3_XXS", 1)] = newer = b"N" * 9500  # as Unsloth did on 29 December 2026
        b, (_, text) = H.look(H.UNSLOTH)["builds"][1], said(H.get, H.UNSLOTH)
        check("the maker has another version now: the one here stays as it is, and get says so", b["here"] and b["newer"] and b["fetch"] == 9500 and open(first_file, "rb").read() == mine and "--new" in text
              and len(asked()) == n + 1, (b, text))
        _, text = said(H.get, H.UNSLOTH, "", True)
        check("... with --new it takes the place of the old one, checked, and nothing is left over", open(first_file, "rb").read() == newer and "replaced" in text and not H.look(H.UNSLOTH)["builds"][1]["newer"]
              and len(os.listdir(os.path.dirname(first_file))) == 2, (text, os.listdir(os.path.dirname(first_file))))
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
        before = len(asked())
        found = H.look("https://huggingface.co/" + qwen4_files.REPO)
        check("no word about the architecture: the file itself says that it is a Qwen4, and the second part is counted in", found["qwen4"] and [(b["name"], b["model"], b["fetch"]) for b in found["builds"]]
              == [("IQ2_S-abliterated", "abliterated-iq2s", b0) for b0 in (found["builds"][0]["bytes"] - 5000,)] + [("IQ3_XXS-abliterated", "abliterated", found["builds"][1]["bytes"] - 5000)], found)
        file, text = said(H.get, qwen4_files.REPO, "IQ3_XXS-abliterated")
        check("... it is fetched, gets the table that is here, and starts by its short name", len(asked()) == before + 1 and os.path.exists(file.replace("-00001-of", "-00002-of")) and "start qwen --model abliterated\n" in text, text)
        check("... after that it is on the list, and \"look\" says so", [m["model"] for m in H.here() if m["from"] == "SC117" and m["whole"]] == ["abliterated"] and H.look(qwen4_files.REPO)["builds"][1]["here"], H.here())
        check("another kind of model is named as what it is", H.look("maker/Silent")["architecture"] == "llama" and not H.look("maker/Silent")["qwen4"])
        check("no header to read: then the name counts", H.look("maker/Named-Qwen4")["qwen4"])

        path, H.shutil.which = H.shutil.which, lambda name: None
        breaks.append(1)
        try:
            file, text = said(H.get, qwen4_files.REPO, "IQ2_S-abliterated")
            check("without aria2c, on a line that breaks every 1,500 bytes: it goes on each time, the checksum is right", "checksum ok" in text and "without aria2c" in text and len(asked()) == before + 1 and not os.path.exists(file + ".part"), text)
        finally:
            H.shutil.which = path
            breaks.clear()
        for why, what, words in (("which build", ("maker/Llama",), "which one?"), ("a build that is not there", ("maker/Llama", "Q9"), "no \"Q9\" there"), ("no such model", ("maker/nobody",), "no such model"),
                                 ("a login and no token", ("maker/closed",), "bin/bun-engine hf login"), ("a wrong checksum", ("maker/broken",), "wrong checksum"), ("no GGUF", ("maker/none",), "no GGUF file")):
            check("get ends and says why: " + why, words in ends(H.get, *what), ends(H.get, *what))
        L.save("hf_another_1")
        check("... a token whose account has not accepted the terms: says so, with the page", "Accept the terms at %s/maker/closed" % L.SITE in ends(H.get, "maker/closed"), ends(H.get, "maker/closed"))
        L.save("hf_checktoken1")
        tokens.clear()
        n = len(asked())
        file, text = said(H.get, "maker/closed")
        check("with the user's token a gated model is fetched, without aria2c, which would show the token", "checksum ok" in text and "wants your login" in text and len(asked()) == n and "hf_" not in text, text)
        said(H.get, "maker/Silent")
        check("... a public one is asked for without it", [k for r, k in tokens if r == "maker/Silent"] and not any(k for r, k in tokens if r == "maker/Silent"), tokens)
        L.remove()
        os.environ["BUN_ENGINE_FREE_GIB"] = "0.000001"
        check("... too little room", "GB are free there" in ends(H.get, "maker/Llama", "Q8"), ends(H.get, "maker/Llama", "Q8"))
        os.environ.pop("BUN_ENGINE_FREE_GIB")
        check("a file with a wrong checksum is put aside, nothing starts it", os.path.exists(H.place("maker/broken", "x") + "/x.gguf.wrong") and "maker/broken" not in [m["from"] for m in H.here()])
        os.makedirs(d + "/mnt/deep/er")
        for n in (1, 2):
            open(d + "/mnt/deep/er/" + qwen4_files.NAME % ("UD-Q2_K_XL", n), "w").close()
        H.model_places, os.environ["BUN_ENGINE_STATE"] = (lambda: [d + "/mnt"]), d + "/state"
        check("Qwen4 files in another folder where \"start\" looks are on the list too", [m["model"] for m in H.here() if m["from"] == d + "/mnt/deep/er"] == [d + "/mnt/deep/er/" + qwen4_files.NAME % ("UD-Q2_K_XL", 1)], H.here())
        have = [m for m in H.here() if m["from"] in ("Unsloth", "maker/Llama", "maker/Qwen4-half")]
        check("the list of what is here", [(m["model"], m["whole"], m["qwen4"]) for m in have][:2] == [("UD-IQ2_S", True, True), ("UD-IQ3_XXS", True, True)]
              and {m["from"]: m["qwen4"] for m in have[2:]} == {"maker/Llama": False, "maker/Qwen4-half": True}, have)
        open(d + "/models/UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf.aria2", "w").close()
        check("... one that was cut off counts as unfinished", [m["whole"] for m in H.here() if m["model"] == "UD-IQ2_S"] == [False])
        pins(d, table, repos, part, asked)
        site.shutdown()
    print("all passed" if not bad else "%d failed" % bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
