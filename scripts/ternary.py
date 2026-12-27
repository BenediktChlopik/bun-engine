#!/usr/bin/env python3
"""Run ternary GGUF models from Hugging Face through PrismML's llama.cpp fork. Started by: bin/bun-engine ternary

  ternary list                          models that were looked at, and what stands in their way
  ternary check MODEL                   read only the header and say whether it can run. MODEL: file.gguf or org/repo[:file.gguf]
  ternary build [-- cmake options]      fetch the pinned fork, apply patches/prism, build llama-server (CUDA if nvcc is there)
  ternary download org/repo[:file]      download (resumable, sha256 checked) into models/ternary/
  ternary fix file.gguf                 write file.fixed.gguf without repeated metadata keys, which llama.cpp refuses
  ternary run MODEL [-- llama-server options]      check, fix if needed, then start llama-server on 127.0.0.1:8080

The FPGA boards are not used here (only bin/bun-engine run uses them, for AitherZeal v2). Python 3 standard library only.
"""
import glob
import hashlib
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_trunk_gguf import Reader  # noqa: E402

ROOT = os.path.dirname(HERE)
FORK_URL = "https://github.com/PrismML-Eng/llama.cpp"
FORK_COMMIT = "30256a29ac568755d53fc5ee2eea3facd0a780a9"  # branch prism, 2026-12-25; the patches apply to this commit
FORK = os.path.join(ROOT, "runs", "ternary", "llama.cpp")
MODELS = os.environ.get("TERNARY_MODELS", os.path.join(ROOT, "models", "ternary"))
HUB = "https://huggingface.co"

STR, ARR = 8, 9
TERNARY = {34: "TQ1_0", 35: "TQ2_0", 41: "Q1_0", 42: "Q2_0", 142: "PQ2_0", 143: "PTQ1_0", 144: "PQ1_0"}
# every other type the fork knows: F32, F16, the K and IQ quants, integers, BF16
ORDINARY = set(range(0, 4)) | set(range(6, 31)) | {39, 40}
ARCHS_HADAMARD = {"llama", "qwen3", "qwen3moe", "qwen35", "qwen35moe", "qwen3next", "gemma4", "qwen4exp"}  # fork's list + patch 0001

# (repo, file, note). Looked at on 2026-12-25 from the model pages and file lists; NONE of these files has been run here.
CATALOG = [
    ("prism-ml/Ternary-Bonsai-2-9B-gguf", "Ternary-Bonsai-2-9B-PTQ1_0.gguf", "2.0 GB; fork's own models; fits one 6 GB card"),
    ("prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", "6.0 GB; fork's own models"),
    ("Tractorman/bitnet-b1.58-2B-4T-TQ2_0-GGUF", "bitnet-b1.58-2B-4T-TQ2_0.gguf", "0.9 GB; BitNet; smallest first test"),
    ("MonkeyPuzzle/MonkeyPuzzle-Qwen4-35B-PTQ1.0-Ternary", "monkeypuzzle-35b-a3b-00001-of-00002.gguf",
     "21 GB in 2 parts; needs patches 0001 and 0002; add: -- -ot per_layer_token_embd=CPU"),
    ("g023/Ternary-Muse-Glimmer-1.5-30B-PTQ1_0", "muse-glimmer-1.5-30B-PTQ1_0.gguf", "12.8 GB; the page names no engine: run 'check' first"),
    ("Aitherium/AitherZeal-35B-v2.1-PTQ1_0-MoTE", "AitherZeal-35B-v2.1-PTQ1_0-MoTE.gguf",
     "23.6 GB; the author's engine is awzeal-core; here it is untested"),
    ("DogukanUrker/loyal-6gb-PTQ1_0-GGUF", "loyal-6gb-PTQ1_0.gguf", "BLOCKED: needs the author's patch (sign mode explicit-post), in the repo"),
    ("DogukanUrker/Pack-of-Pups-PTQ1_S-GGUF", "pack-of-pups-PTQ1_S.gguf", "BLOCKED: needs the author's patch (new type PTQ1_S), in the repo"),
    ("microsoft/bitnet-b1.58-2B-4T-gguf", "ggml-model-i2_s.gguf", "BLOCKED: i2_s needs bitnet.cpp; use the TQ2_0 conversion above"),
]


def die(msg):
    raise SystemExit("ternary: " + msg)


# ---------------------------------------------------------------- GGUF header

class Header:
    """kv: key -> str / int / list of str; raw: [(key bytes, type, value bytes)] first occurrence; tensors: [(name, shape, type, info bytes)]"""

    def __init__(self, f):
        r = Reader(f)
        if r.raw(4) != b"GGUF":
            die("not a GGUF file")
        self.version = r.u32()
        if self.version != 3:
            die("GGUF version %d, only 3 is supported" % self.version)
        n_tensors, n_kv = r.u64(), r.u64()
        self.kv, self.raw, self.duplicates, self.tensors = {}, [], [], []
        size = 24
        for _ in range(n_kv):
            key = r.string()
            t = r.u32()
            data, items = r.value(t)
            size += 8 + len(key) + 4 + len(data)
            name = key.decode()
            if name in self.kv:
                self.duplicates.append(name)
                continue
            if t == STR:
                self.kv[name] = data[8:].decode(errors="replace")
            elif t == ARR:
                self.kv[name] = [s.decode(errors="replace") for s in items] if items is not None else None
            else:
                self.kv[name] = int.from_bytes(data, "little")
            self.raw.append((key, t, data))
        for _ in range(n_tensors):
            name = r.string()
            dims = r.u32()
            shape = [r.u64() for _ in range(dims)]
            t, offset = r.u32(), r.u64()
            info = struct.pack("<Q", len(name)) + name + struct.pack("<I%dQIQ" % dims, dims, *shape, t, offset)
            size += len(info)
            self.tensors.append((name.decode(), shape, t, info))
        self.size = size

    @property
    def alignment(self):
        return self.kv.get("general.alignment", 32)


def align(n, a):
    return (n + a - 1) // a * a


def judge(headers_kv, tensor_types, duplicates):
    """(blockers, notes): why the fork plus patches/prism cannot load this, and what to know"""
    blockers, notes = [], []
    kv = headers_kv
    arch = kv.get("general.architecture", "?")
    unknown = sorted(t for t in tensor_types if t not in TERNARY and t not in ORDINARY)
    if unknown:
        blockers.append("tensor type(s) %s unknown to the fork (a model author's own format, or bitnet.cpp's i2_s = 36)" % ", ".join(map(str, unknown)))
    if not any(t in TERNARY for t in tensor_types):
        notes.append("no ternary or 1/2-bit tensor found: an ordinary quant")
    sign = kv.get("prism.hadamard.sign_mode")
    if sign is not None:
        if sign not in ("identity", "explicit"):
            blockers.append("prism.hadamard.sign_mode '%s' is not in the fork; the model repo may ship a patch" % sign)
        if arch not in ARCHS_HADAMARD:
            blockers.append("the fork does not apply the Hadamard transform for architecture '%s'" % arch)
    if any(k.startswith("awzeal.") for k in kv):
        notes.append("has awzeal.* keys for the author's engine (awzeal-core); this fork ignores them")
    if duplicates:
        notes.append("%d repeated metadata key(s): 'run' and 'fix' remove them" % len(duplicates))
    if "split.count" in kv and kv["split.count"] > 1:
        notes.append("split in %d files: keep them in one directory" % kv["split.count"])
    return blockers, notes


def report(h, label):
    types = {}
    for _, shape, t, _ in h.tensors:
        types[t] = types.get(t, 0) + 1
    print("model   : %s" % label)
    print("arch    : %s" % h.kv.get("general.architecture", "?"))
    print("tensors : " + ", ".join("%d x %s" % (n, TERNARY.get(t, "type %d" % t)) for t, n in sorted(types.items())))
    blockers, notes = judge(h.kv, set(types), h.duplicates)
    for n in notes:
        print("note    : " + n)
    for b in blockers:
        print("blocked : " + b)
    print("verdict : " + ("cannot run" if blockers else "should load (header check only, not proof that the output is right)"))
    return not blockers


# ---------------------------------------------------------------- Hugging Face

def split_spec(spec):
    repo, _, name = spec.partition(":")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        die("not a file and not org/repo: " + spec)
    return repo, name


def open_url(url, start=0):
    req = urllib.request.Request(url, headers={"User-Agent": "bun-engine-ternary"})
    if os.environ.get("HF_TOKEN"):
        req.add_unredirected_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])  # not sent on to the CDN
    if start:
        req.add_header("Range", "bytes=%d-" % start)
    return urllib.request.urlopen(req, timeout=60)


def repo_files(repo):
    """{path: (size, sha256 or None)}"""
    with open_url("%s/api/models/%s/tree/main?recursive=true" % (HUB, repo)) as r:
        return {e["path"]: (e["size"], e.get("lfs", {}).get("oid")) for e in json.load(r) if e["type"] == "file"}


def pick(repo, name, files):
    """the model file and, if split, all its parts"""
    if not name:
        known = [f for r, f, _ in CATALOG if r == repo]
        ggufs = sorted(f for f in files if f.endswith(".gguf") and not re.search(r"mmproj|audio|whisper|mtp|DFlash", f, re.I))
        firsts = [f for f in ggufs if not re.search(r"-(?!00001)\d{5}-of-\d{5}\.gguf$", f)]
        if known:
            name = known[0]
        elif len(firsts) == 1:
            name = firsts[0]
        else:
            die("choose a file: %s:FILE, one of\n  %s" % (repo, "\n  ".join(ggufs) or "(no .gguf in this repo)"))
    m = re.fullmatch(r"(.*)-00001-of-(\d{5})\.gguf", name)
    parts = ["%s-%05d-of-%s.gguf" % (m[1], i, m[2]) for i in range(1, int(m[2]) + 1)] if m else [name]
    for p in parts:
        if p not in files:
            die("%s has no file %s" % (repo, p))
        if p.startswith("/") or ".." in p.split("/"):
            die("unsafe file name: " + p)
    return parts


def url_of(repo, path):
    return "%s/%s/resolve/main/%s" % (HUB, repo, urllib.parse.quote(path))


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def download(spec):
    repo, name = split_spec(spec)
    files = repo_files(repo)
    parts = pick(repo, name, files)
    out_dir = os.path.join(MODELS, repo.replace("/", "--"))
    for p in parts:
        size, digest = files[p]
        if not digest:
            die("the hub gives no sha256 for %s: not downloading unchecked weights" % p)
        out = os.path.join(out_dir, p)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if os.path.exists(out):
            if os.path.getsize(out) == size and sha256_of(out) == digest:
                print("present : " + out)
                continue
            die("%s exists and differs from the hub: move it away first" % out)
        tmp = out + ".part"
        have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        if have > size:
            have = 0
        if have < size:
            print("loading : %s (%.1f GB%s)" % (p, size / 1e9, ", resuming" if have else ""), flush=True)
            with open_url(url_of(repo, p), have) as r, open(tmp, "ab" if have and r.status == 206 else "wb") as f:
                shutil.copyfileobj(r, f, 1 << 22)
        if os.path.getsize(tmp) != size:
            die("incomplete download of %s: run the command again" % p)
        if sha256_of(tmp) != digest:
            os.remove(tmp)
            die("sha256 mismatch for %s: removed" % p)
        os.replace(tmp, out)
        print("checked : " + out)
    return os.path.join(out_dir, parts[0])


# ---------------------------------------------------------------- commands

def parts_of(path):
    m = re.fullmatch(r"(.*)-00001-of-(\d{5})\.gguf", path)
    return ["%s-%05d-of-%s.gguf" % (m[1], i, m[2]) for i in range(1, int(m[2]) + 1)] if m else [path]


def check(model):
    """True when nothing blocks. Local files: all parts. A repo: the headers are read over the network, the weights are not."""
    if os.path.isfile(model):
        sources = [(p, lambda p=p: open(p, "rb")) for p in parts_of(model)]
    else:
        repo, name = split_spec(model)
        sources = [("%s:%s" % (repo, p), lambda p=p: io.BufferedReader(open_url(url_of(repo, p)), 1 << 20)) for p in pick(repo, name, repo_files(repo))]
    head = None
    for label, opener in sources:
        with opener() as f:
            h = Header(f)
        if head is None:
            head, first = h, label
        else:
            head.tensors += h.tensors
            head.duplicates += h.duplicates
    return report(head, first)


def fix(path, out=None):
    """remove repeated metadata keys (the first value stays); tensor data is copied unchanged"""
    with open(path, "rb") as f:
        h = Header(f)
    if not h.duplicates:
        return path
    out = out or re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", lambda m: ".fixed%s.gguf" % (m[1] or ""), path)
    head = struct.pack("<4sIQQ", b"GGUF", h.version, len(h.tensors), len(h.raw))
    head += b"".join(struct.pack("<Q", len(k)) + k + struct.pack("<I", t) + v for k, t, v in h.raw)
    head += b"".join(t[3] for t in h.tensors)
    data = os.path.getsize(path) - align(h.size, h.alignment)
    if os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(path) and os.path.getsize(out) == align(len(head), h.alignment) + data:
        return out
    print("fixing  : %s -> %s (%d repeated keys; needs %.1f GB of disk)" % (path, out, len(h.duplicates), (len(head) + data) / 1e9))
    with open(path, "rb") as src, open(out + ".part", "wb") as dst:
        dst.write(head + bytes(align(len(head), h.alignment) - len(head)))
        src.seek(align(h.size, h.alignment))
        shutil.copyfileobj(src, dst, 1 << 22)
    os.replace(out + ".part", out)
    return out


def build(cmake_args):
    def git(*a, **k):
        return subprocess.run(["git", "-C", FORK, *a], check=True, **k)
    if not os.path.isdir(os.path.join(FORK, ".git")):
        os.makedirs(FORK, exist_ok=True)
        git("init", "-q")
        git("remote", "add", "origin", FORK_URL)
    if subprocess.run(["git", "-C", FORK, "cat-file", "-e", FORK_COMMIT + "^{commit}"], capture_output=True).returncode:
        git("fetch", "-q", "--depth", "1", "origin", FORK_COMMIT)
    git("checkout", "-q", "--force", "--detach", FORK_COMMIT)  # our own clone: drops the patches of the last build
    for p in sorted(glob.glob(os.path.join(ROOT, "patches", "prism", "*.patch"))):
        git("apply", p)
    cuda = ["-DGGML_CUDA=ON"] if shutil.which("nvcc") else []
    print("build   : " + ("with CUDA" if cuda else "no nvcc found, CPU only"), flush=True)
    subprocess.run(["cmake", "-S", FORK, "-B", FORK + "/build", "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_BUILD_TESTS=OFF", *cuda, *cmake_args], check=True)
    subprocess.run(["cmake", "--build", FORK + "/build", "-j", str(os.cpu_count() or 2), "--target", "llama-server", "llama-quantize"], check=True)


def run(model, extra):
    server = os.environ.get("TERNARY_SERVER", FORK + "/build/bin/llama-server")
    if not os.path.isfile(server):
        die("not built: bin/bun-engine ternary build")
    if not os.path.isfile(model):
        model = download(model)
    if not check(model):
        die("not starting")
    parts = parts_of(model)
    fixed = [fix(p) for p in parts]
    if fixed != parts and len(parts) > 1:
        die("repeated keys in a split model: not handled")
    args = [server, "-m", fixed[0], "--host", "127.0.0.1", "--port", "8080", "--jinja", "-c", "8192", "-np", "1"]
    print("starting: llama-server, default http://127.0.0.1:8080/v1", flush=True)
    os.execv(server, args + extra)  # later options win over the defaults above


def main(argv):
    extra = []
    if "--" in argv:
        argv, extra = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    cmd, rest = (argv[0], argv[1:]) if argv else ("", [])
    port = []
    if cmd == "run" and "--port" in rest[:-1]:  # llama-server takes the last one, so it may stand before the model
        i = rest.index("--port")
        port, rest = rest[i:i + 2], rest[:i] + rest[i + 2:]
    if cmd == "list" and not rest:
        for repo, name, note in CATALOG:
            print("%s\n    %s\n    %s" % (repo, name, note))
    elif cmd == "check" and len(rest) == 1:
        return 0 if check(rest[0]) else 1
    elif cmd == "build" and not rest:
        build(extra)
    elif cmd == "download" and len(rest) == 1:
        print(download(rest[0]))
    elif cmd == "fix" and len(rest) == 1:
        print(fix(rest[0]))
    elif cmd == "run" and len(rest) == 1:
        run(rest[0], port + extra)
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except urllib.error.URLError as e:
        die("cannot reach Hugging Face: %s" % e)
