"""The embedding and reranker models of bun-engine, in one place: what "download", "start", the pool, the diet and the web page know about them.

An entry with "file" was read on its model page (or is one this project already fetched) and can be downloaded and started. An entry without "file" is
one that issue #149 names and that cannot be used here: it is listed with what is known and what is missing ("not checked" where nothing was read),
and nothing downloads or starts it. Nothing in it is a guess. Sizes, licenses and checksums are those of huggingface.co on 1 January 2027.
A .gguf file of your own in models/embed/, models/rerank/ or models/multivector/ is a model too, under its file name.

Which model the pool, the diet and the databases use is what "embeddings use NAME" wrote (runs/embed/choice.json); nothing changes it by itself.
Another dense model makes other vectors: every text has to be embedded again."""
import json
import os

import ports

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STANDARD = {"dense": "qwen3-0.6b", "rerank": "rerank"}
FOLDERS = {"dense": "embed", "rerank": "rerank", "multi": "multivector", "multimodal": "multimodal"}  # of models/
CATEGORIES = {"dense": "Dense", "sparse": "Sparse", "multi": "Multi-vector (late interaction)", "multimodal": "Multimodal (text and pictures)", "rerank": "Reranker"}
LFM = "LFM Open License 1.0 (its own terms: read LICENSE in the repository before use)"
GEMMA = "Gemma terms (Google's; read them before use)"
MODELS = {}


def model(name, category, title, license, repo, revision, file, size, sha256, **more):
    """one file that can be fetched. "server": the name under which "start" runs it, on "port"; without: "start embed --model NAME" or the server of the
    family ("like"). "pooling" and "context": as llama-server gets them; "ubatch": a model that reads a text at once needs it as large as the context"""
    MODELS[name] = {"category": category, "title": title, "license": license, "repo": repo, "revision": revision, "file": file, "bytes": size,
                    "sha256": sha256, "folder": FOLDERS[category], **more}


def quants(like, names):
    """further quantizations of a model: (suffix of the name, the quantization in the file's name, bytes, SHA-256)"""
    base = MODELS[like]
    for suffix, quant, size, sha256 in names:
        more = {k: v for k, v in base.items() if k not in ("server", "port", "download")}
        MODELS[like + "-" + suffix] = {**more, "title": base["title"].rsplit(",", 1)[0] + ", " + quant, "bytes": size, "sha256": sha256, "like": like,
                                       "file": base["file"].replace("Q8_0", quant)}


def unused(name, category, title, missing, license="not checked"):
    """named by issue #149, cannot be used here"""
    MODELS[name] = {"category": category, "title": title, "license": license, "missing": missing}


model("qwen3-0.6b", "dense", "Qwen3-Embedding-0.6B, Q8_0", "Apache 2.0", "Qwen/Qwen3-Embedding-0.6B-GGUF", None, "Qwen3-Embedding-0.6B-Q8_0.gguf",
      639150592, "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439", server="embed", port=ports.EMBED, pooling="last", context=8192,
      ubatch=512, download="embed", note="today's model; many languages")
quants("qwen3-0.6b", [("f16", "f16", 1197629632, "421a27e58d165478cc7acb984a688c2aa41404968b0203e7cd743ece44c54340")])
MODELS["qwen3-0.6b-f16"]["revision"] = "370f27d7550e0def9b39c1f16d3fbaa13aa67728"
model("qwen3-4b", "dense", "Qwen3-Embedding-4B, Q8_0", "Apache 2.0", "Qwen/Qwen3-Embedding-4B-GGUF", "f4602530db1d980e16da9d7d3a70294cf5c190be",
      "Qwen3-Embedding-4B-Q8_0.gguf", 4279660224, "b60ae5ce2dd6a0b77f82cadf21def1f310a3e10cde380ad0081b07a9d416949d", server="embed-qwen4b",
      port=ports.EMBED_QWEN4B, pooling="last", context=8192, ubatch=512, note="larger; never run here")
quants("qwen3-4b", [("q4", "Q4_K_M", 2496703776, "2b0cf8f17b4c723c27303015383c27ec4bf2d8314bb677d05e920dd70bb0f16b")])
model("qwen3-8b", "dense", "Qwen3-Embedding-8B, Q8_0", "Apache 2.0", "Qwen/Qwen3-Embedding-8B-GGUF", "69d0e58a13e463cd99a9b83e3f5fee7c10265fab",
      "Qwen3-Embedding-8B-Q8_0.gguf", 8047105824, "d20ddc71e8a5c4344f2343481e242233a997dc5eaff442427a945836c97b4deb", server="embed-qwen8b",
      port=ports.EMBED_QWEN8B, pooling="last", context=8192, ubatch=512, note="the largest of the family; never run here")
quants("qwen3-8b", [("q4", "Q4_K_M", 4676804928, "3fcd3febec8b3fd64435204db75bf0dd73b91e8d0661e0331acfe7e7c3120b85")])
model("bge-m3", "dense", "BGE-M3, Q8_0", "MIT", "ggml-org/bge-m3-Q8_0-GGUF", "9eba04c5d75ba5a1595e45de734d36bef4e5cb98", "bge-m3-q8_0.gguf",
      634553760, "aa473d51f451a22f0fcf39ba3330c14bed38a385712b1113440f69df4047a173", server="embed-bge-m3", port=ports.EMBED_BGE, pooling="cls",
      context=8192, ubatch=8192, note="only its dense vectors. Never run here")
model("embeddinggemma-300m", "dense", "EmbeddingGemma 300M, Q8_0", GEMMA, "ggml-org/embeddinggemma-300M-GGUF", "0f741b5a6585bd53aeb15cd1372c56f2a0f65e12",
      "embeddinggemma-300M-Q8_0.gguf", 333590944, "b5ce9d77a3fc4b3b39ccb5643c36777911cc4eb46a66962eadfa3f5f60490d63", server="embed-gemma",
      port=ports.EMBED_GEMMA, pooling="mean", context=2048, ubatch=2048, note="texts go to it without its task prompts. Never run here")
model("embeddinggemma-2", "multimodal", "EmbeddingGemma 2, Q8_0", "Apache 2.0", "ggml-org/embeddinggemma-2-GGUF", "bfcd298762cc34d0357ece5ebdd31791a3a374d8",
      "embeddinggemma-2-Q8_0.gguf", 309855456, "2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135", server="embed-gemma2",
      port=ports.EMBED_GEMMA2, pooling=None, context=2048, ubatch=2048,
      mmproj=("mmproj-embeddinggemma-2-Q8_0.gguf", 554821024, "c4a8a52691ecef40618438928bdf9e68379b854e24166f292592353db0aab64f"),
      note="text and pictures (no PDF pages: make pictures of them first). Never run here")
model("colbert", "multi", "LFM2.5-ColBERT-350M, Q8_0", LFM, "LiquidAI/LFM2.5-ColBERT-350M-GGUF", "bc240003aba07253e261a8aaf0d2c9683318a967",
      "LFM2.5-ColBERT-350M-Q8_0.gguf", 378097248, "5765e4987f1e63e6c52572198abd65fe9616416edf523c0fa95a077a3e501d47", server="embed-colbert",
      port=ports.EMBED_COLBERT, pooling="none", context=512, ubatch=512,
      note="one vector per token, compared by MaxSim in \"embeddings compare\" and in databases with \"sources set NAME --multi colbert\". Never run here")
quants("colbert", [("q4", "Q4_K_M", 228407552, "1f783c71a42dd367cf296496c23e0f53c6a2685f2d5bd10e062878346844b5b7")])
model("rerank", "rerank", "Qwen3-Reranker-0.6B, Q8_0", "Apache 2.0", "ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF", "a02f48bb4f057028298c21fa033da2b30d7742d5",
      "qwen3-reranker-0.6b-q8_0.gguf", 640e6, "22c9979ce4fbcdc5acdc310c6641c32797eff1aa980b8f7a2db8a8ea23429a48", server="rerank", port=ports.RERANK,
      pooling="rank", context=4096, ubatch=512, download="rerank", note="orders what was found")
MODELS["bm25"] = {"category": "sparse", "title": "BM25", "license": "no model", "bytes": 0,
                  "note": "part of bun-engine; for a database: sources set NAME --sparse bm25"}
unused("harrier-oss-0.6b", "dense", "Harrier-OSS-v1 0.6B", "Microsoft offers no GGUF (model.safetensors, 1.19 GB); other people's conversions are not taken. Whether llama.cpp runs it: not checked", "MIT")
unused("splade", "sparse", "SPLADE v3", "only PyTorch weights (438 MB), llama.cpp gives no sparse vectors; you would have to accept its terms yourself",
       "CC BY-NC-SA 4.0 (not for commercial use), gated")
unused("bge-m3-sparse", "sparse", "BGE-M3, sparse output", "llama.cpp's converter has no layer for it", "MIT")
unused("bge-m3-multi", "multi", "BGE-M3, multi-vector output", "llama.cpp's converter has no layer for it", "MIT")
unused("colpali", "multimodal", "ColPali v1.3 (PDF pages as pictures)", "only an adapter for PaliGemma (safetensors), no GGUF; whether llama.cpp runs it: not checked",
       "MIT per its page; the base model's terms: not checked")
SERVED = {m["server"]: n for n, m in MODELS.items() if "server" in m}  # {server's name: model}


def models_dir():
    return os.environ.get("EMBED_DIR") or ROOT + "/models"


def state_dir():
    return os.environ.get("EMBED_STATE") or ROOT + "/runs/embed"


def read(name):
    try:
        with open(state_dir() + "/" + name) as f:
            got = json.load(f)
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def write(name, value):
    os.makedirs(state_dir(), exist_ok=True)
    tmp = state_dir() + "/" + name + ".new"
    with open(tmp, "w") as f:
        json.dump(value, f, indent=1)
    os.replace(tmp, state_dir() + "/" + name)


def own():
    """{name: entry} of the .gguf files that are not of the catalog"""
    known = {(m.get("folder"), f) for m in MODELS.values() for f in (m.get("file"), m.get("mmproj", (None,))[0])}
    out = {}
    for category, folder in FOLDERS.items():
        if category == "multimodal":  # it needs a second file that only an entry names
            continue
        try:
            files = sorted(os.listdir(models_dir() + "/" + folder))
        except OSError:
            continue
        for file in files:
            name = file[:-len(".gguf")]
            if file.endswith(".gguf") and (folder, file) not in known and name not in MODELS:
                size = os.path.getsize(models_dir() + "/" + folder + "/" + file)
                out[name] = {"category": category, "title": file, "license": "your file: not known here", "bytes": size, "folder": folder, "file": file,
                             "pooling": {"dense": None, "rerank": "rank", "multi": "none"}[category], "context": 4096 if category == "rerank" else 8192,
                             "ubatch": 4096 if category == "rerank" else 8192, "own": True, "note": "a file of yours"}
    return out


def every():
    return {**MODELS, **own()}


def file_of(name, entry=None):
    """where the model's file is. EMBED_MODEL and RERANK_MODEL are the usual model's place, as before"""
    entry = entry or every()[name]
    for category, variable in (("dense", "EMBED_MODEL"), ("rerank", "RERANK_MODEL")):
        if name == STANDARD[category] and os.environ.get(variable):
            return os.environ[variable]
    return "%s/%s/%s" % (models_dir(), entry["folder"], entry["file"])


def mmproj_of(entry):
    return "%s/%s/%s" % (models_dir(), entry["folder"], entry["mmproj"][0]) if "mmproj" in entry else None


def startable(entry):
    return "file" in entry


def here(name, entry=None):
    entry = entry or every()[name]
    return name == "bm25" or startable(entry) and os.path.isfile(file_of(name, entry)) and (not mmproj_of(entry) or os.path.isfile(mmproj_of(entry)))


def chosen(category="dense"):
    """the model that the pool, the diet and the databases use"""
    name = read("choice.json").get(category)
    entry = every().get(name)
    return name if entry and startable(entry) and entry["category"] == category else STANDARD[category]


def choose(name):
    """-> its category. ValueError: it cannot be chosen"""
    entry = every().get(name)
    if not entry or not startable(entry) or entry["category"] not in STANDARD:
        raise ValueError("choose a dense model or a reranker that can be started: %s" % ", ".join(
            n for n, m in every().items() if startable(m) and m["category"] in STANDARD))
    write("choice.json", {**read("choice.json"), entry["category"]: name})
    return entry["category"]


def instruct(text):
    """the words before a question, which Qwen3-Embedding is made for; another family gets the question alone"""
    return text if chosen().startswith("qwen3-") else ""


def memory_db():
    """the file of the diet's vectors: one for each dense model, as vectors of two models cannot be compared"""
    name = chosen()
    return "memory.sqlite" if name == STANDARD["dense"] else "memory-%s.sqlite" % name


def path_of(entry):
    return {"rerank": "/v1/rerank", "multi": "/embedding"}.get(entry["category"], "/v1/embeddings")


def server_options(name, entry, threads, batch=None, parallel=1):
    """llama-server's options for this model, without where it computes and listens. parallel: requests at once, each with the whole context"""
    if entry["category"] == "rerank":
        kind = ["--reranking"]
    else:
        kind = ["--embeddings"] + (["--pooling", entry["pooling"]] if entry["pooling"] else [])
    # a model with pooling "last" or "rank" may read a text in parts (the same results, less RAM); the others need all of it at once
    ubatch = batch if batch and entry["pooling"] in ("last", "rank") else entry["ubatch"]
    context = str(entry["context"])
    more = ["--mmproj", mmproj_of(entry)] if mmproj_of(entry) else []
    return [*kind, "-c", str(entry["context"] * parallel), "-b", str(max(entry["context"], ubatch)), "-ub", str(ubatch), "-np", str(parallel), "--cache-ram", "0", *(["-t", str(threads)] if threads else []), *more]
