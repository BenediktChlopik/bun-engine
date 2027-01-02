"""A second engine for the embeddings, off unless asked: Sentence Transformers (PyTorch), with the original weights instead of a GGUF.

  bin/bun-engine embed --engine st --setup [--flash]    once: its own environment in runs/embed-st (torch is several GB); --flash builds FlashAttention-2

It serves llama.cpp's embedding features to one contract (scripts/cli/cli_run.py starts it):
  serve NAME HOST PORT [--pooling none|mean|cls|last|rank] [--category dense|rerank|multi|multimodal] [--context N] [--cpu]
dense -> POST /v1/embeddings (OpenAI shape), rerank -> POST /v1/rerank (a CrossEncoder), multi with pooling none -> POST /embedding (a vector per token);
GET /health is always there. --cpu runs on the processor (no card needed, no flash-attn); with a card the dtype and FlashAttention are chosen as before.

Its vectors can differ a little from the GGUF's: the diet notices and makes its stored vectors again (as at a change of model). The torch imports are
inside functions, so the module imports with no torch installed and the torch-free logic (argv and body parsing, normalizing, matryoshka, base64, routing)
can be tested on its own."""
import base64
import importlib.util
import json
import math
import os
import struct
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VENV = os.environ.get("EMBED_ST_VENV", ROOT + "/runs/embed-st/venv")
MODELS = os.environ.get("EMBED_ST_MODELS", ROOT + "/models/embed-st")
PACKAGES = ("sentence-transformers==6.3.0", "transformers==5.27.1", "torch==2.9.1")
FLASH = ("packaging", "ninja", "wheel", "setuptools"), "flash-attn==2.8.3.post2"  # built from source: nvcc, and a long wait
REPOS = {"qwen3-0.6b": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),  # the original weights, not the GGUF of embed_models.py;
         "qwen3-4b": ("Qwen/Qwen3-Embedding-4B", "5cf2132abc99cad020ac570b19d031efec650f2b"),  # only the Qwen3 dense revisions are verified and pinned, as before
         "qwen3-8b": ("Qwen/Qwen3-Embedding-8B", None), "bge-m3": ("BAAI/bge-m3", None),  # the rest load the latest on the Hub until checked on a real machine
         "embeddinggemma-300m": ("google/embeddinggemma-300m", None), "colbert": ("LiquidAI/LFM2.5-ColBERT-350M", None),
         "rerank": ("Qwen/Qwen3-Reranker-0.6B", None)}
POOLING = {"qwen3-0.6b": "last", "qwen3-4b": "last", "qwen3-8b": "last", "bge-m3": "cls",  # the small per-model map; anything else defaults to "last"
           "embeddinggemma-300m": "mean", "colbert": "none", "rerank": "rank"}
POOLINGS, CATEGORIES = ("none", "mean", "cls", "last", "rank"), ("dense", "rerank", "multi", "multimodal")
PATHS = {"dense": "/v1/embeddings", "rerank": "/v1/rerank", "multi": "/embedding"}
CONTEXT, BATCH, BODY_MOST = 8192, 32, 16 * 2**20


def die(message):
    sys.exit("embed (st): " + message)


def setup(flash):
    python = VENV + "/bin/python"
    if not os.path.isfile(python):
        subprocess.run([sys.executable, "-m", "venv", VENV], check=True)
    pip = [python, "-m", "pip", "install"]
    subprocess.run([*pip, *PACKAGES], check=True)
    if flash:
        subprocess.run([*pip, *FLASH[0]], check=True)
        subprocess.run([*pip, "--no-build-isolation", FLASH[1]], check=True)


# ---- torch-free logic: small pure functions a test can call without torch ----

def parse_serve(argv):
    """["serve", NAME, HOST, PORT, flags...] -> the config dict. The flags after PORT are optional. Raises ValueError on bad input."""
    if len(argv) < 4 or argv[0] != "serve":
        raise ValueError("serve NAME HOST PORT [--pooling P] [--category C] [--context N] [--cpu]")
    name, host, port = argv[1], argv[2], argv[3]
    if not port.isdigit():
        raise ValueError("PORT is a number")
    config = {"name": name, "host": host, "port": int(port), "category": "dense", "pooling": None, "context": CONTEXT, "cpu": False}
    rest, i = argv[4:], 0
    while i < len(rest):
        word = rest[i]
        if word == "--cpu":
            config["cpu"], i = True, i + 1
            continue
        value = rest[i + 1] if i + 1 < len(rest) else None
        if word == "--pooling" and value in POOLINGS:
            config["pooling"] = value
        elif word == "--category" and value in CATEGORIES:
            config["category"] = value
        elif word == "--context" and value and value.isdigit() and int(value) >= 1:
            config["context"] = int(value)
        elif word in ("--pooling", "--category", "--context"):
            raise ValueError("%s wants one of: %s" % (word, ", ".join(POOLINGS if word == "--pooling" else CATEGORIES if word == "--category" else ["a positive number"])))
        else:
            raise ValueError("unknown option %s" % word)
        i += 2
    config["pooling"] = config["pooling"] or POOLING.get(name, "last")
    config["default_normalize"] = "l2" if config["category"] == "dense" else "none"
    return config


def check_config(category, pooling):
    """the category and pooling have to fit each other and have a Sentence-Transformers path. Raises ValueError otherwise."""
    allowed = {"dense": ("mean", "cls", "last"), "multi": ("none",), "rerank": ("rank",)}
    if category == "multimodal":
        raise ValueError("no Sentence-Transformers path for multimodal: use --engine llama")
    if pooling not in allowed[category]:
        raise ValueError("category %s wants pooling %s (not %s)" % (category, " or ".join(allowed[category]), pooling))


def endpoint_for(category):
    return PATHS[category]


def parse_normalize(value, default):
    """None|"none"|"max"|"l1"|"l2"|"pN" -> a mode the normalizer knows, like llama.cpp's --embd-normalize. Raises ValueError."""
    if value is None:
        return default
    if isinstance(value, str):
        mode = value.lower()
        if mode in ("none", "max", "l1", "l2"):
            return mode
        if mode.startswith("p") and mode[1:].isdigit() and int(mode[1:]) >= 1:
            return mode
    raise ValueError('"normalize" is none, max, l1, l2 or pN (N a whole number)')


def normalize_vec(v, mode):
    """none (raw), max (max absolute), l1, l2 or pN, as llama.cpp --embd-normalize. A zero vector stays zero."""
    if mode == "none":
        return list(v)
    if mode == "max":
        norm = max((abs(x) for x in v), default=0.0)
    elif mode == "l1":
        norm = sum(abs(x) for x in v)
    elif mode == "l2":
        norm = math.sqrt(sum(x * x for x in v))
    else:
        p = int(mode[1:])
        norm = sum(abs(x) ** p for x in v) ** (1.0 / p)
    inv = 1.0 / norm if norm > 0 else 0.0
    return [x * inv for x in v]


def matryoshka(v, dims):
    """the first N dimensions (matryoshka); a clamp if N is larger than the vector, the whole vector if N is not asked for."""
    return list(v[:dims]) if dims is not None and dims < len(v) else list(v)


def finish_vector(v, dims, normalize):
    """the matryoshka cut first, then the normalizing, so a shorter vector is renormalized."""
    return normalize_vec(matryoshka(v, dims), normalize)


def b64(v):
    """OpenAI's base64: the little-endian float32 bytes of the vector."""
    return base64.b64encode(struct.pack("<%df" % len(v), *v)).decode()


def all_finite(vectors):
    return all(math.isfinite(x) for v in vectors for x in v)


def pool_tokens(rows, pooling):
    """rows: per text a list of its token vectors (the padding already gone with the attention mask). none: the rows themselves (per token);
    cls: the first token; last: the last; mean: the average. Raises ValueError on an empty text or an unknown mode."""
    if pooling == "none":
        return rows
    out = []
    for toks in rows:
        if not toks:
            raise ValueError("a text had no tokens to pool")
        if pooling == "cls":
            out.append(list(toks[0]))
        elif pooling == "last":
            out.append(list(toks[-1]))
        elif pooling == "mean":
            acc = [0.0] * len(toks[0])
            for t in toks:
                for i, x in enumerate(t):
                    acc[i] += x
            out.append([x / len(toks) for x in acc])
        else:
            raise ValueError("pooling is none, mean, cls or last")
    return out


def parse_embed_body(body, default_normalize):
    """POST /v1/embeddings -> (texts, prompt_name|None, dims|None, normalize, encoding). Raises ValueError on a bad body."""
    if not isinstance(body, dict):
        raise ValueError("the body is a JSON object")
    texts = body.get("input")
    texts = [texts] if isinstance(texts, str) else texts
    if not texts or not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
        raise ValueError('"input" is a text or a list of texts')
    encoding = body.get("encoding_format", "float")
    if encoding not in ("float", "base64"):
        raise ValueError('"encoding_format" is "float" or "base64"')
    dims = body.get("dimensions")
    if dims is not None and (isinstance(dims, bool) or not isinstance(dims, int) or dims < 1):
        raise ValueError('"dimensions" is a positive whole number')
    prompt_name = body.get("prompt_name")
    if prompt_name is None and body.get("query"):
        prompt_name = "query"
    if prompt_name is not None and not isinstance(prompt_name, str):
        raise ValueError('"prompt_name" is a text')
    normalize = parse_normalize(body.get("normalize"), default_normalize)
    return texts, prompt_name, dims, normalize, encoding


def parse_content_body(body, default_normalize):
    """POST /embedding (token vectors) -> (texts, normalize). Raises ValueError on a bad body."""
    if not isinstance(body, dict):
        raise ValueError("the body is a JSON object")
    texts = body.get("content")
    texts = [texts] if isinstance(texts, str) else texts
    if not texts or not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
        raise ValueError('"content" is a text or a list of texts')
    return texts, parse_normalize(body.get("normalize"), default_normalize)


def parse_rerank_body(body):
    """POST /v1/rerank -> (query, documents). Raises ValueError on a bad body."""
    if not isinstance(body, dict):
        raise ValueError("the body is a JSON object")
    query, documents = body.get("query"), body.get("documents")
    if not isinstance(query, str) or not query:
        raise ValueError('"query" is a text')
    if not documents or not isinstance(documents, list) or not all(isinstance(d, str) for d in documents):
        raise ValueError('"documents" is a list of texts')
    return query, documents


def nan_error():
    return {"error": {"message": "the model gave a broken vector (NaN)"}}


def embeddings_payload(name, vecs, tokens, encoding):
    data = [{"object": "embedding", "index": i, "embedding": b64(v) if encoding == "base64" else v} for i, v in enumerate(vecs)]
    return {"object": "list", "model": name, "usage": {"prompt_tokens": tokens, "total_tokens": tokens}, "data": data}


def run_embeddings(body, config, embed):
    """a vector per text, pooled and normalized here. -> (status, payload)."""
    texts, prompt_name, dims, normalize, encoding = parse_embed_body(body, config["default_normalize"])
    rows = embed(texts, prompt_name)
    vecs = [finish_vector(v, dims, normalize) for v in pool_tokens(rows, config["pooling"])]
    if not all_finite(vecs):
        return 500, nan_error()
    return 200, embeddings_payload(config["name"], vecs, sum(len(r) for r in rows), encoding)


def run_multi(body, config, embed):
    """a vector per token of each text (late interaction / ColBERT), as llama.cpp /embedding with pooling none. -> (status, payload)."""
    texts, normalize = parse_content_body(body, config["default_normalize"])
    out = []
    for i, toks in enumerate(embed(texts, None)):
        vv = [normalize_vec(t, normalize) for t in toks]
        if not all_finite(vv):
            return 500, nan_error()
        out.append({"index": i, "embedding": vv})
    return 200, out


def run_rerank(body, config, rank):
    """a score per document, in the order of the documents, as llama.cpp --reranking. -> (status, payload)."""
    query, documents = parse_rerank_body(body)
    scores = rank(query, documents)
    if not all(math.isfinite(s) for s in scores):
        return 500, nan_error()
    return 200, {"model": config["name"], "results": [{"index": i, "relevance_score": s} for i, s in enumerate(scores)]}


def dispatch(path, body, config, fns, lock):
    """route one POST to its category's worker. -> (status, payload). Raises ValueError for a bad body (the caller answers 400)."""
    category = config["category"]
    if path != endpoint_for(category):
        return 404, {"error": {"message": "this server answers POST " + endpoint_for(category)}}
    with lock:  # one call on the card at a time; the texts of one call go together
        if category == "rerank":
            return run_rerank(body, config, fns["rank"])
        if category == "multi":
            return run_multi(body, config, fns["embed"])
        return run_embeddings(body, config, fns["embed"])


# ---- torch lives only below here ----

def runtime(cpu):
    """-> (device, model_kwargs, a line about how it runs). --cpu: the processor, float32, sdpa, no CUDA. With a card: today's dtype and flash logic."""
    import torch
    if cpu:
        return "cpu", {"dtype": torch.float32, "attn_implementation": "sdpa", "use_safetensors": True}, "cpu, float32, sdpa"
    if not torch.cuda.is_available():
        die("PyTorch sees no card (run on the processor with --cpu)")
    major, card = torch.cuda.get_device_capability(0)[0], torch.cuda.get_device_name(0)
    # bfloat16 from an RTX 30 on; a GTX 16 was reported slow in float16
    dtype = torch.bfloat16 if major >= 8 else torch.float32 if "GTX 16" in card else torch.float16
    attention = "flash_attention_2" if major >= 8 and importlib.util.find_spec("flash_attn") else "sdpa"
    return "cuda", {"dtype": dtype, "attn_implementation": attention, "use_safetensors": True}, "%s, %s, %s" % (card, str(dtype).split(".")[-1], attention)


def encode_tokens(model, texts, prompt_name, batch):
    """per text the list of its token vectors, the padding already removed by the attention mask. Long texts fall back to one at a time on an OOM."""
    import torch
    more = {"prompt_name": prompt_name} if prompt_name else {}
    try:
        rows = model.encode(texts, output_value="token_embeddings", batch_size=batch, convert_to_numpy=False, **more)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        rows = model.encode(texts, output_value="token_embeddings", batch_size=1, convert_to_numpy=False, **more)
    return [r.float().cpu().tolist() for r in rows]


def load_encoder(config):
    """-> (embed(texts, prompt_name) -> per-text token vectors, a line about how it runs). The whole text goes in one pass; cls/mean need it so, last does not."""
    from sentence_transformers import SentenceTransformer
    device, model_kwargs, how = runtime(config["cpu"])
    repo, revision = REPOS[config["name"]]
    model = SentenceTransformer(repo, revision=revision, cache_folder=MODELS, trust_remote_code=False, device=device,
                                model_kwargs=model_kwargs, processor_kwargs={"padding_side": "left"})
    model.max_seq_length = config["context"]
    return lambda texts, prompt_name: encode_tokens(model, texts, prompt_name, BATCH), how


def load_reranker(config):
    """-> (rank(query, documents) -> a score per document, a line about how it runs). A sentence_transformers CrossEncoder (Qwen3-Reranker)."""
    from sentence_transformers import CrossEncoder
    device, model_kwargs, how = runtime(config["cpu"])
    repo, revision = REPOS[config["name"]]
    model = CrossEncoder(repo, revision=revision, cache_folder=MODELS, trust_remote_code=False, device=device,
                         model_kwargs=model_kwargs, max_length=config["context"])
    return lambda query, documents: [float(s) for s in model.predict([(query, d) for d in documents], batch_size=BATCH)], how


def load(config):
    """-> (fns, a line about how it runs). fns is {"rank": ...} for a reranker, else {"embed": ...}. The torch imports are in the loaders."""
    if config["category"] == "rerank":
        rank, how = load_reranker(config)
        return {"rank": rank}, how
    embed, how = load_encoder(config)
    return {"embed": embed}, how


def handler(config, fns):
    lock = threading.Lock()
    path = endpoint_for(config["category"])

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, status, got):
            data = json.dumps(got).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.send(200 if self.path == "/health" else 404, {"status": "ok"} if self.path == "/health" else {"error": {"message": "no such path"}})

        def do_POST(self):
            # only JSON: a web page in a browser cannot send that here without being allowed to
            length = self.headers.get("Content-Length", "")
            if self.headers.get_content_type() != "application/json" or not length.isdigit() or int(length) > BODY_MOST:
                return self.send(400, {"error": {"message": "send JSON to POST " + path}})
            try:
                body = json.loads(self.rfile.read(int(length)))
            except ValueError:
                return self.send(400, {"error": {"message": "the body is not JSON"}})
            try:
                status, payload = dispatch(self.path, body, config, fns, lock)
            except ValueError as e:
                return self.send(400, {"error": {"message": str(e)}})
            except RuntimeError as e:
                return self.send(500, {"error": {"message": "the card refused (%s)" % type(e).__name__}})
            self.send(status, payload)

    return Handler


def serve(config):
    name, host, port = config["name"], config["host"], config["port"]
    if name not in REPOS:
        die("no Sentence-Transformers path for %s (known: %s)" % (name, ", ".join(sorted(REPOS))))
    print("loading %s (the first time: its weights are fetched into %s) ..." % (name, MODELS), flush=True)
    fns, how = load(config)
    print("ready on http://%s:%s%s (%s)" % (host, port, endpoint_for(config["category"]), how), flush=True)
    ThreadingHTTPServer((host, port), handler(config, fns)).serve_forever()


def main(argv):
    """--setup [--flash] | serve NAME HOST PORT [--pooling P] [--category C] [--context N] [--cpu]"""
    if argv[:1] == ["--setup"]:
        return setup("--flash" in argv)
    try:
        config = parse_serve(argv)
        check_config(config["category"], config["pooling"])
    except ValueError as e:
        die(str(e))
    python = VENV + "/bin/python"
    if not os.environ.get("EMBED_ST_IN_VENV"):  # torch is in an environment of its own: start again with its Python
        if not os.path.isfile(python):
            die("not set up yet: bin/bun-engine embed --engine st --setup")
        sys.stdout.flush()
        os.execve(python, [python, os.path.abspath(__file__), *argv], dict(os.environ, EMBED_ST_IN_VENV="1", HF_HUB_DISABLE_TELEMETRY="1"))
    serve(config)


if __name__ == "__main__":
    main(sys.argv[1:])
