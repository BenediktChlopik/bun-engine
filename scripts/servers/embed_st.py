"""A second engine for the embeddings, off unless asked: Sentence Transformers (PyTorch) on a card, with the original weights instead of a GGUF.

  bin/bun-engine embed --engine st --setup [--flash]    once: its own environment in runs/embed-st (torch is several GB); --flash builds FlashAttention-2
  bin/bun-engine embed --engine st --gpu N [--model qwen3-0.6b | qwen3-4b] [--port 8081]

It answers /v1/embeddings as llama-server does. Why: Sentence Transformers' own benchmark on an RTX 3090 has it 2.4 to 6.7 times as fast as llama.cpp
on small models, 5 to 11 % on a 4B one (their numbers, not measured here; never run on a card by us). FlashAttention-2 needs an RTX 30 or newer.
Its vectors can differ a little from the GGUF's: the diet notices and makes its stored vectors again."""
import importlib.util
import json
import math
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VENV = os.environ.get("EMBED_ST_VENV", ROOT + "/runs/embed-st/venv")
MODELS = os.environ.get("EMBED_ST_MODELS", ROOT + "/models/embed-st")
PACKAGES = ("sentence-transformers==6.3.0", "transformers==5.27.1", "torch==2.9.1")
FLASH = ("packaging", "ninja", "wheel", "setuptools"), "flash-attn==2.8.3.post2"  # built from source: nvcc, and a long wait
REPOS = {"qwen3-0.6b": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),  # Apache 2.0; the revisions are pinned
         "qwen3-4b": ("Qwen/Qwen3-Embedding-4B", "5cf2132abc99cad020ac570b19d031efec650f2b")}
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


def load(name):
    """-> (encode(texts) -> (vectors, tokens), a line about how it runs)"""
    import torch
    from sentence_transformers import SentenceTransformer
    if not torch.cuda.is_available():
        die("PyTorch sees no card")
    major, card = torch.cuda.get_device_capability(0)[0], torch.cuda.get_device_name(0)
    # bfloat16 from an RTX 30 on; a GTX 16 was reported slow in float16
    dtype = torch.bfloat16 if major >= 8 else torch.float32 if "GTX 16" in card else torch.float16
    attention = "flash_attention_2" if major >= 8 and importlib.util.find_spec("flash_attn") else "sdpa"
    repo, revision = REPOS[name]
    model = SentenceTransformer(repo, revision=revision, cache_folder=MODELS, trust_remote_code=False, device="cuda",
                                model_kwargs={"dtype": dtype, "attn_implementation": attention, "use_safetensors": True},
                                processor_kwargs={"padding_side": "left"})
    model.max_seq_length = CONTEXT

    def encode(texts):
        tokens = sum(map(len, model.tokenizer(texts, truncation=True, max_length=CONTEXT)["input_ids"]))
        try:
            got = model.encode(texts, batch_size=BATCH, normalize_embeddings=True, convert_to_numpy=True)
        except torch.cuda.OutOfMemoryError:  # long texts: one at a time
            torch.cuda.empty_cache()
            got = model.encode(texts, batch_size=1, normalize_embeddings=True, convert_to_numpy=True)
        return [v.tolist() for v in got], tokens

    return encode, "%s, %s, %s" % (card, str(dtype).split(".")[-1], attention)


def handler(encode, name):
    lock = threading.Lock()  # one call on the card at a time; the texts of one call go together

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
            if self.path != "/v1/embeddings" or self.headers.get_content_type() != "application/json" or not length.isdigit() or int(length) > BODY_MOST:
                return self.send(400, {"error": {"message": "there is POST /v1/embeddings with JSON"}})
            try:
                texts = json.loads(self.rfile.read(int(length)))["input"]
                texts = [texts] if isinstance(texts, str) else texts
                if not texts or not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
                    raise ValueError
            except (ValueError, KeyError, TypeError):
                return self.send(400, {"error": {"message": '"input" is a text or a list of texts'}})
            try:
                with lock:
                    vectors, tokens = encode(texts)
            except RuntimeError as e:
                return self.send(500, {"error": {"message": "the card refused (%s)" % type(e).__name__}})
            if not all(math.isfinite(x) for v in vectors for x in v):
                return self.send(500, {"error": {"message": "the model gave a broken vector (NaN)"}})
            self.send(200, {"object": "list", "model": name, "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
                            "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)]})

    return Handler


def main(argv):
    """--setup [--flash] | serve NAME HOST PORT"""
    if argv[:1] == ["--setup"]:
        return setup("--flash" in argv)
    name, host, port = argv[1:4]
    python = VENV + "/bin/python"
    if not os.environ.get("EMBED_ST_IN_VENV"):  # torch is in an environment of its own: start again with its Python
        if not os.path.isfile(python):
            die("not set up yet: bin/bun-engine embed --engine st --setup")
        sys.stdout.flush()
        os.execve(python, [python, os.path.abspath(__file__), *argv], dict(os.environ, EMBED_ST_IN_VENV="1", HF_HUB_DISABLE_TELEMETRY="1"))
    print("loading %s (the first time: its weights are fetched into %s) ..." % (name, MODELS), flush=True)
    encode, how = load(name)
    print("ready on http://%s:%s/v1/embeddings (%s)" % (host, port, how), flush=True)
    ThreadingHTTPServer((host, int(port)), handler(encode, name)).serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
