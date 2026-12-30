"""The models beside Qwen4 that the web page's "Models" lists (scripts/page/others.js): what this tool fetches and starts itself (Muse, DeepSeek,
voice, speak, embeddings), and the other models that RustingStrata runs, each with the repository of Hugging Face that holds its GGUF files.

The repositories are those that the engine's own docs/MODELS.md names; for Qwen3.6, Gemma 4, GigaChat 4, NemoChonk, Ternary Bonsai 2, Inkling 2 Mini
and GLM it names none, so those were looked up on Hugging Face on 30 December 2026. None of the other models was run here.
"""
# the key is that of "bun-engine get KEY"; "server" is what "start" takes; "bytes": what "get" fetches
READY = [
    {"key": "muse", "server": "muse", "name": "Muse Glimmer 1.5 30B", "about": "ternary, on RustingStrata", "bytes": 11.7e9},
    {"key": "voice", "server": "voice", "name": "Voice: talk with the model", "about": "hears (Parakeet) and speaks German (Thorsten) on the processor", "bytes": 555e6},
    {"key": "speak", "server": "speak", "name": "Speak: NeuTTS Mini (reads text aloud)",
     "about": "on the processor; once, first accept its terms on Hugging Face and log in there in a terminal (docs/extras.md)", "bytes": 205e6},
    {"key": "embed", "server": "embed", "name": "Embeddings: Qwen3-Embedding-0.6B", "about": "on llama.cpp, many languages", "bytes": 640e6},
    {"key": "deepseek", "server": "deepseek", "name": "DeepSeek-V4.1-Flash", "about": "on RustingStrata; far more than 16 GB of RAM can hold", "bytes": 214e9},
]
# (name, what the engine's docs say about it, repository)
MORE = [
    ("Qwen3.6 35B-A3B", "also Qwen3, Qwen3.5 and Qwen3-Next: paste their link above", "unsloth/Qwen3.6-35B-A3B-GGUF"),
    ("Ternary Bonsai 2 9B", "2 GB with PTQ1_0", "prism-ml/Ternary-Bonsai-2-9B-gguf"),
    ("MiniCPM5 15B-A2.5B", "text only", "openbmb/MiniCPM5-15B-A2.5B-GGUF"),
    ("Gemma 4 26B-A4B", "17 GB with UD-Q4_K_XL", "unsloth/gemma-4-26B-A4B-it-GGUF"),
    ("Inkling 2 Mini", "17.6 GB with IQ4_NL", "unsloth/Inkling-2-Mini-GGUF"),
    ("GigaChat 4 37B-A4B", "23 GB with Q4_K_M", "ai-sage/GigaChat4-37B-A4B-GGUF"),
    ("Nemotron Labs Cascade 3 30B-A3B", "text only", "bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF"),
    ("NemoChonk Nano 95B-A7B", "35 GB with IQ2_M", "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF"),
    ("Kolibri 1.1", "43 GB with Q4_K_M", "Aleph-Alpha/Kolibri-1.1-GGUF"),
    ("GLM-5.3-Flash", "119 GB with UD-Q2_K_XL", "unsloth/GLM-5.3-Flash-GGUF"),
    ("Hy4.1-flash", "126 GB and more", "AngelSlim/Hy4.1-flash-GGUF"),
    ("SparkV1.1 50M Chat", "tiny", "rusting-studio/SparkV1.1-50M"),
    ("SparkV1 10M", "tiny, on the processor", "rusting-studio/SparkV1-10M-A7M"),
]
# "general.architecture" of the GGUF files that RustingStrata reads beside Qwen4's own (its docs/MODELS.md)
RUNS = ("qwen3", "qwen3moe", "qwen3next", "qwen35", "qwen35moe", "minicpm5_moe", "sensenova_loop", "flint", "spark11", "kazet", "gemma4", "deepseek41",
        "glm5-next", "hy_v4_flash", "kolibri1", "gigachat4", "inkling2_loop", "inkling2", "raon1", "nemotron_h_moe", "nemochonk", "muse-glimmer")


def catalog():
    """what the page draws; it is the same on every PC"""
    return {"ready": READY, "more": [{"name": n, "about": a, "repo": r} for n, a, r in MORE], "runs": RUNS}


def here():
    """{key of READY: is it on this PC, ready to start}"""
    from cli_fetch import models
    known = models()
    return {m["key"]: bool(known[m["key"]][1]) for m in READY}
