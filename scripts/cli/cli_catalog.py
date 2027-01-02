"""The models beside Qwen4 that the web page's "Models" lists (scripts/page/others.js): what this tool fetches and starts itself (Muse, DeepSeek,
Qwen3.8-Flash-Next, voice, speak, embeddings), and the other models that RustingStrata runs, each with the repository of Hugging Face that holds its GGUF files.

The repositories are those that the engine's own docs/MODELS.md names; for Qwen3.6, Gemma 4, GigaChat 4, NemoChonk, Ternary Bonsai 2, Inkling 2 Mini
and GLM it names none, so those were looked up on Hugging Face on 30 December 2026. None of the other models was run here.

ABOUT is what the page's "Tools" writes under each server, in words for somebody who does not know it.
"""
import embed_models

# the key is that of "bun-engine get KEY"; "server" is what "start" takes; "bytes": what "get" fetches
READY = [
    {"key": "muse", "server": "muse", "name": "Muse Glimmer 1.5 30B", "about": "ternary, on RustingStrata", "bytes": 11.7e9},
    {"key": "minicpm-o", "server": "minicpm-o", "name": "MiniCPM-o 5.5, text only", "about": "on RustingStrata; more than 16 GB of RAM holds, never run here", "bytes": 21.2e9},
    {"key": "voice", "server": "voice", "name": "Voice: talk with the model", "about": "hears (Parakeet) and speaks German (Thorsten) on the processor", "bytes": 555e6},
    {"key": "speak", "server": "speak", "name": "Speak: NeuTTS Mini (reads text aloud)",
     "about": "on the processor; once, first accept its terms on Hugging Face and log in there in a terminal (docs/extras.md)", "bytes": 205e6},
    {"key": "embed", "server": "embed", "name": "Embeddings: Qwen3-Embedding-0.6B", "about": "on llama.cpp, many languages", "bytes": 640e6},
    {"key": "deepseek", "server": "deepseek", "name": "DeepSeek-V4.1-Flash", "about": "on RustingStrata; far more than 16 GB of RAM can hold", "bytes": 214e9},
    {"key": "flash-next-iq2xs", "server": "other", "name": "Qwen3.8-Flash-Next IQ2_XS", "about": "on RustingStrata; untested on a card", "bytes": 68.0e9},
    {"key": "flash-next-iq3xxs", "server": "other", "name": "Qwen3.8-Flash-Next IQ3_XXS", "about": "on RustingStrata; untested on a card", "bytes": 75.8e9},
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


ABOUT = {
    "muse": "A second chat model beside Qwen4: Muse Glimmer 30B, ternary (each weight is -1, 0 or 1). Fetch it first on \"Models\".",
    "rusting": "The same Qwen4 as on \"Start\", under the name of its engine.",
    "deepseek": "DeepSeek-V4.1-Flash, a very large chat model: 214 GB on disk, far more than 16 GB of RAM can hold.",
    "minicpm-o": "MiniCPM-o 5.5 as a chat model, its text part only: no hearing, speech or pictures. Fetch it first on \"Models\" (21.2 GB).",
    "other": "Any other model that RustingStrata runs, from a .gguf file. Easiest from \"Models\": fetch the file, then Start it there.",
    "bantam": "Qwen4 on the llama.cpp engine instead of RustingStrata; it can use FPGA boards if there are any.",
    "cluster": "One model split over several graphics cards (and FPGA boards), for when one card is not enough.",
    "ternary": "Small ternary models on llama.cpp. \"bun-engine ternary list\" names them; type the name into Options.",
    "fpga": "bun-engine's own engine: the ternary model AitherZeal on FPGA boards, or on the processor. Wants 32 GB of RAM.",
    "embed": "Turns text into numbers, so that text is found by its meaning. Used by the context diet, \"thoughts\" and your own programs.",
    **{s: ("Puts found passages in order of how well they fit a question: " if s == "rerank" else "Another embedding model, ") + embed_models.MODELS[m]["title"] + ", on a port of its own."
       for s, m in embed_models.SERVED.items() if s != "embed"},
    "speak": "Reads text aloud with a German or English voice (NeuTTS). For programs; it has no page of its own.",
    "voice": "Talk with the running model: a page with the microphone. It hears and speaks on the processor, in German.",
    "duplex": "For programs that speak OpenAI's Realtime protocol: talk with the running model, and talking over it interrupts. It uses the parts of \"voice\"; on this PC only.",
    "harness": "A second web interface (CPM-o Desktop): an assistant with voice and tasks. First \"harness build\", needs Node.js 22.",
    "pool": "Several models behind one address; each is started when a request asks for it.",
    "share": "Lends this PC's graphics card to the pool of another PC, only while no game or other program here needs it.",
    "diet": "Shortens long chats to the parts that fit the question before the model reads them, so answers start sooner.",
    "door": "One address that is always there: requests wait while the model behind it loads or restarts.",
    "ahead": "Reads what a tool will probably answer while the tool still runs. Needs a running RustingStrata.",
    "freellm": "Free models of providers on the internet; what you ask there leaves this PC. Set it up in the tab FreeLLM.",
    "thoughts": "Notices when the model's thinking goes in circles in other words. Needs \"embed\" and a running model.",
}


def catalog():
    """what the page draws; it is the same on every PC"""
    return {"ready": READY, "more": [{"name": n, "about": a, "repo": r} for n, a, r in MORE], "runs": RUNS, "about": ABOUT}


def here():
    """{key of READY: is it on this PC, ready to start}"""
    from cli_fetch import models
    known = models()
    return {m["key"]: bool(known[m["key"]][1]) for m in READY}


def short():
    """{key of a Flash-Next: [bytes to fetch, bytes free]} where its disk has too little room"""
    import hugging_face
    from cli_fetch import flash_next_need
    from launchlib import FLASH_NEXT, FLASH_NEXT_DIR
    free = hugging_face.free(FLASH_NEXT_DIR)
    return {n: [need, free] for n in FLASH_NEXT if (need := flash_next_need(n)) > free}
