"""bin/bun-engine: fetching models with their checksums ("download"), and the models that "get" and "status" know."""

import json
import os
import shutil

import cli_voice
import embed_models
import file_hash
from cli_base import die, MINICPM_O, pools_module, qwen4_files, ROOT, RUSTING, say
from cli_build import (
    BANTAM, call, cards, dflash_file, engine_built, env, MUSE_DIR, MUSE_DRAFT_SMALL, MUSE_FAST, need_submodule, output, python, TRUNK)


def fetch(repo, file, folder, version=None):
    """one file from Hugging Face; version: the commit there, for a repository that still changes"""
    os.makedirs(folder, exist_ok=True)
    if not shutil.which("aria2c"):
        import hugging_face
        to = folder + "/" + os.path.basename(file)
        if not os.path.isfile(to) or os.path.exists(to + ".aria2"):
            say("note    : without aria2c, over one connection; with it downloads are faster")
            hugging_face.fetch_plain("https://huggingface.co/%s/resolve/%s/%s" % (repo, version or "main", file), to)
        return
    if version:
        call(["aria2c", "-x4", "--console-log-level=error", "--summary-interval=0", "--auto-file-renaming=false", "--allow-overwrite=true", "--continue=true",
              "-d", folder, "-o", os.path.basename(file), "https://huggingface.co/%s/resolve/%s/%s" % (repo, version, file)])
        return
    call(["bash", BANTAM + "/scripts/dl.sh", repo, file, folder])  # not executed directly: its #!/bin/bash does not exist on NixOS


def check_sha256(file, wanted):
    if not os.path.isfile(file):
        die("no such file: " + file)
    if file_hash.sha256(file) != wanted:
        die("wrong checksum: delete %s and download it again" % file)
    say("checksum ok: " + file)


def fetch_deepseek(get, verify_only):
    """the files of DeepSeek, if the disk has room for what is still missing"""
    from launchlib import DEEPSEEK_DIR, DEEPSEEK_FILES, DEEPSEEK_REPO
    if not verify_only:
        os.makedirs(DEEPSEEK_DIR, exist_ok=True)
        have = lambda file: os.path.getsize(DEEPSEEK_DIR + "/" + file) if os.path.isfile(DEEPSEEK_DIR + "/" + file) else 0
        need, free = sum(max(size - have(file), 0) for file, size, _ in DEEPSEEK_FILES), shutil.disk_usage(DEEPSEEK_DIR).free
        if need > free:
            die("DeepSeek needs %.0f GB more in %s, only %.0f GB are free" % (need / 1e9, DEEPSEEK_DIR, free / 1e9))
    for file, _, wanted in DEEPSEEK_FILES:
        get(DEEPSEEK_REPO, file, DEEPSEEK_DIR)
        check_sha256(DEEPSEEK_DIR + "/" + file, wanted)


def flash_next_parts(name):
    """(file on this PC, bytes, SHA-256) of both parts of one Flash-Next file"""
    from launchlib import FLASH_NEXT, FLASH_NEXT_DIR, FLASH_NEXT_FILE, FLASH_NEXT_TABLE
    quant, size, wanted = FLASH_NEXT[name]
    return [(FLASH_NEXT_DIR + "/" + FLASH_NEXT_FILE % (quant, n), *got) for n, got in ((1, (size, wanted)), (2, FLASH_NEXT_TABLE))]


def flash_next_table():
    """the n-gram table that is here already, beside either of the two first parts, or None"""
    from launchlib import FLASH_NEXT, FLASH_NEXT_TABLE
    seconds = (flash_next_parts(n)[1][0] for n in FLASH_NEXT)
    return next((f for f in seconds if qwen4_files().whole(f) and os.path.getsize(f) == FLASH_NEXT_TABLE[0]), None)


def flash_next_need(name):
    """bytes that "download NAME" still has to fetch"""
    import hugging_face
    (first, size, _), (second, table, _) = flash_next_parts(name)
    need = 0 if qwen4_files().whole(first) else max(size - hugging_face.written(first), 0)
    return need + (0 if flash_next_table() else max(table - hugging_face.written(second), 0))


def fetch_flash_next(name, verify_only):
    """both parts of one Flash-Next file; the n-gram table (second part) that the other one brought is linked, not fetched again"""
    import hugging_face  # its download says how far it is, which the web page draws
    from launchlib import FLASH_NEXT, FLASH_NEXT_DIR, FLASH_NEXT_REPO, FLASH_NEXT_REVISION
    parts = flash_next_parts(name)
    if not verify_only:
        os.makedirs(FLASH_NEXT_DIR, exist_ok=True)
        have, second = flash_next_table(), parts[1][0]
        if have and not os.path.exists(second):
            qwen4_files().link(have, second)
        need, free = flash_next_need(name), hugging_face.free(FLASH_NEXT_DIR)
        if need > free:
            die("%s needs %.1f GB more in %s, only %.1f GB are free (FLASH_NEXT_DIR=/folder: another disk)" % (name, need / 1e9, FLASH_NEXT_DIR, free / 1e9))
    for file, size, checksum in parts:
        if not verify_only and not qwen4_files().whole(file):
            hugging_face.fetch("%s/%s/resolve/%s/%s/%s" % (hugging_face.SITE, FLASH_NEXT_REPO, FLASH_NEXT_REVISION, FLASH_NEXT[name][0], os.path.basename(file)), file, size)
        check_sha256(file, checksum)
    say("ready   : bin/bun-engine start other %s   (never run here)" % name)


def fetch_minicpm_o(verify_only):
    """the text part of MiniCPM-o 5.5 (Apache 2.0) at a fixed commit, if the disk has room for it"""
    folder = os.path.dirname(MINICPM_O)
    if not verify_only:
        os.makedirs(folder, exist_ok=True)
        free = shutil.disk_usage(folder).free
        if not any(os.path.exists(MINICPM_O + end) for end in ("", ".part")) and free < 21.3e9:
            die("MiniCPM-o needs 21.2 GB in %s, only %.1f GB are free" % (folder, free / 1e9))
        fetch("openbmb/MiniCPM-o-5_5-gguf", os.path.basename(MINICPM_O), folder, "e955c56b2e3ecb10041cf2a9f51d1de17a788610")
    check_sha256(MINICPM_O, "20988ab7be8e2236c7d6fd3eed3647bb2ff240d09a8c02a3c0e94f63d194389b")


def fetch_loops(verify_only):
    """the two loop adapters, each with the file that names its checksum"""
    for n, wanted in (("2", "2795b9111492ce5a1a4afab373f322f85dd66e1e47d9450642dbb6aa537ab23b"), ("3", "0ea469a73beed5b4efbe1e629bbd96318e6579055a1c185bcc147655f352cddc")):
        folder = "%s/models/loops/%s" % (ROOT, n)
        for file in ("loop_adapter_mlx.json", "loop_adapter_mlx.safetensors"):
            if not verify_only and not os.path.isfile(folder + "/" + file):
                fetch("sliderforthewin/Looped-Qwen4-35B-A3B", "sushi/default_t%s/%s" % (n, file), folder, "1574631bdf25566d969a65292cc41234da4228c8")
        check_sha256(folder + "/loop_adapter_mlx.safetensors", wanted)
        with open(folder + "/loop_adapter_mlx.json") as f:
            if json.load(f).get("sha256") != wanted:
                die("the two files in %s do not belong together: delete them and download them again" % folder)


def fetch_glimmer15_tokenizer(get):
    """the tokenizer of Meta's packed repository, for the engine of "glimmer15 build" """
    folder = MUSE_DIR + "/packed-int4"
    for file in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        get("meta-models/Muse-Glimmer-1.5-30B-INT4", file, folder)
    check_sha256(folder + "/tokenizer.json", "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d")
    for file, wanted in (("tokenizer_config.json", "1423a32f774322ffa8d7158c45783a7f3c2bc66a"), ("chat_template.jinja", "57cf3bfd886ecc129d2a8e529c76fb7c83942915")):
        if output(["git", "hash-object", folder + "/" + file]) != wanted:
            die("wrong checksum: delete %s/%s and download it again" % (folder, file))


def fetch_small(name, get, verify_only):
    """"embed": Qwen3-Embedding-0.6B (many languages), "rerank": Qwen3-Reranker-0.6B for "diet --rerank" and agents; each Apache 2.0, about 640 MB"""
    if name == "embed":
        get("Qwen/Qwen3-Embedding-0.6B-GGUF", "Qwen3-Embedding-0.6B-Q8_0.gguf", ROOT + "/models/embed")
        return check_sha256(ROOT + "/models/embed/Qwen3-Embedding-0.6B-Q8_0.gguf", "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439")
    folder, file = ROOT + "/models/rerank", "qwen3-reranker-0.6b-q8_0.gguf"
    if not verify_only and not os.path.isfile(folder + "/" + file):
        fetch("ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF", file, folder, "a02f48bb4f057028298c21fa033da2b30d7742d5")
    wanted = "22c9979ce4fbcdc5acdc310c6641c32797eff1aa980b8f7a2db8a8ea23429a48"
    if os.path.isfile(folder + "/" + file) and file_hash.sha256(folder + "/" + file) != wanted:  # "diet --rerank" loads what is at this name
        os.replace(folder + "/" + file, folder + "/" + file + ".wrong")
        die("wrong checksum: set aside as %s/%s.wrong; download it again" % (folder, file))
    check_sha256(folder + "/" + file, wanted)


def fetch_embedding(name, verify_only):
    """a further embedding model or reranker of scripts/tools/embed_models.py, at the commit and with the checksum that are written there"""
    import hugging_face  # its download says how far it is, which the web page draws
    entry = embed_models.MODELS[name]
    if "file" not in entry:
        die("%s cannot be fetched: %s" % (name, entry.get("missing") or entry["note"]))
    folder = "%s/%s" % (embed_models.models_dir(), entry["folder"])
    files = [(entry["file"], entry["bytes"], entry["sha256"])] + ([entry["mmproj"]] if "mmproj" in entry else [])
    if not verify_only:
        os.makedirs(folder, exist_ok=True)
        need, free = sum(size for file, size, _ in files if not os.path.isfile(folder + "/" + file)), shutil.disk_usage(folder).free
        if need > free:
            die("%s needs %.1f GB more in %s, only %.1f GB are free" % (name, need / 1e9, folder, free / 1e9))
    say("license : %s (https://huggingface.co/%s)" % (entry["license"], entry["repo"]))
    for file, size, wanted in files:
        to = folder + "/" + file
        if not verify_only and (not os.path.isfile(to) or os.path.exists(to + ".aria2")):
            hugging_face.fetch("%s/%s/resolve/%s/%s" % (hugging_face.SITE, entry["repo"], entry["revision"] or "main", file), to, size)
        if os.path.isfile(to) and file_hash.sha256(to) != wanted:  # a server would load what is at this name
            os.replace(to, to + ".wrong")
            die("wrong checksum: set aside as %s.wrong; download it again" % to)
        check_sha256(to, wanted)


def download(args):
    cards()
    name = args[0] if args else ""
    if name.startswith("neutts"):
        python("speak.py", ["download"] + args)
    if name == "voice":
        python("voice.py", ["download"] + args[1:])
    verify_only = args[1:2] == ["--verify-only"]
    if name in embed_models.MODELS and name not in ("rerank", "qwen3-0.6b"):  # those two as "embed" and "rerank" always were
        return fetch_embedding(name, verify_only)
    need_submodule()

    def get(repo, file, folder=MUSE_DIR):
        if not verify_only:
            fetch(repo, file, folder)

    def muse_fast_file():
        get("ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", os.path.basename(MUSE_FAST))
        check_sha256(MUSE_FAST, "744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762")
    # the checksums are the hub's of 25 and 26 December 2026
    if name == "muse-q4k":  # the boards take only this one
        get("meta-models/Muse-Glimmer-1.5-30B-GGUF", "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
        check_sha256(MUSE_DIR + "/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91")
    elif name == "muse-ternary":  # ternary feed-forward weights (HCHs), TQ1_0 repacks: GPUs only, the boards cannot take them
        fetch("HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-GGUF", "compat/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-TQ1_0.gguf", MUSE_DIR)
    elif name in ("muse", "muse-ternary-hybrid"):
        get("HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-Hybrid-GGUF", "compat/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-hybrid-TQ1_0.gguf")
        check_sha256(MUSE_DIR + "/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-hybrid-TQ1_0.gguf", "8f3efe68862e4ab8109b3c3d32a09777354ab06ef7d9667323d2654aef6643fd")
    elif name == "muse-iq3":  # IQ3_XXS (AtomicChat, Apache 2.0), 3 bit: fits a 12 GB card whole
        get("AtomicChat/Muse-Glimmer-1.5-30B-GGUF", "Muse-Glimmer-1.5-30B-IQ3_XXS.gguf")
        # --verify-only [FILE]: check a file that is already there
        check_sha256(args[2] if len(args) > 2 and args[2] else MUSE_DIR + "/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf", "53393fa7715f5e9b02cc9a0e6fddbb0d2ee751bfe32563ebb28d2c0796e1f7ff")
    elif name == "muse-glimmer15":  # the engine of "glimmer15 build": muse-fast's model file, and the tokenizer of Meta's packed repo
        muse_fast_file()
        fetch_glimmer15_tokenizer(get)
    elif name == "muse-dflash":
        fetch("meta-models/Muse-Glimmer-1.5-30B-GGUF", "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", MUSE_DIR)
    elif name == "muse-fast":  # both Apache 2.0
        muse_fast_file()
        get("ARRANCORE/DFlash2-Muse-Glimmer-1.5-30B-LowVRAM", os.path.basename(MUSE_DRAFT_SMALL))
        check_sha256(MUSE_DRAFT_SMALL, "e0642d7fee440b86a2426f4143ca257664e699ccbba25eae573be4aed22b649f")
    elif name == "deepseek":  # for "rusting run --deepseek"
        fetch_deepseek(get, verify_only)
    elif name in ("flash-next-iq2xs", "flash-next-iq3xxs"):  # for "start other NAME"
        fetch_flash_next(name, verify_only)
    elif name == "minicpm-o":  # for "start minicpm-o"
        fetch_minicpm_o(verify_only)
    elif name in ("embed", "rerank", "qwen3-0.6b"):  # the small models of "diet"
        fetch_small("embed" if name == "qwen3-0.6b" else name, get, verify_only)
    elif name == "aitherzeal":  # the checksum is the one of configs/models/qwen4-35b-a3b-mote.yaml
        folder = ROOT + "/models/qwen4-ternary"
        get("Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE", "AitherZeal-35B-v2-PTQ1_0-MoTE.gguf", folder)
        check_sha256(folder + "/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf", "100ba4d5f1bcc919d419416a03ae137d26d902785e11f52207d28cbfbf97c637")
    elif name == "loops":  # Looped-Qwen4 2.2 (MIT), for "rusting run --loops 2|3"
        fetch_loops(verify_only)
    elif name == "vision":  # Qwen4's image reader, for "rusting run"
        folder = ROOT + "/models/vision"
        if not verify_only and not os.path.isfile(folder + "/mmproj-Qwen4-35B-A3B-Q8_0.gguf"):
            fetch("ggml-org/Qwen4-35B-A3B-GGUF", "mmproj-Qwen4-35B-A3B-Q8_0.gguf", folder, "5582a44ed7ba36fa308da296ca31b1fd8874bb23")
        check_sha256(folder + "/mmproj-Qwen4-35B-A3B-Q8_0.gguf", "a9a7a9f782a7865bf7df063814d0c7914d4c726979c397f9bcad7bd8a79cc491")
    elif name == "dflash2":  # small draft model for --dflash
        fetch("unsloth/Qwen4-35B-A3B-GGUF", "MTP/" + os.path.basename(dflash_file()), os.path.dirname(dflash_file()))
    elif name in qwen4_files().FILES:  # a file of Qwen4 that is not Unsloth's, with its n-gram table beside it: "start rusting --model NAME"
        qwen4_files().download(name, fetch, say, die, verify_only)
    elif (name or "UD-IQ3_XXS") in qwen4_files().QUANTS:  # Unsloth's quants, at a fixed revision and checked: not Bantam's script, which takes the newest
        import hugging_face
        hugging_face.pinned(name or "UD-IQ3_XXS", verify_only)
    elif name in ("mixA", "mixB"):  # Bantam splices them from two quants; with those and the table in place its script fetches nothing
        import hugging_face
        top = BANTAM + "/models/unsloth"  # the only place where the script looks
        parts = [hugging_face.pinned(q, verify_only, top) for q in ("UD-IQ2_XXS", "UD-IQ2_M")]
        if not verify_only:
            table = top + "/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"
            if not os.path.exists(table):
                os.makedirs(os.path.dirname(table), exist_ok=True)
                qwen4_files().link(os.path.realpath(parts[0].replace("-00001-of-", "-00002-of-")), table)
            call(["scripts/setup_models.sh", name], cwd=BANTAM)
    else:
        die("download what? No checksum is kept for \"%s\", only for %s. Another file of Unsloth: bin/bun-engine get %s --file NAME"
            % (name, ", ".join(qwen4_files().QUANTS), qwen4_files().TABLE[0]))


def deepseek_here():
    from launchlib import DEEPSEEK_DIR, DEEPSEEK_FILES
    return all(os.path.isfile(DEEPSEEK_DIR + "/" + file) for file, _, _ in DEEPSEEK_FILES)


def muse_file():
    return MUSE_DIR + "/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-hybrid-TQ1_0.gguf"


def models():
    """MODEL: (what it is, is it there, the steps of "get" as words of this tool)"""
    embed_file = env("EMBED_MODEL") or ROOT + "/models/embed/Qwen3-Embedding-0.6B-Q8_0.gguf"
    build = [] if engine_built() else [["llama", "build"]]
    pools_module()
    import rusting
    ready = bool(env("RUSTING_BIN")) or os.path.isfile(RUSTING + "/target/release/rustingstrata")
    engine, qwen = [] if ready else [["rusting", "build"]], os.path.isfile(rusting.model())
    from launchlib import FLASH_NEXT
    flash_next = {n: ("Qwen3.8-Flash-Next %s (%.1f GB), on RustingStrata, untested on a card" % (FLASH_NEXT[n][0], sum(p[1] for p in flash_next_parts(n)) / 1e9),
                      all(qwen4_files().whole(p[0]) for p in flash_next_parts(n)) and ready, [["download", n]] + engine) for n in FLASH_NEXT}
    further = {n: ("%s (%.1f GB)" % (m["title"], m["bytes"] / 1e9), embed_models.here(n, m) and engine_built(), [["download", n]] + build)
               for n, m in embed_models.MODELS.items() if embed_models.startable(m) and n != embed_models.STANDARD["dense"]}
    return {
        **flash_next,
        **further,
        "qwen": ("Qwen4 on RustingStrata (about 28 GB)", qwen and ready, ([] if qwen else [["download", env("QUANT_NAME", "UD-IQ3_XXS")]]) + engine),
        "muse": ("Muse Glimmer 1.5 30B, ternary hybrid (11.7 GB), on RustingStrata", os.path.isfile(muse_file()) and ready, [["download", "muse"]] + engine),
        "deepseek": ("DeepSeek-V4.1-Flash (214 GB), on RustingStrata", deepseek_here() and ready, [["download", "deepseek"]] + engine),
        "minicpm-o": ("MiniCPM-o 5.5, text only, Q4_K_M (21.2 GB, more than 16 GB of RAM holds; never run here), on RustingStrata",
                      qwen4_files().whole(MINICPM_O) and ready, [["download", "minicpm-o"]] + engine),
        "embed": ("Qwen3-Embedding-0.6B (640 MB)", os.path.isfile(embed_file) and engine_built(), [["download", "embed"]] + build),
        "speak": ("NeuTTS Mini 1, text to speech (accept its terms on Hugging Face first)",
                  os.path.isdir(env("SPEAK_MODEL") or ROOT + "/models/speak/neutts-mini-1"), [["speak", "setup"], ["download", "neutts"]]),
        "voice": ("to talk with the model, on the CPU: hearing and a voice, as set on the web page \"Voice\" (without: Parakeet, 488 MB, and Thorsten, 67 MB)",
                  cli_voice.installed(), cli_voice.steps()),
        "aitherzeal": ("AitherZeal, ternary Qwen4 (23.5 GB, 16 GB more for the split file; wants 32 GB of RAM)",
                       os.path.isfile(TRUNK) and engine_built(), [["download", "aitherzeal"]] + build + [["split-model"]]),
    }


def installed():
    return ", ".join(n for n, m in models().items() if m[1]) or "nothing yet (bun-engine get)"
