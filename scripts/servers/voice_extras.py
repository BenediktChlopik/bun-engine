"""More ears, voices, a turn detector and bridge phrases for "bun-engine voice" (voice.py, issue #109). Each one is chosen; nothing here runs unasked.

  --stt tinyasr        TinyASR (dkaraush/tinyasr, GPL-3 or later): built on this PC with Rust from one pinned commit, not part of this repository
  --tts neutts-mini    NeuTTS Mini 1 (Neuphonic, NeuTTS Open License), the package "neutts"; its model asks you to accept terms on Hugging Face
  --tts voxtream3      VoXtream3 (code MIT, weights CC BY-NC 4.0: not for commercial use), in an environment of its own because it needs PyTorch
  --turn duplexturn    DuplexTurn-Nano (Apache-2.0), ONNX: is the sentence finished, and was that "mhm" or an interruption
  --bridge             short phrases, made once and kept in RAM, played while the model starts its answer"""
import ctypes as C
import glob
import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import time

import voice_models as models

TINY_REPO = "https://github.com/dkaraush/tinyasr"
TINY_COMMIT = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"   # of 29 December 2026
TINY_RAW = "https://raw.githubusercontent.com/dkaraush/tinyasr/%s/models/" % TINY_COMMIT
TINY_SUMS = dict(line.split() for line in """
am.tzf 51a75b6df8bdc1b1d220015c5a9849499dfe63b8e1c59b7e9d4fa5777f6bb827
ar.tzf 5fe1ead077de58c3ad899b9ca8f25bf64797872ca8f8a380d41a8ed927e8cbb4
be.tzf 550c75a2e67f7d9a8f9a294a30d174ea3d4e6823035ce7905581f034c406f744
bg-sr-hr-bs-sl-mk.tzf 633afa5ce0d5f8395bf340c40d74135e8c688e9039d7a29b2f3793ceb1fe55a9
bn.tzf acf676cdf33b97072f83224a5af7af105f1a4d86d7e448b6a4afc5d387cba791
el.tzf d3f8672c1908d2bcc34c92ee33b32ea89deea0c0e94559b923d5b4a7f3cc2361
en-es-it-pt.tzf 7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20
en-fa.tzf 026ec5da9f9eede7619f2c18e1fe2766a389dd6368f998572d2edc7cb9e36411
en-km.tzf 3c967ecf85208ef859f8610084df306b844f01a82f072aeda1413f960774d590
en-ru-uk.tzf 5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53
fa.tzf aaec798b1752cac92070a21f76ade1eb5773d118990345006f92891978a81514
fr-de.tzf bad824503ae2250abab9004e36e863746e540209e01200a2294314e185a6b226
gu-bn-pa-si-or-as.tzf 5199fb8981ed019731d7baa1b078043607814b9c10ee76f0ef741a4583d9c83d
he.tzf dcda824d137c690816796803af6dfccaab82beb3a1d9387e446803b12aa2d365
hi-mr-ur.tzf 5f537351717b1770462a9d5b5c073e02a8f861b7610afcf517f7b7127cff3840
hu-fi-et.tzf 1a9748a89206e1dd0d34111d36e9c26e6ce81118da9258287601adcaaebca353
id-ms.tzf 6182c427226c7ac59e92690fb86cde8414eba8ecb41af1d048bfb19d0e552756
ja.tzf a45ae9ceefd835f445129186d305162ee40a2c7603b2c8bd762e4a51cbb303d7
ka-hy.tzf 28977ea8f4dae34968e1bc8f717dc8c34773fdbad97e5991c4fa369e22e5d73b
kk-ky.tzf 8cebf29c2f128fbbeed46a93681f47303dc80d0418a723671ba56fe2c2da1f06
ko.tzf 90628502ceb88b0d06f7d47a0d01f2a2c5be7ff5df940050c8a58837396a24f0
ku.tzf 9036cad19914bbdef6e57e75632c397bfea8a38fa2c247ac07098deb73e4b04a
lt-lv.tzf 908d833e27a77289c20ff114b9567e45836d33eb7b79af037df649906b7d6991
mn.tzf 4ad0c074a4996f2e7de27a96504b5967fb53dc218b1c701c7c7b34d87f50f295
my.tzf d0deec7b8c745e5f66424c3b98e745d300b0c5f881372a040216dfcbdffda7ce
nl-sv-no-da-is-af.tzf f3953e13b986071c11fc333ae6d9ca973fc0a67e9364fb5203e4ac7082e8d234
pl-cs-sk.tzf 571550b959e5214de3d8426db75cf108eda63bb532795200c32f0838fbb91849
ro-sq.tzf 3ded1e7a2330cf38ebabbf1521d90f91ab6f3c32fbf01be009910fc190546d91
ta-te-kn-ml.tzf 650a602c38c3472f0edc7aed79419fa059dc1b8887dc2e49e2333503add04853
tg.tzf 33eaf337b15c98673606e8865be06aa5847c329aed16fd623ac80cdf46592785
th-lo.tzf eb8454822468b5d6b84846cd51ad92b1714278d435cefb818f8b43de68916e5c
tk.tzf 17c8a03f92f6a80f3d20536fea81b685b8fe801f7b2226c767cf0f27fb27c967
tr-az.tzf 84120b4649fa4d0d44888ef149d03cac9e4cdfd895d3dd17739f07cc63c85f67
tt-ba.tzf ef115fb5378a2dfed47504c39383fb64a57561fdc417044e1732a2959b7feb7c
uz.tzf 525696fb30a35ca5adb5615faec55553f451b9c2aa5401b33fa15bec2ae833b6
vi.tzf 3181dd5e2382c447fb09e204b90dd43f5cf93d44dab32ee20bb2b162cee139bb
yue.tzf 8e7cce5aed5c546930259bb7f0eb5073b72194c2a403775b5b30e00c32fec29e
zh.tzf 5c381dab6ed388ac485c957835e3fe0d67edaebf00c98163b0666dabab478eea
silero_vad.onnx 4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13
tinylid.bin 3c5a84e8ef21c8245f07a9fe1f3ea2c0bf1366b2a2db7ecc26668d491ecf8e79
""".strip().splitlines())
NEUTTS = "neutts==2.1.0"
NEUTTS_REPO = "neuphonic/neutts-mini-1"  # wants its terms accepted on Hugging Face (hf_login.py)
NEUTTS_LANGUAGES = ("en", "fr", "de", "es", "pt", "it", "ko", "zh", "ja")
NEUTTS_SPEAKERS = {"de": "jonas", "en": "arthur"}  # else the first that speaks the language
DUPLEX = "duplexturn[hub]==2.3.0"
DUPLEX_REPO, DUPLEX_REVISION = "neilonix88/DuplexTurn", "6a27d9c27e9a06edd3d9828b8773257bd5d91732"
VOXTREAM = "voxtream==0.3.2"
VOXTREAM_VENV = os.environ.get("VOXTREAM_VENV", models.ROOT + "/runs/voice/voxtream")
WORKER = os.path.dirname(os.path.abspath(__file__)) + "/voice_voxtream.py"
REFERENCE_TEXT = "Guten Tag. Ich lese diesen Satz ganz ruhig und deutlich vor, damit man meine Stimme gut hören kann."
BRIDGES = {"de": ("Einen Moment.", "Moment, ich überlege kurz.", "Gute Frage, einen Augenblick."), "en": ("One moment.", "Let me think.", "Good question, just a second."),
           "fr": ("Un instant.", "Laissez-moi réfléchir."), "es": ("Un momento.", "Déjame pensar."), "it": ("Un momento.", "Fammi pensare."),
           "nl": ("Een moment.", "Even nadenken."), "pl": ("Chwileczkę.", "Niech pomyślę."), "pt": ("Um momento.", "Deixa-me pensar.")}


def run(command, **more):
    try:
        subprocess.run(command, check=True, **more)
    except (OSError, subprocess.CalledProcessError) as e:
        models.die("this failed: %s (%s)" % (" ".join(command), e))


def pcm(sound):
    """floats from -1 to 1 as 16 bit"""
    import numpy as np
    return (np.clip(np.asarray(sound, "float32").reshape(-1), -1, 1) * 32767).astype("<i2").tobytes()


# ---- TinyASR: the ear

def tiny_folder():
    return models.MODELS + "/tinyasr"


def tiny_file(language):
    """the model file that knows the language: its name lists the languages"""
    for name in TINY_SUMS:
        if name.endswith(".tzf") and language in name[:-4].split("-"):
            return name
    raise ValueError("TinyASR has no model for \"%s\"" % language)


def heard_languages(language, hear=None):
    """the languages the ear listens for: --hear, else the answer's language and English"""
    return list(dict.fromkeys(x.strip() for x in (hear or language + ",en").split(",") if x.strip()))


def tiny_files(languages):
    try:
        wanted = [tiny_file(x) for x in languages]
    except ValueError as e:
        models.die(str(e))
    return list(dict.fromkeys(wanted + ["silero_vad.onnx"] + (["tinylid.bin"] if len(languages) > 1 else [])))


def tiny_missing(languages):
    return ["tinyasr/" + f for f in ["libtinyasr.so"] + tiny_files(languages) if not os.path.isfile(tiny_folder() + "/" + f)]


def tiny_build():
    """the library from the pinned commit: only src and include are checked out, the models are fetched one by one"""
    if not (shutil.which("git") and shutil.which("cargo")):
        models.die("--stt tinyasr is built on this PC and needs git and Rust (https://rustup.rs)")
    source = models.ROOT + "/runs/voice/tinyasr"
    if not os.path.isdir(source + "/.git"):
        run(["git", "clone", "--filter=blob:none", "--no-checkout", TINY_REPO, source])
    run(["git", "-C", source, "sparse-checkout", "set", "src", "include"])
    run(["git", "-C", source, "-c", "advice.detachedHead=false", "checkout", "--force", TINY_COMMIT])
    run(["cargo", "rustc", "--release", "--features", "c-api", "--lib", "--crate-type", "cdylib"], cwd=source, env=dict(os.environ, CARGO_TARGET_DIR=source + "/target"))
    os.makedirs(tiny_folder(), exist_ok=True)
    shutil.copy(source + "/target/release/libtinyasr.so", tiny_folder() + "/libtinyasr.so")


def tiny_download(languages):
    os.makedirs(tiny_folder(), exist_ok=True)
    for name in tiny_files(languages):
        if not os.path.isfile(tiny_folder() + "/" + name):
            models.fetch(name + ".gz", "", TINY_SUMS[name], source=TINY_RAW, folder=tiny_folder())


def tiny_library():
    lib = C.CDLL(tiny_folder() + "/libtinyasr.so")
    text, size, model, floats = C.c_char_p, C.c_size_t, C.c_void_p, C.c_void_p
    for name, result, arguments in (("tinyasr_load_file", model, (text, text, text, size)), ("tinyasr_free", None, (model,)), ("tinyasr_set_threads", None, (model, C.c_uint32)),
                                    ("tinyasr_file_new", model, (model, text, C.c_uint32, text, size)), ("tinyasr_file_push", None, (model, floats, size)),
                                    ("tinyasr_file_finish", None, (model,)), ("tinyasr_file_next", text, (model,)), ("tinyasr_file_free", None, (model,)),
                                    ("tinylid_load", model, (text, size)), ("tinylid_free", None, (model,)), ("tinylid_set_vad", C.c_int32, (model, text, size)),
                                    ("tinylid_detect", C.c_int32, (model, floats, size, text, text, size, C.c_void_p))):
        function = getattr(lib, name)
        function.restype, function.argtypes = result, arguments
    return lib


class TinyEar(models.Ear):
    """speech to text with TinyASR: one model per group of languages, and tinylid says which language a recording is in"""

    def __init__(self, languages, threads=0, rest=600):
        self.languages = languages
        super().__init__(languages[0], threads, rest)

    def load(self):
        with self.lock:
            self.used = time.monotonic()
            if self.model is None:
                self.model = self.open()
            return self.model

    def open(self):
        lib, folder, err, loaded, guess = tiny_library(), tiny_folder() + "/", C.create_string_buffer(300), {}, None
        for language in self.languages:
            name = tiny_file(language)
            if name not in loaded:
                loaded[name] = lib.tinyasr_load_file((folder + name).encode(), (folder + "silero_vad.onnx").encode(), err, len(err))
                if not loaded[name]:
                    raise RuntimeError("TinyASR: %s" % err.value.decode(errors="replace"))
                lib.tinyasr_set_threads(loaded[name], self.threads)
        if len(self.languages) > 1:
            with open(folder + "tinylid.bin", "rb") as f, open(folder + "silero_vad.onnx", "rb") as g:
                data, vad = f.read(), g.read()
            guess = lib.tinylid_load(data, len(data))
            if not guess or lib.tinylid_set_vad(guess, vad, len(vad)):
                raise RuntimeError("TinyASR: the language detector does not load")
        return lib, loaded, guess

    def drop(self):
        lib, loaded, guess = self.model
        for model in loaded.values():
            lib.tinyasr_free(model)
        if guess:
            lib.tinylid_free(guess)
        self.model = None

    def which(self, sound):
        """the language of the recording, "" if nobody speaks"""
        lib, _, guess = self.model
        if not guess:
            return self.languages[0]
        out, chance = C.create_string_buffer(32), C.c_float()
        found = lib.tinylid_detect(guess, sound.ctypes.data, len(sound), ",".join(self.languages).encode(), out, len(out), C.byref(chance))
        return out.value.decode() if found == 1 else ""

    def words(self, sound, language):
        """one recording in one language"""
        import numpy as np
        lib, loaded, _ = self.model
        sound = np.ascontiguousarray(np.concatenate([sound, np.zeros(models.HEARS // 2, "float32")]), "float32")  # quiet at the end, for the last word
        err = C.create_string_buffer(300)
        file = lib.tinyasr_file_new(loaded[tiny_file(language)], language.encode(), 0, err, len(err))
        if not file:
            raise RuntimeError("TinyASR: %s" % err.value.decode(errors="replace"))
        said = []
        try:
            lib.tinyasr_file_push(file, sound.ctypes.data, len(sound))
            lib.tinyasr_file_finish(file)
            while (part := lib.tinyasr_file_next(file)) is not None:
                said += [w["text"] for w in json.loads(part)]
        finally:
            lib.tinyasr_file_free(file)
        return " ".join(" ".join(said).split())

    def hear(self, sound, rate):
        """the words in a recording, "" if nobody speaks. TinyASR hears one language at a time and drops the rest: with several, the stretches between
        pauses are asked for theirs one by one. A change of language inside a sentence is not followed"""
        import numpy as np
        sound = np.ascontiguousarray(models.to_rate(sound, rate), "float32")
        with self.lock:
            self.load()
            runs = []  # [language, start, end]
            for start, end in stretches(sound) if len(self.languages) > 1 else [(0, len(sound))]:
                language = self.which(np.ascontiguousarray(sound[start:end]))
                if runs and language in ("", runs[-1][0]):
                    runs[-1][2] = end
                elif language:
                    runs.append([language, start, end])
            text = " ".join(filter(None, (self.words(sound[start:end], language) for language, start, end in runs)))
            self.used = time.monotonic()
        return text


def stretches(sound, pause=0.25, least=1.5):
    """(start, end) of the parts of a recording between its pauses, none shorter than `least` seconds: a language is hard to tell from less"""
    import numpy as np
    step = models.HEARS // 50
    whole = len(sound) // step
    if not whole:
        return [(0, len(sound))]
    level = np.sqrt((sound[:whole * step].reshape(whole, step) ** 2).mean(axis=1))
    quiet, cuts, still = level < max(0.005, 0.08 * float(np.percentile(level, 95))), [0], 0
    for i, is_quiet in enumerate(quiet):
        if is_quiet:
            still += 1
            continue
        middle = (i - still // 2) * step
        if still >= pause * 50 and middle - cuts[-1] >= least * models.HEARS:
            cuts.append(middle)
        still = 0
    if len(cuts) > 1 and len(sound) - cuts[-1] < least * models.HEARS:
        cuts.pop()
    return list(zip(cuts, cuts[1:] + [len(sound)]))


# ---- the voices

class NeuTTSMini:
    """NeuTTS Mini 1 in this process"""
    name, rate = "neutts-mini", 24000

    def __init__(self, language, speaker=None):
        from neutts import NeuTTSMini as Model
        self.language, self.lock = language, threading.Lock()
        self.model = Model(language=language, telemetry=False)
        self.rate = self.model.sample_rate
        names = getattr(self.model, "SPEAKERS", ())
        if speaker and names and speaker not in names:
            models.die("NeuTTS Mini 1 has no voice \"%s\"; there are: %s" % (speaker, ", ".join(names)))
        self.speaker = speaker or NEUTTS_SPEAKERS.get(language)

    def speak(self, text):
        with self.lock:
            for chunk in self.model.infer_stream(text, speaker=self.speaker, language=self.language):
                yield pcm(chunk)


def neutts_missing():
    """NeuTTS Mini 1 lies in Hugging Face's cache, where its package puts it: is it there?"""
    home = os.environ.get("HF_HOME") or (os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")) + "/huggingface"
    cache = os.environ.get("HF_HUB_CACHE") or home + "/hub"
    there = {os.path.basename(f) for f in glob.glob(glob.escape(cache) + "/models--neuphonic--neutts-mini-1/snapshots/*/*.gguf") if os.path.isfile(f)}
    return [] if {"neutts-backbone-q8_0.gguf", "neutts-decoder-q8_0.gguf"} <= there else ["NeuTTS Mini 1"]


class VoXtream:
    """VoXtream3 in a process of its own (voice_voxtream.py): a line of JSON in, sound out in pieces of a known length, an empty one at the end"""
    name, rate = "voxtream3", 24000

    def __init__(self, language, reference, threads=0, command=None, offline=True):
        python = VOXTREAM_VENV + "/bin/python"
        if command is None and not os.path.isfile(python):
            models.die("VoXtream3 is not set up: bin/bun-engine voice setup --tts voxtream3")
        env = dict(os.environ, HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", **({"HF_HUB_OFFLINE": "1"} if offline else {}))  # public models: no token
        self.lock = threading.Lock()
        self.worker = subprocess.Popen(command or [python, WORKER, reference, language, str(threads or 4)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        self.piece()  # the empty piece that says it is ready

    def piece(self):
        head = self.worker.stdout.read(4)
        if len(head) < 4:
            raise RuntimeError("VoXtream3 stopped; its message is in the log")
        return self.worker.stdout.read(struct.unpack("<I", head)[0])

    def speak(self, text):
        with self.lock:
            try:
                self.worker.stdin.write(json.dumps({"text": text}).encode() + b"\n")
                self.worker.stdin.flush()
            except OSError as e:  # not to be taken for a browser that hung up
                raise RuntimeError("VoXtream3 stopped; its message is in the log") from e
            done = False
            try:
                while data := self.piece():
                    yield data
                done = True
            except RuntimeError:
                done = True
                raise
            finally:
                while not done and self.piece():  # nobody listens any more: the rest must not be taken for the next sentence
                    pass


def reference_file():
    return models.MODELS + "/voxtream-reference.wav"


def make_reference():
    """the voice VoXtream3 copies, if you give none with --reference: a German sentence in the CC0 voice of Thorsten"""
    import wave
    mouth = models.Mouth()
    with wave.open(reference_file(), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(mouth.rate)
        f.writeframes(b"".join(mouth.speak(REFERENCE_TEXT)))


# ---- DuplexTurn: is it my turn?

def duplex_folder():
    return models.MODELS + "/duplexturn"


def duplex_missing():
    d = duplex_folder() + "/weights/duplexturn-nano/onnx"
    there = os.listdir(d) if os.path.isdir(d) else []
    return ["duplexturn/... " + part for part in ("eou", "duplex") if not any(f.endswith(part + "_int8.onnx") for f in there)]


class Turn:
    """DuplexTurn-Nano: from the sound, whether the speaker is done, and whether speech over the answer only agrees with it"""

    def __init__(self, threads=0, model=None):
        if model is None:
            from duplexturn import load_nano_onnx
            model = load_nano_onnx(duplex_folder(), num_threads=threads or 2)
        self.model, self.lock = model, threading.Lock()

    def judge(self, sound, rate, played=None, played_rate=0):
        """played: what this PC said in the same seconds, so that both end now"""
        user = models.to_rate(sound, rate)
        echo = None if played is None else models.to_rate(played, played_rate)
        with self.lock:
            out = self.model.predict(user, echo)
        complete = float(out["eou"][0]) >= 0.5  # COMPLETE, INCOMPLETE_HOLD, FILLER_HESITATION
        kinds = [float(x) for x in out["bargein"]]  # NO_USER, BACKCHANNEL, TRUE_INTERRUPT
        return {"complete": complete, "backchannel": echo is not None and kinds[1] > max(kinds[0], kinds[2])}


# ---- bridge phrases

def bridge_sounds(mouth, language):
    """the phrases in this voice, made once and kept in RAM"""
    return [b"".join(mouth.speak(text)) for text in BRIDGES.get(language, ())]


# ---- setting up and fetching

def setup(a, python):
    """what the chosen parts need on top of the ear and the voice of bun-engine"""
    if a.stt == "tinyasr":
        tiny_build()
    more = ([NEUTTS] if a.tts == "neutts-mini" else []) + ([DUPLEX] if a.turn == "duplexturn" else [])
    if more:
        run([python, "-m", "pip", "install", *more])
    if a.tts == "voxtream3":
        own = VOXTREAM_VENV + "/bin/python"
        if not os.path.isfile(own):
            run([sys.executable, "-m", "venv", VOXTREAM_VENV])
        run([own, "-m", "pip", "install", "torch<2.9", "torchaudio<2.9", "--index-url", "https://download.pytorch.org/whl/cpu"])  # without CUDA
        run([own, "-m", "pip", "install", VOXTREAM])


def download(a):
    """the chosen parts' models. NeuTTS and VoXtream3 put theirs into Hugging Face's cache"""
    if a.stt == "tinyasr":
        tiny_download(heard_languages(a.language, a.hear))
    if a.turn == "duplexturn" and duplex_missing():
        from huggingface_hub import snapshot_download
        try:
            snapshot_download(DUPLEX_REPO, revision=DUPLEX_REVISION, allow_patterns=["weights/duplexturn-nano/onnx/*int8.onnx"], local_dir=duplex_folder(), token=False)  # public
        except Exception as e:  # the hub's errors have many kinds
            models.die("DuplexTurn-Nano is not here: %s" % e)
    if a.tts == "neutts-mini":
        try:
            list(NeuTTSMini(a.language).speak(BRIDGES.get(a.language, BRIDGES["en"])[0]))
        except Exception as e:  # the hub's errors have many kinds
            import hf_login
            reason = hf_login.refused(NEUTTS_REPO)  # a failed login is only one of the things that can go wrong: ask
            models.die("NeuTTS Mini 1 is not here: %s%s" % (e, "\n" + reason if reason else ""))
    if a.tts == "voxtream3":
        if not os.path.isfile(reference_file()):
            make_reference()
        voice = VoXtream(a.language, reference_file(), offline=False)
        list(voice.speak(BRIDGES.get(a.language, BRIDGES["en"])[0]))  # a first sentence fetches what is loaded late
        voice.worker.terminate()
