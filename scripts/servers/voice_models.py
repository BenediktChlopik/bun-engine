"""The ear and the mouth of "bun-engine voice" (voice.py), both on the processor: Parakeet TDT 0.6B v3 (NVIDIA, 25 languages, CC-BY-4.0) hears, through
sherpa-onnx; Piper speaks with the German voice of Thorsten Müller (CC0). Both files come from the releases of sherpa-onnx, checked by SHA-256.
Piper is GPL-3 and is installed into runs/voice, not part of this repository."""
import ctypes
import gzip
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VENV = os.environ.get("VOICE_VENV", ROOT + "/runs/voice/venv")
MODELS = os.environ.get("VOICE_MODELS", ROOT + "/models/voice")
PACKAGES = ("sherpa-onnx==2.0.4", "piper-tts==1.9.3", "numpy>=2,<3", "soundfile>=0.12,<1")
SOURCE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
EAR = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
MOUTH = "vits-piper-de_DE-thorsten-medium"
DETECTOR = "silero_vad.onnx"
FILES = {  # file: (where, SHA-256 of 30 December 2026)
    EAR + ".tar.bz2": ("asr-models/", "45894326b0394a80b928be7f80dad937e94275acd0ebbd8de356c95f4d539f9d"),
    MOUTH + ".tar.bz2": ("tts-models/", "50487d9c95fdf2191f31d2588569381063ba1591dcd4c7d4bdd30f12b2191714"),
    DETECTOR: ("asr-models/", "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6"),
}
HEARS = 16000   # samples a second that the ear and the detector want
LONG = 60       # seconds; a longer recording is heard in the pieces between its pauses


def die(message):
    sys.exit("voice: " + message)


# ---- the environment and the files

def in_venv(script):
    """sherpa-onnx and Piper have an environment of their own: start again with its Python"""
    if os.environ.get("VOICE_IN_VENV"):
        return
    python = VENV + "/bin/python"
    if not os.path.isfile(python):
        die("not set up yet: bin/bun-engine voice setup")
    sys.stdout.flush()
    os.execve(python, [python, script] + sys.argv[1:], dict(os.environ, VOICE_IN_VENV="1"))


def setup():
    python = VENV + "/bin/python"
    if not os.path.isfile(python):
        subprocess.run([sys.executable, "-m", "venv", VENV], check=True)
    subprocess.run([python, "-m", "pip", "install", *PACKAGES], check=True)


def missing(ear=True, mouth=True):
    """ear: Parakeet and its detector; mouth: the voice of Thorsten. Other ears and voices are in voice_extras.py"""
    there = (("%s/encoder.int8.weights" % EAR, "%s/tokens.txt" % EAR, DETECTOR) if ear else ()) + (("%s/de_DE-thorsten-medium.onnx.json" % MOUTH,) if mouth else ())
    return [f for f in there if not os.path.isfile("%s/%s" % (MODELS, f))]


def fetch(name, where, wanted, source=None, folder=None):
    folder = folder or MODELS
    part = "%s/%s.part" % (folder, name)
    print("fetching %s ..." % name, flush=True)
    seen = hashlib.sha256()
    with urllib.request.urlopen((source or SOURCE) + where + name, timeout=60) as r, open(part, "wb") as f:
        while data := r.read(2**20):
            seen.update(data)
            f.write(data)
    if seen.hexdigest() != wanted:
        os.replace(part, part[:-5] + ".wrong")
        die("wrong checksum: %s. Nothing of it is used" % name)
    unpack(part, name, folder)


def unpack(part, name, folder):
    """the checked file into its place: an archive opened, a .gz unpacked, anything else as it is"""
    if name.endswith(".tar.bz2"):
        target = "%s/%s" % (folder, name[:-8])
        shutil.rmtree(target + ".new", ignore_errors=True)
        with tarfile.open(part) as tar:
            tar.extractall(target + ".new", filter="data")
        shutil.rmtree(target, ignore_errors=True)
        os.replace("%s.new/%s" % (target, name[:-8]), target)
        shutil.rmtree(target + ".new")
        os.remove(part)
    elif name.endswith(".gz"):
        with gzip.open(part) as packed, open(part + ".open", "wb") as f:
            shutil.copyfileobj(packed, f, 2**20)
        os.replace(part + ".open", "%s/%s" % (folder, name[:-3]))
        os.remove(part)
    else:
        os.replace(part, "%s/%s" % (folder, name))


def download(ear=True, mouth=True):
    os.makedirs(MODELS, exist_ok=True)
    gone = missing(ear, mouth)
    for name, (where, wanted) in FILES.items():
        if any(f.split("/")[0] == name.replace(".tar.bz2", "") for f in gone):
            fetch(name, where, wanted)
    print("checksum ok, in %s" % MODELS)


# ---- hearing

def read_wav(file):
    """(samples as floats, rate) of a recording: WAV, FLAC, OGG or MP3"""
    import soundfile
    try:
        sound, rate = soundfile.read(file, dtype="float32", always_2d=True)
    except soundfile.LibsndfileError as e:
        raise ValueError("not a recording I can read (WAV, FLAC, OGG, MP3): %s" % e) from None
    return sound.mean(axis=1), rate


def to_rate(sound, rate, wanted=HEARS):
    """the same sound with another number of samples a second. First a mean over what one new sample stands for, or high tones would come back as low ones"""
    import numpy as np
    if rate == wanted or not len(sound):
        return sound
    step = rate / wanted
    if step > 1:
        wide = max(int(round(step)), 1)
        sound = np.convolve(sound, np.ones(wide, "float32") / wide, "same")
    return np.interp(np.arange(int(len(sound) / step)) * step, np.arange(len(sound)), sound).astype("float32")


class Ear:
    """speech to text. After `rest` seconds without work it leaves the RAM, about 850 MB, and comes back in two seconds"""

    def __init__(self, language="de", threads=0, rest=600):
        self.language, self.rest = language, rest
        self.threads = threads or max(1, min(4, (os.cpu_count() or 2) // 2))
        self.lock, self.model, self.used = threading.RLock(), None, 0.0
        if rest:
            threading.Thread(target=self.watch, daemon=True).start()

    def load(self):
        import sherpa_onnx
        with self.lock:
            self.used = time.monotonic()
            if self.model is None:
                p = "%s/%s/" % (MODELS, EAR)
                self.model = sherpa_onnx.OfflineRecognizer.from_transducer(encoder=p + "encoder.int8.onnx", decoder=p + "decoder.int8.onnx", joiner=p + "joiner.int8.onnx",
                                                                           tokens=p + "tokens.txt", model_type="nemo_transducer", num_threads=self.threads)
            return self.model

    def watch(self):
        while True:
            time.sleep(min(self.rest, 15))
            with self.lock:
                if self.model is not None and time.monotonic() - self.used > self.rest:
                    self.drop()
                    try:
                        ctypes.CDLL(None).malloc_trim(0)
                    except AttributeError:  # not glibc
                        pass
                    print("the ear rests: out of the RAM until somebody speaks", flush=True)

    def drop(self):
        self.model = None

    def speech(self, sound):
        """the parts of the sound with a voice in them"""
        import sherpa_onnx
        c = sherpa_onnx.VadModelConfig()
        c.silero_vad.model, c.silero_vad.min_speech_duration, c.silero_vad.min_silence_duration = MODELS + "/" + DETECTOR, 0.1, 0.5
        c.silero_vad.max_speech_duration, c.sample_rate = 25, HEARS
        vad, parts, size = sherpa_onnx.VoiceActivityDetector(c, buffer_size_in_seconds=120), [], c.silero_vad.window_size

        def take():
            while not vad.empty():
                parts.append(list(vad.front.samples))
                vad.pop()

        for at in range(0, len(sound) - size + 1, size):
            vad.accept_waveform(sound[at:at + size])
            take()
        vad.flush()
        take()
        return parts

    def words(self, sound):
        model = self.load()
        stream = model.create_stream()
        stream.accept_waveform(HEARS, sound)
        model.decode_stream(stream)
        self.used = time.monotonic()
        return stream.result.text.strip()

    def hear(self, sound, rate):
        """the words in a recording, "" if nobody speaks in it"""
        import numpy as np
        sound = to_rate(sound, rate)
        with self.lock:
            parts = self.speech(np.concatenate([sound, np.zeros(HEARS // 2, "float32")]))
            if not parts:
                return ""
            text = " ".join(filter(None, (self.words(p) for p in parts))) if len(sound) > LONG * HEARS else self.words(sound)
        if self.language == "de" and re.fullmatch(r"(yeah|yes|ya)[.!]?", text, re.I):  # a "Ja" alone is too short for it to notice the language
            text = "Ja."
        return text


# ---- speaking

class Mouth:
    """text to speech with Piper, German"""
    name, language = "thorsten", "de"

    def __init__(self):
        from piper_tts import PiperVoice
        p = "%s/%s/de_DE-thorsten-medium.onnx" % (MODELS, MOUTH)
        self.lock, self.model = threading.Lock(), PiperVoice.load(p, p + ".json")
        self.rate = self.model.config.sample_rate

    def speak(self, text):
        """the sound as it is made, 16 bit"""
        with self.lock:
            for chunk in self.model.synthesize(text):
                yield chunk.audio_int16_bytes
