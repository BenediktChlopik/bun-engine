"""VoXtream3 for "bun-engine voice --tts voxtream3", run by the Python of its own environment (it needs PyTorch). Never run with the model yet.

usage (by voice_extras.py): python voice_voxtream.py REFERENCE.wav LANGUAGE THREADS
A line of JSON {"text": ...} comes in; the sound goes out as pieces of [4 bytes length][16 bit samples], an empty piece at the end."""
import json
import os
import struct
import sys
from importlib.resources import files
from pathlib import Path


def send(out, data=b""):
    out.write(struct.pack("<I", len(data)) + data)
    out.flush()


def main(reference, language, threads):
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # what the libraries print belongs into the log, not between the sound
    import numpy as np
    from voxtream.config import SpeechGeneratorConfig
    from voxtream.generator import SpeechGenerator
    configs = files("voxtream") / "_resources" / "configs"
    config = dict(json.loads((configs / "generator.json").read_text()), cpu_threads=int(threads))
    generator = SpeechGenerator(SpeechGeneratorConfig(**config), json.loads((configs / "speaking_rate.json").read_text()))
    send(out)  # ready
    for line in sys.stdin:
        for frame, _ in generator.generate_stream(prompt_audio_path=Path(reference), text=json.loads(line)["text"], language=language):
            send(out, (np.clip(np.asarray(frame, "float32").reshape(-1), -1, 1) * 32767).astype("<i2").tobytes())
        send(out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
