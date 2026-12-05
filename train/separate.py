"""separate.py -- step 2: Demucs's fine-tuned drums and bass models over one
track, each stem written as a WAV beside a note of how long it took.

    software/tactus/train/py separate.py TRACK OUTDIR [--stems drums,bass]

htdemucs_ft is a bag of four models, one fine-tuned per stem (drums, bass,
other, vocals); only the ones asked for are run. Each takes the whole mix
and returns all four stems, but only its own is kept -- the one it was tuned
for. On the CPU for now (--device).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # an op MPS lacks runs on the CPU instead of failing

import numpy as np
import soundfile as sf
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("track")
    ap.add_argument("outdir")
    ap.add_argument("--stems", default="drums,bass")
    ap.add_argument("--device", default="cpu", help="cpu, or mps (the GPU: PyTorch 2.7's MPS refuses Demucs's first layer, a conv1d over 344k samples)")
    a = ap.parse_args()

    if a.device == "mps" and not torch.backends.mps.is_available():
        sys.exit("FATAL: no GPU (MPS). Inside Claude Code's sandbox it is hidden: run outside it.")
    dev = torch.device(a.device)

    bag = get_model("htdemucs_ft")
    want = a.stems.split(",")
    for s in want:
        if s not in bag.sources:
            sys.exit(f"FATAL: no stem {s!r}; there are {bag.sources}")

    audio, sr = sf.read(a.track, dtype="float32", always_2d=True)  # (samples, channels)
    if sr != bag.samplerate:
        sys.exit(f"FATAL: {sr} Hz; Demucs wants {bag.samplerate} (resample first)")
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    mix = torch.from_numpy(audio.T.copy())  # (channels, samples)

    # Demucs was trained on mixes scaled to mean 0, spread 1: do the same,
    # and undo it on the way out
    ref = mix.mean(0)
    mu, sd = ref.mean(), ref.std()
    x = ((mix - mu) / sd)[None]

    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    seconds = audio.shape[0] / sr
    log = {"track": a.track, "seconds": round(seconds, 1), "device": a.device, "threads": torch.get_num_threads(), "stems": {}}
    for s in want:
        i = bag.sources.index(s)
        model = bag.models[bag.weights.index([1.0 if j == i else 0.0 for j in range(len(bag.sources))])]
        t = time.perf_counter()
        with torch.no_grad():
            y = apply_model(model, x, device=dev, shifts=1, split=True, overlap=0.25, progress=False)
        took = time.perf_counter() - t
        stem = (y[0, model.sources.index(s)] * sd + mu).numpy().T
        sf.write(out / f"{s}.wav", stem, sr, subtype="PCM_24")
        log["stems"][s] = {"seconds_taken": round(took, 1), "x_realtime": round(seconds / took, 1)}
        print(f"{s}: {took:.1f} s for {seconds:.0f} s of music ({seconds / took:.1f}x real time)")
    (out / "separate.json").write_text(json.dumps(log, indent=1) + "\n")


if __name__ == "__main__":
    main()
