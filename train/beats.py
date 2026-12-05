"""beats.py -- step 3: Beat This! over one track. Writes its beats and
downbeats, its per-frame scores (the activations), and a grid fitted
through the beats.

    software/tactus/train/py beats.py TRACK OUTDIR [--device cpu|mps]

Beat This! (JKU Linz, ISMIR 2024) hears the whole track at once: a log-mel
spectrogram (22.05 kHz, 128 bands, a frame every 20 ms) into a transformer,
which scores every frame for "a beat here" and "a downbeat here". The minimal
postprocessor keeps each local peak scoring over 50%, so its times come in
20 ms steps. The GRID is a straight line through all the beats (constant
tempo): it averages that rounding away and carries on through breakdowns,
where there is nothing to hear. How well the line fits is the check.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from beat_this.inference import Audio2Frames
from beat_this.model.postprocessor import Postprocessor

FPS = 50


def fit_grid(beats: np.ndarray) -> dict:
    """A constant tempo through the beats, by least squares. Each beat is
    numbered from the one before it (a gap rounds cleanly to 1 beat, or 2
    where one is missing), never from the first beat by one period: the
    beats come in 20 ms steps, so the median gap is off by up to 10 ms
    (460 ms for 128 bpm's 468.75), and that error, times hundreds of beats,
    would number them wrong."""
    gaps = np.diff(beats)
    period = float(np.median(gaps))
    for _ in range(3):
        n = np.concatenate([[0], np.cumsum(np.maximum(1, np.round(gaps / period)))])
        A = np.vstack([n, np.ones_like(n)]).T
        (period, start), *_ = np.linalg.lstsq(A, beats, rcond=None)
    res = beats - (period * n + start)
    return {"bpm": 60.0 / period, "period": period, "start": start,
            "residual_ms_sd": float(res.std() * 1000), "residual_ms_max": float(np.abs(res).max() * 1000),
            "skipped_beats": int(n[-1] + 1 - len(beats))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("track")
    ap.add_argument("outdir")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    if a.device == "mps" and not torch.backends.mps.is_available():
        sys.exit("FATAL: no GPU (MPS). Inside Claude Code's sandbox it is hidden: run outside it.")

    audio, sr = sf.read(a.track, dtype="float32", always_2d=True)
    t = time.perf_counter()
    a2f = Audio2Frames(checkpoint_path="final0", device=a.device)
    with torch.no_grad():
        beat_logits, downbeat_logits = a2f(audio, sr)
    beats, downbeats = Postprocessor(type="minimal", fps=FPS)(beat_logits, downbeat_logits)
    took = time.perf_counter() - t

    beats, downbeats = np.asarray(beats, float), np.asarray(downbeats, float)
    grid = fit_grid(beats)
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "beat_frames.npy", np.stack([beat_logits.float().cpu().numpy(), downbeat_logits.float().cpu().numpy()]))
    seconds = audio.shape[0] / sr
    (out / "beats.json").write_text(json.dumps({
        "track": a.track, "device": a.device, "seconds_taken": round(took, 1), "x_realtime": round(seconds / took, 1),
        "beats": [round(b, 3) for b in beats], "downbeats": [round(b, 3) for b in downbeats], "grid": grid,
    }, indent=1) + "\n")
    print(f"{len(beats)} beats, {len(downbeats)} downbeats in {took:.1f} s ({seconds / took:.0f}x real time, {a.device})")
    print(f"grid: {grid['bpm']:.4f} bpm; the beats sit {grid['residual_ms_sd']:.1f} ms (sd) off it, "
          f"{grid['residual_ms_max']:.1f} ms at most; {grid['skipped_beats']} grid beats with no beat")


if __name__ == "__main__":
    main()
