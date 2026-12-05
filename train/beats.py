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


def fit_grid(beats: np.ndarray, duration: float) -> dict:
    """The beat grid: a time for every beat of the track, from before its
    start to after its end.

    1. NUMBER the beats gap by gap: a gap of about one period is the next
       beat, of two a missing one. Never from the first beat by one period:
       the beats come in 20 ms steps, so the median gap is off by up to 10 ms
       (460 ms for 128 bpm's 468.75), and that error, times hundreds of
       beats, would number them wrong. Each beat is measured from the last
       one that was ON the beat: one landing more than a fifth of a period
       off a whole number of periods is an EXTRA (Beat This! puts some in a
       fill or a broken breakdown) and is set aside -- counted as a beat,
       it would number every later beat wrong. Eight in a row off phase
       mean the phase itself moved, and the walk follows it. The period is the median of the last
       16 single gaps, so a tempo that moves is followed.
    2. A STRAIGHT LINE through the numbered beats (a constant tempo), by
       least squares, refitted without beats more than a tenth of a beat off
       it. It averages the 20 ms rounding away and carries on through
       breakdowns, where there is nothing to hear.
    3. If the line does not fit (the beats sd 15 ms or more off it, or more
       than a tenth of them off it), the tempo moves: a LOCAL line instead,
       through the beats within 16 of each one."""
    beats = np.asarray(beats, float)
    period = float(np.median(np.diff(beats)))
    kept, n, recent, extra, missed = [beats[0]], [0], [period], 0, 0
    for t in beats[1:]:
        g = t - kept[-1]
        p = float(np.median(recent[-16:]))
        k = int(round(g / p))
        if k < 1 or (abs(g - k * p) > 0.2 * p and missed < 8):
            extra += 1                          # off the beat's phase: set aside
            missed += 1
            continue
        missed = 0                              # 8 off phase in a row: the phase itself moved
        kept.append(t)
        n.append(n[-1] + k)
        if k == 1:
            recent.append(g)
    kept, n = np.array(kept), np.array(n, float)

    use = np.ones(len(kept), bool)
    for _ in range(4):
        A = np.vstack([n[use], np.ones(int(use.sum()))]).T
        (P, c), *_ = np.linalg.lstsq(A, kept[use], rcond=None)
        res = kept - (P * n + c)
        use = np.abs(res) < 0.1 * P
    constant = bool(res[use].std() < 0.015 and use.mean() > 0.9)

    if constant:
        m = np.arange(np.floor(-c / P) - 1, np.ceil((duration - c) / P) + 2)
        times = c + P * m
        fit = P * n + c
    else:
        nums = np.arange(n.min(), n.max() + 1)
        times = np.empty(len(nums))
        for i, m in enumerate(nums):
            w = use & (np.abs(n - m) <= 16)
            if w.sum() < 4:
                w = np.abs(n - m) <= 16
            pp = np.polyfit(n[w], kept[w], 1)
            times[i] = np.polyval(pp, m)
        p0, p1 = times[1] - times[0], times[-1] - times[-2]
        before = times[0] - p0 * np.arange(int(np.ceil(times[0] / p0)) + 1, 0, -1)
        after = times[-1] + p1 * np.arange(1, int(np.ceil((duration - times[-1]) / p1)) + 2)
        times = np.concatenate([before, times, after])
        fit = np.interp(n, nums, times[len(before): len(before) + len(nums)])
        P = float(np.median(np.diff(times)))
        c = float(times[0])
    r = (kept - fit)[use]
    return {"bpm": 60.0 / P, "period": float(P), "start": float(times[0]), "constant": constant,
            "residual_ms_sd": float(r.std() * 1000), "residual_ms_max": float(np.abs(r).max() * 1000),
            "missing_beats": int(n[-1] + 1 - len(kept)), "extra_beats": extra, "off_grid": int((~use).sum()),
            "times": [round(float(x), 4) for x in times]}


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
    grid = fit_grid(beats, audio.shape[0] / sr)
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "beat_frames.npy", np.stack([beat_logits.float().cpu().numpy(), downbeat_logits.float().cpu().numpy()]))
    seconds = audio.shape[0] / sr
    (out / "beats.json").write_text(json.dumps({
        "track": a.track, "device": a.device, "seconds_taken": round(took, 1), "x_realtime": round(seconds / took, 1),
        "beats": [round(b, 3) for b in beats], "downbeats": [round(b, 3) for b in downbeats], "grid": grid,
    }, indent=1) + "\n")
    print(f"{len(beats)} beats, {len(downbeats)} downbeats in {took:.1f} s ({seconds / took:.0f}x real time, {a.device})")
    print(f"grid: {grid['bpm']:.4f} bpm, {'constant' if grid['constant'] else 'MOVING (a local line per beat)'}; "
          f"the beats sit {grid['residual_ms_sd']:.1f} ms (sd) off it, {grid['residual_ms_max']:.1f} ms at most; "
          f"{grid['missing_beats']} grid beats with no beat, {grid['extra_beats']} extra beats dropped, "
          f"{grid['off_grid']} beats off it")


if __name__ == "__main__":
    main()
