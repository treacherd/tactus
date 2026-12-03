"""A synthetic DJ-set excerpt with exact labels, for scoring the detector.

Five sections, the cases tactus exists for, with the tempo moving the way a
set moves (a slow ramp, then a short DJ bump):

  intro      16 bars  kick 4/4, closed hats on the 16ths            122.0
  groove     32 bars  + clap on 2 and 4, open hat and bass on the
                      offbeats                               122.0 -> 124.0
  breakdown  16 bars  no kick, no bass: a pad, rims off the beat,
                      hats on the offbeats in the second half          124.0
  drop       32 bars  the groove again, bumped to 125 over bars 8-9
  breakbeat  16 bars  kick on 1, the "a" of 2 and the "and" of 3; snare
                      on 2 and 4; hats only between beats, so beat 3 is
                      EMPTY                                            125.0

Writes NAME.wav (48 kHz mono, 16 bit) and NAME.json beside it:

  beats    every beat: t, bar, beat (0-3), bpm, hits (instruments on it)
  onsets   every hit: t, inst, band (low / mid / high)
  sections name, t0, t1

A hit's time is its first sample. The pad has no onset: it fades in over
seconds. Deterministic: the same seed makes the same file.

    .venv/bin/python tactus/bench/synth.py [--out tactus/bench/out] [--name set]
"""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np

RATE = 48000
BAND = {"kick": "low", "bass": "low", "clap": "mid", "snare": "mid", "rim": "mid",
        "chat": "high", "ohat": "high"}


def tail(x: np.ndarray, ms: float = 10) -> np.ndarray:
    """A short fade at the end, so a cut-off sample does not click."""
    n = min(len(x), int(ms / 1000 * RATE))
    x[-n:] *= np.linspace(1, 0, n)
    return x


def instruments(rng: np.random.Generator) -> dict[str, np.ndarray]:
    def t(seconds: float) -> np.ndarray:
        return np.arange(int(seconds * RATE)) / RATE

    def noise(seconds: float) -> np.ndarray:
        return rng.standard_normal(int(seconds * RATE))

    k = t(0.35)
    sweep = 2 * np.pi * np.cumsum(48 + 120 * np.exp(-k / 0.025)) / RATE
    kick = np.sin(sweep) * np.exp(-k / 0.13)
    click = noise(0.003) * np.linspace(1, 0, int(0.003 * RATE)) * 0.25
    kick[: len(click)] += click

    def hat(seconds: float, decay: float) -> np.ndarray:
        n = noise(seconds + 2 / RATE)
        hp = np.diff(np.diff(n))  # two first differences: a 12 dB/oct high pass
        return hp / 4 * np.exp(-t(seconds) / decay)

    c = t(0.25)
    band = np.convolve(np.diff(noise(0.25 + 1 / RATE)), np.ones(6) / 6, mode="same")
    clap = band * np.exp(-c / 0.06)

    s = t(0.25)
    snare = 0.6 * np.convolve(noise(0.25), np.ones(3) / 3, mode="same") * np.exp(-s / 0.09) \
        + 0.7 * np.sin(2 * np.pi * 190 * s) * np.exp(-s / 0.05)

    r = t(0.06)
    rim = (np.sin(2 * np.pi * 1700 * r) + 0.6 * np.sin(2 * np.pi * 820 * r)) * np.exp(-r / 0.012)

    b = t(0.32)
    bass = np.sin(2 * np.pi * 55 * b) + 0.3 * np.sin(2 * np.pi * 110 * b)
    bass *= np.minimum(1, b / 0.012) * np.exp(-b / 0.16)

    kit = {"kick": kick * 0.9, "chat": hat(0.05, 0.012) * 0.10, "ohat": hat(0.25, 0.07) * 0.14,
           "clap": clap * 0.35, "snare": snare * 0.45, "rim": rim * 0.22, "bass": bass * 0.40}
    return {name: tail(x.astype(np.float64)) for name, x in kit.items()}


# per section: which instruments hit on which 16th of the bar
PATTERNS = {
    "intro": {"kick": [0, 4, 8, 12], "chat": list(range(16))},
    "groove": {"kick": [0, 4, 8, 12], "clap": [4, 12], "ohat": [2, 6, 10, 14], "bass": [2, 6, 10, 14],
               "chat": [1, 3, 5, 7, 9, 11, 13, 15]},
    "breakdown": {"rim": [3, 6, 11]},
    "breakdown2": {"rim": [3, 6, 11], "chat": [2, 6, 10, 14]},
    "breakbeat": {"kick": [0, 7, 10], "snare": [4, 12], "chat": [2, 3, 6, 10, 11, 14]},
}


def plan() -> list[tuple[str, str, float, float]]:
    """(section, pattern, bpm at its start, bpm at its end) per bar."""
    bars: list[tuple[str, str, float, float]] = []
    for i in range(16):
        bars.append(("intro", "intro", 122.0, 122.0))
    for i in range(32):
        bars.append(("groove", "groove", 122 + 2 * i / 32, 122 + 2 * (i + 1) / 32))
    for i in range(16):
        bars.append(("breakdown", "breakdown" if i < 8 else "breakdown2", 124.0, 124.0))
    for i in range(32):
        a = 124 + min(1, max(0, (i - 8) / 2))
        z = 124 + min(1, max(0, (i - 7) / 2))
        bars.append(("drop", "groove", a, z))
    for i in range(16):
        bars.append(("breakbeat", "breakbeat", 125.0, 125.0))
    return bars


def build(seed: int = 1) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    kit = instruments(rng)

    # the time of every 16th, the tempo moving smoothly within each bar
    steps: list[tuple[float, float]] = []  # (time, bpm)
    t = 0.5  # a little silence first
    bars = plan()
    for section, pattern, a, z in bars:
        for s in range(16):
            bpm = a + (z - a) * s / 16
            steps.append((t, bpm))
            t += 60 / bpm / 4
    length = t + 1.0
    x = np.zeros(int(length * RATE) + RATE)

    beats, onsets, sections = [], [], []
    for b, (section, pattern, _, _) in enumerate(bars):
        if not sections or sections[-1]["name"] != section:
            if sections:
                sections[-1]["t1"] = steps[b * 16][0]
            sections.append({"name": section, "t0": steps[b * 16][0]})
        hits_at: dict[int, list[str]] = {}
        for inst, where in PATTERNS[pattern].items():
            for s in where:
                hits_at.setdefault(s, []).append(inst)
        for s in range(16):
            when, bpm = steps[b * 16 + s]
            insts = hits_at.get(s, [])
            for inst in insts:
                gain = 1.0 if inst in ("kick", "bass") else rng.uniform(0.8, 1.0)
                at = int(round(when * RATE))
                hit = kit[inst]
                x[at: at + len(hit)] += hit * gain
                onsets.append({"t": round(when, 6), "inst": inst, "band": BAND[inst]})
            if s % 4 == 0:
                beats.append({"t": round(when, 6), "bar": b, "beat": s // 4, "bpm": round(bpm, 4),
                              "hits": insts})
    sections[-1]["t1"] = steps[-1][0] + 60 / steps[-1][1] / 4

    # the pad under the breakdown: an A minor chord fading in and out over seconds
    bd = next(s for s in sections if s["name"] == "breakdown")
    i0, i1 = int(bd["t0"] * RATE), int(bd["t1"] * RATE)
    tt = np.arange(i1 - i0) / RATE
    pad = sum(np.sin(2 * np.pi * f * tt) + np.sin(2 * np.pi * f * 1.003 * tt) for f in (220.0, 261.63, 329.63))
    env = np.minimum(1, tt / 3.0) * np.minimum(1, (tt[-1] - tt) / 3.0)
    x[i0:i1] += pad * env * 0.025

    x += rng.standard_normal(len(x)) * 10 ** (-66 / 20)  # a noise floor
    x *= 10 ** (-1 / 20) / np.max(np.abs(x))            # peak at -1 dBFS
    labels = {"rate": RATE, "seed": seed, "beats": beats, "onsets": onsets, "sections": sections,
              "bands": BAND}
    return x, labels


def write_wav(path: Path, x: np.ndarray) -> None:
    pcm = np.clip(np.round(x * 32767), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(Path(__file__).parent / "out"))
    ap.add_argument("--name", default="set")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    x, labels = build(a.seed)
    write_wav(out / f"{a.name}.wav", x)
    (out / f"{a.name}.json").write_text(json.dumps(labels, indent=1))
    print(f"{out / a.name}.wav: {len(x) / RATE:.1f} s, {len(labels['beats'])} beats, "
          f"{len(labels['onsets'])} hits, sections {', '.join(s['name'] for s in labels['sections'])}")


if __name__ == "__main__":
    main()
