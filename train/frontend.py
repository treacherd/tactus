"""frontend.py -- what the network hears, the training's copy of tactus's
src/mel.hpp, and the check that the two agree.

    software/tactus/train/py frontend.py check [DIR ...]

mel_frames(x, sr) is the network's input: a log-mel spectrogram, 64 bands
from 30 Hz to 16 kHz, a frame every 5 ms looking at the last 23 ms, the level
evened out by the track's LOUD level as it goes (mel.hpp says why: live, the whole track's level
is not known in advance). From step 6 on, training uses this, so what the
network learns from is what tactus will give it.

check, on each pilot track DIR (default: three of them):
  1. without the running level, this is librosa's melspectrogram at 44.1 kHz
     (what steps 5's networks were trained on), to rounding;
  2. tactus's C++ (`tactus mel`) gives the same frames as this, at 44.1 kHz
     and on the same audio resampled to 48 kHz;
  3. how close 48 kHz frames come to 44.1 kHz ones -- the window and hop keep
     their length in time, so they should be near, not equal;
  4. how far the level it is evened by sits from the whole track's.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
TACTUS = HERE.parent / "build" / "tactus"
BANDS, FMIN, FMAX = 64, 30.0, 16000.0
REF_RATE, REF_WINDOW = 44100, 1024
LEVEL_SECONDS, SILENCE, TARGET_POWER, FLOOR = 30.0, 1e-6, 0.01, 1e-10
PRIOR_DB, PRIOR_SECONDS = -10.6, 10.0   # where the running level starts, and its weight (mel.hpp)


def sizes(sr: int) -> tuple[int, int, int]:
    """hop, window, fft size: the window and hop keep their length in time."""
    hop = int(sr / 200)
    window = int(round(REF_WINDOW * sr / REF_RATE))
    nfft = 1 << int(np.ceil(np.log2(window)))
    return hop, window, nfft


def hann(n: int) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)   # periodic, as librosa's


def running_level(x: np.ndarray, sr: int) -> np.ndarray:
    """Each frame's mean square to even the level by: the samples since the
    last frame (the first frame: its whole window) update a running mean --
    of everything until LEVEL_SECONDS, then a moving average that long --
    unless they are silent. Starts at PRIOR_DB, counted as PRIOR_SECONDS
    already heard."""
    hop, window, _ = sizes(sr)
    n = 1 + (len(x) - window) // hop
    ends = window + hop * np.arange(n)
    starts = np.concatenate([[0], ends[:-1]])
    c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    ms = (c[ends] - c[starts]) / (ends - starts)
    memory = LEVEL_SECONDS * sr / hop
    level, updates, out = 10 ** (PRIOR_DB / 10), int(round(PRIOR_SECONDS * sr / hop)), np.empty(n)
    for i in range(n):
        if ms[i] >= SILENCE:
            updates += 1
            level += (ms[i] - level) / min(updates, memory)
        out[i] = level
    return out


SHORT_SECONDS, RISE_SECONDS, FALL_DB_PER_MIN = 3.0, 10.0, 2.0   # the "loud" level (loud_level)


def loud_level(x: np.ndarray, sr: int) -> np.ndarray:
    """Each frame's mean square to even the level by, following the track's
    LOUD level rather than its average: the last SHORT_SECONDS' power (silence
    left out), which the level follows up with a RISE_SECONDS time constant
    and down by at most FALL_DB_PER_MIN -- so a breakdown lowers it a dB or
    two, not five, and its low sounds are not lifted to look like kicks.
    Starts at PRIOR_DB."""
    hop, window, _ = sizes(sr)
    n = 1 + (len(x) - window) // hop
    ends = window + hop * np.arange(n)
    starts = np.concatenate([[0], ends[:-1]])
    c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    ms = (c[ends] - c[starts]) / (ends - starts)
    dt = hop / sr
    a_short, a_rise, fall = 1 - np.exp(-dt / SHORT_SECONDS), 1 - np.exp(-dt / RISE_SECONDS), FALL_DB_PER_MIN / 60 * dt
    short = 10 ** (PRIOR_DB / 10)
    level = PRIOR_DB
    out = np.empty(n)
    for i in range(n):
        if ms[i] >= SILENCE:
            short += (ms[i] - short) * a_short
        s_db = 10 * np.log10(short)
        level = level + (s_db - level) * a_rise if s_db > level else max(s_db, level - fall)
        out[i] = 10 ** (level / 10)
    return out


def mel_frames(x: np.ndarray, sr: int, level: str = "loud") -> np.ndarray:
    """(frames, BANDS) dB. level "loud" (tactus: loud_level), "running" (a
    30 s average, tried first: in a breakdown it fell 5.8 dB and the
    breakdown's low sounds looked like kicks), "track" (the step 5 training:
    the whole track's RMS), or "none"."""
    hop, window, nfft = sizes(sr)
    n = 1 + (len(x) - window) // hop
    w = hann(window)
    scale = (REF_WINDOW * np.sum(hann(REF_WINDOW) ** 2)) / (nfft * np.sum(w ** 2))
    idx = np.arange(window)[None, :] + hop * np.arange(n)[:, None]
    P = np.abs(np.fft.rfft(x[idx] * w, nfft)) ** 2
    fb = librosa.filters.mel(sr=sr, n_fft=nfft, n_mels=BANDS, fmin=FMIN, fmax=FMAX)
    E = (P @ fb.T.astype(np.float64)) * scale
    if level == "running":
        gain = TARGET_POWER / running_level(x, sr)
    elif level == "loud":
        gain = TARGET_POWER / loud_level(x, sr)
    elif level == "track":
        gain = np.full(n, TARGET_POWER / (np.mean(x.astype(np.float64) ** 2) + 1e-18))
    else:
        gain = np.ones(n)
    return (10 * np.log10(E * gain[:, None] + FLOOR)).astype(np.float32)


def tactus_mel(path: Path) -> tuple[np.ndarray, dict]:
    with tempfile.NamedTemporaryFile(suffix=".f32") as f:
        r = subprocess.run([str(TACTUS), "mel", str(path), f.name], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"FATAL: tactus mel {path}: {r.stderr.strip()}")
        M = np.fromfile(f.name, dtype=np.float32).reshape(-1, BANDS)
    return M, json.loads(r.stderr.strip().splitlines()[-1])


def compare(a: np.ndarray, b: np.ndarray, quiet_db: float = -80) -> str:
    """Differences in dB where either is above quiet_db (the floor's own
    rounding is not a difference anyone hears)."""
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    loud = (a > quiet_db) | (b > quiet_db)
    d = np.abs(a - b)[loud]
    return f"{n} frames: max {d.max():.4f} dB, 99.9% under {np.quantile(d, 0.999):.4f}, mean {d.mean():.5f}"


def check(dirs: list[Path]) -> None:
    if not TACTUS.exists():
        raise SystemExit(f"FATAL: no {TACTUS}: build tactus first (cmake --build build)")
    for d in dirs:
        print(f"== {d.name}")
        x, sr = sf.read(d / "mix.wav", dtype="float32", always_2d=True)
        x = x.mean(1)
        x = x[: 90 * sr]                                   # 90 s is plenty
        hop, window, nfft = sizes(sr)
        L = librosa.feature.melspectrogram(y=x, sr=sr, n_fft=nfft, hop_length=hop, n_mels=BANDS, fmin=FMIN,
                                           fmax=FMAX, center=False, power=2.0)
        print("  1. this, no level, against librosa at 44.1 kHz:  ", compare(mel_frames(x, sr, "none"),
                                                                       (10 * np.log10(L + FLOOR)).T))
        with tempfile.TemporaryDirectory() as t:
            w44 = Path(t) / "x44.wav"
            sf.write(w44, x, sr, subtype="FLOAT")
            C44, info = tactus_mel(w44)
            P44 = mel_frames(x, sr)
            print(f"  2. tactus against this, 44.1 kHz (hop {info['hop']}, window {info['window']}, fft {info['fft']}):",
                  compare(C44, P44))
            x48 = librosa.resample(x, orig_sr=sr, target_sr=48000, res_type="soxr_vhq").astype(np.float32)
            w48 = Path(t) / "x48.wav"
            sf.write(w48, x48, 48000, subtype="FLOAT")
            C48, info = tactus_mel(w48)
            P48 = mel_frames(x48, 48000)
            print(f"     tactus against this, 48 kHz (hop {info['hop']}, window {info['window']}, fft {info['fft']}):  ",
                  compare(C48, P48))
        # 48 kHz frames against 44.1 kHz ones at the same times
        t44 = (window + hop * np.arange(len(P44))) / sr
        h48, w48_, _ = sizes(48000)
        t48 = (w48_ + h48 * np.arange(len(P48))) / 48000
        j = np.clip(np.round((t44 * 48000 - w48_) / h48).astype(int), 0, len(P48) - 1)
        near = np.abs(t48[j] - t44) < 0.0006
        print("  3. 48 kHz against 44.1 kHz, the nearest frame (<0.6 ms apart):", compare(P48[j][near], P44[near]))
        off = 10 * np.log10(np.mean(x.astype(np.float64) ** 2) / loud_level(x, sr))
        print(f"  4. the loud level against the whole 90 s's: at 1 s {off[200]:+.1f} dB, 10 s {off[2000]:+.1f}, "
              f"30 s {off[6000]:+.1f}, 60 s {off[12000]:+.1f}, 89 s {off[-1]:+.1f}")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] != "check":
        raise SystemExit(__doc__)
    pilot = HERE / "data" / "pilot"
    dirs = [Path(a) for a in sys.argv[2:]] or [pilot / k for k in
                                               ("03-on-deck-b37d176c", "04-espacial-conexao-81211095",
                                                "03-till-the-end-5bd2173c")]
    check(dirs)
