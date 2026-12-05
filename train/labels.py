"""labels.py -- step 4: labels from a drum stem. Every hit found, given a
fingerprint, grouped with its repeats, and placed on the bar.

    software/tactus/train/py labels.py DIR

DIR holds drums.wav (separate.py) and beats.json (beats.py); labels.json is
written beside them, with a per-group summary and each group's averaged
sound, group_means.npy (the track's kit, as fingerprints).

1. ONSETS. Spectral flux: how much louder each frequency band got since a
   moment ago, summed over the bands, every 2.9 ms. A hit is a peak of it.
   Offline, the peak picker can look ahead as well as back. Each peak is then
   moved to where the sound actually starts: the steepest rise of a 1 ms
   envelope within the 15 ms before it.
2. FINGERPRINTS. What ARRIVED in the first 80 ms of each hit (the power
   after the onset less what was ringing just before it), as a log-mel
   spectrogram: 64
   bands from 30 Hz to 16 kHz, a frame every 5 ms, in dB below the hit's own
   loudest point. That is its shape, whatever its level. The level is kept
   apart.
3. GROUPS. Repeats of one sample have near-identical fingerprints, so they
   sit close together. PCA squeezes the 1,088 numbers of a fingerprint into
   the 16 that vary most. HDBSCAN then finds the dense clusters and leaves
   a hit that is like nothing else unlabelled (group -1).
4. NAMES. Each group is named from what it is like (name(), describe()):
   the kick from its low end, a clap and a hat from how noisy they are and
   how they ring, perc for the rest, and nothing for a near pure tone.
5. THE BAR. Each hit's place on the fitted grid: bar, beat, sixteenth, and
   how far off the sixteenth in ms. Bar 1 is the music's own first sound,
   not Beat This!'s downbeat (step 3).
"""

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA

SR = 44100
HOP_FLUX = 128          # 2.9 ms
HOP_PRINT = 220         # 5 ms
PRINT_FRAMES = 17       # 80 ms from the onset (frame 0 holds the onset)
MELS = 64


def load_mono(path: Path) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SR:
        raise SystemExit(f"FATAL: {path} is {sr} Hz, not {SR}")
    return x.mean(1)


def find_onsets(x: np.ndarray) -> np.ndarray:
    flux = librosa.onset.onset_strength(y=x, sr=SR, hop_length=HOP_FLUX, n_fft=1024, n_mels=128, fmin=30, fmax=16000)
    peaks = librosa.onset.onset_detect(onset_envelope=flux, sr=SR, hop_length=HOP_FLUX, units="samples",
                                       pre_max=3, post_max=3, pre_avg=30, post_avg=10, delta=0.15, wait=8)
    # refine: the steepest rise of a 1 ms envelope in the 15 ms before the peak
    w = 44
    env = np.sqrt(np.convolve(x ** 2, np.ones(w) / w, "same"))
    out = []
    for p in peaks:
        a = max(1, p - int(0.015 * SR))
        seg = 20 * np.log10(env[a: p + 1] + 1e-9)
        rise = seg[w:] - seg[:-w] if len(seg) > w else np.diff(seg)
        out.append((a + int(np.argmax(rise)) + (w if len(seg) > w else 0) // 2) / SR)
    return np.array(out)


def fingerprints(x: np.ndarray, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    M = librosa.feature.melspectrogram(y=x, sr=SR, n_fft=1024, hop_length=HOP_PRINT, n_mels=MELS, fmin=30, fmax=16000, center=False)
    D = 10 * np.log10(M + 1e-10)
    prints, levels = [], []
    for t in times:
        f0 = int(round(t * SR / HOP_PRINT))  # frame whose window starts at the onset
        patch = M[:, f0: f0 + PRINT_FRAMES]
        if patch.shape[1] < PRINT_FRAMES:
            patch = np.pad(patch, ((0, 0), (0, PRINT_FRAMES - patch.shape[1])))
        # what ARRIVED: the power after the onset less what was ringing just
        # before it (the frame ending at the onset), so a hat after a kick is
        # printed as a hat, not as a hat plus the kick's tail
        before = M[:, max(0, f0 - 5)] if f0 >= 5 else np.zeros(MELS)
        new = 10 * np.log10(np.maximum(patch - before[:, None], 0) + 1e-10)
        top = new.max()
        prints.append(np.clip(new - top, -60, 0))
        levels.append(top)
    return np.array(prints), np.array(levels)


def describe(x: np.ndarray, times: np.ndarray, prints: np.ndarray) -> dict:
    """What a group of hits is like, from its members (medians, so one odd
    hit does not move it):
    - low: the share of the arrived energy below 150 Hz (the kick's band)
    - centre: where the arrived energy sits, Hz
    - flatness, 300 Hz-8 kHz, of what arrived in its first 30 ms: 0 is a pure
      tone (a stab, a pitched blip), 1 is white noise (a clap, a hat)
    - ring: how long the 5-16 kHz part takes to fall 20 dB from its peak, ms
      (up to 250): an open hat rings, a closed one does not"""
    f_mel = librosa.mel_frequencies(n_mels=MELS + 2, fmin=30, fmax=16000)[1:-1]
    pw = 10 ** (prints.mean(0) / 10)
    spec = pw.sum(1)
    S = np.abs(librosa.stft(x, n_fft=1024, hop_length=HOP_PRINT)) ** 2
    f = librosa.fft_frequencies(sr=SR, n_fft=1024)
    mid, high = (f >= 300) & (f < 8000), (f >= 5000) & (f < 16000)
    flats, rings = [], []
    for t in times:
        f0 = int(round(t * SR / HOP_PRINT))
        new = np.maximum(S[:, f0: f0 + 6] - S[:, max(0, f0 - 5)][:, None], 1e-12)[mid].mean(1)
        flats.append(np.exp(np.mean(np.log(new))) / np.mean(new))
        e = 10 * np.log10(S[high, f0: f0 + 50].sum(0) + 1e-12)
        pk = int(np.argmax(e[:6]))
        rings.append(int(np.argmax(np.r_[e[pk:] < e[pk] - 20, True])) * 5)
    return {"low": round(float(spec[f_mel < 150].sum() / spec.sum()), 2),
            "centre": int((spec * f_mel).sum() / spec.sum()),
            "flatness": round(float(np.median(flats)), 2), "ring_ms": int(np.median(rings))}


def name(g: dict) -> list[str]:
    """A group's names, from what it is like -- tactus's six, for the kit
    only. Rough on purpose, and read off one track (Drivin Me Crazy): the
    pilot's 20 tracks and ADTOF check them. A group can carry two names (a
    kick with a clap on it).
    - kick: 40% or more of it below 150 Hz
    - clap (clap and snare, as in tactus): noisy (flatness 0.35+), ringing
      75 ms+, centred 1-4 kHz -- or on a kick, where the kick moves the centre
    - hat: very noisy (0.5+), centred above 3 kHz; open (ohat) if it rings
      60 ms+
    - perc: the rest that is percussive (flatness 0.1+)
    - nothing: near a pure tone -- a stab or a pitched blip, as tactus
      leaves stabs unnamed"""
    names = []
    kick = g["low"] >= 0.4
    if kick:
        names.append("kick")
    noisy_ring = g["flatness"] >= 0.35 and g["ring_ms"] >= 75
    if noisy_ring and (kick or 1000 <= g["centre"] <= 4000):
        names.append("clap")
    elif not kick and g["flatness"] >= 0.5 and g["centre"] >= 3000:
        names.append("ohat" if g["ring_ms"] >= 60 else "hat")
    elif not kick and g["flatness"] >= 0.1:
        names.append("perc")
    return names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--min-group", type=int, default=12, help="smallest group HDBSCAN may call a sound")
    a = ap.parse_args()
    d = Path(a.dir)
    x = load_mono(d / "drums.wav")
    beats = json.loads((d / "beats.json").read_text())
    P, c = beats["grid"]["period"], beats["grid"]["start"]

    times = find_onsets(x)
    prints, levels = fingerprints(x, times)
    flat = prints.reshape(len(prints), -1)
    pca = PCA(n_components=16, random_state=0).fit(flat)
    z = pca.transform(flat)
    group = HDBSCAN(min_cluster_size=a.min_group, min_samples=5).fit_predict(z)

    # the bar: the music's first sound (the mix's, from beats.json's track) sets beat 1
    mix = load_mono(Path(beats["track"]))
    env = np.sqrt(np.convolve(mix ** 2, np.ones(441) / 441, "same"))[::441]
    first = int(np.argmax(env > 10 ** (-40 / 20))) * 0.01
    bar_offset = int(round((first - c) / P)) % 4

    hits = []
    for t, g, lv in zip(times, group, levels):
        q = (t - c) / P * 4                     # sixteenths since grid beat 0
        s = int(round(q))
        b = s // 4 - bar_offset
        hits.append({"t": round(float(t), 4), "group": int(g), "level_db": round(float(lv), 1),
                     "bar": b // 4 + 1, "beat": b % 4 + 1, "six": "1e&a"[s % 4],
                     "off_ms": round((q - s) * P / 4 * 1000, 1)})

    groups = {}
    means = []
    for g in sorted(set(group)):
        idx = np.where(group == g)[0]
        pos = {}
        for i in idx:
            key = f"{hits[i]['beat']}{hits[i]['six']}"
            pos[key] = pos.get(key, 0) + 1
        groups[int(g)] = {"hits": int(len(idx)), "level_db": round(float(np.median(levels[idx])), 1),
                          "positions": dict(sorted(pos.items(), key=lambda kv: -kv[1])[:6]),
                          "off_ms_sd": round(float(np.std([hits[i]["off_ms"] for i in idx])), 1)}
        groups[int(g)].update(describe(x, times[idx], prints[idx]))
        # a hit in no group is not named: it is left out of training, not guessed
        groups[int(g)]["names"] = name(groups[int(g)]) if g >= 0 else []
        for i in idx:
            hits[i]["names"] = groups[int(g)]["names"]
        means.append(prints[idx].mean(0))
    np.save(d / "group_means.npy", np.array(means))
    (d / "labels.json").write_text(json.dumps({"bar_offset": bar_offset, "first_sound": first,
                                                "pca_explained": round(float(pca.explained_variance_ratio_.sum()), 3),
                                                "groups": groups, "hits": hits}, indent=1) + "\n")
    print(f"{len(times)} onsets; PCA's 16 numbers keep {pca.explained_variance_ratio_.sum():.0%} of the fingerprints' variation; "
          f"{len(set(group)) - (1 if -1 in group else 0)} groups, {int(np.sum(group == -1))} hits in none")
    print("  group  hits  low  centre  flat  ring  names          where")
    for g, s in groups.items():
        print(f"  {g:5d} {s['hits']:5d} {s['low']:4.2f} {s['centre']:6d} {s['flatness']:5.2f} {s['ring_ms']:4d}  "
              f"{'+'.join(s['names']) or '-':14s} {s['positions']}")


if __name__ == "__main__":
    main()
