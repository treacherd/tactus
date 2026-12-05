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
4. NAMES. Each group is named from what it is like (describe()) and from
   ADTOF's vote on its hits (adtof_drums.json, if there): name() says how.
   A hit in no group is named kick or clap on its own where ADTOF backs it
   (name_alone()); "known" lists the names whose answer it then has.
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


def stem(d: Path, name: str) -> Path:
    """A stem Demucs wrote: NAME.wav, or NAME.flac once pilot.py --slim has
    compressed it."""
    w = d / f"{name}.wav"
    return w if w.exists() or not (d / f"{name}.flac").exists() else d / f"{name}.flac"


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


def physics(S: np.ndarray, times: np.ndarray, prints: np.ndarray) -> np.ndarray:
    """Each hit's physics, four numbers per hit (columns: low, centre,
    flatness, ring_ms) -- what describe() summarises per group, and what a
    hit can be characterised by without a name."""
    f_mel = librosa.mel_frequencies(n_mels=MELS + 2, fmin=30, fmax=16000)[1:-1]
    f = librosa.fft_frequencies(sr=SR, n_fft=1024)
    mid, high = (f >= 300) & (f < 16000), (f >= 5000) & (f < 16000)
    out = np.zeros((len(times), 4))
    for i, (t, pr) in enumerate(zip(times, prints)):
        spec = (10 ** (pr / 10)).sum(1)
        f0 = int(round(t * SR / HOP_PRINT))
        new = np.maximum(S[:, f0: f0 + 6] - S[:, max(0, f0 - 5)][:, None], 1e-12)[mid].mean(1)
        e = 10 * np.log10(S[high, f0: f0 + 50].sum(0) + 1e-12)
        pk = int(np.argmax(e[:6]))
        out[i] = [spec[f_mel < 150].sum() / spec.sum(), (spec * f_mel).sum() / spec.sum(),
                  np.exp(np.mean(np.log(new))) / np.mean(new),
                  int(np.argmax(np.r_[e[pk:] < e[pk] - 20, True])) * 5]
    return out


def describe(S: np.ndarray, times: np.ndarray, prints: np.ndarray) -> dict:
    """What a group of hits is like, from its members (medians, so one odd
    hit does not move it):
    - low: the share of the arrived energy below 150 Hz (the kick's band)
    - centre: where the arrived energy sits, Hz
    - flatness, 300 Hz-16 kHz, of what arrived in its first 30 ms: 0 is a pure
      tone (a stab, a pitched blip), 1 is white noise (a clap, a hat)
    - ring: how long the 5-16 kHz part takes to fall 20 dB from its peak, ms
      (up to 250): an open hat rings, a closed one does not"""
    f_mel = librosa.mel_frequencies(n_mels=MELS + 2, fmin=30, fmax=16000)[1:-1]
    pw = 10 ** (prints.mean(0) / 10)
    spec = pw.sum(1)
    f = librosa.fft_frequencies(sr=SR, n_fft=1024)
    mid, high = (f >= 300) & (f < 16000), (f >= 5000) & (f < 16000)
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
    """A group's names -- tactus's six, for the kit only -- from what it is
    like and from ADTOF's vote (g["adtof"]: the share of the group's hits
    ADTOF marks as each of its classes, on the drum stem). A group can carry
    two names (a kick with a clap on it). Read off the pilot's first tracks
    (2026-12-05): physics alone took offbeat hats centred at 3-4 kHz for
    claps and hats centred at 9 kHz for perc, and bass leaking into the drum
    stem for kicks; ADTOF's vote mends all three.
    - kick: 40% or more of it below 150 Hz, and ADTOF hears a kick in most
      of its hits -- or a snare: ADTOF misses a kick under a clap
    - clap (clap and snare, as in tactus): ADTOF hears a snare in most of
      its hits (it has no clap; a clap comes out as its snare) -- unless it
      hears a hi-hat in 90%+ of them and the group plays on the "&": then
      it is the offbeat hat
    - hat: centred above 5 kHz, or above 2.5 kHz with ADTOF hearing a hat;
      open (ohat) if its top end rings 60 ms+
    - perc: the rest that is percussive (flatness 0.1+). ADTOF calls perc
      hi-hat too, so its hat vote alone does not make a hat
    - nothing: near a pure tone -- a stab, a pitched blip, the bass
      Without ADTOF's vote, physics alone (the rules of the first track)."""
    a = g.get("adtof")
    if a is None:
        return name_physics(g)
    names = []
    if g["low"] >= 0.4 and (a["kick"] >= 0.5 or a["snare"] >= 0.5):
        names.append("kick")
    # ADTOF hears a hi-hat in nearly every hit and it plays on the "&": the
    # offbeat open hat, whatever snare ADTOF also hears in it (on the pilot
    # these were called claps, and a network trained on the other tracks
    # heard them as hats: Road's 918 at 6.7 kHz, Protobop's seven groups)
    on_and = sum(c for p, c in g.get("positions", {}).items() if p.endswith("&")) / max(1, g.get("hits", 1))
    offbeat_hat = a["hihat"] >= 0.9 and on_and >= 0.6
    if a["snare"] >= 0.5 and not (offbeat_hat and not names):
        names.append("clap")
    if names:
        return names
    if offbeat_hat:
        return ["ohat" if g["ring_ms"] >= 60 else "hat"]
    if g["centre"] >= 5000 or (g["centre"] >= 2500 and a["hihat"] >= 0.5):
        return ["ohat" if g["ring_ms"] >= 60 else "hat"]
    if g["flatness"] >= 0.1:
        return ["perc"]
    return []


def name_physics(g: dict) -> list[str]:
    """Physics alone, the first track's rules: kick 40%+ below 150 Hz; hat
    centred above 5 kHz, or above 3 kHz and very noisy; clap noisy and
    ringing, centred 1-4 kHz; perc the rest that is percussive."""
    names = []
    kick = g["low"] >= 0.4
    if kick:
        names.append("kick")
    hat = not kick and (g["centre"] >= 5000 or (g["flatness"] >= 0.5 and g["centre"] >= 3000))
    noisy_ring = g["flatness"] >= 0.35 and g["ring_ms"] >= 75
    if not hat and noisy_ring and (kick or 1000 <= g["centre"] <= 4000):
        names.append("clap")
    elif hat:
        names.append("ohat" if g["ring_ms"] >= 60 else "hat")
    elif not kick and g["flatness"] >= 0.1:
        names.append("perc")
    return names


ADTOF_CLASSES = ("kick", "snare", "tom", "hihat", "cymbal")


def adtof_at(d: Path, times: np.ndarray) -> dict | None:
    """For each hit, whether ADTOF (adtof_drums.json) marks each of its
    classes within 25 ms, once ADTOF's clock is put on ours (the median
    offset of its hits from our nearest onsets). None without ADTOF."""
    f = d / "adtof_drums.json"
    if not f.exists():
        return None
    a = {k: np.array(v) for k, v in json.loads(f.read_text())["hits"].items()}
    every = np.concatenate([v for v in a.values() if len(v)] or [np.array([])])
    if not len(every) or not len(times):
        return None
    dd = np.array([times[np.argmin(np.abs(times - t))] - t for t in every])
    dd = dd[np.abs(dd) <= 0.05]
    shift = float(np.median(dd)) if len(dd) else 0.0
    return {c: np.array([len(a.get(c, [])) > 0 and bool(np.min(np.abs(a[c] + shift - t)) <= 0.025) for t in times])
            for c in ADTOF_CLASSES}


def name_alone(h: dict, at: dict, i: int) -> tuple[list[str], list[str]]:
    """A hit in no group, named on its own -- only where ADTOF backs it, and
    only kick and clap: (names, the names whose answer is known). HDBSCAN
    leaves out hits that vary, and a kick varies with whatever lands on it
    (on the pilot's first tracks most missed kicks were these). Kick: 40%+
    of the hit below 150 Hz and ADTOF hearing a kick or a snare there; clap:
    ADTOF hearing a snare. Its hat and perc stay unknown."""
    names = []
    if h["low"] >= 0.4 and (at["kick"][i] or at["snare"][i]):
        names.append("kick")
    if at["snare"][i]:
        names.append("clap")
    return names, ["kick", "clap"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--min-group", type=int, default=12, help="smallest group HDBSCAN may call a sound")
    a = ap.parse_args()
    d = Path(a.dir)
    x = load_mono(stem(d, "drums"))
    beats = json.loads((d / "beats.json").read_text())
    gr = beats["grid"]
    grid = np.array(gr["times"]) if "times" in gr else gr["start"] + gr["period"] * np.arange(int(1e4))

    def beat_no(t):
        """beats since grid beat 0, fractional; the grid may bend (beats.py)"""
        return np.interp(t, grid, np.arange(len(grid)))

    def period_at(t):
        return float(np.interp(t, grid[1:], np.diff(grid)))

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
    bar_offset = int(round(float(beat_no(first)))) % 4

    hits = []
    for t, g, lv in zip(times, group, levels):
        q = float(beat_no(t)) * 4               # sixteenths since grid beat 0
        s = int(round(q))
        b = s // 4 - bar_offset
        hits.append({"t": round(float(t), 4), "group": int(g), "level_db": round(float(lv), 1),
                     "bar": b // 4 + 1, "beat": b % 4 + 1, "six": "1e&a"[s % 4],
                     "off_ms": round((q - s) * period_at(t) / 4 * 1000, 1)})

    groups = {}
    means = []
    at = adtof_at(d, times)
    S = np.abs(librosa.stft(x, n_fft=1024, hop_length=HOP_PRINT)) ** 2   # power, for describe()
    for g in sorted(set(group)):
        idx = np.where(group == g)[0]
        pos = {}
        for i in idx:
            key = f"{hits[i]['beat']}{hits[i]['six']}"
            pos[key] = pos.get(key, 0) + 1
        groups[int(g)] = {"hits": int(len(idx)), "level_db": round(float(np.median(levels[idx])), 1),
                          "positions": dict(sorted(pos.items(), key=lambda kv: -kv[1])[:6]),
                          "off_ms_sd": round(float(np.std([hits[i]["off_ms"] for i in idx])), 1)}
        groups[int(g)].update(describe(S, times[idx], prints[idx]))
        if at is not None:
            groups[int(g)]["adtof"] = {c: round(float(at[c][idx].mean()), 2) for c in ADTOF_CLASSES}
        # a hit in no group is not named: it is left out of training, not guessed
        groups[int(g)]["names"] = name(groups[int(g)]) if g >= 0 else []
        for i in idx:
            hits[i]["names"] = groups[int(g)]["names"]
        means.append(prints[idx].mean(0))
    # every hit's own physics too, grouped or not (the user, 2026-12-05: a hit
    # can be characterised rather than named)
    for h, (lo, ce, fl, ri) in zip(hits, physics(S, times, prints)):
        h.update({"low": round(float(lo), 2), "centre": int(ce), "flat": round(float(fl), 2), "ring_ms": int(ri)})
    # a hit in no group, named on its own where ADTOF backs it (name_alone)
    alone = 0
    if at is not None:
        for i, h in enumerate(hits):
            if h["group"] < 0:
                h["names"], h["known"] = name_alone(h, at, i)
                alone += bool(h["names"])
    np.save(d / "group_means.npy", np.array(means))
    (d / "labels.json").write_text(json.dumps({"bar_offset": bar_offset, "first_sound": first,
                                                "pca_explained": round(float(pca.explained_variance_ratio_.sum()), 3),
                                                "groups": groups, "hits": hits}, indent=1) + "\n")
    print(f"{len(times)} onsets; PCA's 16 numbers keep {pca.explained_variance_ratio_.sum():.0%} of the fingerprints' variation; "
          f"{len(set(group)) - (1 if -1 in group else 0)} groups, {int(np.sum(group == -1))} hits in none "
          f"({alone} of them named on their own: kick or clap, ADTOF backing)")
    print("  group  hits  low  centre  flat  ring  names          where")
    for g, s in groups.items():
        print(f"  {g:5d} {s['hits']:5d} {s['low']:4.2f} {s['centre']:6d} {s['flatness']:5.2f} {s['ring_ms']:4d}  "
              f"{'+'.join(s['names']) or '-':14s} {s['positions']}")


if __name__ == "__main__":
    main()
