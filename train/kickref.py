"""kickref.py -- an answer key of kicks for one track, from the MIX: one kick
cut out of the mix and matched across it.

    software/tactus/train/py kickref.py DIR

DIR holds mix.wav and labels.json. The kick to match is a hit from the
labels' biggest kick group (any hit of it would do: they are one sample's
repeats). Writes kicks_ref.json, [time, match] pairs, as check.py reads it.

How: a 90 ms stretch of the mix from just before that kick, filtered to
30-400 Hz (the kick's body, where hats and claps are not), is slid along the
whole mix, the same filtered. At each place the match is the NORMALISED
CROSS-CORRELATION: how alike the two shapes are, whatever their level, 1.0
identical. Every repeat of that sample scores near 1 even under other
sounds, a different kick far less. Peaks over 0.8, at least 150 ms apart,
are the key -- unless the drum stem has no kick's low end there: a
bassline note can match a kick below 400 Hz. It finds THAT kick's repeats
only: a second kick sample in the track is not in it.
"""

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from numpy.lib.stride_tricks import sliding_window_view

SR = 44100
L = int(0.09 * SR)
LEAD = 0.005


def main() -> None:
    d = Path(sys.argv[1])
    lab = json.loads((d / "labels.json").read_text())
    kicks = [(int(g), s) for g, s in lab["groups"].items() if "kick" in s["names"] and int(g) >= 0]
    if not kicks:
        (d / "kicks_ref.json").write_text("[]\n")
        print("no kick group: no answer key")
        return
    g, _ = max(kicks, key=lambda kv: kv[1]["hits"])
    ts = sorted(h["t"] for h in lab["hits"] if h["group"] == g)
    t0 = ts[len(ts) // 2]

    x, sr = sf.read(d / "mix.wav", dtype="float64", always_2d=True)
    assert sr == SR, sr
    x = x.mean(1)
    N = 1 << int(np.ceil(np.log2(len(x) + L)))
    fr = np.fft.rfftfreq(N, 1 / SR)
    lp = np.fft.irfft(np.fft.rfft(x, N) * ((fr >= 30) & (fr <= 400)), N)[: len(x)]

    s0 = int((t0 - LEAD) * SR)
    tpl = lp[s0: s0 + L] - lp[s0: s0 + L].mean()
    tpl /= np.linalg.norm(tpl)
    c = np.fft.irfft(np.fft.rfft(lp, N) * np.conj(np.fft.rfft(tpl, N)), N)[: len(x) - L]
    cs = np.concatenate([[0], np.cumsum(lp ** 2)])
    ncc = c / (np.sqrt(cs[L: L + len(c)] - cs[: len(c)]) + 1e-9)

    step = 44
    n2 = ncc[::step]
    w = int(0.15 * SR / step)
    mx = sliding_window_view(np.pad(n2, w, constant_values=-1), 2 * w + 1).max(1)
    pk = np.where((n2 == mx) & (n2 > 0.5))[0]
    times = pk * step / SR + LEAD

    # a bassline note can have a kick's shape below 400 Hz (Eastside Sunset:
    # 134 offbeat "kicks" with nothing in the drum stem, the bass stem up
    # 31 dB): a match counts only if the drum stem has a kick's low end there,
    # within 15 dB of the template kick's
    drums = d / "drums.wav" if (d / "drums.wav").exists() else d / "drums.flac"   # FLAC once slimmed (pilot.py)
    dr, _ = sf.read(drums, dtype="float64", always_2d=True)
    dr = dr.mean(1)
    dlo = np.fft.irfft(np.fft.rfft(dr, N) * ((fr >= 30) & (fr <= 150)), N)[: len(dr)]
    lvl = lambda t: 10 * np.log10(np.mean(dlo[max(0, int(t * SR)): int((t + 0.06) * SR)] ** 2) + 1e-12)
    floor = lvl(t0) - 15
    ref, dropped = [], 0
    for t, p in zip(times, pk):
        if n2[p] >= 0.8 and lvl(t - LEAD) < floor:
            dropped += 1
            continue
        ref.append([round(float(t), 4), round(float(n2[p]), 3)])
    (d / "kicks_ref.json").write_text(json.dumps(ref) + "\n")
    print(f"template: group {g} at {t0:.3f} s; {sum(v >= 0.8 for _, v in ref)} kicks match 0.8+ "
          f"({dropped} more matched with no kick in the drum stem: the bass, dropped)")


if __name__ == "__main__":
    main()
