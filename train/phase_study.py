"""phase_study.py -- would an 8-bar evidence check keep tactus's beat off the "&"?

    software/tactus/train/py phase_study.py [OUT] [--weights FILE] [--jobs 6] [--split] [--show NAME ...]

training_notes 6.5. tactus's loop keeps the phase it locked to first, so on
a track whose kicks fall on the "&" as often as on the beat it can sit half
a beat out for good. This asks, without changing tactus, what a check that
each bar weighs the last 8 bars' evidence -- for the loop's phase against
half a beat over -- would decide, scored against Beat This!'s grid:

  RIGHT      the grid's phase has twice the evidence (and 8 hits' worth):
             a check would move a loop that sat on the "&" back
  WRONG      the "&" has twice: a check would move a right loop off
  undecided  neither: a check would leave the loop where it is

The hits are the network's (`tactus file`'s own: `tactus net` with the
built-in weights, or --weights FILE), picked as tactus picks them. What
votes, in turn: kicks; claps; hats (for the "&", so counted the other way);
and BACKBEAT claps -- a clap with another two beats away and none one beat
away, as on 2 and 4 (a clap on every "&" or every beat does not pass, nor a
roll). Each track's network answers are kept in data/trial/net/ (by the
weights' name), so a second run is quick. --split: a table for the tracks
split.json holds out and one for those learnt from (for a network trained
by `detect.py --split`, whose own tracks flatter it).
"""

import argparse
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import detect
import frontend

HERE = Path(__file__).resolve().parent
TACTUS = HERE.parent / "build" / "tactus"
BUILT_IN = HERE / "data" / "trial" / "detect_30ms_loud.bin"   # the built-in network's own weights
RATIO, MIN, WINDOW, STEP = 2.0, 8.0, 32, 4                     # beats
LOOK = 0.030                                                   # the network answers this late
# what votes: (all claps, hats on the "&", backbeat claps), kicks always at 1
VOTES = ((0.25, 0, 0), (0.25, 0.25, 0), (0, 0, 1), (0, 0, 2), (0, 0.25, 1), (0, 0.25, 2))


def answers(out: Path, k: str, e: dict, weights: Path, cache: Path) -> Path:
    """The network's answers to one track, cached: P (frames x 4) and the grid."""
    dst = cache / f"{k}.npz"
    if dst.exists():
        return dst
    with tempfile.TemporaryDirectory() as t:
        wav = out / k / "mix.wav"
        if not wav.exists():   # slimmed: from the source again, as pilot.py
            wav = Path(t) / "mix.wav"
            r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(Path(e["root"]) / e["source"]), "-vn",
                                "-ac", "2", "-ar", "44100", str(wav)], capture_output=True, text=True)
            if r.returncode:
                raise SystemExit(f"FATAL: ffmpeg on {k}: {r.stderr.strip()[:300]}")
        f = Path(t) / "p.f32"
        r = subprocess.run([str(TACTUS), "net", str(wav), str(f), "--weights", str(weights)],
                           capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"FATAL: tactus net on {k}: {r.stderr.strip()[:300]}")
        P = np.fromfile(f, dtype=np.float32).reshape(-1, 4)
        rate = json.loads(r.stderr.strip().splitlines()[-1]).get("rate", 44100)
    grid = np.array(json.loads((out / k / "beats.json").read_text())["grid"]["times"])
    np.savez_compressed(dst, P=P.astype(np.float16), grid=grid, rate=rate)
    return dst


def hits(f: Path) -> tuple[int, dict] | None:
    """Each kind of hit as (beat number, place in the beat -1/2..1/2) by the grid."""
    z = np.load(f)
    P, g, rate = z["P"].astype(np.float32), z["grid"], int(z["rate"])
    if not 118 <= 60 / float(np.median(np.diff(g))) <= 132.5:   # tactus's range
        return None
    hop, window, _ = frontend.sizes(rate)
    ev = {}
    for j, name in enumerate(("kick", "clap", "hat")):
        pk = detect.peaks(P[:, j], gap=int(round(0.1 * rate / hop)))
        t = (pk * hop + window) / rate - LOOK
        q = np.interp(t[(t > g[0]) & (t < g[-1])], g, np.arange(len(g)))
        ev[name] = (q, (q + .5) % 1 - .5)
        if name == "clap":
            d = np.abs(q[:, None] - q[None, :])
            back = (np.abs(d - 2) < .1).any(1) & ~(np.abs(d - 1) < .1).any(1)
            ev["backbeat"] = (q[back], ev["clap"][1][back])
    return len(g), ev


def windows(n: int, ev: dict, clap: float, hat: float, back: float) -> tuple[np.ndarray, np.ndarray]:
    """Per window: RIGHT and WRONG, as booleans."""
    w = []
    for s in range(0, max(1, n - WINDOW), STEP):
        on = off = 0.0
        for name, vote, flip in (("kick", 1.0, False), ("clap", clap, False), ("hat", hat, True), ("backbeat", back, False)):
            if not vote:
                continue
            q, p = ev[name]
            m = (q >= s) & (q < s + WINDOW)
            a, b = float(np.sum(np.abs(p[m]) < .1)), float(np.sum(np.abs(p[m]) > .4))
            if flip:
                a, b = b, a
            on, off = on + vote * a, off + vote * b
        w.append((on, off))
    w = np.array(w)
    return (w[:, 0] >= RATIO * w[:, 1]) & (w[:, 0] >= MIN), (w[:, 1] >= RATIO * w[:, 0]) & (w[:, 1] >= MIN)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=str(HERE / "data" / "pilot"))
    ap.add_argument("--weights", default=str(BUILT_IN))
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--split", action="store_true", help="a table each for split.json's held-out and learnt tracks")
    ap.add_argument("--show", nargs="*", default=[], help="tracks (part of the name) to show window by window")
    a = ap.parse_args()
    out, weights = Path(a.out), Path(a.weights)
    if not weights.exists():
        raise SystemExit(f"FATAL: no weights at {weights}")
    cache = HERE / "data" / "trial" / "net" / weights.stem
    cache.mkdir(parents=True, exist_ok=True)
    index = json.loads((out / "index.json").read_text())["tracks"]
    keys = sorted(k for k, e in index.items() if e.get("status") == "done")
    with ThreadPoolExecutor(a.jobs) as ex:
        files = list(ex.map(lambda k: answers(out, k, index[k], weights, cache), keys))
    tracks = {f.stem: h for f in files if (h := hits(f)) is not None}
    groups = {"": tracks}
    if a.split:
        sf = out / "split.json"
        if not sf.exists():
            raise SystemExit(f"FATAL: no {sf}: run split.py first")
        side = {k: v["set"] for k, v in json.loads(sf.read_text())["tracks"].items()}
        groups = {"held out by the split": {k: h for k, h in tracks.items() if side.get(k) == "test"},
                  "learnt from": {k: h for k, h in tracks.items() if side.get(k) == "train"}}
    for name, group in groups.items():
        print(f"{len(group)} tracks in range{', ' + name if name else ''}, network {weights.name}; "
              f"windows of {WINDOW // 4} bars, each bar")
        print("| votes (kicks at 1): claps / hats on the & / backbeat claps | right | WRONG | undecided | tracks >5% wrong |")
        print("|---|---|---|---|---|")
        for v in VOTES:
            r = x = n = 0
            bad = []
            for k, (beats, ev) in group.items():
                rw, ww = windows(beats, ev, *v)
                r, x, n = r + rw.sum(), x + ww.sum(), n + len(rw)
                if ww.mean() > 0.05:
                    bad.append(f"{k[:24]} {ww.mean():.0%}")
            print(f"| {v[0]} / {v[1]} / {v[2]} | {r / n:.1%} | {x / n:.2%} | {(n - r - x) / n:.1%} | {'; '.join(bad)} |")
        print()
    for frag in a.show:
        for k, (beats, ev) in tracks.items():
            if frag in k:
                cells = []
                for v in VOTES:
                    rw, ww = windows(beats, ev, *v)
                    cells.append(f"{rw.mean():.0%}/{ww.mean():.0%}")
                print(f"  {k[:40]:40s} right/WRONG by votes as above: {'  '.join(cells)}")


if __name__ == "__main__":
    sys.exit(main())
