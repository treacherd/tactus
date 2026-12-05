"""check.py -- step 4's scores: a track's labels (labels.py) against ADTOF's
transcription (adtof.py), and against an answer key of kicks if the folder
has one (kicks_ref.json: one kick's waveform matched across the mix,
kickref.py).

    software/tactus/train/py check.py DIR

Prints the scores and writes them to check.json. Each source's constant
offset (where in a hit's attack it puts the time) is measured on the kicks
and removed before matching, within 25 ms.
"""

import collections
import json
import sys
from pathlib import Path

import numpy as np

WIN = 0.025
CLASSES = ("kick", "snare", "tom", "hihat", "cymbal")


def nearest(ts: np.ndarray, t: float) -> float:
    return float(np.min(np.abs(ts - t))) if len(ts) else np.inf


def offset(ts: np.ndarray, ref: np.ndarray) -> float:
    if not len(ts) or not len(ref):
        return 0.0
    d = np.array([ts[np.argmin(np.abs(ts - r))] - r for r in ref])
    d = d[np.abs(d) <= 0.05]
    return float(np.median(d)) if len(d) else 0.0


def scores(d: Path) -> dict:
    hits = json.loads((d / "labels.json").read_text())["hits"]
    out = {"hits": len(hits)}
    ours_kick = np.array([h["t"] for h in hits if "kick" in h.get("names", [])])
    adtof = {}
    for src in ("drums", "mix"):
        f = d / f"adtof_{src}.json"
        if f.exists():
            adtof[src] = {k: np.array(v) for k, v in json.loads(f.read_text())["hits"].items()}

    ref_file = d / "kicks_ref.json"
    if ref_file.exists() and json.loads(ref_file.read_text()):
        k = np.array(json.loads(ref_file.read_text()))
        ref = k[k[:, 1] >= 0.8, 0]
        key = {"kicks": int(len(ref))}
        for label, ts in [("ours", ours_kick)] + [(f"adtof_{s}", a.get("kick", np.array([]))) for s, a in adtof.items()]:
            ts = ts - offset(ts, ref)
            key[label] = int(sum(nearest(ts, r) <= WIN for r in ref))
        out["answer_key"] = key

    # ADTOF (drum stem) on our clock, by its kicks against ours
    a = adtof.get("drums", {})
    shift = offset(a.get("kick", np.array([])), ours_kick)
    a = {k: v - shift for k, v in a.items()}
    agree = {}
    count = collections.Counter("+".join(h.get("names", [])) or "(none)" for h in hits)
    for names, n in count.most_common():
        ts = [h["t"] for h in hits if ("+".join(h.get("names", [])) or "(none)") == names]
        agree[names] = {"hits": n}
        for c in CLASSES:
            v = a.get(c, np.array([]))
            agree[names][c] = round(float(np.mean([nearest(v, t) <= WIN for t in ts])), 2)
    out["adtof_shift_ms"] = round(shift * 1000, 1)
    out["names_vs_adtof"] = agree
    return out


def main() -> None:
    d = Path(sys.argv[1])
    s = scores(d)
    (d / "check.json").write_text(json.dumps(s, indent=1) + "\n")
    if "answer_key" in s:
        k = s["answer_key"]
        print(f"ANSWER KEY: {k['kicks']} kicks; found by " + ", ".join(f"{n} {v}" for n, v in k.items() if n != "kicks"))
    print(f"OUR NAMES against ADTOF (drum stem; its clock moved {s['adtof_shift_ms']:+.1f} ms onto ours):")
    for names, row in s["names_vs_adtof"].items():
        said = ", ".join(f"{c} {row[c]:.0%}" for c in CLASSES if row[c] >= 0.05)
        print(f"  {names:12s} {row['hits']:5d} hits | ADTOF says: {said or 'nothing'}")


if __name__ == "__main__":
    main()
