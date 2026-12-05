"""check.py -- step 4's scores: a track's labels (labels.py) against ADTOF's
transcription (adtof.py), and against an answer key of kicks if the folder
has one (kicks_ref.json: one kick's waveform matched across the track).

    software/tactus/train/py check.py DIR

Each source's constant offset (where in a hit's attack it puts the time) is
measured on the kicks and removed before matching, within 25 ms.
"""

import collections
import json
import sys
from pathlib import Path

import numpy as np

WIN = 0.025
ADTOF_FOR = {"kick": "kick", "clap": "snare", "hat": "hihat", "ohat": "hihat", "perc": None}


def main() -> None:
    d = Path(sys.argv[1])
    hits = json.loads((d / "labels.json").read_text())["hits"]
    adtof = {k: np.array(v) for k, v in json.loads((d / "adtof_drums.json").read_text())["hits"].items()}
    ours_kick = np.array([h["t"] for h in hits if "kick" in h.get("names", [])])

    def offset(ts, ref):
        return float(np.median([ts[np.argmin(np.abs(ts - r))] - r for r in ref]))

    ref_file = d / "kicks_ref.json"
    if ref_file.exists():
        k = np.array(json.loads(ref_file.read_text()))
        ref = k[k[:, 1] >= 0.8, 0]
        print(f"ANSWER KEY: {len(ref)} kicks")
        for label, ts in [("ours", ours_kick), ("ADTOF, drum stem", adtof["kick"])]:
            ts = ts - offset(ts, ref)
            found = sum(np.min(np.abs(ts - r)) <= WIN for r in ref)
            print(f"  {label:18s} finds {found}/{len(ref)}")
        ours_kick = ours_kick - offset(ours_kick, ref)

    # put ADTOF on our clock: its kicks against ours
    shift = offset(adtof["kick"], ours_kick) if len(ours_kick) else 0.0
    adtof = {k: v - shift for k, v in adtof.items()}
    print(f"\nOUR NAMES against ADTOF (drum stem; its clock moved {shift * 1000:+.1f} ms onto ours):")
    count = collections.Counter("+".join(h.get("names", [])) or "(none)" for h in hits)
    for names, n in count.most_common():
        ts = np.array([h["t"] for h in hits if ("+".join(h.get("names", [])) or "(none)") == names])
        agree = []
        for c in ("kick", "snare", "tom", "hihat", "cymbal"):
            v = adtof.get(c, np.array([]))
            share = np.mean([len(v) > 0 and np.min(np.abs(v - t)) <= WIN for t in ts])
            if share >= 0.05:
                agree.append(f"{c} {share:.0%}")
        print(f"  {names:12s} {n:5d} hits | ADTOF says: {', '.join(agree) or 'nothing'}")


if __name__ == "__main__":
    main()
