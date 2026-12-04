"""Scores tactus's hit NAMES against the bench's labelled kit: for each
instrument (or instruments struck together), how often tactus named it
right, and what it said instead.

    .venv/bin/python tactus/bench/names.py tactus/bench/out/set.wav [--bin tactus/build/tactus]

Right means exactly the names expected: a kick is "kick", a clap or a snare
"clap+snare" (physics names them together), a closed hat "hat", an open hat
"ohat", a rim "perc", the bass nothing. A tactus onset no label is near
(within 30 ms) should have no name. 2026-12-04: every row 96-100% but
chat+rim (8 hits, named perc only).
"""

from __future__ import annotations

import argparse
import bisect
import collections
import json
import subprocess
from pathlib import Path

WANT = {"kick": {"kick"}, "clap": {"clap", "snare"}, "snare": {"clap", "snare"}, "chat": {"hat"},
        "ohat": {"ohat"}, "rim": {"perc"}, "bass": set()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--bin", default=str(Path(__file__).parent.parent / "build" / "tactus"))
    a = ap.parse_args()
    out = subprocess.run([a.bin, "file", a.wav], capture_output=True, text=True, check=True).stdout
    ev = [e for e in map(json.loads, out.splitlines()) if e["kind"] != "beat"]
    labels = json.loads(Path(a.wav).with_suffix(".json").read_text())

    ts = [e["t"] for e in ev]
    struck: dict[int, set[str]] = collections.defaultdict(set)
    for o in labels["onsets"]:
        i = bisect.bisect_left(ts, o["t"])
        near = [j for j in (i - 1, i) if 0 <= j < len(ts)]
        if not near:
            continue
        j = min(near, key=lambda j: abs(ts[j] - o["t"]))
        if abs(ts[j] - o["t"]) < 0.03:
            struck[j].add(o["inst"])

    table: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for j, e in enumerate(ev):
        truth = "+".join(sorted(struck[j])) if j in struck else "(no label)"
        table[truth][e["hits"] or "(none)"] += 1
    print(f"{'struck':14s} {'hits':>5}  right  named")
    for truth, got in sorted(table.items(), key=lambda kv: -sum(kv[1].values())):
        want = set() if truth == "(no label)" else set().union(*(WANT[i] for i in truth.split("+")))
        n = sum(got.values())
        right = sum(v for g, v in got.items() if set(g.split("+")) - {"(none)"} == want)
        print(f"{truth:14s} {n:5d}  {100 * right // n:4d}%  " + ", ".join(f"{g} {v}" for g, v in got.most_common(4)))


if __name__ == "__main__":
    main()
