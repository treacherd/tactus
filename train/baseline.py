"""baseline.py -- tactus as it is, over every pilot track's mix: the numbers
a trained network has to beat.

    software/tactus/train/py baseline.py [OUT]      (OUT: data/pilot)

Runs the tactus command (software/tactus/build/tactus, as shipped) over each
done track's mix.wav into tactus_mix.jsonl, and scores it:

- kicks: of the answer key's kicks (kickref.py), how many tactus named kick,
  within 25 ms once its constant offset is removed; and of tactus's kick
  events, how many land on a kick our labels or ADTOF (mix) found -- the
  rest are false kicks.
- beats: tactus's beats (bare or with an onset) against Beat This!'s grid,
  within 70 ms (the usual window), from the music's first sound to its
  last: the share of grid beats found, and of tactus's beats that are real
  -- and of its beats on the OFFBEAT, half a beat late: the tempo right,
  the phase locked to the bassline or the open hat on the "&".

Writes baseline.json into each track's folder, OUT/baseline.md, and prints
the table.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BIN = HERE.parent / "build" / "tactus"
WIN, BEAT_WIN = 0.025, 0.07


def near(ts, t):
    return float(np.min(np.abs(ts - t))) if len(ts) else np.inf


def offset(ts, ref):
    if not len(ts) or not len(ref):
        return 0.0
    d = np.array([ts[np.argmin(np.abs(ts - r))] - r for r in ref])
    d = d[np.abs(d) <= 0.05]
    return float(np.median(d)) if len(d) else 0.0


def score(d: Path) -> dict:
    ev_file = d / "tactus_mix.jsonl"
    if not ev_file.exists():
        with open(ev_file, "w") as f:
            r = subprocess.run([str(BIN), "file", str(d / "mix.wav")], stdout=f, stderr=subprocess.PIPE, text=True)
        if r.returncode != 0 or ev_file.stat().st_size == 0:
            ev_file.unlink(missing_ok=True)
            raise SystemExit(f"FATAL: tactus failed on {d}: {r.stderr.strip()[:300]}")
    ev = [json.loads(l) for l in ev_file.read_text().splitlines() if l.strip()]
    t_kick = np.array([e["t"] for e in ev if "kick" in e["hits"].split("+")])
    t_beat = np.array([e["t"] for e in ev if "beat" in e["kind"]])

    out = {"events": len(ev), "kick_events": int(len(t_kick))}
    k = json.loads((d / "kicks_ref.json").read_text())
    ref = np.array([t for t, v in k if v >= 0.8])
    if len(ref):
        tk = t_kick - offset(t_kick, ref)
        out["key"] = int(len(ref))
        out["key_found"] = int(sum(near(tk, r) <= WIN for r in ref))
    lab = json.loads((d / "labels.json").read_text())["hits"]
    real = np.array(sorted([h["t"] for h in lab if "kick" in h.get("names", [])] +
                           json.loads((d / "adtof_mix.json").read_text())["hits"].get("kick", [])))
    if len(t_kick) and len(real):
        tk = t_kick - offset(t_kick, real)
        out["kick_events_real"] = round(float(np.mean([near(real, t) <= WIN for t in tk])), 2)

    b = json.loads((d / "beats.json").read_text())
    first, last = b["beats"][0], b["beats"][-1]
    grid = np.array(b["grid"]["times"])
    grid = grid[(grid >= first - 0.01) & (grid <= last + 0.01)]
    tb = t_beat - offset(t_beat, grid)
    inside = tb[(tb >= first - 1) & (tb <= last + 1)]
    out["beats_found"] = round(float(np.mean([near(inside, t) <= BEAT_WIN for t in grid])), 2) if len(grid) else None
    out["beats_real"] = round(float(np.mean([near(grid, t) <= BEAT_WIN for t in inside])), 2) if len(inside) else None
    # locked half a beat late: on the "&", where the bassline and the open hat sit
    off = (grid[1:] + grid[:-1]) / 2
    raw = t_beat[(t_beat >= first - 1) & (t_beat <= last + 1)]
    out["beats_on_offbeat"] = round(float(np.mean([near(off, t) <= BEAT_WIN for t in raw])), 2) if len(raw) else None
    (d / "baseline.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def main() -> None:
    if not BIN.exists():
        raise SystemExit(f"FATAL: no tactus command at {BIN} -- build it (README)")
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data" / "pilot"
    index = json.loads((out / "index.json").read_text())
    lines = ["| track | key kicks | tactus named kick | its kicks real | beats found | its beats real | its beats on the offbeat |",
             "|---|---|---|---|---|---|---|"]
    tot_key = tot_found = 0
    for k, e in sorted(index["tracks"].items()):
        if e.get("status") != "done":
            continue
        s = score(out / k)
        tot_key += s.get("key", 0)
        tot_found += s.get("key_found", 0)
        pct = lambda v: "-" if v is None else f"{v:.0%}"
        lines.append(f"| {k[:40]} | {s.get('key', 0)} | {s.get('key_found', '-')} | {pct(s.get('kick_events_real'))} | "
                     f"{pct(s.get('beats_found'))} | {pct(s.get('beats_real'))} | {pct(s.get('beats_on_offbeat'))} |")
    if tot_key:
        lines += ["", f"tactus named {tot_found} of {tot_key} answer-key kicks ({tot_found / tot_key:.0%})."]
    (out / "baseline.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
