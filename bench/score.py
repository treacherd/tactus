"""Scores the tactus binary against a labelled WAV (bench/synth.py's, or any
with labels in that shape). Runs the binary itself, so what is scored is
what would ship; fails loudly if the binary fails or says nothing.

What it measures, overall and per section:

  beats      every beat found (bare or with an onset) against the true
             beats: F-measure at 70 ms (the usual window) and 25 ms (tight),
             and how far off they land
  classes    on the beats found: an EMPTY beat must come out bare, a hit one
             as beat+onset; and the kick separately -- a kicked beat must
             carry the low band, an unkicked one must not
  onsets     every onset found (alone or on a beat) against the true hits,
             F at 50 ms, the median offset (a calibration for --shift), and
             recall per band
  off-beat   hits between beats must come out as bare onsets
  sections   the labelled breakdown and drop: a mark of each, its `since`
             within a bar of the section's start; marks that answer none
  tempo      the median bpm error on matched beats

    .venv/bin/python tactus/bench/score.py tactus/bench/out/set.wav [--bin tactus/build/tactus] [-- OPTIONS]

Anything after `--` goes to the binary (e.g. -- --delay 0.06).
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
BAND_BIT = {"low": "low", "mid": "mid", "high": "high"}


def match(truth: list[float], pred: list[float], tol: float) -> list[tuple[int, int]]:
    """One-to-one pairs (truth index, pred index) within `tol`, nearest first."""
    pairs = []
    j0 = 0
    for i, t in enumerate(truth):
        while j0 < len(pred) and pred[j0] < t - tol:
            j0 += 1
        j = j0
        while j < len(pred) and pred[j] <= t + tol:
            pairs.append((abs(pred[j] - t), i, j))
            j += 1
    pairs.sort()
    used_t, used_p, out = set(), set(), []
    for _, i, j in pairs:
        if i not in used_t and j not in used_p:
            used_t.add(i)
            used_p.add(j)
            out.append((i, j))
    return out


def f_measure(n_truth: int, n_pred: int, n_match: int) -> tuple[float, float, float]:
    p = n_match / n_pred if n_pred else 0.0
    r = n_match / n_truth if n_truth else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:5.1f}%" if b else "    --"


def run(binary: Path, wav: Path, extra: list[str]) -> list[dict]:
    if not binary.exists():
        sys.exit(f"score: no binary at {binary} -- build it: cmake -S tactus -B tactus/build && cmake --build tactus/build")
    proc = subprocess.run([str(binary), "file", str(wav), *extra], capture_output=True, text=True)
    if proc.returncode != 0:
        sys.exit(f"score: {binary.name} failed ({proc.returncode}): {proc.stderr.strip()}")
    events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    events = [e for e in events if e["kind"] != "state"]
    if not events:
        sys.exit("score: the binary released no events at all")
    print(proc.stderr.strip())
    return events


def score(labels: dict, events: list[dict], t0: float = 0.0, t1: float = 1e9) -> dict:
    """Every measure, for truth and predictions inside [t0, t1)."""
    inside = lambda t: t0 <= t < t1  # noqa: E731
    beats = [b for b in labels["beats"] if inside(b["t"])]
    # hits at one instant are one onset, its bands the union
    hits: dict[float, set[str]] = {}
    for h in labels["onsets"]:
        if inside(h["t"]):
            hits.setdefault(h["t"], set()).add(h["band"])
    on_beat_times = {b["t"] for b in labels["beats"]}
    onset_times = sorted(hits)

    pb = [e for e in events if e["kind"] in ("beat", "beat+onset") and inside(e["t"])]
    po = [e for e in events if e["kind"] in ("onset", "beat+onset") and inside(e["t"])]

    r: dict = {}
    bt = [b["t"] for b in beats]
    pbt = [e["t"] for e in pb]
    m70 = match(bt, pbt, 0.070)
    m25 = match(bt, pbt, 0.025)
    r["beat_f70"] = f_measure(len(bt), len(pbt), len(m70))
    r["beat_f25"] = f_measure(len(bt), len(pbt), len(m25))
    offs = [1000 * (pbt[j] - bt[i]) for i, j in m70]
    r["beat_offset_ms"] = (statistics.median(offs), max(map(abs, offs))) if offs else (0.0, 0.0)

    empty_n = empty_ok = hit_n = hit_ok = kick_n = kick_ok = nokick_n = nokick_ok = 0
    bpm_err = []
    for i, j in m70:
        b, e = beats[i], pb[j]
        bpm_err.append(abs(e["bpm"] - b["bpm"]))
        if b["hits"]:
            hit_n += 1
            hit_ok += e["kind"] == "beat+onset"
        else:
            empty_n += 1
            empty_ok += e["kind"] == "beat"
        has_low = e["kind"] == "beat+onset" and "low" in e["bands"].split("+")
        if "kick" in b["hits"]:
            kick_n += 1
            kick_ok += has_low
        else:
            nokick_n += 1
            nokick_ok += not has_low
    r["empty"] = (empty_ok, empty_n)
    r["hit"] = (hit_ok, hit_n)
    r["kick"] = (kick_ok, kick_n)
    r["nokick"] = (nokick_ok, nokick_n)
    r["bpm_err"] = statistics.median(bpm_err) if bpm_err else float("nan")

    pot = [e["t"] for e in po]
    m50 = match(onset_times, pot, 0.050)
    r["onset_f50"] = f_measure(len(onset_times), len(pot), len(m50))
    offs = [1000 * (pot[j] - onset_times[i]) for i, j in m50]
    r["onset_offset_ms"] = statistics.median(offs) if offs else 0.0
    per_band = {}
    for band in ("low", "mid", "high"):
        n = ok = 0
        for i, j in m50:
            if band in hits[onset_times[i]]:
                n += 1
                ok += band in po[j]["bands"].split("+")
        missed = sum(1 for t in onset_times if band in hits[t]) - n
        per_band[band] = (ok, n + missed)
    r["band_recall"] = per_band
    off_n = off_ok = 0
    for i, j in m50:
        if onset_times[i] not in on_beat_times:
            off_n += 1
            off_ok += po[j]["kind"] == "onset"
    r["offbeat"] = (off_ok, off_n)
    return r


def sections(labels: dict, events: list[dict]) -> list[str]:
    """The section layer: each labelled breakdown and drop against the mark
    of its kind -- a breakdown's `since`, a drop's own time, within a bar of
    the section's start, and how
    long after it the mark came out -- then every breakdown or drop mark that
    answers no label, inside the labelled music (the end's silence is not a
    breakdown). Builds are not labelled: listed."""
    secs = labels["sections"]
    start, end = secs[0]["t0"], secs[-1]["t1"]
    marked = [e for e in events if any(k in e.get("marks", "").split("+") for k in ("breakdown", "build", "drop"))]
    used, lines, ok = set(), [], 0
    want = [s for s in secs if s["name"] in ("breakdown", "drop")]
    for s in want:
        near = [b for b in labels["beats"] if abs(b["t"] - s["t0"]) < 3]
        bar = 4 * 60 / (near[0]["bpm"] if near else 124)
        kind = s["name"]
        # a breakdown says when it began; a drop is its kick
        at = (lambda e: e["since"]) if kind == "breakdown" else (lambda e: e["t"])
        cands = [(abs(at(e) - s["t0"]), i) for i, e in enumerate(marked) if kind in e["marks"].split("+")]
        if not cands or min(cands)[0] > bar:
            lines.append(f"  {kind:9} at {s['t0']:7.2f}  MISSED")
            continue
        d, i = min(cands)
        used.add(i)
        e = marked[i]
        ok += 1
        lines.append(f"  {kind:9} at {s['t0']:7.2f}  dated {at(e):7.2f} ({(at(e) - s['t0']) * 1000:+5.0f} ms), "
                     f"out at {e['t']:7.2f} (+{e['t'] - s['t0']:.2f} s)")
    false = [e for i, e in enumerate(marked) if i not in used and start <= e["t"] < end - 0.1
             and any(k in e["marks"].split("+") for k in ("breakdown", "drop"))]
    builds = [f"{e['since']:.2f}" for e in marked if "build" in e["marks"].split("+")]
    lines.insert(0, f"sections: {ok} of {len(want)} found within a bar; {len(false)} false"
                 + (": " + ", ".join(f"{e['marks']} at {e['t']:.2f}" for e in false) if false else ""))
    lines.append(f"  builds (not labelled): {', '.join(builds) if builds else 'none'}")
    return lines


def main() -> None:
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        k = argv.index("--")
        argv, extra = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("wav")
    ap.add_argument("--labels", help="default: the WAV's name with .json")
    ap.add_argument("--bin", default=str(HERE.parent / "build" / "tactus"))
    a = ap.parse_args(argv)

    wav = Path(a.wav)
    labels_path = Path(a.labels) if a.labels else wav.with_suffix(".json")
    if not labels_path.exists():
        sys.exit(f"score: no labels at {labels_path}")
    labels = json.loads(labels_path.read_text())
    events = run(Path(a.bin), wav, extra)

    rows = [("all", 0.0, 1e9)] + [(s["name"], s["t0"], s["t1"]) for s in labels["sections"]]
    print()
    print(f"{'':10} {'beat F70':>8} {'F25':>6} {'off ms':>7} {'worst':>6} | {'empty':>6} {'hit':>6} "
          f"{'kick':>6} {'nokick':>6} | {'onset F50':>9} {'off-beat':>8} | {'bpm err':>7}")
    for name, t0, t1 in rows:
        r = score(labels, events, t0, t1)
        print(f"{name:10} {r['beat_f70'][2]:8.3f} {r['beat_f25'][2]:6.3f} {r['beat_offset_ms'][0]:7.1f} "
              f"{r['beat_offset_ms'][1]:6.1f} | {pct(*r['empty'])} {pct(*r['hit'])} {pct(*r['kick'])} "
              f"{pct(*r['nokick'])} | {r['onset_f50'][2]:9.3f} {pct(*r['offbeat']):>8} | {r['bpm_err']:7.2f}")
    r = score(labels, events)
    p, rc, _ = r["onset_f50"]
    bands = ", ".join(f"{b} {pct(*v).strip()}" for b, v in r["band_recall"].items())
    print()
    print(f"onsets: precision {p:.3f}, recall {rc:.3f}; median offset {r['onset_offset_ms']:+.1f} ms "
          f"(pass --shift to correct); band recall {bands}")
    print("empty = empty beats released bare; hit = hit beats released as beat+onset; kick = kicked beats "
          "with the low band; nokick = unkicked beats without it")
    print()
    print("\n".join(sections(labels, events)))


if __name__ == "__main__":
    main()
