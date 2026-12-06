"""steer.py -- tactus's beat steered by the network's kicks, against its
low-band onsets (docs/training_notes.md, step 6.3): the real thing, `tactus
file --steer network|onsets`, on every done track, scored against Beat
This!'s grid.

    software/tactus/train/py steer.py [OUT] [--jobs 6] [--weights FILE] [--split] [--steers network] [--phase-check on|off]

For each track and steering, from 8 s after the music's first beat to its
last:

  right    of tactus's beats, the share within a tenth of a beat of the grid
           (47 ms at 128 bpm), as lock.py scores
  offbeat  the share within a tenth of a beat of the "&": the tempo right,
           the phase half a beat out
  found    of the grid's beats, the share with a right tactus beat: what a
           visual firing on the beat actually gets
  timing   how far the right beats sit from the grid, ms: the median and the
           90th percentile of the distance

And the kicks, by name (Event::hits): with the network steering, its kicks
name them; with the onsets, the physics does, as before:

  key found  of the answer key's kicks (kickref.py), the share with a tactus
             event named kick within 25 ms
  real       of tactus's kick events, the share on a kick our labels or
             ADTOF (on the mix) found, within 25 ms
  ceiling    of the answer key's kicks, the share with ANY tactus event
             within 25 ms: naming cannot find more than that

A beat goes out at the hit's time when it has a hit on it, and the grid's
prediction when it is bare: these are the times a program receives. Each
steering's constant delay is measured over a group's tracks and removed, as
lock.py does: a calibration, not a per-track fit.

Tracks fall into three groups by what the built-in network (the pilot's
fold 0) heard in training:

  pilot, trained on   24 tracks: flatters the network
  pilot, held out      7 tracks
  library              the library tracks labelled so far: never heard --
                       the honest group. A slimmed track is decoded from its
                       source again (ffmpeg, as pilot.py), into a temporary
                       file.

With --split the groups are split.json's instead (split.py: whole releases
and lead artists held out) -- for a network trained by `detect.py --split`:

  library, held out    never heard by the pilot's network, kept from the
                       library's: the honest group for comparing the two
  library, learnt      the new network's training tracks
  pilot, held out / learnt by the split

--weights FILE runs the network steering with those weights (export.py's
.bin, `tactus file --weights`) instead of the built-in ones; --steers
network leaves the onsets out (half the time). The report goes to
data/trial/steer.md, or steer_<weights' name>.md with --weights; with
--phase-check on|off, _phaseon or _phaseoff before the .md.

A track whose tempo is outside tactus's range (Config: 118-132 bpm) is
shown, marked, and left out of its group's totals: tactus cannot follow it
by design, whatever steers it.

Writes data/trial/steer.md and prints it.
"""

import argparse
import json
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import trial

HERE = Path(__file__).resolve().parent
BIN = HERE.parent / "build" / "tactus"
SKIP = 8.0           # s after the first beat before scoring: a tracker's acquisition
RIGHT = 0.1          # beats
BPM_MIN, BPM_MAX = 118, 132   # tactus's Config
STEERS = ("network", "onsets")


WIN = 0.025          # s, a kick event on a kick


WEIGHTS: list[str] = []   # ["--weights", FILE] for the network steering, or none
PHASE: list[str] = []     # ["--phase-check", "on"|"off"], or tactus's default


def events(audio: Path, steer: str) -> list[dict]:
    extra = WEIGHTS + PHASE if steer == "network" else []
    r = subprocess.run([str(BIN), "file", str(audio), "--steer", steer, *extra], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"FATAL: tactus on {audio}: {r.stderr.strip()[:300]}")
    return [json.loads(l) for l in r.stdout.splitlines() if l.strip()]


def within(ts: np.ndarray, t: np.ndarray, win: float) -> np.ndarray:
    """For each of t, whether some ts is within win of it."""
    if not len(ts):
        return np.zeros(len(t), bool)
    i = np.clip(np.searchsorted(ts, t), 1, max(1, len(ts) - 1))
    return np.minimum(np.abs(ts[np.minimum(i, len(ts) - 1)] - t), np.abs(ts[i - 1] - t)) <= win


def kicks(r: dict, steer: str) -> dict:
    ev = r["events"][steer]
    named = np.array(sorted(e["t"] for e in ev if "kick" in e["hits"].split("+")))
    hits = np.array(sorted(e["t"] for e in ev if e["kind"] != "beat"))
    key, real = r["key_kicks"], r["real_kicks"]
    return {"found": within(named, key, WIN), "real": within(real, named, WIN), "ceiling": within(hits, key, WIN)}


def run(out: Path, k: str, entry: dict) -> dict:
    d = out / k
    mix = d / "mix.wav"
    with tempfile.TemporaryDirectory() as t:
        if not mix.exists():
            src = Path(entry["root"]) / entry["source"]
            mix = Path(t) / "mix.wav"
            r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vn", "-ac", "2", "-ar", "44100",
                                "-c:a", "pcm_s24le", str(mix)], capture_output=True, text=True)
            if r.returncode:
                raise SystemExit(f"FATAL: ffmpeg on {src}: {r.stderr.strip()[:300]}")
        ev = {s: events(mix, s) for s in STEERS}
    beats = {s: np.array([e["t"] for e in ev[s] if e["kind"] in ("beat", "beat+onset")]) for s in STEERS}
    key = np.array(sorted(t for t, v in json.loads((d / "kicks_ref.json").read_text()) if v >= 0.8))
    lab = json.loads((d / "labels.json").read_text())["hits"]
    real = np.array(sorted([h["t"] for h in lab if "kick" in h.get("names", [])] +
                           json.loads((d / "adtof_mix.json").read_text())["hits"].get("kick", [])))
    b = json.loads((d / "beats.json").read_text())
    grid = np.array(b["grid"]["times"])
    grid = grid[(grid >= b["beats"][0] - 0.01) & (grid <= b["beats"][-1] + 0.01)]
    return {"key": k, "grid": grid, "beats": beats, "events": ev, "key_kicks": key, "real_kicks": real}


def phase(times: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Each time's distance from its nearest grid beat, in beats, in [-0.5, 0.5)."""
    q = np.interp(times, grid, np.arange(len(grid)))
    return (q + 0.5) % 1.0 - 0.5


def score(r: dict, steer: str, delay: float) -> dict:
    grid = r["grid"]
    P = float(np.median(np.diff(grid)))
    t = r["beats"][steer] - delay
    t = t[(t >= grid[0] + SKIP) & (t <= grid[-1])]
    g = grid[grid >= grid[0] + SKIP]
    if not len(t) or not len(g):
        return {"right": 0.0, "offbeat": 0.0, "found": 0.0, "err_ms": np.array([])}
    ph = phase(t, grid)
    ok = np.abs(ph) < RIGHT
    i = np.clip(np.searchsorted(t, g), 1, len(t) - 1)
    nearest = np.minimum(np.abs(t[i] - g), np.abs(t[i - 1] - g))
    return {"right": float(np.mean(ok)), "offbeat": float(np.mean(np.abs(ph) > 0.5 - RIGHT)),
            "found": float(np.mean(nearest < RIGHT * P)), "err_ms": np.abs(ph[ok]) * P * 1000, "n": len(t)}


def constant_delay(rs: list[dict], steer: str) -> float:
    e = []
    for r in rs:
        P = float(np.median(np.diff(r["grid"])))
        x = phase(r["beats"][steer], r["grid"]) * P
        e.append(x[np.abs(x) < 0.06])
    e = np.concatenate(e) if e else np.array([])
    return float(np.median(e)) if len(e) else 0.0


def main() -> None:
    global STEERS, WEIGHTS, PHASE
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=str(HERE / "data" / "pilot"))
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--weights", help="the network's weights (export.py's .bin) instead of the built-in")
    ap.add_argument("--split", action="store_true", help="group by split.json (detect.py --split's held-out tracks)")
    ap.add_argument("--steers", default=",".join(STEERS), help="network,onsets or one of them")
    ap.add_argument("--phase-check", choices=("on", "off"),
                    help="tactus's phase check (training_notes 6.7) on or off; the report is named for it")
    a = ap.parse_args()
    STEERS = tuple(x for x in a.steers.split(",") if x)
    if not STEERS or any(x not in ("network", "onsets") for x in STEERS):
        raise SystemExit("FATAL: --steers is network, onsets or both")
    if a.weights:
        if not Path(a.weights).exists():
            raise SystemExit(f"FATAL: no weights at {a.weights}")
        WEIGHTS = ["--weights", str(a.weights)]
    if a.phase_check:
        PHASE = ["--phase-check", a.phase_check]
    out = Path(a.out)
    for _ in range(5):          # the labelling run rewrites the index as it goes
        try:
            index = json.loads((out / "index.json").read_text())["tracks"]
            break
        except json.JSONDecodeError:
            time.sleep(2)
    keys = sorted(k for k, e in index.items() if e.get("status") == "done" and (out / k / "beats.json").exists())
    pilot = {k for k, e in index.items() if Path(e.get("root", "")).name == "26-06"}
    t0 = time.time()
    with ThreadPoolExecutor(a.jobs) as ex:
        rs = list(ex.map(lambda k: run(out, k, index[k]), keys))
    if a.split:
        sf = out / "split.json"
        if not sf.exists():
            raise SystemExit(f"FATAL: no {sf}: run split.py first")
        side = {k: v["set"] for k, v in json.loads(sf.read_text())["tracks"].items()}
        missing = [r["key"] for r in rs if r["key"] not in side]
        if missing:   # labelled since split.py ran: left out, not guessed a side
            print(f"NOTE: {len(missing)} tracks are not in split.json and are left out (e.g. {missing[0]})", flush=True)
            rs = [r for r in rs if r["key"] in side]
        groups = {"library, held out by the split": [r for r in rs if r["key"] not in pilot and side[r["key"]] == "test"],
                  "library, learnt from": [r for r in rs if r["key"] not in pilot and side[r["key"]] == "train"],
                  "pilot, held out by the split": [r for r in rs if r["key"] in pilot and side[r["key"]] == "test"],
                  "pilot, learnt from": [r for r in rs if r["key"] in pilot and side[r["key"]] == "train"]}
    else:
        groups = {"pilot, trained on": [r for r in rs if r["key"] in pilot and not trial.is_test(r["key"], 0)],
                  "pilot, held out": [r for r in rs if r["key"] in pilot and trial.is_test(r["key"], 0)],
                  "library, never heard": [r for r in rs if r["key"] not in pilot]}

    lines = [f"tactus's beat by what steers it ({len(rs)} tracks, {time.time() - t0:.0f} s): right / offbeat / found, "
             f"from {SKIP:.0f} s in; timing of the right beats, median and 90th percentile, ms", "",
             f"The network: {Path(a.weights).name if a.weights else 'built in'}; the phase check: "
             f"{a.phase_check or 'as tactus has it'}.", ""]
    head = "| track | bpm | " + " | ".join(f"{s}: right / off / found | {s}: ms" for s in STEERS) + " |"
    for name, grp in groups.items():
        if not grp:
            continue
        delay = {s: constant_delay(grp, s) for s in STEERS}
        lines += [f"### {name} ({len(grp)} tracks)", "", head, "|---" * (2 + 2 * len(STEERS)) + "|"]
        tot = {s: [] for s in STEERS}
        for r in grp:
            bpm = 60 / float(np.median(np.diff(r["grid"])))
            inside = BPM_MIN - 0.5 <= bpm <= BPM_MAX + 0.5
            row = [r["key"][:38] + ("" if inside else " (out of range)"), f"{bpm:.0f}"]
            for s in STEERS:
                c = score(r, s, delay[s])
                if inside:
                    tot[s].append(c)
                row += [f"{c['right']:.0%} / {c['offbeat']:.0%} / {c['found']:.0%}",
                        f"{np.median(c['err_ms']):.0f} / {np.quantile(c['err_ms'], 0.9):.0f}" if len(c["err_ms"]) else "-"]
            lines.append("| " + " | ".join(row) + " |")
        row = [f"**ALL** in range ({len(tot[STEERS[0]])}; beats weighted alike)", ""]
        for s in STEERS:
            n = np.array([c.get("n", 0) for c in tot[s]], float)
            w = n / max(1.0, n.sum())
            err = np.concatenate([c["err_ms"] for c in tot[s]])
            row += [f"**{sum(c['right'] * x for c, x in zip(tot[s], w)):.0%} / "
                    f"{sum(c['offbeat'] * x for c, x in zip(tot[s], w)):.0%} / "
                    f"{np.mean([c['found'] for c in tot[s]]):.0%}**",
                    f"**{np.median(err):.0f} / {np.quantile(err, 0.9):.0f}**" if len(err) else "-"]
        lines += ["| " + " | ".join(row) + " |", "",
                  "Constant delays removed (ms): " + ", ".join(f"{s} {v * 1000:+.1f}" for s, v in delay.items()), ""]
        lines += ["Kicks, by name: " + "; ".join(f"{s} -- key found / real" for s in STEERS) + "; ceiling", "",
                  "| track | " + " | ".join(f"{s}: found / real" for s in STEERS) + " | ceiling |",
                  "|---" * (2 + len(STEERS)) + "|"]
        tk = {s: [] for s in STEERS}
        for r in grp:
            row = [r["key"][:38]]
            for s in STEERS:
                c = kicks(r, s)
                tk[s].append(c)
                row.append(f"{np.mean(c['found']):.0%} / {np.mean(c['real']):.0%}" if len(c["found"]) and len(c["real"]) else "-")
            row.append(f"{np.mean(kicks(r, STEERS[0])['ceiling']):.0%}" if len(r["key_kicks"]) else "-")
            lines.append("| " + " | ".join(row) + " |")
        row = ["**ALL** (kicks weighted alike)"]
        for s in STEERS:
            f = np.concatenate([c["found"] for c in tk[s]])
            rl = np.concatenate([c["real"] for c in tk[s]])
            row.append(f"**{np.mean(f):.1%} / {np.mean(rl):.1%}** of {len(f)}")
        row.append(f"**{np.mean(np.concatenate([c['ceiling'] for c in tk[STEERS[0]]])):.1%}**")
        lines += ["| " + " | ".join(row) + " |", ""]
    name = f"steer_{Path(a.weights).stem}" if a.weights else "steer"
    name += f"_phase{a.phase_check}.md" if a.phase_check else ".md"
    (HERE / "data" / "trial" / name).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
