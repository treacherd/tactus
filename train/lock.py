"""lock.py -- where would the beat sit, steered by each source of events?

    software/tactus/train/py lock.py [OUT] [--look 20]

tactus's beat is steered by its low-band onsets, and in a full mix those
include the bassline: on the pilot its beat often sits half a beat late
(baseline.py). This asks what the network's kicks (detect.py, on the
held-out tracks), and its kicks with its claps (as equals, and with a
clap a quarter of a kick's vote), would do instead -- through the SAME simple tracker for
every source, so only the events differ:

  the tracker knows the tempo (the true one: tactus's own is mostly right)
  and at every beat looks at the events of the last 8 seconds; its beat goes
  where most of them fall in the beat (the peak of their phase density --
  as a phase-locked loop locks to the strongest train of events, not their
  average). Once locked it only corrects within 0.15 of a beat, half of the
  way each beat (a few stray hits in a breakdown must not walk it), and holds
  where nothing supports it (a breakdown; a section with only a ghost kick
  off the beat); after 4 bars unsupported, or a bar with twice the support
  elsewhere, it searches the whole beat again -- given 8 events at least:
  a few stray hits in a breakdown must not re-lock it.

Scored at every beat of the track (from 8 s in): RIGHT if the tracker's beat
is within a tenth of a beat (47 ms at 128 bpm) of the true beat, OFFBEAT if
within a tenth of the "&". For comparison, tactus's own beats, scored the
same way directly.

Each source's constant delay (how late its events come, as a live system's
latency) is measured once over all the tracks and removed: a fixed
calibration, not a per-track one.
"""

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WINDOW, MIN_EVENTS = 8.0, 4
CLAP_WEIGHT = 0.25    # a clap's vote against a kick's: enough to settle a broken kick
                      # pattern (Mosh 2, Till The End: as many kicks on the "&" as on
                      # the beat), too little to re-lock a breakdown of claps alone
PHASES = np.arange(-0.5, 0.5, 0.01)
KAPPA = 12.0          # how narrow each event's vote is: about a twentieth of a beat
CAPTURE = 0.15        # once locked, how far (beats) it looks from where it is
SUPPORT = 0.5         # events' worth of density needed there, per MIN_EVENTS
LOST = 16             # beats without support before it searches the whole beat
GAIN = 0.5            # how much of the way to the events' phase it moves per beat
MIN_ACQUIRE = 8       # events in the window before it searches the whole beat


def track_lock(events: np.ndarray, grid: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """The tracker's error at every grid beat, in beats, in [-0.5, 0.5).
    Like a phase-locked loop it has inertia: once locked it looks only
    within CAPTURE of where it is, and moves to the densest phase there;
    with too little support there (a section whose only low hits are off
    the beat, a breakdown) it holds; after LOST beats without support it
    searches the whole beat again."""
    P = float(np.median(np.diff(grid)))
    if weights is None:
        weights = np.ones(len(events))
    errs, last, lost = [], np.nan, 0
    for T in grid[grid >= grid[0] + WINDOW]:
        sel = (events > T - WINDOW) & (events <= T)
        w, wt = events[sel], weights[sel]
        if wt.sum() >= MIN_EVENTS:                          # events' worth: a clap counts its weight
            ph = (w - T) / P
            dens = (np.exp(KAPPA * (np.cos(2 * np.pi * (ph[None, :] - PHASES[:, None])) - 1)) * wt[None, :]).sum(1)
            if np.isnan(last) or lost >= LOST:
                if wt.sum() >= MIN_ACQUIRE:                 # a whole-beat search needs more evidence
                    last, lost = float(PHASES[np.argmax(dens)]), 0
            else:
                near = np.abs((PHASES - last + 0.5) % 1.0 - 0.5) <= CAPTURE
                here = dens[near].max()
                if here >= SUPPORT * MIN_EVENTS:            # move GAIN of the way there, as a loop corrects
                    step = (float(PHASES[near][np.argmax(dens[near])]) - last + 0.5) % 1.0 - 0.5
                    last = (last + GAIN * step + 0.5) % 1.0 - 0.5
                # a much stronger train elsewhere for a bar wins (lock to the
                # main kick, not a syncopated one it caught first)
                stronger = dens.max() > 2 * here and wt.sum() >= MIN_ACQUIRE
                lost = lost + 1 if (here < SUPPORT * MIN_EVENTS or stronger) else 0
                if stronger and lost >= 4:
                    lost = LOST
        errs.append(last)
    return np.array(errs)


def phase_err(times: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Each event's distance from its nearest grid beat, in beats."""
    q = np.interp(times, grid, np.arange(len(grid)))
    return (q + 0.5) % 1.0 - 0.5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=str(HERE / "data" / "pilot"))
    ap.add_argument("--look", default="20")
    ap.add_argument("--hits", default=str(HERE / "data" / "trial" / "detect_hits.json"))
    a = ap.parse_args()
    out = Path(a.out)
    det = json.loads(Path(a.hits).read_text())[a.look]
    src = {}
    for k, found in det.items():
        ev = [json.loads(l) for l in (out / k / "tactus_mix.jsonl").read_text().splitlines() if l.strip()]
        b = json.loads((out / k / "beats.json").read_text())
        g = np.array(b["grid"]["times"])
        g = g[(g >= b["beats"][0]) & (g <= b["beats"][-1])]
        src[k] = {"grid": g,
                  "network kicks": np.array(found["kick"]),
                  "network kicks + claps": np.array(sorted(found["kick"] + found["clap"])),
                  "_kick": np.array(found["kick"]), "_clap": np.array(found["clap"]),
                  "tactus low-band onsets": np.array([e["t"] for e in ev if "low" in e["bands"].split("+")]),
                  "tactus kicks": np.array([e["t"] for e in ev if "kick" in e["hits"].split("+")]),
                  "tactus beats": np.array([e["t"] for e in ev if "beat" in e["kind"]])}
    names = ["network kicks", "network kicks + claps", "tactus low-band onsets", "tactus kicks"]
    KC = "network kicks + claps at a quarter"
    delay = {}
    for n in names + ["tactus beats"]:      # one constant delay per source, over all tracks
        e = np.concatenate([phase_err(s[n], s["grid"]) * np.median(np.diff(s["grid"])) for s in src.values() if len(s[n])])
        e = e[np.abs(e) < 0.06]
        delay[n] = float(np.median(e)) if len(e) else 0.0

    delay[KC] = delay["network kicks + claps"]
    for s in src.values():
        ev = np.concatenate([s["_kick"], s["_clap"]])
        wt = np.concatenate([np.ones(len(s["_kick"])), np.full(len(s["_clap"]), CLAP_WEIGHT)])
        o = np.argsort(ev)
        s[KC], s[KC + "_w"] = ev[o], wt[o]
    names = names[:2] + [KC] + names[2:]
    lines = ["| track | " + " | ".join(f"{n}: right / offbeat" for n in names) + " | tactus's own beats: right / offbeat |",
             "|---" * (len(names) + 2) + "|"]
    tot = {n: [] for n in names + ["tactus beats"]}
    for k, s in sorted(src.items()):
        row = [k[:36]]
        for n in names:
            err = track_lock(s[n] - delay[n], s["grid"], s.get(n + "_w"))
            tot[n].append(err)
            ok = err[~np.isnan(err)]
            row.append(f"{np.mean(np.abs(ok) < 0.1):.0%} / {np.mean(np.abs(ok) > 0.4):.0%}" if len(ok) else "-")
        pe = phase_err(s["tactus beats"] - delay["tactus beats"], s["grid"])
        tot["tactus beats"].append(pe)
        row.append(f"{np.mean(np.abs(pe) < 0.1):.0%} / {np.mean(np.abs(pe) > 0.4):.0%}" if len(pe) else "-")
        lines.append("| " + " | ".join(row) + " |")
    allrow = ["ALL"]
    for n in names + ["tactus beats"]:
        e = np.concatenate(tot[n])
        e = e[~np.isnan(e)]
        allrow.append(f"{np.mean(np.abs(e) < 0.1):.0%} / {np.mean(np.abs(e) > 0.4):.0%}")
    lines.append("| " + " | ".join(allrow) + " |")
    lines += ["", "Locked (has a beat at all), share of beats: " + ", ".join(
        f"{n} {np.mean(~np.isnan(np.concatenate(tot[n]))):.0%}" for n in names),
        "", "Constant delays removed (ms): " + ", ".join(f"{n} {v * 1000:+.0f}" for n, v in delay.items())]
    (HERE / "data" / "trial" / "lock.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
