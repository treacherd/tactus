"""detect.py -- a DETECTOR on the full mix, as tactus would run it: every
5 ms, from what it has heard so far, "did a kick (a clap, a hat, a perc)
start L ms ago?". No list of onsets given -- it finds them.

    software/tactus/train/py detect.py [OUT] [--looks 10,20,30] [--epochs 12]

Run it outside Claude Code's sandbox (the GPU). Reads trial.py's cached
features (data/trial/cache, made there if missing); results to
data/trial/detect.json, its hits on the held-out tracks to
data/trial/detect_hits.json (lock.py reads them).

Why this as well as trial.py: on the pilot tactus's beat sits on the grid
only 30-50% of the time on most tracks, and on some is locked half a beat
late, on the bassline's offbeat (baseline.py). Its beat is steered by its
low-band onsets, and in a full mix the bass is there too. Kicks found
reliably in the mix are what the beat should lock to -- and claps (on 2
and 4) and hats (on the "&") settle the beat where the kick alone cannot
(Mosh 2: kicks on 1 and 3 and as many on the "&"s).

TARGETS. Frame by frame, one answer per name: 1 where a hit so named
(labels.py) started L ms before the frame's end, 0 elsewhere. Near a hit
whose answer for that name is unknown (in no group and not named alone)
that name's frames are left out of the loss: unknown, not "no".

TRAINING draws frames, not hits (with --gain-db, each one's level shifted
at random, as tactus's running level can sit a few dB off): every hit's frame (and the frames either
side, the timing jitter a live detector has, at half a yes), every frame
at another hit or a bassline note (the hard "no"s), and as many random
frames again.

THE TEST, on whole held-out tracks (the same as trial.py's): the network
over every frame; for each name, peaks over 0.5 at least 100 ms apart (50
for hats and perc) are its hits; against the labels' hits of that name
within 25 ms, once a constant offset is removed: recall (found), precision
(real); and for the kick, the answer key's kicks found and bassline notes
called kick.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trial  # noqa: E402
from labels import find_onsets, load_mono  # noqa: E402

HERE = Path(__file__).resolve().parent
K = trial.K
NAMES = trial.NAMES                    # kick, clap, hat, perc
GAP = {"kick": 20, "clap": 20, "hat": 10, "perc": 10}   # frames between two hits of a name


def has(h: dict, n: str) -> bool:
    return n in ["hat" if x == "ohat" else x for x in h.get("names", [])]


def unknown(h: dict, n: str) -> bool:
    return h["group"] < 0 and n not in h.get("known", [])


def track_frames(f: dict, hits: list, look: float):
    """Per frame and name: target and loss mask; and the frames to train on."""
    n = f["M"].shape[1]
    y = np.zeros((n, len(NAMES)), np.float32)
    m = np.ones((n, len(NAMES)), np.float32)
    pos_all = []
    for j, nm in enumerate(NAMES):
        for e in trial.end_frame(np.array([h["t"] for h in hits if unknown(h, nm)]), look):
            m[max(0, e - 2): e + 3, j] = 0
        ek = trial.end_frame(np.array([h["t"] for h in hits if has(h, nm)]), look)
        ek = ek[(ek >= K) & (ek < n - 1)]
        for dd, v in ((-1, 0.5), (1, 0.5), (0, 1.0)):
            y[ek + dd, j] = np.maximum(y[ek + dd, j], v)
            m[ek + dd, j] = 1.0
        pos_all.append(np.concatenate([ek - 1, ek, ek + 1]))
    pos = np.concatenate(pos_all)
    other = trial.end_frame(np.array([h["t"] for h in hits]), look)
    hard = np.concatenate([other, trial.end_frame(f["bass_t"], look)])
    hard = hard[(hard >= K) & (hard < n)]
    rand = np.random.default_rng(0).integers(K, n, size=len(pos) + len(hard))
    return y, m, np.unique(np.concatenate([pos, hard, rand]))


def peaks(p: np.ndarray, thr: float = 0.5, gap: int = 20) -> np.ndarray:
    """Local maxima over thr, at least gap frames apart (the larger kept)."""
    c = np.where((p[1:-1] >= thr) & (p[1:-1] >= p[:-2]) & (p[1:-1] > p[2:]))[0] + 1
    taken = np.zeros(len(p), bool)
    keep = []
    for i in c[np.argsort(-p[c])]:
        if not taken[max(0, i - gap + 1): i + gap].any():
            keep.append(i)
            taken[i] = True
    return np.array(sorted(keep), dtype=np.int64)


def offset(found: np.ndarray, ref: np.ndarray) -> float:
    if not len(found) or not len(ref):
        return 0.0
    d = np.array([found[np.argmin(np.abs(found - r))] - r for r in ref])
    d = d[np.abs(d) <= 0.05]
    return float(np.median(d)) if len(d) else 0.0


def near(ts: np.ndarray, t: float, win: float = 0.025) -> bool:
    return bool(len(ts)) and bool(np.min(np.abs(ts - t)) <= win)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=str(HERE / "data" / "pilot"))
    ap.add_argument("--looks", default="10,20,30")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--fold", type=int, default=0, help="which fifth of the tracks to hold out (0-4)")
    ap.add_argument("--gain-db", type=float, default=0.0,
                    help="shift each training example's level by up to this many dB, either way (0: none)")
    a = ap.parse_args()
    out, dev = Path(a.out), torch.device(a.device)
    if a.device == "mps" and not torch.backends.mps.is_available():
        sys.exit("FATAL: no GPU (MPS). Inside Claude Code's sandbox it is hidden: run outside it.")
    res_dir = HERE / "data" / "trial"
    cache = res_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    index = json.loads((out / "index.json").read_text())
    keys = sorted(k for k, e in index["tracks"].items() if e.get("status") == "done")
    tracks, hits = {}, {}
    for k in keys:
        tracks[k] = trial.features(out / k, cache)
        hits[k] = json.loads((out / k / "labels.json").read_text())["hits"]
        bf = cache / f"{k}.bass.npy"
        if not bf.exists():
            np.save(bf, find_onsets(load_mono(out / k / "bass.wav")))
        tracks[k]["bass_t"] = np.load(bf)
    test = [k for k in keys if trial.is_test(k, a.fold)]
    train = [k for k in keys if k not in test]
    print(f"{len(keys)} tracks ({len(train)} to learn from, {len(test)} held out)", flush=True)

    results = {"test": test, "looks": {}}
    found_all = {}
    for look in [float(v) for v in a.looks.split(",")]:
        torch.manual_seed(0)
        np.random.seed(0)
        Ms, Y, Mk, E, offs = [], [], [], [], 0
        for k in train:
            y, m, pick = track_frames(tracks[k], hits[k], look)
            Ms.append(tracks[k]["M"]); Y.append(y); Mk.append(m); E.append(pick + offs)
            offs += tracks[k]["M"].shape[1]
        M = np.concatenate(Ms, 1).astype(np.float32)
        mu, sd = float(M.mean()), float(M.std())
        M_t = torch.from_numpy((M - mu) / sd).to(dev)
        del M
        Y_t, Mk_t = torch.from_numpy(np.concatenate(Y)).to(dev), torch.from_numpy(np.concatenate(Mk)).to(dev)
        E = np.concatenate(E)
        net = trial.Net().to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
        steps = a.epochs * (len(E) // 512 + 1)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
        lossf = nn.BCEWithLogitsLoss(reduction="none")
        t0 = time.perf_counter()
        for ep in range(a.epochs):
            net.train()
            perm = np.random.permutation(len(E))
            for i in range(0, len(perm), 512):
                e = torch.from_numpy(E[perm[i: i + 512]]).to(dev)
                x = trial.patches(M_t, e)
                if a.gain_db:   # the same patch heard a few dB louder or quieter: the level is not the hit
                    x = x + (torch.rand(len(e), 1, 1, device=dev) * 2 - 1) * (a.gain_db / sd)
                loss = (lossf(net(x), Y_t[e]) * Mk_t[e]).sum() / Mk_t[e].sum().clamp(min=1)
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        net.eval()
        tot = {nm: {"labels": 0, "found_of_labels": 0, "found": 0, "real": 0} for nm in NAMES}
        tot["kick"].update({"key": 0, "key_found": 0, "bass": 0, "bass_kick": 0})
        per_track = {}
        for k in test:
            f = tracks[k]
            Mt = torch.from_numpy((f["M"].astype(np.float32) - mu) / sd).to(dev)
            ends = np.arange(K, f["M"].shape[1])
            with torch.no_grad():
                p = np.concatenate([torch.sigmoid(net(trial.patches(Mt, torch.from_numpy(ends[i: i + 4096]).to(dev)))).cpu().numpy()
                                    for i in range(0, len(ends), 4096)])
            prob = np.zeros((f["M"].shape[1], len(NAMES)))
            prob[ends] = p
            row = {}
            for j, nm in enumerate(NAMES):
                pk = peaks(prob[:, j], gap=GAP[nm])
                t_found = (pk * trial.HOP + trial.NFFT) / trial.SR - look / 1000   # the frame's end is "now"
                lab = np.array([h["t"] for h in hits[k] if has(h, nm)])
                unk = np.array([h["t"] for h in hits[k] if unknown(h, nm)])
                tf = t_found - offset(t_found, lab)
                judged = [t for t in tf if near(lab, t) or not near(unk, t)]   # a find at an unknown hit is not judged
                r = {"labels": len(lab), "found_of_labels": int(sum(near(tf, t) for t in lab)),
                     "found": len(judged), "real": int(sum(near(lab, t) for t in judged))}
                if nm == "kick":
                    key = f["key"]
                    r["key"] = len(key)
                    r["key_found"] = int(sum(near(t_found - offset(t_found, key), t) for t in key))
                    bass = np.array([t for t in f["bass_t"] if not near(lab, t, 0.03)])
                    r["bass"], r["bass_kick"] = len(bass), int(sum(near(tf, t) for t in bass))
                for kk in r:
                    tot[nm][kk] += r[kk]
                row[nm] = r
                found_all.setdefault(str(int(look)), {}).setdefault(k, {})[nm] = [round(float(t), 4) for t in tf]
            per_track[k] = row
        pc = lambda a_, b_: f"{a_ / b_:.1%}" if b_ else "-"
        r = {"total": tot, "tracks": per_track, "seconds": round(time.perf_counter() - t0, 1)}
        results["looks"][str(int(look))] = r
        print(f"look {look:3.0f} ms ({r['seconds']:.0f} s):", flush=True)
        for nm in NAMES:
            t = tot[nm]
            extra = (f"; answer-key kicks found {pc(t['key_found'], t['key'])}, bassline notes called kick {pc(t['bass_kick'], t['bass'])}"
                     if nm == "kick" else "")
            print(f"  {nm:5s}: found {pc(t['found_of_labels'], t['labels'])} of {t['labels']}, its hits real {pc(t['real'], t['found'])}{extra}", flush=True)
        torch.save({"state": net.state_dict(), "mu": mu, "sd": sd, "look_ms": look, "names": NAMES},
                   res_dir / f"detect_{int(look)}ms{'' if a.fold == 0 else f'_fold{a.fold}'}.pt")
        del M_t
    tag = "" if a.fold == 0 else f"_fold{a.fold}"
    (res_dir / f"detect{tag}.json").write_text(json.dumps(results, indent=1) + "\n")
    (res_dir / f"detect_hits{tag}.json").write_text(json.dumps(found_all) + "\n")


if __name__ == "__main__":
    main()
