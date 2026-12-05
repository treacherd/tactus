"""detect.py -- a kick DETECTOR on the full mix, as tactus would run it: every
5 ms, from what it has heard so far, "did a kick start L ms ago?". No list
of onsets given -- it finds them.

    software/tactus/train/py detect.py [OUT] [--looks 10,20,30] [--epochs 12]

Run it outside Claude Code's sandbox (the GPU). Reads trial.py's cached
features (data/trial/cache, made there if missing); results to
data/trial/detect.json.

Why this as well as trial.py: on the pilot tactus's beat sits on the grid
only 30-50% of the time on most tracks, and on some is locked half a beat
late, on the bassline's offbeat (baseline.py). Its beat is steered by its
low-band onsets, and in a full mix the bass is there too. Kicks found
reliably in the mix are what the beat should lock to.

TARGETS. Frame by frame: 1 where a labelled kick (labels.py, named kick in
a group or on its own) started L ms before the frame's end, 0 elsewhere.
Near a hit whose kick answer is unknown (in no group and not named alone)
the frames are left out of the loss: unknown, not "no".

TRAINING draws frames, not hits: every kick frame (and the frames either
side, the timing jitter a live detector has), every frame at another hit or
a bassline note (the hard "no"s), and as many random frames again.

THE TEST, on whole held-out tracks (the same as trial.py's): the network
over every frame, peaks over 0.5 at least 100 ms apart are its kicks;
against the labels' kicks and the answer key's, within 25 ms once a constant
offset is removed: recall (kicks found), precision (its kicks that are
real), and how many bassline notes it called kick.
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


def track_frames(f: dict, hits: list, look: float):
    """Per frame: target and loss mask; and the frames to train on."""
    n = f["M"].shape[1]
    y = np.zeros(n, np.float32)
    m = np.ones(n, np.float32)
    kick_t = np.array([h["t"] for h in hits if "kick" in h.get("names", [])])
    unknown_t = np.array([h["t"] for h in hits if h["group"] < 0 and not h.get("known")])
    other_t = np.array([h["t"] for h in hits if "kick" not in h.get("names", [])])
    for t in unknown_t:                        # unknown: out of the loss, a frame either side
        e = trial.end_frame(np.array([t]), look)[0]
        m[max(0, e - 2): e + 3] = 0
    ek = trial.end_frame(kick_t, look)
    ek = ek[(ek >= K) & (ek < n - 1)]
    y[ek] = 1.0
    m[ek] = 1.0
    for dd in (-1, 1):                         # a frame early or late: half a yes, not a no
        y[ek + dd] = np.maximum(y[ek + dd], 0.5)
        m[ek + dd] = 1.0
    hard = np.concatenate([trial.end_frame(other_t, look), trial.end_frame(f["bass_t"], look)])
    hard = hard[(hard >= K) & (hard < n)]
    pos = np.concatenate([ek - 1, ek, ek + 1])
    rand = np.random.default_rng(0).integers(K, n, size=len(pos) + len(hard))
    pick = np.unique(np.concatenate([pos, hard, rand]))
    return y, m, pick


def peaks(p: np.ndarray, thr: float = 0.5, gap: int = 20) -> np.ndarray:
    """Local maxima over thr, at least gap frames apart (the larger kept)."""
    c = np.where((p[1:-1] >= thr) & (p[1:-1] >= p[:-2]) & (p[1:-1] > p[2:]))[0] + 1
    keep = []
    for i in c[np.argsort(-p[c])]:
        if all(abs(i - j) >= gap for j in keep):
            keep.append(i)
    return np.array(sorted(keep), dtype=np.int64)


def match(found: np.ndarray, ref: np.ndarray, win: float = 0.025):
    if not len(found) or not len(ref):
        return 0, 0.0
    d = np.array([found[np.argmin(np.abs(found - r))] - r for r in ref])
    d = d[np.abs(d) <= 0.05]
    sh = float(np.median(d)) if len(d) else 0.0
    f = found - sh
    hit = sum(np.min(np.abs(f - r)) <= win for r in ref)
    return int(hit), sh


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=str(HERE / "data" / "pilot"))
    ap.add_argument("--looks", default="10,20,30")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--device", default="mps")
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
    test = [k for k in keys if trial.is_test(k)]
    train = [k for k in keys if k not in test]
    print(f"{len(keys)} tracks ({len(train)} to learn from, {len(test)} held out)", flush=True)

    results = {"test": test, "looks": {}}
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
        Y_t, Mk_t = torch.from_numpy(np.concatenate(Y)).to(dev), torch.from_numpy(np.concatenate(Mk)).to(dev)
        E = np.concatenate(E)
        net = nn.Sequential(trial.Net().conv, nn.Flatten(), nn.Linear(32 * 8, 64), nn.ReLU(), nn.Dropout(0.2),
                            nn.Linear(64, 1)).to(dev)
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
                loss = (lossf(net(trial.patches(M_t, e)[:, None]).squeeze(1), Y_t[e]) * Mk_t[e]).sum() / Mk_t[e].sum().clamp(min=1)
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        net.eval()
        r = {"tracks": {}}
        tot = {"labels": 0, "labels_found": 0, "key": 0, "key_found": 0, "found": 0, "found_real": 0, "bass": 0, "bass_kick": 0}
        for k in test:
            f = tracks[k]
            Mt = torch.from_numpy((f["M"].astype(np.float32) - mu) / sd).to(dev)
            ends = np.arange(K, f["M"].shape[1])
            with torch.no_grad():
                p = np.concatenate([torch.sigmoid(net(trial.patches(Mt, torch.from_numpy(ends[i: i + 4096]).to(dev))[:, None])).squeeze(1).cpu().numpy()
                                    for i in range(0, len(ends), 4096)])
            prob = np.zeros(f["M"].shape[1]); prob[ends] = p
            pk = peaks(prob)
            # a frame's END is "now"; the kick started L ms before it
            t_found = (pk * trial.HOP + trial.NFFT) / trial.SR - look / 1000
            lab_k = np.array([h["t"] for h in hits[k] if "kick" in h.get("names", [])])
            unknown = np.array([h["t"] for h in hits[k] if h["group"] < 0 and not h.get("known")])
            n_lab, sh = match(t_found, lab_k)
            n_key, _ = match(t_found, f["key"])
            tf = t_found - sh
            real = [np.min(np.abs(lab_k - t)) <= 0.025 if len(lab_k) else False for t in tf]
            unk = [len(unknown) and np.min(np.abs(unknown - t)) <= 0.025 for t in tf]
            judged = [r_ for r_, u in zip(real, unk) if r_ or not u]   # a found kick at an unknown hit is not judged
            bass = f["bass_t"][[len(lab_k) == 0 or np.min(np.abs(lab_k - t)) > 0.03 for t in f["bass_t"]]]
            bk = sum(np.min(np.abs(tf - t)) <= 0.025 for t in bass) if len(tf) and len(bass) else 0
            row = {"labels": len(lab_k), "labels_found": n_lab, "key": len(f["key"]), "key_found": n_key,
                   "found": len(judged), "found_real": int(sum(judged)), "bass": int(len(bass)), "bass_kick": int(bk)}
            r["tracks"][k] = row
            for kk in tot:
                tot[kk] += row[kk]
        r["total"] = tot
        r["seconds"] = round(time.perf_counter() - t0, 1)
        results["looks"][str(int(look))] = r
        pc = lambda a_, b_: f"{a_ / b_:.1%}" if b_ else "-"
        print(f"look {look:3.0f} ms: labelled kicks found {pc(tot['labels_found'], tot['labels'])}, "
              f"answer-key kicks found {pc(tot['key_found'], tot['key'])}, its kicks real {pc(tot['found_real'], tot['found'])}, "
              f"bassline notes called kick {pc(tot['bass_kick'], tot['bass'])} ({r['seconds']:.0f} s)", flush=True)
        torch.save({"state": net.state_dict(), "mu": mu, "sd": sd, "look_ms": look}, res_dir / f"detect_{int(look)}ms.pt")
    (res_dir / "detect.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
