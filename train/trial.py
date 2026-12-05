"""trial.py -- a first look at step 6: how many milliseconds of a hit does a
small network need to name it in the FULL MIX?

    software/tactus/train/py trial.py [OUT] [--looks 5,10,15,20,30,40,60]

Run it outside Claude Code's sandbox (the GPU). OUT is data/pilot; results go
to data/trial/.

THE EXAMPLES. Every hit the labels named or grouped (labels.py, from the
drum stem) is an example, its target four yes/no answers: kick, clap, hat
(open or closed), perc. A grouped hit with no name (a pure tone) answers no
to all four. A hit in no group counts only for the names labels.py
could give it on its own (kick and clap, where ADTOF backs it); its other
answers are unknown, not "no", and are masked out of the loss. The mix
also has onsets the drums do not -- the bassline, stabs, chords -- found by
the same onset detector run on the mix; those more than 30 ms from any drum
hit answer no to all four. They teach the network what is NOT a drum, which
is tactus's hardest problem (the bass under the kick). In this music the
drums hit almost every sixteenth, so those are few; so the bassline's own
notes (the bass stem's onsets) with no kick near are added as "not a kick"
-- the one answer known there (the rest are masked out of the loss, unless
no drum is near at all).

THE INPUT, what tactus could have heard by then. The mix's log-mel
spectrogram (64 bands, a 23 ms window every 5 ms), each track's level
evened out first. For a hit at time o and a LOOK of L ms, the network gets
the last 12 frames that end by o + L: about 70 ms before the hit (what was
already sounding) and L ms of the hit. Nothing after o + L, so it could run
live, L ms late. The onset is jittered by up to a frame each time, as a live
detector's timing would be.

THE NETWORK. A small convolutional network (about 30,000 weights): three
layers of 2-D filters that slide over frequency and time looking for local
shapes -- an attack's edge, a band of noise, a low thump -- then two small
layers that weigh what was found into four answers. One is trained per
LOOK, so the scores show what each extra 5 ms buys.

THE TEST. Whole tracks are held out (every fifth, by name): the network
never hears their kits, as tactus will not hear a DJ's next record. Scored
there per name (precision: of the hits it called kick, how many were;
recall: of the kicks, how many it called; F1 their balance), and on the
answer key's kicks, which come from matching one kick in the mix, not from
the labels.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frontend  # noqa: E402
from labels import SR, find_onsets, load_mono  # noqa: E402

HERE = Path(__file__).resolve().parent
NAMES = ["kick", "clap", "hat", "perc"]
HOP, NFFT, MELS, K = 220, 1024, 64, 12
# what the network hears: "loud" or "running", tactus's own frontend (src/mel.hpp, frontend.py: the level
# evened as it goes, by the track's loud level or its 30 s average), from step 6 on; "track", step 5's (librosa, each track scaled by its whole level). The cache is per frontend
FRONTEND = "loud"
NEG_GAP = 0.03


def targets(names: list[str]) -> list[float]:
    s = set("hat" if n == "ohat" else n for n in names)
    return [1.0 if n in s else 0.0 for n in NAMES]


def bass_onsets(d: Path, cache: Path) -> np.ndarray:
    """The bass stem's onsets -- its notes -- cached, as the stem itself goes
    once a track is done (pilot.py --slim)."""
    f = cache / f"{d.name}.bass.npy"
    if not f.exists():
        np.save(f, find_onsets(load_mono(d / "bass.wav")))
    return np.load(f)


def features(d: Path, cache: Path) -> dict:
    """The track's mel frames and its examples: (time, targets) and the
    answer key's kicks, cached."""
    f = cache / f"{d.name}.{FRONTEND}.npz"
    if f.exists() and f.stat().st_mtime > (d / "labels.json").stat().st_mtime and f.stat().st_mtime > (d / "kicks_ref.json").stat().st_mtime:
        z = np.load(f, allow_pickle=True)
        return {k: z[k] for k in z.files}
    x = load_mono(d / "mix.wav")
    if FRONTEND == "track":                    # step 5: librosa, the whole track's level
        xs = x * (0.1 / (np.sqrt(np.mean(x ** 2)) + 1e-9))
        M = librosa.feature.melspectrogram(y=xs, sr=SR, n_fft=NFFT, hop_length=HOP, n_mels=MELS, fmin=30,
                                           fmax=16000, center=False, power=2.0)
        M = (10 * np.log10(M + 1e-10)).astype(np.float16)
    else:                                      # step 6 on: tactus's own (frontend.py = src/mel.hpp)
        M = frontend.mel_frames(x, SR, FRONTEND).T.astype(np.float16)
    x = x * (0.1 / (np.sqrt(np.mean(x ** 2)) + 1e-9))   # for finding the mix's onsets, as before
    hits = json.loads((d / "labels.json").read_text())["hits"]
    t_all = np.array([h["t"] for h in hits])
    ts, ys, ms = [], [], []
    for h in hits:
        if h["group"] >= 0:
            ts.append(h["t"])
            ys.append(targets(h.get("names", [])))
            ms.append([1.0] * 4)
        elif h.get("known"):                   # in no group, named on its own: only those answers known
            ts.append(h["t"])
            ys.append(targets(h.get("names", [])))
            ms.append([1.0 if n in h["known"] else 0.0 for n in NAMES])
    n_drum = len(ts)
    for t in find_onsets(x):
        if not len(t_all) or np.min(np.abs(t_all - t)) > NEG_GAP:
            ts.append(float(t))
            ys.append([0.0] * 4)
            ms.append([1.0] * 4)
    n_mix = len(ts)
    # the bassline's notes with no kick near: "not a kick", whatever else is there
    t_kick = np.array([h["t"] for h in hits if "kick" in h.get("names", [])])
    for t in bass_onsets(d, cache):
        if len(t_kick) and np.min(np.abs(t_kick - t)) > NEG_GAP and np.min(np.abs(np.array(ts) - t)) > 0.005:
            ts.append(float(t))
            ys.append([0.0] * 4)
            ms.append([1.0] * 4 if np.min(np.abs(t_all - t)) > NEG_GAP else [1.0, 0.0, 0.0, 0.0])
    k = json.loads((d / "kicks_ref.json").read_text())
    ref = np.array([t for t, v in k if v >= 0.8])
    kick_t = np.array([h["t"] for h in hits if "kick" in h.get("names", [])])
    if len(ref) and len(kick_t):
        dd = np.array([kick_t[np.argmin(np.abs(kick_t - r))] - r for r in ref])
        dd = dd[np.abs(dd) <= 0.05]
        ref = ref + (np.median(dd) if len(dd) else -0.0057)   # onto the labels' clock
    out = {"M": M, "t": np.array(ts), "y": np.array(ys, dtype=np.float32), "mask": np.array(ms, dtype=np.float32),
           "n_drum": np.array(n_drum), "n_mix": np.array(n_mix), "key": ref}
    np.savez(f, **out)
    return out


def is_test(key: str, fold: int = 0) -> bool:
    """Every fifth track, by its name's hash, is held out of training; fold
    0-4 says which fifth (cross-validation: five runs, each track held out
    once)."""
    return int(hashlib.sha1(key.encode()).hexdigest(), 16) % 5 == fold


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, (5, 3), padding=(2, 1)), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d((2, 1)),
            nn.Conv2d(16, 32, (5, 3), padding=(2, 1)), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d((2, 2)),
            nn.Conv2d(32, 32, (3, 3), padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.AdaptiveMaxPool2d((8, 1)))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(32 * 8, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, len(NAMES)))

    def forward(self, x):                      # x: (batch, mels, frames)
        return self.head(self.conv(x[:, None]))


def end_frame(t: np.ndarray, look_ms: float) -> np.ndarray:
    """The last frame that ends by t + look: frame i covers samples
    [i*HOP, i*HOP + NFFT)."""
    return np.floor((t * SR + look_ms / 1000 * SR - NFFT) / HOP).astype(np.int64)


def build(tracks: dict, keys: list[str], look_ms: float):
    """All examples of these tracks as (global end frame, targets), over one
    long tensor of every track's frames."""
    Ms, ends, ys, ms, kinds, offs = [], [], [], [], [], 0
    for k in keys:
        f = tracks[k]
        n = f["M"].shape[1]
        e = end_frame(f["t"], look_ms)
        ok = (e - K + 1 - 1 >= 0) & (e + 1 < n)
        Ms.append(f["M"])
        ends.append(e[ok] + offs)
        ys.append(f["y"][ok])
        ms.append(f["mask"][ok])
        i = np.arange(len(f["t"]))
        kinds.append(np.where(i < int(f["n_drum"]), 0, np.where(i < int(f["n_mix"]), 1, 2))[ok])
        offs += n
    return np.concatenate(Ms, 1), np.concatenate(ends), np.concatenate(ys), np.concatenate(ms), np.concatenate(kinds)


def patches(M: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    idx = e[:, None] + torch.arange(-K + 1, 1, device=e.device)[None]
    return M[:, idx].permute(1, 0, 2)          # (batch, mels, K)


def prf(p: np.ndarray, y: np.ndarray) -> dict:
    tp = float(np.sum(p & y)); fp = float(np.sum(p & ~y)); fn = float(np.sum(~p & y))
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(pr, 3), "recall": round(rc, 3), "f1": round(2 * pr * rc / (pr + rc), 3) if pr + rc else 0.0,
            "n": int(y.sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=str(HERE / "data" / "pilot"))
    ap.add_argument("--looks", default="5,10,15,20,30,40,60")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    out = Path(a.out)
    dev = torch.device(a.device)
    if a.device == "mps" and not torch.backends.mps.is_available():
        sys.exit("FATAL: no GPU (MPS). Inside Claude Code's sandbox it is hidden: run outside it.")
    res_dir = HERE / "data" / "trial"
    cache = res_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    index = json.loads((out / "index.json").read_text())
    keys = sorted(k for k, e in index["tracks"].items() if e.get("status") == "done")
    t = time.perf_counter()
    tracks = {k: features(out / k, cache) for k in keys}
    test = [k for k in keys if is_test(k)]
    train = [k for k in keys if k not in test]
    if not test or not train:
        sys.exit(f"FATAL: {len(keys)} tracks done -- too few to hold any out")
    n_ex = sum(len(tracks[k]["t"]) for k in keys)
    print(f"{len(keys)} tracks ({len(train)} to learn from, {len(test)} held out), {n_ex} examples; features {time.perf_counter() - t:.0f} s", flush=True)

    results = {"train": train, "test": test, "looks": {}}
    for look in [float(v) for v in a.looks.split(",")]:
        torch.manual_seed(0)
        np.random.seed(0)
        Mtr, etr, ytr, mtr, _ = build(tracks, train, look)
        Mte, ete, yte, mte, kte = build(tracks, test, look)
        mu, sd = float(Mtr.astype(np.float32).mean()), float(Mtr.astype(np.float32).std())
        Mtr_t = torch.from_numpy(((Mtr.astype(np.float32) - mu) / sd)).to(dev)
        Mte_t = torch.from_numpy(((Mte.astype(np.float32) - mu) / sd)).to(dev)
        ytr_t = torch.from_numpy(ytr).to(dev)
        mtr_t = torch.from_numpy(mtr).to(dev)
        pos = (ytr * mtr).sum(0) / np.maximum(mtr.sum(0), 1)
        net = Net().to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
        steps = a.epochs * (len(etr) // 512 + 1)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
        lossf = nn.BCEWithLogitsLoss(reduction="none",
                                     pos_weight=torch.tensor(np.clip((1 - pos) / np.maximum(pos, 1e-3), 1, 10), device=dev))
        t = time.perf_counter()
        for ep in range(a.epochs):
            net.train()
            perm = np.random.permutation(len(etr))
            for i in range(0, len(perm), 512):
                b = perm[i: i + 512]
                e = torch.from_numpy(etr[b] + np.random.randint(-1, 2, len(b))).to(dev)   # jitter a frame
                loss = (lossf(net(patches(Mtr_t, e)), ytr_t[b]) * mtr_t[b]).sum() / mtr_t[b].sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        net.eval()
        with torch.no_grad():
            pr = np.concatenate([torch.sigmoid(net(patches(Mte_t, torch.from_numpy(ete[i: i + 2048]).to(dev)))).cpu().numpy()
                                 for i in range(0, len(ete), 2048)])
        P, Y = pr >= 0.5, yte >= 0.5
        known = mte >= 0.5                     # score each name only where its answer is known
        full = kte < 2                         # the drum hits and the mix's other onsets (not the bass notes)
        r = {n: prf(P[full & known[:, j], j], Y[full & known[:, j], j]) for j, n in enumerate(NAMES)}
        # what the mix's non-drum onsets were called: false drums
        r["non_drum_called_drum"] = round(float(P[kte == 1].any(1).mean()), 3) if (kte == 1).any() else None
        # the bassline's notes with no kick: false kicks (tactus's old trouble)
        r["bass_called_kick"] = round(float(P[kte == 2, 0].mean()), 3) if (kte == 2).any() else None
        r["bass_notes"] = int((kte == 2).sum())
        # the answer key's kicks, by the network at their own times
        offs, kk = 0, []
        for k in test:
            ref = tracks[k]["key"]
            if len(ref):
                e = end_frame(ref, look)
                e = e[(e - K + 1 >= 0) & (e < tracks[k]["M"].shape[1])]
                kk.append(e + offs)
            offs += tracks[k]["M"].shape[1]
        if kk:
            ek = np.concatenate(kk)
            with torch.no_grad():
                pk = torch.sigmoid(net(patches(Mte_t, torch.from_numpy(ek).to(dev)))).cpu().numpy()
            r["key_kicks_named"] = {"found": int((pk[:, 0] >= 0.5).sum()), "of": int(len(ek))}
        r["seconds"] = round(time.perf_counter() - t, 1)
        results["looks"][str(int(look))] = r
        print(f"look {look:4.0f} ms: " + "  ".join(f"{n} F1 {r[n]['f1']:.2f} (P {r[n]['precision']:.2f} R {r[n]['recall']:.2f})" for n in NAMES)
              + f"  | non-drum called drum {r['non_drum_called_drum']}  bass called kick {r['bass_called_kick']} (of {r['bass_notes']})"
              + (f"  | key kicks {r['key_kicks_named']['found']}/{r['key_kicks_named']['of']}" if "key_kicks_named" in r else "")
              + f"  ({r['seconds']:.0f} s)", flush=True)
        torch.save({"state": net.state_dict(), "mu": mu, "sd": sd, "look_ms": look}, res_dir / f"net_{int(look)}ms.pt")
    (res_dir / "results.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
