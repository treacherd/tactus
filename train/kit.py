"""kit.py -- a track's kit as a picture: each group's averaged fingerprint
(labels.py's group_means.npy), what arrived in a hit's first 80 ms, 30 Hz at
the bottom to 16 kHz at the top, bright = loud; under each, its name, size,
where in the bar it plays, and ADTOF's vote.

    .venv/bin/python software/tactus/train/kit.py DIR [DIR ...]

Run with the repo's own .venv (numpy and Pillow), not the training one.
Writes DIR/kit.png.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ORDER = ["kick", "clap", "ohat", "hat", "perc", ""]
TW, TH, COLS = 120, 150, 8


def draw(d: Path) -> None:
    lab = json.loads((d / "labels.json").read_text())
    G = np.load(d / "group_means.npy")
    keys = sorted(int(k) for k in lab["groups"])
    order = [g for g in keys if g >= 0 and lab["groups"][str(g)]["hits"] >= 12]
    first = lambda g: (lab["groups"][str(g)]["names"] or [""])[0]
    order.sort(key=lambda g: (ORDER.index(first(g)), -lab["groups"][str(g)]["hits"]))
    rows = max(1, (len(order) + COLS - 1) // COLS)
    img = Image.new("RGB", (COLS * (TW + 14) + 20, rows * (TH + 62) + 36), (12, 14, 20))
    dr = ImageDraw.Draw(img)
    hits = lab["hits"]
    named = sum(bool(h.get("names")) for h in hits)
    dr.text((10, 8), f"{d.name}: {len(hits)} hits, {len(order)} groups shown, {named / max(1, len(hits)):.0%} named. "
                     f"Each tile: what arrived in a hit's first 80 ms, 30 Hz (bottom) to 16 kHz (top).", fill=(210, 210, 210))
    for n, g in enumerate(order):
        v = np.clip((G[keys.index(g)] + 60) / 60, 0, 1)[::-1]
        rgb = np.stack([v ** 0.8 * 255, v ** 1.6 * 220, v ** 0.5 * 140 + 30 * (1 - v)], -1).astype(np.uint8)
        x0, y0 = 14 + (n % COLS) * (TW + 14), 30 + (n // COLS) * (TH + 62)
        img.paste(Image.fromarray(rgb).resize((TW, TH), Image.NEAREST), (x0, y0))
        s = lab["groups"][str(g)]
        a = s.get("adtof")
        dr.text((x0, y0 + TH + 3), "+".join(s["names"]) or "(no name)", fill=(255, 200, 120) if s["names"] else (150, 150, 150))
        dr.text((x0, y0 + TH + 16), f"{s['hits']} hits, on {','.join(list(s['positions'])[:2])}", fill=(200, 200, 200))
        dr.text((x0, y0 + TH + 29), f"{s['centre']} Hz, ring {s['ring_ms']}", fill=(150, 150, 150))
        if a:
            dr.text((x0, y0 + TH + 42), f"AD k{a['kick']:.0%} s{a['snare']:.0%} h{a['hihat']:.0%}", fill=(120, 170, 200))
    img.save(d / "kit.png")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        draw(Path(p))
