"""summary.py -- the pilot in one table: every track pilot.py has done, its
tempo and grid, its kit as named, and its scores.

    software/tactus/train/py summary.py [OUT]       (OUT: data/pilot)

Writes OUT/summary.md and OUT/summary.json and prints the table.

Columns:
- bpm, grid sd: Beat This!'s tempo, and how far its beats sit off a straight
  line through them (ms). A few ms: a steady track, the grid good. Tens: the
  tempo moves, or the beat was lost.
- key: the kicks in the answer key (one kick matched across the mix), and
  how many of them our labels, ADTOF on the stem and ADTOF on the mix found.
- named: the share of hits that got a name. none = in no group, or a group
  with no name (a near pure tone).
- kick/clap/hat/perc: hits named so (ohat counted with hat).
- kick~: the share of our kick hits ADTOF (drum stem) also calls kick;
  clap~: the share of our claps it calls snare (it has no clap).
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def row(d: Path, entry: dict) -> dict:
    b = json.loads((d / "beats.json").read_text())
    lab = json.loads((d / "labels.json").read_text())
    chk = json.loads((d / "check.json").read_text())
    sep = json.loads((d / "separate.json").read_text())
    hits = lab["hits"]
    n = len(hits)
    count = {k: 0 for k in ("kick", "clap", "hat", "perc")}
    for h in hits:
        for nm in h.get("names", []):
            count["hat" if nm == "ohat" else nm] += 1
    va = chk["names_vs_adtof"]

    def share(names, cls):
        rows = [(r["hits"], r[cls]) for k, r in va.items() if any(x in k.split("+") for x in names)]
        tot = sum(h for h, _ in rows)
        return round(sum(h * s for h, s in rows) / tot, 2) if tot else None

    key = chk.get("answer_key", {})
    return {
        "track": d.name, "source": entry["source"], "seconds": sep["seconds"],
        "bpm": round(b["grid"]["bpm"], 2), "grid_sd_ms": round(b["grid"]["residual_ms_sd"], 1),
        "grid_constant": b["grid"].get("constant", True), "extra_beats": b["grid"].get("extra_beats", 0),
        "hits": n, "groups": len([g for g in lab["groups"] if int(g) >= 0]),
        "named": round(sum(bool(h.get("names")) for h in hits) / n, 2) if n else 0,
        **count,
        "key": key.get("kicks", 0), "key_ours": key.get("ours"), "key_adtof_stem": key.get("adtof_drums"),
        "key_adtof_mix": key.get("adtof_mix"),
        "kick_adtof": share(["kick"], "kick"), "clap_adtof_snare": share(["clap"], "snare"),
        "took_s": round(sum(entry.get("seconds", {}).values())),
    }


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data" / "pilot"
    index = json.loads((out / "index.json").read_text())
    rows, failed = [], []
    for k, e in sorted(index["tracks"].items()):
        if e.get("status") == "done":
            rows.append(row(out / k, e))
        else:
            failed.append((k, e.get("status", "not run")))
    (out / "summary.json").write_text(json.dumps({"rows": rows, "failed": failed}, indent=1) + "\n")

    def f(v, pct=False):
        if v is None:
            return "-"
        return f"{v:.0%}" if pct else str(v)

    lines = ["| track | min | bpm | grid sd | key: kicks | ours | ADTOF stem | ADTOF mix | named | kick | clap | hat | perc | kick~ | clap~ |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['track'][:40]} | {r['seconds'] / 60:.1f} | {r['bpm']} | {r['grid_sd_ms']} | {r['key']} | "
                     f"{f(r['key_ours'])} | {f(r['key_adtof_stem'])} | {f(r['key_adtof_mix'])} | {f(r['named'], True)} | "
                     f"{r['kick']} | {r['clap']} | {r['hat']} | {r['perc']} | {f(r['kick_adtof'], True)} | {f(r['clap_adtof_snare'], True)} |")
    tot = {k: sum((r[k] or 0) for r in rows) for k in ("key", "key_ours", "key_adtof_stem", "key_adtof_mix", "hits")}
    if tot["key"]:
        lines.append("")
        lines.append(f"{len(rows)} tracks, {sum(r['seconds'] for r in rows) / 3600:.1f} h of music, {tot['hits']} hits. "
                     f"Answer-key kicks found: ours {tot['key_ours'] / tot['key']:.1%}, ADTOF stem {tot['key_adtof_stem'] / tot['key']:.1%}, "
                     f"ADTOF mix {tot['key_adtof_mix'] / tot['key']:.1%} (of {tot['key']}).")
    for k, s in failed:
        lines.append(f"- {k}: {s}")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
