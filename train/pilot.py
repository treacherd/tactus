"""pilot.py -- steps 2-4 over a folder of tracks, at any depth: each track
decoded, separated, beat-tracked, labelled, transcribed by ADTOF, given an
answer key of kicks and scored.

    software/tactus/train/py pilot.py SRC [--out data/pilot] [--watch 30]

Run it outside Claude Code's sandbox: the GPU is hidden inside it.

Each track gets a folder, OUT/<name>-<id>/, the id the first 8 characters of
the file's SHA-1, so the same file filed twice (an album folder and a mood
folder) is done once; and once decoded, a track whose AUDIO is another's
(the same track tagged differently) is dropped, so no track can be both
learned from and tested on. Every step is skipped when its output is already
there, so a run can be stopped and started again. A step that fails is
logged in the track's log.txt and marked in OUT/index.json, and the run goes
on to the next track; the run ends non-zero if any failed.

--watch N: tracks may still be copying in. A file is taken only once its
size and time have not changed for a minute, and the run waits for more until N
minutes pass with nothing new.

--redo STEPS: run those steps again on every track (their outputs are
deleted first), e.g. after a change to beats.py: --redo beats,labels,kickref,check.

--slim: once a track is done, its WAVs go (about 300 MB a track): the drum
stem is kept as FLAC (about two thirds of the size -- 58 MB for a 5.5-minute
track -- so the labels can be made again without separating again), the mix
and the bass stem removed. The
features step has cached what training needs from them first; a step run
again later decodes the mix again from the source.

Each track's entry in index.json also keeps its source's root folder and
its tags (album, artist), which split.py groups into releases.
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = str(HERE / "py")
AUDIO = {".mp3", ".wav", ".flac", ".aif", ".aiff", ".m4a", ".ogg"}
SETTLE = 60


def steps(src: Path, d: Path) -> list:
    """(name, output that says it is done, command)"""
    mix = str(d / "mix.wav")
    drums = d / "drums.wav"
    if not drums.exists() and (d / "drums.flac").exists():   # slimmed (--slim)
        drums = d / "drums.flac"
    return [
        ("decode", "mix.wav", ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vn", "-ac", "2", "-ar", "44100",
                               "-c:a", "pcm_s24le", mix]),
        ("separate", "separate.json", [PY, str(HERE / "separate.py"), mix, str(d), "--stems", "drums,bass"]),
        ("beats", "beats.json", [PY, str(HERE / "beats.py"), mix, str(d), "--device", "mps"]),
        ("adtof_drums", "adtof_drums.json", [PY, str(HERE / "adtof.py"), str(drums), str(d / "adtof_drums.json")]),
        ("adtof_mix", "adtof_mix.json", [PY, str(HERE / "adtof.py"), mix, str(d / "adtof_mix.json")]),
        ("labels", "labels.json", [PY, str(HERE / "labels.py"), str(d)]),     # names from ADTOF's vote too
        ("kickref", "kicks_ref.json", [PY, str(HERE / "kickref.py"), str(d)]),
        ("check", "check.json", [PY, str(HERE / "check.py"), str(d)]),
        ("features", "features.json", [PY, str(HERE / "features.py"), str(d)]),   # training's input, cached
    ]


def slug(p: Path) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", p.stem.lower()).strip("-")
    return s[:48].rstrip("-")


def sha1(p: Path) -> str:
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def audio_id(wav: Path) -> str:
    """The decoded audio's own hash. The same track filed twice with
    different tags has different file bytes (and SHA-1) but the same
    samples: on the pilot, Eva Lansberg's EP was in twice."""
    import soundfile as sf
    x, _ = sf.read(wav, dtype="int32")
    return hashlib.sha1(x.tobytes()).hexdigest()


def tags(p: Path) -> dict:
    """The file's album, artist, album artist and label, from its tags."""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags", "-of", "json", str(p)],
                       capture_output=True, text=True)
    try:
        t = {k.lower(): v for k, v in json.loads(r.stdout).get("format", {}).get("tags", {}).items()}
    except json.JSONDecodeError:
        t = {}
    return {k: t[k] for k in ("album", "artist", "album_artist", "publisher", "label") if t.get(k)}


def slim_down(d: Path, entry: dict) -> None:
    """A done track's WAVs: the drum stem to FLAC, the mix and bass stem gone."""
    import soundfile as sf
    w = d / "drums.wav"
    if w.exists():
        x, sr = sf.read(w, dtype="int32")
        sf.write(d / "drums.flac", x, sr, subtype="PCM_24")
        w.unlink()
    for n in ("mix.wav", "bass.wav"):
        (d / n).unlink(missing_ok=True)
    entry["slim"] = True


def run_track(src: Path, d: Path, key: str, entry: dict, by_audio: dict, slim: bool = False) -> bool:
    d.mkdir(parents=True, exist_ok=True)
    entry.setdefault("seconds", {})
    with open(d / "log.txt", "a") as log:
        for name, done, cmd in steps(src, d):
            if name == "separate" and "audio" not in entry:     # decoded: is it a track already done?
                entry["audio"] = audio_id(d / "mix.wav")
                owner = by_audio.setdefault(entry["audio"], key)
                if owner != key:
                    entry["status"] = f"duplicate of {owner}"
                    return True
            if (d / done).exists():
                continue
            log.write(f"\n== {name}: {' '.join(cmd)}\n")
            log.flush()
            t = time.perf_counter()
            r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
            entry["seconds"][name] = round(time.perf_counter() - t, 1)
            if r.returncode != 0:
                entry["status"] = f"FAILED at {name} (exit {r.returncode}; see log.txt)"
                (d / done).unlink(missing_ok=True)
                return False
    if slim:
        slim_down(d, entry)
    entry["status"] = "done"
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", default=str(HERE / "data" / "pilot"))
    ap.add_argument("--watch", type=float, default=0, help="minutes to wait for more tracks")
    ap.add_argument("--redo", default="", help="steps to run again on every track, e.g. beats,labels,kickref,check")
    ap.add_argument("--slim", action="store_true", help="let a done track's WAVs go (the drum stem kept as FLAC)")
    a = ap.parse_args()
    src, out = Path(a.src).resolve(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    idx_file = out / "index.json"
    index = json.loads(idx_file.read_text()) if idx_file.exists() else {"tracks": {}, "duplicates": {}}
    by_hash = {e["sha1"]: k for k, e in index["tracks"].items()}
    for e in index["tracks"].values():       # the pilot's tracks, from before roots and tags were kept
        if "root" not in e and (HERE / "26-06" / e["source"]).exists():
            e["root"] = str(HERE / "26-06")
        if "tags" not in e and "root" in e:
            e["tags"] = tags(Path(e["root"]) / e["source"])
    # every decoded track's audio id; a track already done whose audio is
    # another's (filed twice, tagged differently) is removed
    by_audio = {}
    for k in sorted(index["tracks"]):
        e = index["tracks"][k]
        if "audio" not in e and (out / k / "mix.wav").exists():
            e["audio"] = audio_id(out / k / "mix.wav")
        if "audio" in e:
            owner = by_audio.setdefault(e["audio"], k)
            if owner != k:
                index["duplicates"][e["source"]] = owner
                by_hash[e["sha1"]] = owner
                del index["tracks"][k]
                shutil.rmtree(out / k, ignore_errors=True)
                print(f"same audio as {owner}: {e['source']} (removed)", flush=True)
    idx_file.write_text(json.dumps(index, indent=1) + "\n")
    seen, failed = {}, 0
    redo = [x for x in a.redo.split(",") if x]
    if redo:
        names = [n for n, _, _ in steps(Path("."), Path("."))]
        for x in redo:
            if x not in names:
                sys.exit(f"FATAL: no step {x!r}; the steps are {names}")
        for k, e in index["tracks"].items():
            for n, done, _ in steps(Path("."), out / k):
                if n in redo:
                    (out / k / done).unlink(missing_ok=True)
            if e.get("status") == "done":
                e["status"] = "redo: " + a.redo
        idx_file.write_text(json.dumps(index, indent=1) + "\n")
    last_new = time.time()

    while True:
        now = time.time()
        pending = 0
        for p in sorted(src.rglob("*")):
            if p.suffix.lower() not in AUDIO or not p.is_file() or p.name.startswith("."):
                continue
            rel = str(p.relative_to(src))
            st = p.stat()
            sig = (st.st_size, st.st_mtime)          # a copy still writing changes one or both
            if rel not in seen or seen[rel][0] != sig:
                seen[rel] = (sig, now, False)
                last_new = now
            sig, since, taken = seen[rel]
            if taken:
                continue
            if now - since < SETTLE:
                pending += 1
                continue
            seen[rel] = (sig, since, True)
            h = sha1(p)
            if h in by_hash and index["tracks"][by_hash[h]]["source"] != rel:
                index["duplicates"][rel] = by_hash[h]
                idx_file.write_text(json.dumps(index, indent=1) + "\n")
                print(f"same as {by_hash[h]}: {rel}", flush=True)
                continue
            key = by_hash.get(h) or f"{slug(p)}-{h[:8]}"
            by_hash[h] = key
            entry = index["tracks"].setdefault(key, {"source": rel, "sha1": h})
            entry.setdefault("root", str(src))
            entry.setdefault("tags", tags(p))
            if entry.get("status") == "done":
                continue
            t = time.perf_counter()
            ok = run_track(p, out / key, key, entry, by_audio, a.slim)
            failed += not ok
            if entry["status"].startswith("duplicate of"):
                owner = entry["status"].split()[-1]
                index["duplicates"][rel] = owner
                del index["tracks"][key]
                shutil.rmtree(out / key)
                by_hash[h] = owner
                print(f"same audio as {owner}: {rel}", flush=True)
            else:
                print(f"{entry['status']:8s} {key} ({time.perf_counter() - t:.0f} s)", flush=True)
            idx_file.write_text(json.dumps(index, indent=1) + "\n")
        done = sum(e.get("status") == "done" for e in index["tracks"].values())
        if pending == 0 and time.time() - last_new > a.watch * 60:
            break
        time.sleep(10)
    print(f"END: {done} tracks done, {failed} failed this run, {len(index['duplicates'])} duplicates skipped", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
