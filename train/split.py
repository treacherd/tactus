"""split.py -- which tracks are learned from and which are held out for
testing: whole RELEASES and ARTISTS at a time.

    software/tactus/train/py split.py [OUT]

A network tested on a track whose kit it has already heard -- another track
of the same EP, a remix of the same original, the same producer's next
record -- scores better than it will on a DJ's next record. So tracks are
joined into groups: two tracks are in one group if they share a release
(album tag) or a lead artist (the artist tag's first name), and groups of
groups likewise. About a fifth of the groups are held out, chosen by a hash
of the group's first track, so the choice is random but the same every run.

The split is kept in OUT/split.json. Tracks already there keep their side
when the script runs again; a new track joining a group takes the group's
side, a new group is chosen as above. An album that is only a mood numeral
(i-v: two of the library's were filed so) or "Unknown" is no release.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = "tactus-split-1"
NOT_RELEASES = {"", "i", "ii", "iii", "iv", "v", "unknown", "single"}


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def lead_artist(a: str) -> str:
    return norm(re.split(r",|&| x | vs\.? | feat\.? | ft\.? |/|;", a, flags=re.I)[0]) if a else ""


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data" / "pilot"
    index = json.loads((out / "index.json").read_text())["tracks"]
    keys = sorted(k for k, e in index.items() if e.get("status") == "done")
    f = out / "split.json"
    old = json.loads(f.read_text())["tracks"] if f.exists() else {}

    parent = {k: k for k in keys}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    owner = {}
    for k in keys:
        t = index[k].get("tags", {})
        album = norm(t.get("album", ""))
        links = [("artist", lead_artist(t.get("artist", "")))]
        if album not in NOT_RELEASES and not re.fullmatch(r"[ivx]+", album):
            links.append(("album", album))
        for link in links:
            if not link[1]:
                continue
            o = owner.setdefault(link, k)
            parent[find(k)] = find(o)
    groups = {}
    for k in keys:
        groups.setdefault(find(k), []).append(k)

    tracks = {}
    for members in groups.values():
        first = min(members)
        sides = {old[k]["set"] for k in members if k in old}
        if len(sides) == 1:
            side = sides.pop()
        else:   # new, or two old groups now joined (keep each track's side: a rare leak, reported)
            side = "test" if int(hashlib.sha1((SEED + first).encode()).hexdigest(), 16) % 5 == 0 else "train"
        for k in members:
            tracks[k] = {"set": old[k]["set"] if k in old and len(sides) > 1 else side, "group": first}
    f.write_text(json.dumps({"seed": SEED, "tracks": tracks}, indent=1) + "\n")

    sizes = sorted((len(m) for m in groups.values()), reverse=True)
    test = [k for k, v in tracks.items() if v["set"] == "test"]
    mixed = [g for g, m in groups.items() if len({tracks[k]["set"] for k in m}) > 1]
    print(f"{len(keys)} tracks in {len(groups)} groups (largest {sizes[:5]}, {sum(s == 1 for s in sizes)} alone); "
          f"held out: {len(test)} tracks in {len({tracks[k]['group'] for k in test})} groups"
          + (f"; {len(mixed)} groups on both sides (joined after the split)" if mixed else ""))


if __name__ == "__main__":
    main()
