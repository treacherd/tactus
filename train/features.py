"""features.py -- a track's training input, made and cached while its audio
is still there: what the network hears (trial.features: the mel frames, by
trial.FRONTEND, with the examples and the answer key) and the bass stem's
notes. After this, pilot.py --slim can let the WAVs go.

    software/tactus/train/py features.py DIR

Writes DIR/features.json (what was made); the cache is data/trial/cache/.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trial  # noqa: E402

HERE = Path(__file__).resolve().parent


def main() -> None:
    d = Path(sys.argv[1])
    cache = HERE / "data" / "trial" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    bass = trial.bass_onsets(d, cache)
    f = trial.features(d, cache)
    (d / "features.json").write_text(json.dumps({"frontend": trial.FRONTEND, "frames": int(f["M"].shape[1]),
                                                 "examples": int(len(f["t"])), "bass_notes": int(len(bass))}) + "\n")
    print(f"features ({trial.FRONTEND}): {f['M'].shape[1]} frames, {len(f['t'])} examples, {len(bass)} bass notes")


if __name__ == "__main__":
    main()
