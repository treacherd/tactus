"""adtof.py -- step 4's second opinion: ADTOF's drum transcription of one
audio file, as times per class.

    software/tactus/train/py adtof.py AUDIO OUT.json

ADTOF (Zehren et al.; PyTorch port by X. Riley) was trained on 359 hours of
recorded music charted by rhythm-game players. It scores every 10 ms frame
for five classes and keeps the peaks over a threshold per class. Its classes
are a drum kit's: kick, snare, toms, hi-hat, cymbals. It has no clap: a clap
should come out as snare.
"""

import json
import sys
import time

import numpy as np
from adtof_pytorch import transcribe_to_midi
from adtof_pytorch.post_processing import FRAME_RNN_THRESHOLDS, LABELS_5, PeakPicker

NAMES = {35: "kick", 38: "snare", 47: "tom", 42: "hihat", 49: "cymbal"}


def main() -> None:
    audio, out = sys.argv[1], sys.argv[2]
    t = time.perf_counter()
    pred = transcribe_to_midi(audio, "/dev/null", return_activations=True, device="cpu")
    picked = PeakPicker(thresholds=FRAME_RNN_THRESHOLDS, fps=100).pick(pred, labels=LABELS_5, label_offset=0)[0]
    took = time.perf_counter() - t
    hits = {NAMES[k]: [round(float(x), 3) for x in np.asarray(v).ravel()] for k, v in picked.items()}
    with open(out, "w") as f:
        json.dump({"audio": audio, "seconds_taken": round(took, 1), "hits": hits}, f, indent=1)
    print(f"{audio}: {', '.join(f'{n} {len(v)}' for n, v in hits.items())} ({took:.0f} s)")


if __name__ == "__main__":
    main()
