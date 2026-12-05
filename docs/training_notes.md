# Training notes

A running account of training tactus's networks, written as it happens, to
learn from: what each step does, why, and what came out. The plan it follows
is `plan.md` ("How is the DJ library labelled", "The network").

## The road

1. **Install** the tools.
2. **Demucs** on one track, *Drivin Me Crazy*, whose 358 kicks are already
   known (below), to see whether it really pulls the kick away from the bass.
3. **Beat This!** on it, against the kick grid of 127.95 bpm.
4. **Labels** from the drum stem: onsets, grouped by repetition, named;
   scored against the 358 kicks, and against ADTOF's transcription.
5. **The pilot**: about 20 tracks from the laptop, and the user's ear check.
6. **Train**: features from tactus's own C++, train, score on the bench, and
   into the C++.

Why this track first: on 2026-12-05 tactus named a kick on only 24 of its 358
kicks and its beat locked onto the offbeat, because a loud sustained bass
fills the low band. The kicks themselves were found by matching one kick's
waveform across the track: a mastered track repeats one sample, so the
matches score 0.85-1.0 and nothing else above 0.55. That is an answer key
for every step below.

## Step 1: the tools (2026-12-05)

**What.** Four tools, in one folder, `software/tactus/train/`:

| tool | what it does | from |
|---|---|---|
| PyTorch 2.7.1 | the engine every model here runs on | Meta / the PyTorch Foundation |
| Demucs 4.0.1 | splits a mix into drums, bass, vocals and other | Meta research |
| Beat This! | every beat and downbeat of a whole track, offline | JKU Linz, 2024 |
| ADTOF (PyTorch port) | drum transcription: kick, snare, toms, hi-hat, cymbals | Zehren et al.; port by X. Riley |

**How it is installed.** `setup.sh` builds it all inside the folder:

- `.python/`: Python 3.12, downloaded by **uv** (a fast installer for
  Python packages), not the system's. The repo's other Python is 3.14,
  newer than these tools support.
- `.venv/`: a **virtual environment**, a folder holding its own Python
  libraries, separate from everything else on the Mac.
- `.cache/torch/`: the models' **weights**, downloaded on first use. Weights
  are the millions of numbers a network learned in training; the code is
  only the shape they fill.

`requirements.txt` names what to install, with the versions **pinned**
(exact). `requirements.lock` records all 55 packages that came with them, so
the same environment can be rebuilt later, or on the laptop. To undo
everything: delete `.python/`, `.venv/` and `.cache/`.

**What came out.**

- All tools import. Size: 764 MB (uv's 700 MB download cache was
  cleared after install; a rebuild downloads again).
- The GPU: PyTorch reaches it through **MPS** (Metal Performance Shaders,
  Apple's GPU interface). One 4096 x 4096 matrix multiply, the calculation a
  neural network is made of:

  | | time | multiply-adds per second |
  |---|---|---|
  | CPU | 65 ms | 2.1 trillion |
  | GPU (MPS) | 24 ms | 5.7 trillion |

  The GPU is ~2.7x the CPU here. For Demucs over many tracks, that is the
  difference between a long evening and an overnight run.

**Found on the way.**

- **Claude Code's sandbox hides the GPU.** Inside it, PyTorch claims macOS
  is too old. Run outside it, the GPU appears. GPU work (Demucs, Beat
  This!) must run outside the sandbox, or from the desktop Terminal. This
  is likely also why scenelab's `--shot` uses Apple's software renderer.
- The sandbox also stops `git` writing its hook files, so ADTOF is installed
  from a zip of one exact commit (`85c192e`), not cloned.

**Run** anything here with `software/tactus/train/py script.py`. It is the
environment's Python, and it keeps the weights in this folder.
