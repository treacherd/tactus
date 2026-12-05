# Training notes

A running account of training tactus's networks, written as it happens, to
learn from: what each step does, why, and what came out. The plan it follows
is `plan.md` ("How is the DJ library labelled", "The network").

## The road

1. **Install** the tools.
2. **Demucs** on one track, *Drivin Me Crazy*, whose 358 kicks are already
   known (below), to see whether it really pulls the kick away from the bass.
3. **Beat This!** on it, against the kick grid: exactly 128.0000 bpm.
4. **Labels** from the drum stem: onsets, grouped by repetition, named;
   scored against the 358 kicks, and against ADTOF's transcription.
5. **The pilot**: about 20 tracks from the laptop, and the user's ear check.
6. **Train**: features from tactus's own C++, train, score on the bench, and
   into the C++.

Why this track first: on 2026-12-05 tactus named a kick on only 24 of its 358
kicks and its beat wandered (125-132 bpm, up to a quarter-beat off the kick),
because a loud sustained bass fills the low band. The kicks themselves were
found by matching one kick's waveform across the track: a mastered track
repeats one sample, so the matches score 0.85-1.0 and nothing else above
0.55. That is an answer key for every step below. A straight line through
all 358 kick times gives **128.0000 bpm**, with a spread of 0.3 ms. (A first
reading of 127.95 came from the matcher's 1 ms steps: the median gap was
rounded to them. A fit through all the kicks has no such rounding.)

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

## Step 2: Demucs on one track (2026-12-05)

**What.** `separate.py` runs two of the four models in Demucs's fine-tuned
bag, **htdemucs_ft**, over *Drivin Me Crazy*. Each model (42 million
weights) was tuned for one stem, and the bag's **weights table** says which
model's output counts for which stem: model 0 for drums, model 1 for bass.
A model works on 7.8 s **segments**: the track is cut into overlapping
windows, each separated, and the results crossfaded back. The stems land in
`train/data/drivin/` (gitignored).

**How long.** On the CPU, 2.7x real time per model: two minutes each for
5.5 minutes of music. The GPU refused: PyTorch 2.7's MPS will not run a
1-D convolution whose output is longer than 65,536 values, and Demucs's first
layer reads 344,000 samples (7.8 s). The whole library, drums only, would be
~16 hours on the CPU. Making the GPU work comes before the full run.

**What came out**, measured against the 358-kick answer key:

| at each kick, 30-150 Hz | mix | drum stem | bass stem |
|---|---|---|---|
| how much it rises (60 ms after vs 60 ms before) | +6.4 dB | +23.8 dB | -8.1 dB |

- **98%** of each kick's low energy went to the drum stem (10th percentile
  95%). The kick separated cleanly.
- **The bass stem dips 8 dB at every kick.** That is **sidechain
  compression**: the bass is ducked out of the way each time the kick
  lands. It explains the morning's puzzle (The road, above). In the mix the kick does not add to
  the bass, it *replaces* it, so the low band rises only 6 dB. Separated,
  the kick is a 24 dB jump: trivial to find.
- The picture (`train/data/drivin/three_stems.png`) shows two bars. Top,
  the mix. Middle, the drum stem: each kick a clean sweep from ~400 Hz down
  to ~50 Hz, ringing low until near the next one. Bottom, the bass stem: the
  bassline's notes, nothing above 1 kHz, and no kick sweep anywhere.

**tactus on the drum stem alone**, against the mix:

| | mix | drum stem |
|---|---|---|
| kicks named kick | 24 / 358 | 2 / 358 |
| kick names where there is no kick | 54 | 0 |
| tempo through the kick sections | 121.5-132.0 | 127.4-128.1 |
| beats within 0.25 bpm of 128 | 35% | 97% |
| beat against the kick (fraction of a beat, per 30 s) | -0.25 to +0.23 | -0.02 to 0.00 |

The bass was steering the beat. Without it the tempo holds. But the kick is
still not *named*, and the reason is in the kick itself. Its low end blooms
late. The sweep carries the energy downwards over time: 150-400 Hz peaks 5
ms after the onset, 60-150 Hz at 45 ms, 30-60 Hz at ~130 ms. tactus names a
hit from its first 40 ms, against the low band's loudest, which is this same
kick's own later peak. So the kick reads about -12 dB, under the rule's -6
dB, and is called perc. The rule was tuned on kicks that peak sooner
(test_104, the bench). This is the brittleness a trained classifier is for.

**On the drum stem, the beat tracker is fine.** It holds 128.0 and sits
on the kick (within 0.02 of a beat, ~5 ms early) for the whole track. The
only excursion is a re-lock as the kick returns after the breakdown: 127.4
at 92 s, climbing back to 128 by 99 s. (A "drift" first reported here was
the measuring grid's error, 127.95 instead of 128.00: see The road.) On the
mix it is not a transient: the tempo wanders through steady grooves, for
example 126.4 for six seconds in the first drop. That is the bass, steering
it.

**What it means for labelling.** From the drum stem, a kick is a 24 dB jump
in the low band. A simple offline detector on the stem will find the kicks.
tactus's live naming rules are not used for labels.

## Step 3: Beat This! on one track (2026-12-05)

**What.** `beats.py` runs Beat This! over the full mix. It turns the track
into a spectrogram (22.05 kHz, 128 bands, a **frame** every 20 ms) and feeds
it to a **transformer**, a network that can relate every moment of the
track to every other. For each frame it outputs two **activations**:
scores for "a beat here" and "a downbeat here". A score is a **logit**,
which the sigmoid function turns into a probability from 0 to 100%. **Peak
picking** keeps each local peak over 50%. So its times come in 20 ms steps.
The **grid** is a straight line through all the beats (constant tempo),
which averages that rounding away. It runs on the GPU: 22 s the first time
(loading the model), 3.7 s after, 90x real time.

**A trap, met twice in a day.** Measure a tempo from the *median gap*
between rounded times and it inherits the rounding. At 128 bpm the gap is
468.75 ms, but Beat This!'s gaps can only be 460 or 480, so the median says
130.4 bpm. The same thing gave 127.95 from the 1 ms kick matcher. The fix
(`fit_grid`): number each beat from the one before it, since each gap rounds
cleanly to 1 beat (or 2 where one is missing), then fit the line.

**What came out.**

| | result |
|---|---|
| tempo (the grid) | **128.0000 bpm**, every grid beat with a beat |
| raw beats against the grid | 6.6 ms sd, 19 ms at most: the 20 ms rounding |
| **the grid against the 358 kicks** | **every kick 6.3 ms before its grid beat, sd 0.3 ms** |
| beats through the breakdowns (no kick) | all there, as close to the grid as in the drops |
| downbeats | **104 on beat 1, 101 on beat 3** |

- **The beat is excellent.** It holds through the breakdowns with no kick,
  hearing the pulse in everything else. The grid and the kick sample agree
  to 0.3 ms. The constant 6.3 ms between them is a matter of definition
  (which point of a kick's attack is "the beat"). It is set once for all
  labels, from precession's takes, where MIDI says exactly when each note
  was played.
- **Two beats in silence.** The music starts at 1.00 s. Beat This! put two
  beats before it, carrying the grid backwards. Labels count only beats
  where there is sound.
- **The downbeat is a coin toss between beat 1 and beat 3.** The bar is
  known from the track itself. Its first sound lands on a beat, and every
  section change (the kick back at grid beats 66, 194, 450, 578) falls on
  that same bar line. Beat This! is right in about half the track and on
  beat 3 in the rest (30-118 s, 144-148 s, 180-195 s). The picture
  (`train/data/drivin/beat_this.png`) shows it in the first drop and a
  breakdown: the downbeat score near 100% on beat 3 of every bar.
  **Confident is not the same as right.** Why: in four-on-the-floor,
  beats 1 and 3 sound alike (a kick, no clap), as do 2 and 4 (kick and
  clap). Only the music's *structure* says which is "1": where phrases
  start, where the kick comes back.

**What it means for labelling.**

- Beats come from the fitted grid, not the raw beats.
- The downbeat comes from structure first (the music's start, the kick's
  returns after a breakdown), with Beat This!'s vote as a check. A track
  where the two disagree is flagged.
- The silent lead-in is left unlabelled.
