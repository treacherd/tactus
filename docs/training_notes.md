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

## Step 4: labels from the drum stem (2026-12-05)

**What.** Three scripts:

- `labels.py`: every hit on the drum stem, grouped with its repeats,
  named, and placed on the bar.
- `adtof.py`: the second opinion, ADTOF's transcription.
- `check.py`: scores the labels against ADTOF and the answer key.

Steps, in order (`labels.py`'s header has the detail):

1. **Onsets.** Spectral flux (how much louder each band got since a moment
   ago) every 2.9 ms. Each peak is moved back to where the sound starts.
   Offline, the peak picker can look ahead: 2,454 hits.
2. **Fingerprints.** What *arrived* in each hit's first 80 ms: the power
   after the onset less what was ringing just before, as 64 bands x 17
   frames.
3. **Groups.** **PCA** squeezes each fingerprint's 1,088 numbers into the 16
   that vary most (keeping 87% of the variation). **HDBSCAN** then finds the
   dense clusters, which are a sample's repeats, and leaves a hit like
   nothing else ungrouped.
4. **Names.** From each group's medians: how much sits below 150 Hz, how
   noisy it is (**spectral flatness**, 0 a pure tone, 1 white noise), and
   how long its top end rings.
5. **The bar.** Each hit's bar, beat and sixteenth on step 3's grid.

**A fingerprint must describe what arrived.** The first version printed
everything audible in the 80 ms, including the tail of whatever rang before.
In a looped pattern each position always follows the same hits, so the hats
split into a group per sixteenth, grouped by place rather than sound.
Subtracting what was ringing before fixed it: 40 groups became 21, and the
offbeat hat became one group of 611 hits across all four "&"s.

**What came out.** The kit (`train/data/drivin/kit.png` shows each group's
averaged fingerprint):

| name | hits | where | what it is like |
|---|---|---|---|
| kick | 177 + 78 | beats 1 and 3 | 91% below 150 Hz; the intro's thinner kick 56% |
| kick + clap | 179 + 78 | beats 2 and 4 | the kick, with broad noise over it |
| clap | 78 | 2 and 4, no kick | noisy (0.50), centred 1.9 kHz, rings 100 ms |
| ohat | 611 | every "&" | noisy (0.60), centred 4 kHz |
| hat | 21 | mostly beat 3 | noisy (0.62), centred 5.3 kHz, short |
| perc | 383 | one "e" or "a" each | pitched and noisy, 700-3,000 Hz |
| clap? | 71 + 21 | 4a; 1e | noisy (0.37, 0.54), ringing: borderline |
| no name | 284 | 2e and 4e mostly | a pure tone (flatness 0.00), rings 240 ms |
| no group | 473 | | left out of training, not guessed |

**Scored.**

| kicks, of the 358 in the answer key | found |
|---|---|
| tactus, live, on the mix (the morning) | 24 |
| our labels | 356 (the 2 missed are in no group: both start a section) |
| ADTOF, drum stem | 358 |
| ADTOF, the full mix | 358 |

- **ADTOF and our groups agree on the kick and the clap.** On kick + clap,
  ADTOF marks a snare on 100% of the hits. On the clap alone, 99%. ADTOF
  has no clap, so a clap comes out as its snare.
- **They disagree on the intro's kick on 2 and 4**, which ADTOF calls a
  snare only. Matching one intro kick from beat 1 against those hits gives
  0.99, with the same low-end level (-15.9 against -15.7 dBFS). The clap
  alone gives 0.37 at -58 dBFS. So the kick is there, and the clap hides it
  from ADTOF.
- **ADTOF calls every percussion hit a hi-hat.** Its vocabulary is a band's
  kit (kick, snare, toms, hi-hat, cymbals), and tech house percussion falls
  between. Its kick and snare are a strong check. Its hats are not.

**Isn't this hand-written rules again?** Yes, but in a different place.
tactus's rules must name *one* hit, *live*, from 40 ms of a *full mix*.
These name a *group* of hundreds of clean repeats, offline, from the whole
drum stem, with the bar position and ADTOF beside them. The network then
learns to name single hits early in the mix, from these labels.

**Questions for the ear** (from about 45 s):

1. With the kick on beats 1 and 3, is there a closed hat? ADTOF hears one
   on every such beat, but the fingerprints show nothing up top. It could
   be the kick's click.
2. On the "e" after beats 2 and 4, is the short pitched sound a drum or a
   synth blip? Left unnamed until known.
3. Is there a quiet clap or snare on the last sixteenth of the bar (4a)?
   Named clap, but borderline.

## The GPU, fixed for Demucs (2026-12-05)

**The cause.** PyTorch's Mac GPU backend (MPS) refuses a 1-D convolution
whose output is longer than 65,536 values. PyTorch's fix (PR #140726,
PyTorch 2.6 and later) needs **macOS 15.1 or later**, and this Mac runs
14.6.1. So it was the operating system, not the PyTorch version. Updating
macOS would also fix it. That is the user's call, given the rig's drivers
(Clarett, Roland, Console 1, UF1, the AUs).

**The fix, on macOS 14.** `mps_fix.py` splits such a convolution along time
into pieces under the limit, runs them on the GPU, and joins them.
`separate.py` uses it by default. A convolution looks only at a window of
its input, so each piece needs only its own stretch plus the kernel's
reach. The decoder's transposed convolutions are joined by **overlap-add**:
each piece adds its spread-out output into one buffer. `py mps_fix.py`
checks it against the CPU: the pieces agree to within 1e-6 of the peak,
which is rounding.

**What came out.**

| Demucs, Drivin Me Crazy (334 s) | CPU | GPU |
|---|---|---|
| drums model | 125 s | 31 s (with warm-up) |
| bass model | 121 s | 23 s |
| 30 s excerpt, drums | 12.8 s | 3.2 s |

On the GPU the whole library, drums only, is about 3 hours rather than 16.

**Same result?** With Demucs's random nudge switched off, GPU against CPU
differ by 119 dB below the stem: rounding. With the nudge on, any two runs
differ by about 33 dB, CPU against CPU too. Demucs shifts the audio by a
**random** amount before separating (`shifts=1`, a quality trick). A run is
made repeatable by fixing the random **seed**, the number the random
choices start from. `separate.py` now does.

## Step 5: the pilot, and the first networks (2026-12-05)

The user dropped a month folder from the library (`train/26-06/`, 61 MP3s)
and asked for a development loop while away: run it, find what is weak, fix
it, run again.

**The pipeline.** `pilot.py` runs steps 2-4 on every track in a folder, at
any depth:

1. decode (ffmpeg);
2. Demucs on the GPU;
3. Beat This!;
4. ADTOF on the drum stem and on the mix;
5. the labels;
6. an answer key of kicks (`kickref.py`: step 0's matcher, now automatic);
7. the scores (`check.py`).

Each track gets a folder named by a hash of its content. Every step is
skipped if its output is there, so the run can be stopped and remade
(`--redo`). It takes about 75 s a track.

### What the pilot broke, and the fixes

Each fix is a lesson in where labels go wrong.

1. **Beat This!'s extra beats.** In a broken breakdown it put 14 beats
   80-360 ms apart. Numbered gap by gap, each counted as a whole beat, and
   every later beat was misnumbered: the grid sat 931 ms off its own beats.
   Now each beat is measured from the last one that was ON the beat, and
   one off phase is set aside. The grid sits 4.9 ms off. (A moving tempo
   gets a local line instead.)
2. **Physics alone misnamed whole groups.**
   - Offbeat open hats centred at 3-4 kHz were called claps.
   - A closed hat centred at 9 kHz was called perc: the noise measure
     stopped at 8 kHz.
   - Bass leaking into the drum stem was called a kick.

   ADTOF's vote now joins the physics: a snare vote means a clap, and a
   kick needs ADTOF to hear a kick (or a snare: it misses a kick under a
   clap).
3. **Kicks in no group.** HDBSCAN leaves out hits that vary, and a kick
   varies with whatever lands on it. A hit in no group is now named kick or
   clap on its own where ADTOF backs it; its other answers stay *unknown*
   and are left out of training.
4. **The answer key had bass notes in it.** On Eastside Sunset, 128
   offbeat "kicks" were bassline notes with a kick's shape below 400 Hz:
   nothing in the drum stem there, the bass stem up 31 dB. A match now needs
   a kick's low end in the drum stem.
5. **Duplicates.** 61 files were 31 tracks: the mood folders hold copies,
   12 of them re-tagged (different bytes, the same samples). They are now
   caught by a hash of the *decoded audio*. A track in both the training
   and the test set would have made every score below look better than it
   is.
6. **Offbeat hats called claps**, found by the network itself (below).

### The labels

31 tracks, 3.4 hours, 68,806 hits.

| kicks found, of 18,185 in the answer keys | |
|---|---|
| our labels (drum stem) | **99.6%** |
| ADTOF, drum stem | 99.1% |
| ADTOF, the full mix | 98.7% |
| tactus as it is, live, on the mix | **25%** |

### tactus as it is (`baseline.py`)

The kick is not the worst of it. **The beat is.** On most tracks tactus's
beat is on the grid only 30-50% of the time, and on some it is locked half
a beat late:

- On Deck: 94% of its beats on the "&";
- Percolator: 42%.

The tempo is right; the *phase* is wrong. Its beat is steered by its
low-band onsets, and in a mix the bassline is in the low band, on the
offbeat. This is the morning's finding on Drivin Me Crazy, now on 31 tracks.

### The first networks

**The test.** Whole tracks are held out: every fifth by a hash of its name,
7 of the 31. The network never hears their kits, as tactus will not hear a
DJ's next record. The scores:

- **Precision:** of the hits it called kick, how many were.
- **Recall:** of the kicks, how many it called.
- **F1:** a single score balancing the two.

**The network** (`trial.py`) is a small convolutional network:

- 34,000 weights;
- about 4 million multiply-adds a call;
- 0.33 ms on one CPU thread, so 7% of a core if run every 5 ms.

Three layers of filters slide over the mix's spectrogram looking for local
shapes (an attack's edge, a band of noise, a low thump), then two small
layers weigh what they found into four answers: kick, clap, hat, perc.

**How many milliseconds of a hit does it need?** It gets the 70 ms before
the hit and L ms of it, nothing later, so it could run live, L ms late.
It is told where the hit is. Hits from held-out tracks, round 2's labels at
20 and 30 ms:

| ms of the hit heard | 5 | 10 | 15 | 20 | 30 | 40 | 60 |
|---|---|---|---|---|---|---|---|
| kick F1 | 0.51 | 0.74 | 0.87 | 0.94 | 0.96 | 0.97 | 0.97 |
| answer-key kicks named | 55% | 86% | 98% | 99% | 99% | 99% | 100% |
| bassline notes called kick | 8.6% | 7.2% | 2.2% | 1.3% | 0.4% | 0.5% | 0.8% |
| hat F1 | 0.49 | 0.65 | 0.73 | **0.88** | 0.87 | | |
| clap F1 | 0.39 | 0.52 | 0.56 | 0.69 | 0.65 | | |

The answer to the morning's question: **15-20 ms of the kick is enough**,
and 30 ms is as good as it gets. A kick's first 5 ms is mostly its click,
which a hat or a clap can also make. By 15 ms its body has begun.

**The detector** (`detect.py`) is the same network run on every 5 ms frame,
told nothing. It must find the hits too. It answers "did a kick start L ms
ago?" Held out:

| | kicks found | its kicks real | answer-key kicks | bassline notes called kick |
|---|---|---|---|---|
| 20 ms | 95.3% | 94.8% | 98.3% | 1.9% |
| 30 ms | 95.2% | **98.9%** | **98.3%** | **0.4%** |

### The beat (`lock.py`)

Does that fix the beat? Each source of events goes through one simple
tracker, so only the events differ. The tracker knows the tempo and, like a
phase-locked loop:

- it puts its beat where most of the last 8 seconds' events fall;
- once locked, it corrects only nearby, and half of the way;
- it holds through a breakdown;
- it searches the whole beat again only on strong evidence elsewhere.

Each rule came from a case that fooled a simpler tracker:

- On Deck: a ghost kick on the last sixteenth, alone in a section;
- Eastside Sunset: a syncopated kick it caught first;
- Espacial Conexao: stray hits in a broken breakdown.

| what steers the beat (7 held-out tracks) | beat right | on the offbeat |
|---|---|---|
| **the network's kicks (30 ms)** | **100%** | **0%** |
| the network's kicks and claps | 97% | 0% |
| tactus's low-band onsets, its steering today | 55% | 26% |
| tactus's own beats today | 37% | 23% |

**Seven tracks is a small test.** Cross-validation runs the whole test five
times. Each time, a different fifth of the tracks is held out and a fresh
network learns from the rest, so every track is scored once by a network
that never heard it. Over all 31 tracks the network's kicks alone gave
**95% right, 5% offbeat**. Two tracks failed:

- Mosh 2 (29% right, 71% offbeat);
- Till The End (0% right, 100% offbeat).

The network was not wrong on either. Till The End is a broken beat at
142 bpm, with kicks on 1 and on the "2&": 141 labelled kicks on the beat,
142 on the "&". **From the kicks alone the beat is a coin toss.** Mosh 2
is the same case.

The claps on 2 and 4 settle it. As equal votes, though, they cost On Deck
25 points. A clap counted as **a quarter of a kick** settles a broken
pattern without leading. The tracker also counts its evidence by weight,
not by number: a breakdown of claps alone holds the beat but cannot
re-lock it.

| what steers the beat (all 31 tracks, cross-validated) | beat right | on the offbeat |
|---|---|---|
| the network's kicks | 95% | 5% |
| the network's kicks and claps, as equals | 98% | 1% |
| **the network's kicks, and claps at a quarter** | **99%** | **0%** |
| tactus's low-band onsets | 55% | 27% |
| tactus's own beats today | 45% | 21% |

Each tracker has a beat on 99% of the beats; the rest is intros before the
first kick. Two tracks are below 97%:

- On Deck (92%): sparse ghost kicks in the intro.
- Nobody Move (89%): a 20 s breakdown with no kicks, where the network
  called 21 other low hits "kick" and the tracker followed them. These are
  the 1-3% of bass and low notes called kick. More tracks to learn from is
  the fix for that, not the tracker.

**The network found the label fault itself.** In round 1, of hits labelled
clap on the held-out tracks, the network called 51% hat. Those were groups
on the "&" that ADTOF heard as hi-hat in every hit *and* as snare. A
network trained on 24 other tracks had learned what everyone else's
offbeat hat sounds like. The rule now says: a hi-hat vote in 90%+ of a
group's hits, on the "&", is a hat. Hat F1 went from 0.74 to 0.88.

**What is still weak.**

- **Perc** (F1 about 0.3): it is everything left over, so its labels
  disagree from track to track.
- **Clap against perc and hat** (0.65-0.69): rims, snares, claps and
  percussion shade into one another.

That fits the user's thought: name the kick, clap and hat where the names
are clear, and describe the rest by its physics. Brightness, noise, ring
and low end are all in `labels.json` for every hit.

## Step 6: into tactus

The network and the beat tracker, in tactus's C++, one checked piece at a
time:

1. what the network hears;
2. the network;
3. the beat steered by its kicks;
4. the bench (done 2026-12-05: the drop mended; the ramp lag kept, below);
5. half a beat out (looked into 2026-12-05: a candidate fix, not built, below).

The full-library run comes after, on the GPU: its weights drop into the
same code.

### 6.1 What the network hears (`src/mel.hpp`, 2026-12-05)

The network never hears audio. It sees a **log-mel spectrogram**:

- every 5 ms, the last 23 ms of sound is split into 64 bands from 30 Hz to
  16 kHz;
- the bands are spaced as the ear spaces pitch (the **mel scale**): narrow
  in the lows, wide in the highs;
- each band's power is in dB.

If tactus computed these numbers even slightly differently from the
training, the network would be looking at a picture it was not taught on.
So the first piece is the C++ that makes this picture, checked number for
number against Python.

**One recipe, two copies.** `train/frontend.py` is the Python copy, and
from now on training uses it too. `py frontend.py check` runs both on real
tracks:

| check (three pilot tracks, 90 s each) | worst difference |
|---|---|
| the Python copy against librosa, the step 5 library, at 44.1 kHz | 0.0000 dB |
| tactus's C++ against the Python copy, 44.1 kHz | 0.003 dB |
| the same, the audio resampled to 48 kHz | 0.005 dB |

What is left is the rounding of 32-bit numbers. `tests/test_mel.cpp`
checks the C++ on its own:

- a tone lands in its band;
- it reads the same at both rates;
- the frames do not depend on how the audio is cut into blocks;
- it never allocates memory, so it is safe in an audio callback.

**Two things live work needs that training did not:**

1. **Other sample rates.** The training was at 44.1 kHz; the Clarett runs
   at 48. The window and hop keep their length in *time*: a 1115-sample
   window in a 2048-point FFT, a 240-sample hop.
   - A tone's total power reads the same to 0.003 dB.
   - Music's bands differ by 0.17 dB typically and 0.5 dB at most, most
     in the lowest bands, where the 48 kHz FFT's bins are finer.
   - Whether the network notices is checked in 6.2.
2. **The level, evened out as it goes.** The training scaled each track to
   one level using the whole track. Live, the whole track is not known in
   advance, so the frontend follows a **running level** instead: a moving
   average of power over 30 s, ignoring silence.
   - Started from nothing, it lifted On Deck's quiet intro by 9 dB.
   - So it starts at a typical track's level (-10.6 dBFS, the pilot's
     median), counted as 10 s already heard. In a DJ set the level carries
     over from the last track anyway. On Deck's intro is now within 3 dB of
     the whole-track figure, and the others within 1 dB.
   - An input much quieter than a track (the Clarett's gain set low) takes
     a minute or two to be evened out.

   The networks are retrained on this running level, so training and
   tactus agree by construction.

### 6.2 The network, in tactus (`src/hitnet.hpp`, 2026-12-05)

**Retrained on what tactus hears.** The step 5 detector learned from
pictures levelled by the whole track. Retrained on 6.1's running level (a
30 s average), it was 1-2 points worse on kicks. Two tracks carried the
difference, for two different reasons:

- **Protobop** missed more kicks, spread evenly through the track, where
  the two levels agree to half a dB. That is not the level. It is how much
  one training run differs from the next, which a 7-track test shows.
- **Espacial Conexao** gained 43 false kicks, all in its breakdown. There
  the 30 s average fell 5.8 dB, which lifted the breakdown's low sounds
  until they looked like kicks. That *is* the level, and it is exactly what
  derails the beat (Nobody Move's error in step 5).

Teaching the network to ignore level did not help. Shifting every training
example by up to ±6 dB made it worse on Espacial (86% real): loudness is
part of what tells a kick from a low tom.

**The fix: follow the track's *loud* level, not its average.** The last 3
seconds' power; the level follows it up within about 10 s and down by at
most 2 dB a minute. The breakdown now moves it 0.8 dB rather than 5.8.
tactus already judges band loudness this way. Retrained on it:

| detector, 30 ms, held-out tracks | kicks found | kicks real | answer-key kicks | bassline called kick |
|---|---|---|---|---|
| step 5, whole-track level | 95.2% | 98.9% | 98.3% | 0.4% |
| running level (30 s average) | 93.6% | 97.7% | 96.7% | 0.9% |
| running level, ±6 dB in training | 93.0% | 96.7% | 96.0% | 1.6% |
| **loud level (tactus now)** | **94.2%** | **98.8%** | **97.3%** | **0.4%** |

Claps (66% found, 65% real) and perc (19%, 36%) came out a little better
than step 5's; hats were the same.

**Into C++.** `train/export.py` writes the trained weights into tactus. It
first **folds** each batch normalisation into the convolution before it.
In training, batch normalisation evens out a layer's outputs by their mean
and spread over the data, then scales and shifts them by two learned
numbers. Once trained those are constants, so they can be multiplied into
the convolution's weights and bias: one step fewer, the same answers.

The 33,934 numbers go two places:

- into `src/hitnet_weights.cpp`, built into tactus, so a program that links
  it (scenelab) needs no file;
- into a `.bin` file that `HitNet::load()` reads, for trying other weights
  without rebuilding.

`py export.py check` runs tactus's C++ (front end and network, frame by
frame, as live) against PyTorch:

| check | result |
|---|---|
| tactus against PyTorch, 7 held-out tracks, every frame of 90 s each | largest difference in any answer 0.00007 |
| tactus alone, whole held-out tracks, 44.1 kHz | kicks 94.2% found, 98.8% real: the training's own score |
| the same audio resampled to 48 kHz | 94.6% found, 98.6% real |

So **48 kHz costs nothing**: the Clarett's rate is fine as it is.

**Speed.** The first C++ took 0.74 ms a run, 15% of a core at a run every
5 ms. Most of that was memory traffic, not arithmetic: each multiply re-read
and re-wrote its output. Summing each output row in registers and storing
it once brought it to **0.19 ms, under 4% of a core** (PyTorch: 0.33 ms),
with every answer bit-for-bit the same.

`tests/test_hitnet.cpp` checks the C++ on its own:

- the built-in weights load;
- each of 18 synthetic kicks is heard, 30 ms late;
- quiet is never called a kick;
- a file that is not a network is refused, and the weights stay;
- it never allocates.

### 6.3 The beat, steered by the network's kicks (2026-12-05)

Until now, tactus's beat tracker (`src/pll.hpp`, a **phase-locked loop**:
it predicts the next beat and nudges that prediction toward each hit that
arrives) was steered by the low band's onsets. In a full mix those include
the bassline, which in house often sits on the offbeat. So the loop was
often pulled half a beat out.

Now the detector runs the network alongside its own analysis:

- every 5 ms, the newest mel frame goes into a ring of the last 12, and the
  network answers;
- a **kick** is where the kick answer peaks above 0.5: at least as high as
  the frame before it and higher than the frame after, at least 100 ms
  after the last one. That is known one frame (5 ms) after the peak;
- the network answers 30 ms after a hit begins, so each kick is **dated**
  30 ms earlier, plus a calibration of +1.8 ms. On the 31 pilot tracks its
  kicks came 1.8 ms before the answer key's, spread 2.4 ms, which is as
  fine as 5 ms frames allow;
- each kick steers the loop with a **full vote**, each clap with a
  **quarter** (step 5's finding: enough to settle a broken kick pattern,
  too little to move the beat in a breakdown of claps alone).

The loop accepts a hit that is already in the past: it matches it to the
beat it was nearest. So the network's 35 ms of lateness costs the beat
nothing, because beats are predictions.

`Config::steer` chooses `Network` (the default) or `Onsets` (as before).
The command takes `--steer network|onsets`.

**Scored** by `train/steer.py`: the real `tactus file`, both ways, on every
labelled track, against Beat This!'s grid, from 8 s in:
- **right** means within a tenth of a beat;
- **offbeat** means within a tenth of the "&";
- **found** is the share of the grid's beats that got a right beat from
  tactus.

The groups follow what the built-in network (pilot fold 0) heard in
training:

| group (tracks in tactus's 118-132 bpm range) | network: right / offbeat / found | timing, median / 90% | onsets (as before): right / offbeat / found | timing |
|---|---|---|---|---|
| pilot, trained on (23) | **98% / 1% / 97%** | 5 / 13 ms | 47% / 21% / 46% | 17 / 36 ms |
| pilot, held out (6) | **98% / 1% / 97%** | 4 / 12 ms | 41% / 25% / 42% | 10 / 33 ms |
| library, **never heard** (25) | **98% / 1% / 97%** | 4 / 13 ms | 48% / 15% / 48% | 14 / 34 ms |

The same on every group: the network generalises, and its kicks are what
the beat needed. The timing improved as well as the phase: the beats sit
within 4 ms of the grid (median), where the onsets left them 14.

**Where the beats sit in time.** A beat with a hit on it takes the hit's
time; a bare beat takes the loop's prediction. Against the answer key:

- beats with a hit come 1.3 ms before the kicks, so they are **on the
  kick**;
- Beat This!'s grid itself sits 15 ms after the kicks on the pilot, which
  is why the table removes a constant 12-15 ms.

Bare beats (mostly in breakdowns, where the loop coasts) come about 13 ms
later than the kicks would. That is left for the bench.

**What is left:**

- **Two tracks are outside the tempo range.** Till The End (142 bpm) and
  Protobop (136) are beyond `Config`'s 118-132, which tactus cannot follow
  by design: 16% and 69% right. They are shown, marked and left out of the
  totals. Whether to widen the range is the user's call; the library run
  will show how many tracks lie outside it.
- **The weakest in range:**
  - On Deck, 83%: the intro's ghost kicks, as in step 5;
  - Eban Krocher, 86% right and 8% offbeat;
  - Vern Faces and No File, 93%.
- **Speed.** The network takes `tactus file` from 446x to 21x real time:
  about 5% of a core live.

#### Kicks named by the network

`Event::hits` named a kick from the physics of the hit:
- a low hit near the loudest;
- with an attack that rose as noise.

On the pilot that named 18% of the answer key's kicks, and 36% of its kicks
were real. The section layer reads its breakdowns and drops from kick names,
so the same weakness ran through them.

Now, with the network steering, its kicks name them:
- **Kept for naming.** Each kick the network hears is kept for a second.
- **Matched.** An onset leaving the 40 ms hold is a kick if one of the
  network's kicks began within 20 ms of it. Each kick names one onset, the
  nearest.
- **Peaks not yet confirmed.** The network takes only a few ms less than
  the hold to answer, so a peak not yet confirmed counts too: the newest
  answer over 0.5, about a hit then.
- **The physics still names** claps, hats and perc. The user: "perc vs clap
  shouldn't be too important, as long as kick is mostly right".

**One fix found on the way.** The first version took the first peak and
ignored any other for 100 ms. A small false peak just before a kick then
shut the kick out: on Turnin' Off The Decks, the network heard 86% of the
kicks and 66% were named.

Now a peak waits out the 100 ms, and a larger one inside it takes its place,
as the training's peak picking keeps the larger. Naming uses the waiting
peak at once; the beat takes it once it has waited, which loses nothing,
since the loop takes hits that arrive late. Turnin' Off went from 66% named
to 81%, and No File from 82% to 97%.

| kicks, `train/steer.py` | network: answer key's kicks named / kicks real | physics (as before) | any event there (the ceiling) |
|---|---|---|---|
| pilot, trained on (24) | **99.4% / 99.4%** | 18.3% / 36.2% | 99.6% |
| pilot, held out (7) | **96.4% / 99.0%** | 16.4% / 35.8% | 99.5% |
| library, **never heard** (42) | **92.9% / 88.4%** | 14.0% / 32.3% | 99.5% |

What is left on the library is the network's own:
- **Kicks it does not hear.** On Unforgettable, Overload Bumpies and Give
  Her The D it hears only 54-66% of the kicks; a third to a half of those
  misses peak between 0.2 and 0.5.
- **False kicks.** On Melhor Som, Vidro Fume and No File it calls extra
  kicks, and 65% of its kicks are real.

It learned from 24 tracks; the library run gives it about 300. That is the
next step. The beat hardly cares: it is right 98% of the time even on
these tracks.

On `test_104` (the scenelab run found tactus naming a kick on only about
one beat in two there):

| | beats with a kick named | kicks off the beat |
|---|---|---|
| network | **65%** | **2** |
| physics | 30% | 122 |

### 6.4 The bench (2026-12-05)

The real tracks score the beat against Beat This!'s grid, but each of them
holds one tempo from start to end. The **bench** (`bench/synth.py`,
`bench/score.py`) is a made-up DJ-set excerpt with exact labels, for what a
set does and a track does not:

- the tempo **ramps** from 122 to 124 bpm across the groove, as a DJ
  pushes the pitch;
- a 16-bar **breakdown** with no kick at all, only rims and hats off the
  beat;
- the **drop**, then a bump to 125;
- a breakbeat with an empty beat 3.

`score.py` runs the real `tactus file` on it. Both steerings:

| bench | network: beats F25 (within 25 ms) / late by, breakdown | the drop dated | onsets: breakdown | the drop |
|---|---|---|---|---|
| before | 0.61 / +21 ms (39 at worst) | **+485 ms** (a beat late) | 1.00 / +11 ms | -5 ms |
| after the fix below | 0.61 / +21 ms | **-5 ms** | 1.00 / +11 ms | -5 ms |

Everywhere else the two steerings score the same: 0.99 of beats found
within 70 ms, and every kicked beat named.

**What the breakdown shows: the loop coasts, a little slow.** Two terms:
- **Coasting** is the loop predicting beats with nothing to correct it.
  The network steers only by kicks (and claps at a quarter), and this
  breakdown has neither. The onsets steering held on through it to the
  rims and hats, which is why it scores 1.00 there.
- **Ramp lag** is how far behind a moving tempo the loop's tempo sits. A
  loop that follows a ramp closely also follows every false or early kick,
  so some lag is the price of steadiness. Here it was 0.15 bpm, about
  0.6 ms a beat, which over 64 coasted beats adds up to 39 ms.

Coasting is the right thing to do when nothing marks the beat, and real
tracks hold one tempo: on them the loop is unbiased (6.3: 4 ms median). So
the lag was tested, not assumed. Faster loops (phase/period gains 0.04 /
0.02 and 0.08 / 0.03, against 0.12 / 0.015 now) cure the bench but cost real
tracks:

| 101 library tracks in range | right | offbeat | found |
|---|---|---|---|
| as committed (6.3) | 97.2% | 0.9% | 96.3% |
| + sub-frame kick times (below) | **97.3%** | 0.9% | **96.4%** |
| + a faster loop, 0.04 / 0.02 | 96.8% | 1.0% | 96.1% |

The faster loop wins on some tracks, but Late Night falls from 60% to 18%
and On Deck from 80% to 69%: it follows those tracks' false kicks. The
gains stay. Once the library training has cut the false kicks, the faster
loop is worth trying again.

**Sub-frame kick times.** The network answers every 5 ms, so a kick's peak
was dated to a whole frame. Now it is placed at the top of a parabola
through the peak and its two neighbours, at most half a frame either way.
That moves the totals by a tenth of a point (Hood Rat 79 to 88%). It does
not cure the ramp lag; that was the first guess, and the comparison
disproved it.

**What the drop showed, and the fix.** After a breakdown the drop is "the
kick back, on a beat". A beat claims a hit within 25 ms of it (the claim
tolerance, set by the 40 ms hold: a hit later than that is not known in
time). After 39 ms of drift, the first kick back went out as a plain
onset, not on a beat, so the section layer waited for the next kick:
the drop came a beat late. A scenelab set that changes scene at the drop
would have changed it a beat late.

Now, after a breakdown, a kick within 0.15 of a beat of the grid, on
either side, is the drop. The beat it is near becomes "1", and the drop is
dated at the kick. If the kick comes before its beat, that beat's bar line
counts as the drop's, so the drop is not undone as "a lone kick". A 16th
off the beat (0.25) is not near: a build's kicks on the "a" of a beat stay
kicks. The breakdown's own drift is unchanged; only the drop is mended.

tactus's 4 tests and scenelab's 7 pass. The beats on real tracks cannot
change: the section layer only numbers bars and marks events.

### 6.5 Half a beat out (2026-12-05, open)

A first library network was trained while the labelling run went on: 108
labelled library tracks, release-split (25 held out; `detect.py --split`).
It names kicks better than the built-in one (on the held-out releases, 94.6%
of its kicks real against 91.8%; found the same, 89.8%). Its beat was no
better: the same on the held-out tracks (96-97% right), worse on three
tracks it learnt from, each of them **half a beat out**. The built-in
network stays until the full library network is compared (6.6).

Terms first:
- The **phase** is where in time the beat sits. Half a beat out means
  every predicted beat lands on the **"&"**, the point halfway between
  beats. In house that is where the open hat plays.
- A loop is **bistable** on a track when two phases each look right to
  it. It keeps whichever it locked to first, and a small change (a
  different network, an earlier first kick) can tip it the other way.

**Why the loop keeps its first phase.** The loop takes a hit within 0.18 of
a beat of where it expects one, and ignores the rest. Only 8 strong hits in
a row off the grid, with none on it between, make it start again (the
relock streak, pll.hpp). Any hit on its grid resets that streak, even a
clap at a quarter vote. So a loop locked on the "&" stays there while
anything at all lands on the "&".

**Where it happens.** In the labels, against Beat This!'s grid, on 260
labelled tracks in tactus's range:

- **Broken kicks: 16 tracks** have kicks on the "&" at least half as
  often as on the beat. On Circuit Sensations 57% are on the "&" and 26%
  on the beat; on Cyberfunk it is 41% and 44%. Kicks alone cannot choose.
  On 13 of the 16 the labelled **claps sit on the beat** (79-99%), the
  backbeat on 2 and 4, so the claps could choose.
- **Offbeat "claps": 14 tracks** have the kick on the beat (75-100%) but
  their labelled claps mostly on the "&": a snappy sound ADTOF hears as a
  snare, playing every "&" (Another Try 78%, Sex Machine, Izzy Dizzy). A
  network trained on those labels learns to call that sound a clap. Its
  claps then hold a loop that slips onto the "&" there. That is what the
  first library network did to Another Try (built-in 92% right, library
  42%: 53% offbeat).

**Why the labels cannot simply be fixed.** The network hears 12 frames,
about 60 ms, around a hit. It cannot know where in the beat a hit falls.
Naming a sound "clap" on one track and "perc" on another, by where it
plays, would teach it a contradiction. Where a clap plays is for the loop
to judge.

**The candidate: a phase check over the last 8 bars.** Each bar, weigh the
evidence for the loop's phase against half a beat over:
- kicks on the beat, at a full vote;
- **backbeat claps**: claps with another clap two beats away and none one
  beat away. A clap on 2 and 4 passes. A clap on every "&" or every beat
  does not, and neither does a roll.

The loop would move half a beat when the other side has twice the evidence
(and 8 hits' worth at least). A study in Python (`train/phase_study.py`)
took the built-in network's hits on 263 tracks, sliding the 8 bars along
each one, and asked how often that check would choose right, choose wrong,
or stay undecided (and so keep the loop where it is):

| what votes, with the kicks | windows right | WRONG | undecided |
|---|---|---|---|
| all claps at a quarter (what steers now) | 82.8% | 0.44% | 16.7% |
| + hats on the "&" at a quarter | 87.2% | 0.38% | 12.4% |
| backbeat claps x1 | 89.4% | 0.42% | 10.2% |
| backbeat claps x2 | 91.8% | 0.55% | 7.6% |
| backbeat claps x1 + hats on the "&" at a quarter | 90.5% | 0.37% | 9.1% |

On the broken-kick tracks the backbeat claps turn undecided into right
(x2): Mosh 2 0 -> 99% of its windows, Your Time 3 -> 98%, Hold Up 0 -> 76%,
Taxi Drivers 0 -> 96%. And the offbeat "claps" of Another Try and Sex
Machine drop out by themselves, being one beat apart.

**Why it is not built.** The wrong windows are not spread thin; they sit on
two tracks.
- **Circuit Sensations**: 24-37% of its windows choose the "&". The network
  calls its open hats claps too (576 "claps" against 202 labelled). So a
  real backbeat clap usually has a "clap" one beat away, few pass the
  test, and the offbeat kicks win. Today's loop gets this track right by
  its first lock. The check would make it reliably wrong.
- **Somesan, Unde e colegu**: about 43% wrong whatever votes. Its kicks
  are 57% on the "&" and its claps split evenly, so Beat This!'s grid
  may be the one that is half a beat out. Only the ear can say.

Today's loop gets most broken-kick tracks right on its first lock. The
check would decide those tracks for good, at the cost of these two. It
waits for better clap naming, and is worth trying again with the full
library network: open hats must stop being called claps.

Questions for the ear: is Another Try's sound on the "&" a clap? Where is
Somesan's beat?

### 6.6 The library network (2026-12-06)

The run 6.5 waited for: a network trained on the whole labelled library,
compared with the built-in one. **The built-in network stays.** The library
network names kicks more truly, but its beat is no better on tracks it never
heard. The one track it gets wrong there is the 6.5 problem again, and the
6.5 check would fix it. That check is the next step (the user's call).

**The training.** 381 labelled tracks (the library and the pilot).
`split.py` holds out whole releases and lead artists, so no held-out track
shares a record or an artist with one learnt from: 308 to learn from, 73
held out. `detect.py --split --looks 30`: the 30 ms network the built-in one
is, 12 passes over the learn side, 31 minutes on the Mac's GPU. Then
`export.py` writes its weights (`data/trial/detect_30ms_split.bin`; the 108-
track network's is kept as `detect_30ms_split108.bin`).

Two words the scores use:
- **found** (recall): of the kicks the answer key has, how many the network
  named.
- **real** (precision): of the kicks the network named, how many the answer
  key has. A network can raise one at the other's cost: naming every bass
  note a kick finds all the kicks and makes few of them real.

**Frame by frame, on the held-out tracks** (`detect.py`'s own score):
kicks found 88.8%, real 96.2%; of the answer key's kicks 94.0% found;
bassline notes called kick 1.3%. Claps found 73.2%, real 80.7%; hats 85.9%,
79.0%; perc 21.1%, 34.2% (perc is still the weak name).

**Against the built-in network, in tactus** (`steer.py --split`, the network
steering the beat, each network in turn, 21 minutes each). The fair group is
the library's held-out tracks: neither network learnt them (the built-in one
learnt only the pilot).

| library, held out (67 tracks) | built-in | library |
|---|---|---|
| beats right / on the "&" / found | 98% / 1% / 97% | 97% / 2% / 96% |
| timing, median / 90th percentile | 5 / 16 ms | 5 / 16 ms |
| kicks found / real (36,441) | 93.6% / 94.3% | 92.8% / **97.9%** |

The other groups are not fair, and say so:
- **The library tracks it learnt from** (283): kicks 98.2% / 97.7% against
  95.4% / 91.2%, beats 97% against 96% right. That is what learning a track
  does; it is not evidence.
- **The pilot's held-out tracks** (6): kicks 88.8% / 96.8% against 98.6% /
  99.4%. The built-in network learnt most of the pilot, so this group
  favours it.

So, on what neither had heard, the library network's kicks are more often
real (a named kick wrong 2.1% of the time against 5.7%), at the cost of
finding slightly fewer. Its beat is a point worse.

**Where the beat point went.** Track by track, 3 of the 65 held-out tracks
moved by more than 3 points:
- **Your Time**: built-in 99% right; library **0% right, 99% on the "&"**.
  It is one of 6.5's broken-kick tracks: kicks on the "&" nearly as often as
  on the beat. The new network's first kicks tipped the loop's first lock
  the other way, and the loop keeps its first phase (6.5).
- **2020** 91% -> 97%, **Boom Blast** 76% -> 97%: better.

Without Your Time the library network would win on beats too. With it, it
loses, and the rule was to replace the built-in network only if it is better
on beats AND kicks. On the tracks it learnt from the same thing shows more
often: 6 flip towards the "&" (Hold Up, Another Try, Circuit Sensations,
Bumblebee Dance, La Poe Le, Late Night), while many more improve (Cyberfunk
14% -> 100%, Work On Me 0% -> 100%). A network trained on more tracks does
not cure a bistable loop; it only tips it differently.

**The 6.5 check, with the library network's hits.** 6.5 left the check
waiting for "better clap naming". `phase_study.py` now takes `--split` and
gives held-out and learnt tracks a table each. On the 71 held-out tracks in
range (a window is 8 bars; "WRONG" = the check would move a right loop off):

| votes, with kicks at 1 | built-in: right / WRONG | library: right / WRONG |
|---|---|---|
| all claps at a quarter (as now) | 82.7% / 0.91% | 82.8% / 0.26% |
| backbeat claps x1 | 88.8% / 0.84% | 89.9% / 0.65% |
| backbeat claps x2 | 92.2% / 1.00% | 92.5% / 0.70% |
| backbeat claps x1 + hats on the "&" at a quarter | 89.6% / 0.80% | 90.9% / 0.40% |

On held-out tracks, every wrong window of either network sits on one track:
**Somesan, Unde e colegu**, the one where Beat This!'s grid may be the one
that is out (6.5). With the library network it is wrong less often there
(14-30% of its windows against 33-45%).

And it would pull the flips back. With backbeat claps x2, the share of
windows where the check finds the beat (and so would move a loop off the
"&"): Your Time 94%, La Poe Le 93%, Another Try 91%, Late Night 67%, Hold
Up 45%, Bumblebee Dance 39%. Circuit Sensations stays undecided (0% either
way): the check would leave it where it locked, neither fixing nor breaking
it. On the learn side, 6.5's worry, Circuit Sensations' open hats called
claps, is gone, but that track was learnt: it shows the network can be
taught the difference, not that it has learnt it in general.

**What next (the user's call).** Build the check into tactus's loop
(backbeat claps x2, the "&" needing twice the evidence and 8 hits' worth),
then compare the two networks again with it in. The check is a change to
how tactus follows a beat live, so it waits for a go. Somesan still needs
the ear: where is its beat?


### 6.7 The phase check, built in (2026-12-06)

The user: "try that building in then and see ... how much better is it than
the original tactus?" So the check from 6.6 is now part of tactus's beat
loop (`src/pll.hpp`, `PhaseCheck`; `Config::phase_check`;
`tactus file --phase-check on|off`; `tests/test_phase.cpp`, 5 checks).

**What it does.** Once a bar, once the loop is sure of its tempo (`Pll::sure()`:
its confidence, not its last onset), it looks back over the last 8 bars.
Each kick the network heard is a vote: on the beat (within a tenth of a
beat) or on the "&" (more than four tenths out). Each backbeat clap -- a
clap with another two beats away and none one beat away, as on 2 and 4 --
is two votes. If the "&" has twice the votes of the beat, and at least 8
votes, and at least 8 kicks were heard at all, the loop moves half a beat
(`Pll::shift_half`). The kick count was added after the first run: without
it, the check moved loops on breakdowns, where a few claps and no kicks
outvoted nothing.

**How it scored** (`steer.py --split --phase-check on`; beats right / off,
in-range tracks):

| | held-out library (65) | learnt library (277) | pilot held out (6) | pilot learnt (23) |
|---|---|---|---|---|
| the original tactus (onsets) | 51% / 17% | 50% / 18% | 36% / 17% | 48% / 24% |
| built-in network | **98% / 1%** | 96% / 1% | 97% / 1% | 98% / 1% |
| built-in + check | 96% / 3% | 97% / 2% | 97% / 1% | 98% / 1% |
| library network | 97% / 2% | 97% / 1% | 97% / 1% | 99% / 0% |
| library + check | 96% / 2% | 97% / 1% | 97% / 1% | 99% / 0% |

Requiring 16 kicks instead of 8 changed no total.

**It trades mistakes; it does not remove them.** Track by track (5 points or
more, either way):
- **Put right**: Your Time 0 -> 93 (library network), Work On Me 0 -> 98 and
  Cyberfunk 14 -> 78 (built-in), Another Try 58 -> 91, Hold Up 49 -> 81 and
  Bumblebee Dance 29 -> 72 (library). These are 6.5's flips, as intended.
- **Put wrong**: Somesan 100 -> 1 (built-in; 100 -> 29 library), Circuit
  Sensations 99 -> 20 and That Look 100 -> 71 (built-in), Cerezo Time
  100 -> 87 and Chi Kaa Chi Koo 89 -> 73 (library). On these the kicks
  and claps really do sit on what the answer key calls the "&" for whole
  stretches: the check is right about the evidence, and the evidence is
  wrong. Somesan is the track whose key may itself be out (6.5).
- The pilot: no track moved.

On held-out tracks, the ones that say whether it helps on music it has not
heard, it costs a point or two. **So it is built in but OFF by default**
(`phase_check = false`): tactus behaves as before unless asked.

**Against the original tactus**, which the user asked about: the network
steering the beat is the step that matters -- 51% of beats right to 98%,
the off-beat lock from 17% to 1%, the timing from 10/36 ms (median / 90th
percentile) to 5/16 ms -- and the phase check adds nothing on top of it
yet.

**What would make it work.** The kick and the clap alone cannot tell a
broken kick pattern on the beat from one on the "&": that is exactly where
the flipped tracks and the wrongly moved tracks look the same. Something
else has to decide -- the bass's own placement, the hats (6.6: hats on the
"&" helped a little), or a longer memory, so a move needs the evidence to
hold for 16 bars rather than 8. Each is a question of what to listen for,
so it waits for the user's go, and Somesan still needs the ear.
