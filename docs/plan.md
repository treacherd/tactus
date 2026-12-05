# tactus -- plan

One beat and onset detector that anything can use: the lights (audio_dmx),
the visuals (audiovisual_machine), precession, whatever comes next. It
replaces the separate versions in those side projects. Started 2026-12-03.
*Tactus* is the musicologist's word for the felt beat, the level of the bar
you tap your foot to.

## What it tells you

Four cases, from two kinds of signal:

```
           1 . . . 2 . . . 3 . . . 4 . . .
beat grid  |       |       |       |
onsets     x   x   x           x   x
event      B+O O   B+O     B   O   B+O
```

- **beat** (B): the grid says a beat is here and nothing hits on it. This is
  the breakbeat case, and every beat of a breakdown.
- **onset** (O): something hit, off the beat.
- **beat+onset** (B+O): both, usually the kick on the beat.
- **neither**: no event. Between events there is the continuous state.

A **beat is a prediction**. A tempo-and-phase tracker knows when the next
one is due, before it happens, and keeps time when there are no hits. An
**onset is a detection**. You only know about one after it has happened.

## Decided

- **Its own folder in trekk**, built on its own (`software/tactus/CMakeLists.txt`),
  depending on nothing else in the repo. This is a folder, not a separate
  git repository: precession was merged into trekk for the reasons in
  `_archive/admin/dev_environment_plan.md`. If it is ever needed outside
  trekk, `git subtree split` gives it its own history.
- **C++, compiled to a binary.** The core is a library (`tactus_core`) that
  any program can link. The `tactus` command is one user of it. Training
  happens in Python and never ships. Only the trained weights do.
- **The music is 120-130 bpm, 99% of the time**, and in a DJ set the tempo
  moves slowly with short bumps. A phase-locked loop (PLL) tracks the beat.
  The range is 118-132 by default.
- **The DJ library is the training data**, recent years first or all of it.
  It is labelled by machine, never by hand (below).
- **What it is for** (2026-12-03): programs for visuals and lighting, whose
  scenes are built from the maths of the triggers. The beat drives steady
  background patterns, onsets drive more intense foreground patterns that
  evolve through a scene, scenes evolve over time, and a breakdown with no
  onsets gives a quieter scene.
- **A module, linked into each program** (2026-12-03), not a service that
  programs ask. audio_dmx will be rewritten in C++ on tactus when the
  lighting work comes. A server that lets several programs share one
  detector is for the future.
- **The visuals move to C++ too** (2026-12-03). They will be one efficient
  program in their own right, so there is no browser build of tactus.
  audiovisual_machine can stay as a sketchpad.
- **One program for visuals and lighting** (2026-12-03), built on tactus:
  - Dear ImGui for the controls, as precession's window has;
  - a "project" option, which is the output fullscreen;
  - visuals and lighting as tabs;
  - the lighting tab holds a model of the physical lights, for designing
    the rig.

  It will be a separate program that links tactus.
- **Its window mirrors precession's: another in the suite** (2026-12-03).
  - It obeys `software/precession/app/DESIGN.md`: one 4 px unit, fixed regions in
    one window, colour carrying one meaning each, the four kinds of
    control, and the same text and motion.
  - It is drawn from the same tokens (`themes.hpp`) and controls
    (`kit.hpp`), with the same themes.
  - Anything it needs that precession's window lacks becomes a rule in
    DESIGN.md first, so the two never drift apart.
- **Scenes are scripts plus drivers, in Lua** (2026-12-03). It borrows
  from precession, Blender and TouchDesigner:
  - **Signals**: everything the music tells you, as named values. From
    tactus come `beat.phase`, `bar.phase`, `bpm`, `intensity`,
    `env.low/mid/high`, and events such as `kick`, `onset` and `drop`.
    Scripts can derive more, such as smoothings and envelopes.
  - **Drivers** (Blender's idea): any parameter of a layer or a fixture
    can follow one of three things:
    - a slider;
    - a MIDI knob (the Launch Control);
    - a short Lua expression over the signals.

    Typing an expression into a slider in the window makes it a driver
    and writes it into the scene's script.
  - **Scenes are Lua files**, as precession's tracks are:
    - a scene declares its layers, its parameters and when it moves on;
    - the window builds its sliders from those declarations, and the code
      owns the values;
    - a save while it runs swaps the scene in on the next bar.
  - **The split, as TouchDesigner's:** Lua computes a few dozen numbers a
    frame, and GLSL shaders on the graphics card draw the pixels. Shaders
    reload on save too.
  - **The lights fall out of the same expressions.**
    - An expression may read a fixture's place in the rig model, so a
      chase or a sweep is one line.
    - Pixel mapping (each light takes the visual's colour at its place) is
      one choice of driver.
  - **Why Lua:**
    - it was made to be embedded in a program;
    - it compiles in with the program, so nothing is installed;
    - precession's core already vendors it (`lua-5.3.6`);
    - the user already writes it;
    - helpers (envelopes, pulse shapes, easings) can be shared with
      precession's tracks.

    Python, Blender's and TouchDesigner's choice, would mean shipping a
    whole interpreter for an ecosystem this does not need.
  - **No node editor for now.** It could come later as another view of the
    same scenes, if it is wanted at all.

## The questions, answered

### A beat is an instant: trigger or held?

A beat has no duration. It is a point in time, and the detector reports
when it is. How long a light stays on, or how a visual decays, is the
listening program's decision. "Held" behaviour comes from the continuous
**state**, which every program can read alongside the events:

- **phase**, from 0 to 1 through each beat: 0 on the beat, 0.5 halfway. A
  light at `1 - phase` pulses with the beat and fades between beats, and it
  keeps doing so through a breakdown.
- **envelope** for each band: how loud the low, mid and high bands are right
  now. A kick's tail shows up here as a slow fall.
- **bpm**, **confidence** and **locked**.

So events are the triggers and the state is the held values. Each program
takes whichever it needs.

### Where does an onset start and end?

An onset is **the start of the attack**, the first transient, and it is also
an instant. The kick's tail is not part of the onset. The tail is what the
band's envelope does afterwards. That is the usual definition, and it suits
both uses: a trigger wants the moment of the attack, and anything that
follows the body of a sound reads the envelope.

Truth labels follow this definition. An onset's time is the hit's first
sample, and a beat's time is the grid's. Scoring allows a window around each
one: 70 ms is the usual window for beats, 50 ms for onsets, and the bench
also reports 25 ms for beats.

### Do we chunk the audio into tiny sections?

There are three layers:

1. **Blocks.** Audio arrives in whatever size the device or file delivers,
   often 64-512 samples. Block size doesn't matter. The detector buffers.
2. **Frames, every 10 ms (the hop).** This is the one clock everything runs
   on. Each frame looks at the last ~21 ms of audio (the window: 1024
   samples at 44.1 or 48 kHz). Short enough to time an attack to within a
   few ms, long enough to tell a kick's 50 Hz from a hat's 10 kHz.
3. **Memory across frames.** A 5 ms chunk on its own can tell you whether
   something just started, which is an onset. It can never tell you whether
   this is the beat, because a beat only exists in context. The tracker (and
   later the network) carries state from frame to frame, so each frame is
   judged against seconds of history.

For training, a frame is the unit. Each 10 ms frame gets a target: 1 on the
frame holding a beat or onset, 0 elsewhere. The neighbouring frames usually
get 0.5, because labels are only accurate to a few ms and the network
shouldn't be punished for being one frame out.

### How is the DJ library labelled, with no listening?

There are four machine sources and one short human check:

1. **A teacher model, run offline.** A recent beat and downbeat tracker
   (e.g. Beat This!, ISMIR 2024) runs over each whole track. Offline it can
   look ahead, so it is far more accurate than anything live can be. Its
   beats and downbeats become the labels, and our small live model learns
   to match them. This is called distillation.
2. **The grid, fitted.** House is made on a grid. Fit a straight line
   (constant tempo) through the teacher's beats, or one line per section
   where the tempo changes. That gives exact beat positions *through the
   breakdowns too*: the grid carries on where there are no hits, and those
   are exactly the empty beats you want. How well the line fits is the
   check. A track that doesn't fit (a live drummer, a tempo drift, a bad
   rip) is flagged and left out, never guessed at.
3. **Onsets, offline.** This detector's own onset stage, or a better
   offline one, run with look-ahead, band by band. Which instrument hit
   (kick, snare/clap, hat) can come from the same pass or from an offline
   drum-transcription model.
4. **precession's takes: exact truth.** `rec` writes `NNN.wav` and `NNN.mid`
   together, so every beat and every hit of every part is known, in this
   music. This is the test set that checks the teacher's labels on music
   like yours. It needs one measured offset between MIDI time and audio
   time.
5. **Synthetic DJ transitions.** Mix two labelled tracks beatmatched, and
   the shared grid labels the transition. This gives training data for the
   moment a DJ set is hardest.

**The human check:** for a handful of tracks, render the labels as clicks
over the audio and listen for a minute each. That is an afternoon, not
months.

The library lives on the Windows laptop (`tracks/`). Labelling and training
run best on the Mac (arm64, 134 GB free on 2026-12-03, and PyTorch can use
its GPU), so a chosen subset is copied over. Which subset is the user's
choice.

## How it is built

```
audio blocks ─> frontend ─> onsets ─┬─> PLL (the beat) ─┐
                 │   (per band)     │                   ├─> fusion ─> events
                 │                  └───────────────────┘   (held 40 ms)
                 └─> envelopes, flux ──────────────────────> state (every frame)
```

- **frontend** (`src/frontend.*`): the spectrum every 10 ms. For each of
  three bands (low 30-150 Hz, mid 150-4000 Hz, high 4-16 kHz) it computes:
  - **SuperFlux:** how much each bin rose over the loudest of its neighbours
    in the last frame, on a log scale, so a falling kick pitch is not
    counted twice;
  - an adaptive threshold;
  - a −50 dBFS silence gate;
  - peak picking one frame late.

  An onset's strength is its rise in *linear* level against the band's
  biggest rise in the last minute. The log scale finds quiet onsets but
  would weigh a leak as heavily as a kick.

  An onset's **level** is how loud each band got over its first 40 ms (the
  time it is held anyway), in dB against that band's **loudest**: the
  envelope's highest, falling 3 dB a minute (`Config::level_fall`). Within
  a track the loudest kicks hardly change; in a set, a next track mixed in
  quieter rescales within its own length. Strength says how sudden, level
  how loud. Steering still reads strength only.
- **PLL** (`src/pll.*`): audio_dmx's loop, ported to C++, plus an integral
  term. Without that term, a tempo even 1 bpm off left every beat 30-60 ms
  early. Only strong low-band onsets steer it (strength ≥ 0.15).
  Re-acquiring takes 8 strong off-grid onsets in a row: in a beatmatched
  set the grid never really jumps, and audio_dmx's 4 stray hits threw it
  away at the first breakdown. Confidence falls slowly with no kick, about
  23 bars from sure to the floor where beats stop being released.
- **fusion** (`src/tactus.cpp`): every event is held for 40 ms. Then each
  beat claims any onset within ±25 ms as beat+onset, and an onset with no
  beat near it goes out alone. 40 ms is lossless on the bench. Lighting
  runs fine on it: sound takes that long to travel 14 m, so the room hears
  the music later anyway. A program that must act early (clock sync) reads
  the state's phase instead, which predicts.

## For visuals and lighting

The programs built on tactus make scenes from the maths of the triggers.
They come in two kinds. Visuals have a screen of pixels. Lighting has a few
fixtures placed in a room, each with a colour, a brightness and sometimes
a direction. tactus hands both the same neutral data, and each program
decides how to show it.

The idea is one layer per time scale of the music, the metrical hierarchy
used as a design:

| time scale | from tactus | visuals | lighting |
|---|---|---|---|
| 16ths (~120 ms) | onsets, band onsets | foreground: sparks, flashes | LED pars, pixel bars: brightness hits |
| beat (~480 ms) | phase 0 → 1 | background: a pulse, motion locked to the beat | a pulse in the base wash |
| bar (~2 s) | bar phase | slower motion | moving heads: pan and tilt (they cannot move on 16ths) |
| phrase (8-32 bars) | bar count | variations within a scene | colour changes, which fixtures are in use |
| section (minutes) | intensity, breakdown / build / drop | which scene, overall energy | which scene; strobes and blinders for the drop |

Some of the maths, as a starting point:

- **The background is a function of phase.** Brightness can be
  `(1 − phase)^k`. Rotation can be `2π · (beat_in_bar + phase) / 4`. Phase
  is predicted, so the background keeps moving through a breakdown.
- **The foreground is a sum of decaying hits.**
  - Each hit adds `strength · e^(−t/τ)`.
  - With no onsets the foreground dies away by itself, so a breakdown
    quietens without a rule for it.
- **Intensity scales everything**: `background · (0.3 + 0.7·I) + foreground · I`.
- **Scenes change on the grid**: on bar 1 or a phrase boundary, the way
  clips launch in precession.
- **A breakdown can switch the background from beat phase to bar phase.**
  The energy then feels pulled back at the same tempo.

**The boundary:** tactus says what the music is doing. Each program decides
what that looks like.

### Band onsets: the spectrum and the stereo field, from physics alone

This is the user's idea (2026-12-03). The foreground can show the sound
itself, with no understanding of instruments. Each onset at each frequency
is placed by where it is in the spectrum and in the stereo field. A visual
draws it as a spark, and a light rig shows it as the fixture nearest that
place.

- **Where they come from.** The detector's onset finding, run on
  ~1/6-octave bands (about 60 between 20 Hz and 20 kHz) instead of three.
  When a band rises sharply, that is a band onset.
- **What one carries.** `{t, freq, pan, width, strength}`.
  - **freq**: the band's centre, for a log-frequency axis (octaves, as the
    ear hears).
  - **pan**: the band's level difference between left and right,
    `(|R| − |L|) / (|R| + |L|)`, in −1..1. This is the same per-frequency
    pan measure stereo-to-surround upmixers use.
  - **width**: how *uncorrelated* left and right are in that band.
    Reverb, chorus and stereo wideners are decorrelated: wide and diffuse,
    not panned. A dry hard-panned sound is correlated but off-centre.
    `1 − |coherence|` over the last few frames gives a 0..1 width. A visual
    can show it as spread or blur; a rig can light more fixtures at once.
  - **strength**: as for onsets, its linear rise against the band's recent
    biggest.
- **Making the field less central.** Most of a club mix sits near the
  middle: the kick, bass and lead are mono. The usual curve for opening up
  small values is the **μ-law curve**, which is logarithmic:
  `pan' = sign(pan) · ln(1 + μ|pan|) / ln(1 + μ)`. It is steep near 0 and
  flat near ±1, so with μ ≈ 50-255 a pan of 0.05 lands at 0.3-0.5 and a hard
  pan stays at 1. It can also adapt to the track: divide by the recent 95th
  percentile of |pan| first, so a narrow mix still fills the stage.
  - **A truly mono sound stays at 0**: no curve spreads it. The kick and
    bass will sit centre unless a program places them some other way, for
    example mirrored left and right.
- **The lows need a longer window.** At 1024 samples a bin is 47 Hz wide,
  so everything under ~150 Hz shares 2-3 bins. The band-onset layer
  analyses the lows with a 4096-sample window (12 Hz bins, about 85 ms to
  settle). A low band onset then takes its *time* from the fast low-band
  onset and its *pitch* from the slow window.
- **This needs stereo in.** The detector currently folds everything to
  mono. The API takes left and right. The beat analysis keeps using the
  mid signal, and the band-onset layer uses both channels.

**Shown as lights.** A rig is a few fixtures at real places in the room,
so the mapping is about *where* each one is:

- **Place each fixture on the same plane as the sound.** Its position
  left-to-right matches pan. Its height, or its row, matches frequency:
  floor fixtures for the lows, high ones for the hats.
- **Light by distance.** Each fixture answers the band onsets near it:
  `brightness_i = Σ strength · e^(−d_i² / σ²) · e^(−t/τ)`, where `d_i` is
  the distance from the fixture's place to the onset's (pan', log freq).
  Wide onsets get a larger `σ` and light more fixtures. A visual's spark is
  the same formula with a fixture at every pixel.
- **Colour from frequency.** Warm for lows, cool for highs, or a palette
  per scene. Strength stays brightness.
- **Fixtures have their own speeds**, which match the time-scale table: LED
  pars and pixels react in milliseconds; moving heads take hundreds of
  milliseconds to travel; a DMX universe refreshes about 44 times a second
  (~23 ms), inside the 40 ms delay.
- **Flashing.** Hats on 16ths at 125 bpm are ~8 flashes a second. That is
  in the range photosensitivity guidance warns about (more than 3 a
  second). Hats should move brightness or colour softly rather than strobe.
  Hard strobes belong to rare moments such as a drop.

Band onsets and the four-class events do different jobs. Band onsets show
the sound, so they are for the foreground. The events and the section
layer interpret it, so they drive the logic: scene changes, intensity, the
beat. Knowing a kick from a snare (the network) matters for the logic, not
for band onsets.

## The network, and where it goes

*2026-12-05: the network's kicks now steer the PLL (training_notes.md,
step 6.3): 98% of beats right, 1% on the offbeat, on library tracks it
never heard.*

The beat stays with the PLL. The network replaces the *front end*, the part
that turns audio into "something hit here, and it was a kick". The bench
already shows the limits it is for:

- **kick or not?** Bands can't tell a snare's low thump from a kick. In the
  bench's breakbeat, a third of the unkicked beats read as "low".
- **which low onsets steer the beat**: kick or bass. The offbeat bass is
  the classic way to end up locked half a beat out.
- **the downbeat**: which beat is "1". The PLL just counts from wherever it
  locked on.

Steps, smallest first:

1. **Onset classifier**: a small convolutional network on a ~50 ms patch of
   spectrum around each onset, answering kick / snare-clap / hat / other.
   Each onset then carries an instrument, not just bands, so programs can
   tell "beat + kick" from "beat + hat".
2. **Beat activation**: a small recurrent network (GRU) that looks only
   backwards, run every frame, outputting the probability of a beat and of
   a downbeat. The PLL steers on that instead of raw onsets, so it hears the
   pulse in hats, bass and chords through a breakdown, and finds "1".

How it runs in the binary:

- **Training** is in PyTorch.
- **Features come from the C++ itself.** A `tactus features` mode will dump
  the frames, and training reads those, so training and the live binary
  can never compute features differently. That is the classic way these
  projects fail.
- **Inference** in C++. Three options:
  - write the forward pass by hand: a GRU of this size is ~100 lines;
  - RTNeural, a library made for running networks inside audio code;
  - ONNX Runtime, already on the Mac from the audiobook narration.

  Hand-written or RTNeural is preferred: no dependency in the audio path,
  and it builds the same on the laptop.

## Phases

1. **The bench, and the classical detector.** Done 2026-12-03:
   - the library;
   - `tactus file`;
   - a unit test;
   - `bench/synth.py` (a labelled synthetic set: intro, groove with offbeat
     bass, breakdown, a drop with a DJ tempo bump, breakbeat);
   - `bench/score.py`.
2. **A module for every program.** Done 2026-12-03:
   - **Safe inside an audio callback.**
     - `process()` takes stereo or mono and writes to a buffer the
       program provides.
     - Held events sit in fixed-size queues. Any that don't fit come out
       on the next call.
     - `test_realtime` proves there are no allocations in 22,000 calls. It
       also checks that a one-event buffer loses nothing and that stereo
       equals its mid.
   - **`tactus live`**: any input device (`--device`, `--channels`), or a
     file played in real time (`--from`), through miniaudio. That is
     precession's vendored copy, so nothing is installed. The detector
     runs on the audio thread and hands events to the printing thread
     through a lock-free queue. `--from` gives exactly the events file
     mode does.
   - **MP3 and FLAC** in `tactus file`, for the DJ library.
   - **Not yet tried, both at the desk:**
     - live input from a real device, since the sandbox has no audio
       system (it now refuses loudly instead of using miniaudio's silent
       stand-in);
     - MSVC and WASAPI on the laptop.
   - **Dropped:** the browser build. The visuals move to C++.
   - **Later, not now:** `tactus serve`, one detector sending events over
     OSC (UDP) or a websocket. It only matters when several programs must
     share one beat.
3. **The section layer** (agreed 2026-12-03; BUILT 2026-12-04, "Sections"
   below). Above the events:
   - intensity: kick presence over the last bars, onset energy;
   - bar and phrase counters;
   - **breakdown**, **build** and **drop** as events.

   Bar 1 comes from the drop's returning kick until the downbeat network
   gives it properly, since house changes on 8/16-bar boundaries. It is
   scored on the bench, whose set already labels its breakdown and drop.
4. **Band onsets** (see "For visuals and lighting"):
   - stereo in;
   - onsets in ~60 bands;
   - pan, width and the μ-law curve;
   - the long window for the lows.

   Scored on a synthetic set with hits panned to known places. Sparks
   (visuals) and fixtures (lighting) are each program's own drawing of them.
5. **Labels.**
   - real precession takes (wav + mid) as the test set;
   - teacher labels and the grid fit on a first library subset;
   - the click-check listen.
6. **Onset classifier.** Trained, exported, in the C++, scored on the bench.
7. **Beat activation network.** Scored against the PLL on the same bench.
   It is kept only if it wins.

## Bench, 2026-12-03

`set.wav`, 220 s. Beats are scored at 70 ms and 25 ms windows, onsets at
50 ms:

| section | beat F70 | beat F25 | worst | empty beats bare | kicked beats with low | onset F50 | bpm error |
|---|---|---|---|---|---|---|---|
| all | 0.992 | 0.990 | 26 ms | 100% | 99.7% | 0.913 | 0.06 |
| intro | 0.976 | 0.961 | 26 ms | -- | 98.4% | 0.996 | 0.11 |
| groove | 0.996 | 0.996 | 8 ms | -- | 100% | 0.889 | 0.17 |
| breakdown | 1.000 | 1.000 | 19 ms | 100% | -- | 1.000 | 0.06 |
| drop | 0.996 | 0.996 | 8 ms | -- | 100% | 0.869 | 0.00 |
| breakbeat | 0.984 | 0.984 | 5 ms | 100% | 100% | 0.949 | 0.00 |

The worst intro beat (26 ms) is during acquisition, in the first bars. Onset
precision is 0.88 (some extra onsets), and low-band recall is 72%: a soft
bass attack is often missed. On real music (track 104's recorded mix, 644
s, unlabelled) it held lock throughout at confidence 0.92-1.0. It tracked
125.4-126.6 bpm, where an offline fit of the kicks gives 125.7-126.5,
drifting by the minute. It runs at ~500x real time.

**The bench's limit:** synthetic drums are cleaner than records. The real
scores come in phase 3.

## Open (the user's call)

- **Which part of the DJ library**, and copying it to the Mac.
- ~~**The visuals and lighting program:** its name and home; where
  `themes.hpp` and `kit.hpp` live.~~ Answered 2026-12-04: **scenelab**,
  `software/scenelab/`; the look moved to `software/shared/look/`.
- **`State::locked` flips on real music.** It needs confidence ≥ 0.6 AND
  the last steering onset within 8% of a beat (`Pll::update_locked`), so it
  follows each kick's timing: on test_104 (2026-12-04) it changed 57 times
  a minute, locked 60% of the time, while confidence held ≥ 0.6 for 99%.
  scenelab reads confidence at the two thresholds instead. Whether
  `locked` should be held (a few beats of hysteresis) is for after the
  desk test.
- **The name.** `tactus` is a working name. Renaming is free until something
  depends on it.

## Kick or bassline (2026-12-04)

**The user's rule: the lows are the bedrock -- kicks only.** The bassline
must not trigger the low lane; mid and high give their own "wandering"
triggers. And **a kick is told by LEVEL, against the track's loudest kicks,
not by strength** against the last minute (the user's call, 2026-12-04):
within one track the loudest kicks are the same all through, and a quieter
ghost kick may later give a smaller reaction.

What test_104 (Kelp Country, 10:44, from 0:30) showed:

- **Strength cannot tell them apart.** 473 strong (≥ 0.6) low onsets on the
  beat, 445 between beats. Between beats they sit mostly on the offbeat
  (0.5 of the beat) and at 0.75: the bassline. With **sidechain
  compression** the bass ducks under each kick and swells back between
  them (the user), so it rises sharply every beat; and in a breakdown, with
  no kick, the bass's rises become the minute's biggest.
- **Level can.** Strong low onsets on the beat: median −2.3 dB against the
  loudest. Low onsets between beats: median −32.6 dB, 90% under −11.6 dB.
  Per section, low onsets within 6 dB of the loudest, on the beat / between:
  grooves 190/15, 142/6, 97/1; breakdown 4/19; 6:30-8:00 19/29.
- **6:30-8:00, after the breakdown, the grid is a 16th out.** Kick-loud
  low hits (−4 dB) land at 0.25 of tactus's beat, and the whole pattern
  sits a 16th late until 8:00, when it is back on. Not extra kicks: the
  tracker re-found the grid on the bass's rises. Steering by level as well
  as strength may fix it -- untried.

Built 2026-12-04: `Event::level` (tactus), and in scenelab `is_kick()` =
a low hit within 6 dB of the loudest, sized by its level -- the low lane and
the low flash show kicks only, the rest of the low band drawn faint.
Unchanged: the bench (`bench/out/set.wav`) scores exactly as before.

Open, to refine systematically later (the user: get everything in place
first):

- **Steer the PLL by level too**, measured on test_104's 6:30-8:00 and the
  bench.
- **A low band under ~80 Hz** for the kick (the user's suggestion). The FFT
  cannot do it: a 1024 window at 48 kHz has 47 Hz bins, so the low band is
  TWO bins (~47 and ~94 Hz) and "under 80 Hz" is one bin, still spanning
  0-94 Hz. A time-domain filter (a biquad low-pass at 80 Hz, its own
  envelope) would, at no cost in timing. In minimal house the sub bass
  often sits at the kick's fundamental anyway, so measure before trusting
  it.
- **The start of a file.** The loudest is the loudest heard so far: a track
  that opens on bass alone reads its bass as kicks until the first kick.
  A whole-track pass (Phases) can seed it; live, the last track's carries
  over.
- **Kicks 25-60 ms off the beat** come out as onsets of their own, not
  beat+onset (379 low onsets on test_104, 112 strong). scenelab counts a
  kick either way; the fusion's tolerance is for the desk test.

## Hit names (2026-12-04)

**The user's names, for the kit only:** kick, clap, snare (often together),
hat, open hat, and perc -- every other percussive hit, rims to glitches, "a
glitch can mangle via its frequency profile". Anything not the kit (the
bassline, stabs, chords) gets no name. `Event::hits` carries them as bits,
as one hit can be several (a clap on a kick); `Event::centre` (Hz) and
`Event::decay` (dB per band) are measured with them.

**Physics names them for now** (`Impl::name`, tactus.cpp), until the
trained classifier (Phases, 6) fills the same names. What each hit carries
for it, all from the frames already computed, nothing added to the latency:
level per band against its loudest; how far each band falls in the hold;
where in each band the rise sits; and how noise-like the rise is (its
spectral flatness: every bin rising for a clap or a hat, a few for a tone).

| name | rule |
|---|---|
| kick | a low hit within `kick_db` (−6) of the loudest, with a broadband attack (a bass note's rises as a tone) -- or within 3 dB, whatever its attack |
| clap + snare | together, as physics cannot split them: a BRIGHT hit (rising at 2 kHz or above) prominent in the mids and highs that does not vanish like a click; or a prominent noise hit that rings on (the high band falls under 4 dB) |
| hat / open hat | a hit louder in the highs than the mids (unless a kick owns the mids): an open hat falls under 4 dB in the hold, a closed one 4-25 (more is a kick's click) |
| perc | what is left that is percussive: mid or high, not a pure tone, falling fast, not faint |

**Scored** (`bench/names.py`, on the bench's labelled kit): kick, rim,
snare, clap on a kick, open hat 100% right; closed hats 97%, a hat on a kick
96%; a hat struck with a rim 0% (8 hits, named perc only). On test_104 (no
labels): in the grooves kicks on 65/63/37/14% of tactus's beats 0-3, claps
on 92% and 87% of beats 1 and 3 and 3% of 0 and 2 -- a backbeat; open hats
on nearly every offbeat. Beat scores unchanged.

**How it was fitted, and so where it will be wrong.** The bench's clap is
long and alone; test_104's is short and bright, and the "bright" half of
the clap rule was fitted on test_104's alternate beats. Two sources, one of
them synthetic: expect other producers' kits to misname, the user to judge
by eye (scenelab's HITS and timeline lanes), and the classifier to do it
properly. Known: 16th hats in a dense mix read as open (the high band never
falls far in 30 ms); test_104's breakdown names 85 claps a minute -- unheard
whether a clap carries on there.

## Sections (2026-12-04)

**Phase 3, built on a dev-queue run** (`Sections` in tactus.cpp). Fed every
event as it goes out, it adds no latency: decisions are at bar lines, from
the bars already heard, and the drop at its own kick.

- **Bars** are numbered from the PLL's beat index (`Event::index`), so a
  beat not released (too unsure) loses no bar. Before any drop, "1" is the
  PLL's guess -- a beat out on the bench, as expected. **At a drop, the
  kick's beat becomes "1" of a new phrase** (bar a multiple of 8), and every
  later beat follows.
- **Breakdown**: a whole bar (`breakdown_bars`) with no kick, marked on the
  next "1", dated (`Event::since`) from the first beat with no kick.
- **Build**: in a breakdown, a bar with 1.8 times its quietest bar's hits
  and 3 more. Not labelled on the bench (its breakdown's hats come in at
  bar 8: found there), not seen on test_104, whose breakdown is busy:
  expect to tune it, or to read a build from the kick coming back.
- **Drop**: the first kick back on a beat. Off the beat -- the PLL drifted
  through the breakdown on the bass -- only once it is in a third beat in
  a row, "1" the first of them: a build brings single kicks and pairs, and
  each must not drop. On its own kick while beats are let go. A drop with
  no second kick in its bar is taken back silently (a lone kick).
  `Event::since` says when the kick went: a scene tells a two-bar kick drop
  from a breakdown. Only a return after 3 bars or more is a Drop SECTION
  (`drop_after_bars`), for 8 bars; a shorter one goes back to the groove.
- **Intensity**: 0.75 x the beats with a kick in the last 8 + 0.25 x the
  hits in them, each against its busiest (falling 10% a minute), eased over
  a second; 0 once beats are let go.

**Scored** (score.py, `sections:`): the bench's breakdown dated +4 ms and
out 3.4 s after it began (a bar, by design); its drop -5 ms; nothing false;
beat scores unchanged to the digit. test_detector: one breakdown, one drop,
intensity 0.98 in the groove and 0.13 in the breakdown.

**test_104, unheard by the user.** The kick goes out for a bar or two before
every 16-bar phrase (drops at 30.5, 45.7, 60.5, 91.4 ... 304.8 s, 30.5 s
apart): marked breakdown and drop, as minimal house's kick drops are --
the phrase changes a visual wants. The long breakdown: the kick gone at
298.6 s; a lone kick at 304.8 taken back; the kick returning in ones and
twos from 441.9 s, three in a row at 461.9 s (the drop, off the grid by
~120 ms: the PLL drifted) and steady from 464.7 s. Which of those is the
drop by ear is the user's call (TODO.md). Of the track: groove 55%,
breakdown 34%, drop 10%.
