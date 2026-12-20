# tactus

A real-time beat and drum-hit detector for electronic music, written in C++17,
with a small neural network trained for it and running inside it.

Give it live audio (or a file) and, 40 ms after each moment, it reports what
happened: a **beat**, a **hit** off the beat, or **both** (usually the kick on
the beat), with what the hit was (kick, clap/snare, hat, open hat, perc), how
loud each frequency band got, and where it sits in the bar and the phrase.
It also keeps a continuous state (tempo, phase through the beat, band
levels) for anything that wants a held value rather than a trigger. It is
built to be linked into other programs: lighting, visuals, and a DJ library
tool, [crate](https://github.com/treacherd/crate), which uses it to measure
each track's tempo.

## Highlights

- **Real-time safe.** `process()` runs on the audio thread and never
  allocates memory, takes a lock or waits. A test checks this.
- **A trained network, end to end.** A convolutional network (3 layers, 16/32/32 filters)
  names drum hits from a log-mel spectrogram every 5 ms. The whole path is
  here: labels made automatically from a music library with pretrained
  research models (Demucs to separate the drums, Beat This! for the beat
  grid, ADTOF to cross-check), training in PyTorch on the Mac's GPU, export
  to plain C++, and a check that the C++ gives the same answers as PyTorch
  (largest difference 0.00007). It costs about 5% of one CPU core.
- **Measured, not assumed.** Every claim is scored against an answer key on
  tracks the network never heard: whole releases and artists are held out,
  and earlier results were cross-validated.

| on held-out tracks | result |
|---|---|
| beat placed correctly (network steering the beat) | 98% of the time, 1% on the offbeat (was 48% / 15% before the network) |
| kicks found | 93% |
| kicks named that were real kicks | 88% |
| beat timing against the grid | within 4 ms (median) |

- **Tested.** Unit tests (`ctest`) for the detector, the real-time
  guarantees, the network's input and the network itself, plus a bench: a
  synthetic, fully labelled DJ-set excerpt (intro, groove, breakdown, drop,
  breakbeat, with tempo ramps) scored section by section.

## How it was made

I specified, designed, reviewed and tested tactus; the code was written
with Claude Code (AI-assisted development). The reasoning is kept like a
lab notebook: [docs/plan.md](docs/plan.md) records each design decision and
why, and [docs/training_notes.md](docs/training_notes.md) records the
network's training step by step, including what didn't work. The commit
history shows the work in order.

tactus is one part of a larger set of home music projects (trekk): a
sequencer (precession), a visuals and lighting program (scenelab), and crate.
This repository is a standalone copy of it.

## Build

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build                        # the detector on a groove; process() never allocates;
                                              # the network's input and the network on their own
```

This builds:

- `libtactus_core.a`, the library a program links. Plain C++17, and nothing
  else.
- `tactus`, the command. For live input and MP3/FLAC files it uses
  miniaudio, the copy vendored in `third_party/` (`TACTUS_MINIAUDIO_DIR`).
  Nothing is installed. Without miniaudio it reads WAV files only.

It builds on the Mac with Apple clang. Windows (MSVC) is not yet tried.

## In a program

```cpp
#include "tactus.hpp"

tactus::Config cfg;
cfg.sample_rate = 48000;
tactus::Detector det(cfg);                   // once, at startup

// in the audio callback, every block:
tactus::Event events[16];
size_t n = det.process(left, right, frames, events, 16);
for (size_t i = 0; i < n; ++i) { /* events[i].kind, .time, .hits, .strength, .level, .centre ... */ }
float pulse = 1.0f - static_cast<float>(det.state().phase);   // a held value
```

`process()` never allocates, locks or waits, so it is safe on the audio
thread. A test proves it. Events that don't fit in the buffer you pass come
out on the next call, in order. Pass `right = nullptr` for mono. Read
`state()` on the same thread, and copy it out to show it elsewhere.

## Run

```
build/tactus file some.wav            # events, one JSON line each (WAV, MP3, FLAC)
build/tactus file some.wav --state    # + the state every 10 ms
build/tactus live --list              # input devices
build/tactus live --device clarett --channels 1,2 [--state]
build/tactus live --from some.wav     # a file in real time, through the live path
build/tactus mel some.wav out.f32     # the trained network's input, 64 bands every 5 ms
build/tactus net some.wav out.f32     # its answers every frame (kick, clap, hat, perc)
```

`live` runs the detector on the audio thread, exactly as a program would.
It must run from the desktop's own terminal, and the Mac asks for
microphone permission the first time. It says so if the input is silent,
and refuses if no audio system answers.

```json
{"t":201.4293,"kind":"beat+onset","bpm":126.45,"beat":3,"strength":0.844,"bands":"low+mid+high","conf":0.992,"level":[-3.0,-6.0,-9.8],"hits":"kick+clap+snare","centre":88,"decay":[0.0,10.0,6.5]}
{"t":200.2293,"kind":"onset","bpm":125.47,"beat":-1,"strength":0.801,"bands":"mid+high","conf":1.000,"level":[-11.6,-15.7,-1.0],"hits":"ohat","centre":7430,"decay":[4.5,0.0,0.0]}
{"t":200.0000,"kind":"state","bpm":125.80,"phase":0.971,"beat":3,"conf":0.984,"locked":false,"env":[0.312,0.509,0.282],"flux":[0.447,1.126,1.019]}
{"t":310.0208,"kind":"beat","bpm":124.98,"beat":3,"strength":0.000,"bands":"","conf":0.976,"level":[-60.0,-60.0,-60.0],"hits":"","centre":0,"decay":[0.0,0.0,0.0]}
```

| field | meaning |
|---|---|
| `t` | seconds from the start: the grid's time for a bare beat, the hit's otherwise |
| `kind` | `beat`, `onset`, `beat+onset` (or `state`) |
| `beat` | position in the bar, 0-3. Which one is "1" is not known yet (plan: the network) |
| `strength` | 0-1, how sudden the hit was against the band's biggest rise of the last minute |
| `level` | low, mid, high: how LOUD each band got over the hit's first 40 ms, in dB against that band's loudest (0 = as loud as the loudest kicks, −6 = half as loud; −60 for a bare beat). What tells a kick from the bassline: strength cannot (plan.md, Decided) |
| `hits` | what the hit was, by name -- the kit only: `kick`, `clap`, `snare`, `hat`, `ohat` (open hat), `perc` (rims, toms, shakers, glitches), joined by `+`; `""` for anything else (the bassline, a stab) and for a bare beat. Clap and snare come together: the physics cannot tell them apart. `kick` is named by the trained network (93% of kicks on tracks it never heard, 88% of its kicks real); the rest from the physics of each hit, rough on purpose (plan.md, "Hit names") |
| `centre` | where the hit sits in frequency, Hz: the centre of the power that arrived in the bands it fired in (a kick ~75, a clap ~450, a hat ~5000) |
| `decay` | low, mid, high: how far each band fell, dB, from the hit's peak to the end of its 40 ms hold -- a click falls far, an open hat hardly at all |
| `bands` | where it hit: `low` (kick, bass), `mid` (clap, snare, rim), `high` (hats) |
| `conf` | the beat tracker's confidence. Beats under 0.25 are not released |
| `phase` | 0-1 through the current beat, 0 on it. Use it for anything held |
| `env` | low, mid, high level, 0-1 for −60..0 dBFS |

Events come out **40 ms after they happen**, already classified. A beat is
predicted, but whether a hit lands on it is only known a moment later.
Options: `--bpm 118:132`, `--delay`, `--tolerance`, `--shift`,
`--sensitivity`, `--floor`, `--decay`, `--steer network|onsets`.

**What steers the beat** (`--steer`, `Config::steer`): by default, the
kicks of the trained network, with its claps at a quarter of a kick's vote.
On 25 library tracks it never heard, the beat is right 98% of the time and
on the offbeat 1%, within 4 ms of the grid (median). `onsets` is the low
band's onsets, as before: 48% right and 15% offbeat, because the bassline
pulls the loop half a beat out (docs/training_notes.md, 6.3). The network
costs about 5% of a core.

## The bench

```
python3 bench/synth.py                       # writes bench/out/set.wav + set.json (needs numpy)
python3 bench/score.py bench/out/set.wav [-- tactus options]
```

`synth.py` makes a labelled synthetic DJ-set excerpt. It has five sections,
and the tempo ramps and bumps the way a set does:

- intro;
- groove, with offbeat bass;
- breakdown, with no kick and only off-beat hits;
- drop;
- breakbeat, with an empty beat 3.

`score.py` runs the binary over it and scores beats, the four classes,
onsets and tempo, for the whole set and for each section, then the section
marks: the breakdown and the drop each within a bar, and none false. Its output is
gitignored and comes out the same every run, so regenerate it rather than
keep it.

## Layout

```
src/tactus.hpp    the library's whole interface: Detector, Event, State, Config
src/frontend.*    spectrum every 10 ms, three bands, onsets, envelopes
src/pll.*         the beat: a phase-locked loop (audio_dmx's, ported, + an integral term)
src/tactus.cpp    the detector: the network's kicks steer the beat; fusion into the four classes
src/mel.*         the trained network's input: log-mel, 64 bands every 5 ms, the level evened
src/hitnet.*      the trained network (kick, clap, hat, perc); hitnet_weights.cpp is GENERATED
                  by train/export.py (docs/training_notes.md, step 6)
src/ring.hpp      the fixed-size queues events are held in
src/wav.*         WAV reading                                   } the command's,
src/io.*          MP3/FLAC and live input, through miniaudio    } not the library's
src/spsc.hpp      the audio thread -> printing thread queue     }
src/main.cpp      the tactus command
tests/            test_detector (a groove), test_realtime (no allocation, buffers, stereo),
                  test_mel, test_hitnet (the network's input and the network on their own)
bench/            synth.py, score.py; out/ is gitignored
docs/plan.md      the design, the questions it answers, the phases
docs/training_notes.md  the network's training, step by step, as it happened
train/            the training pipeline (Python): labelling, training, export to C++
third_party/      miniaudio, vendored
```
