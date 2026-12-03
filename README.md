# tactus

A live beat and onset detector, in C++, for anything to build in: the
lights, the visuals, precession. From any audio it tells you, as it
happens:

- **beat**: the beat, with nothing hitting on it. A breakdown, or a
  breakbeat's empty beat.
- **onset**: something hit, off the beat.
- **beat+onset**: both, usually the kick on the beat.
- **neither**: no event.

It also keeps a continuous **state** (tempo, phase through the beat, each
band's level) for things that want a held value rather than a trigger.

The design, the reasoning and what comes next are in
**[docs/plan.md](docs/plan.md)**.

## Build

```
cmake -S tactus -B software/tactus/build -DCMAKE_BUILD_TYPE=Release
cmake --build software/tactus/build
ctest --test-dir software/tactus/build        # the detector on a groove; process() never allocates
```

This builds:

- `libtactus_core.a`, the library a program links. Plain C++17, and nothing
  else.
- `tactus`, the command. For live input and MP3/FLAC files it uses
  miniaudio, the copy already vendored in
  `software/precession/app/third_party/` (`TACTUS_MINIAUDIO_DIR`). Nothing is
  installed. Without miniaudio it reads WAV files only.

It builds on the Mac with Apple clang. MSVC on the laptop is not yet tried.

## In a program

```cpp
#include "tactus.hpp"

tactus::Config cfg;
cfg.sample_rate = 48000;
tactus::Detector det(cfg);                   // once, at startup

// in the audio callback, every block:
tactus::Event events[16];
size_t n = det.process(left, right, frames, events, 16);
for (size_t i = 0; i < n; ++i) { /* events[i].kind, .time, .strength, .bands ... */ }
float pulse = 1.0f - static_cast<float>(det.state().phase);   // a held value
```

`process()` never allocates, locks or waits, so it is safe on the audio
thread. A test proves it. Events that don't fit in the buffer you pass come
out on the next call, in order. Pass `right = nullptr` for mono. Read
`state()` on the same thread, and copy it out to show it elsewhere.

## Run

```
software/tactus/build/tactus file some.wav            # events, one JSON line each (WAV, MP3, FLAC)
software/tactus/build/tactus file some.wav --state    # + the state every 10 ms
software/tactus/build/tactus live --list              # input devices
software/tactus/build/tactus live --device clarett --channels 1,2 [--state]
software/tactus/build/tactus live --from some.wav     # a file in real time, through the live path
```

`live` runs the detector on the audio thread, exactly as a program would.
It must run from the desktop's own terminal, and the Mac asks for
microphone permission the first time. It says so if the input is silent,
and refuses if no audio system answers.

```json
{"t":10.3293,"kind":"beat+onset","bpm":122.12,"beat":1,"strength":1.000,"bands":"low+mid+high","conf":1.000}
{"t":10.4593,"kind":"onset","bpm":122.10,"beat":-1,"strength":0.262,"bands":"high","conf":1.000}
{"t":10.8300,"kind":"state","bpm":122.10,"phase":0.041,"beat":2,"conf":0.992,"locked":true,"env":[0.219,0.283,0.166],"flux":[3.346,1.042,0.835]}
{"t":100.2304,"kind":"beat","bpm":123.94,"beat":1,"strength":0.000,"bands":"","conf":0.904}
```

| field | meaning |
|---|---|
| `t` | seconds from the start: the grid's time for a bare beat, the hit's otherwise |
| `kind` | `beat`, `onset`, `beat+onset` (or `state`) |
| `beat` | position in the bar, 0-3. Which one is "1" is not known yet (plan: the network) |
| `strength` | 0-1, how big the hit was against the band's biggest of the last minute |
| `bands` | where it hit: `low` (kick, bass), `mid` (clap, snare, rim), `high` (hats) |
| `conf` | the beat tracker's confidence. Beats under 0.25 are not released |
| `phase` | 0-1 through the current beat, 0 on it. Use it for anything held |
| `env` | low, mid, high level, 0-1 for −60..0 dBFS |

Events come out **40 ms after they happen**, already classified. A beat is
predicted, but whether a hit lands on it is only known a moment later.
Options: `--bpm 118:132`, `--delay`, `--tolerance`, `--shift`,
`--sensitivity`, `--floor`, `--decay`.

## The bench

```
.venv/bin/python software/tactus/bench/synth.py                       # writes software/tactus/bench/out/set.wav + set.json
.venv/bin/python software/tactus/bench/score.py software/tactus/bench/out/set.wav [-- tactus options]
```

`synth.py` makes a labelled synthetic DJ-set excerpt. It has five sections,
and the tempo ramps and bumps the way a set does:

- intro;
- groove, with offbeat bass;
- breakdown, with no kick and only off-beat hits;
- drop;
- breakbeat, with an empty beat 3.

`score.py` runs the binary over it and scores beats, the four classes,
onsets and tempo, for the whole set and for each section. Its output is
gitignored and comes out the same every run, so regenerate it rather than
keep it.

## Layout

```
src/tactus.hpp    the library's whole interface: Detector, Event, State, Config
src/frontend.*    spectrum every 10 ms, three bands, onsets, envelopes
src/pll.*         the beat: a phase-locked loop (audio_dmx's, ported, + an integral term)
src/tactus.cpp    the detector: onsets steer the beat; fusion into the four classes
src/ring.hpp      the fixed-size queues events are held in
src/wav.*         WAV reading                                   } the command's,
src/io.*          MP3/FLAC and live input, through miniaudio    } not the library's
src/spsc.hpp      the audio thread -> printing thread queue     }
src/main.cpp      the tactus command
tests/            test_detector (a groove), test_realtime (no allocation, buffers, stereo)
bench/            synth.py, score.py; out/ is gitignored
docs/plan.md      the design, the questions it answers, the phases
```
