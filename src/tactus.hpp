// tactus.hpp -- the beat and onset detector, as a library any program links.
//
// Feed it audio, stereo or mono, in blocks of any size -- from inside an
// audio callback if you like: it never allocates or waits. It hands back
// events, each one of three kinds -- a beat with nothing on it, an onset off
// the beat, or a beat and an onset together -- and keeps a continuous state
// (tempo, phase through the beat, band envelopes) for anything that wants a
// held value rather than a trigger. The fourth case, neither, is the absence
// of an event.
//
// A beat is a PREDICTION: a phase-locked loop over the low band's onsets
// (pll.hpp) knows when the next one is due, and keeps time through a
// breakdown with no hits at all. An onset is a DETECTION, known only a frame
// or two after it happens. So whether a beat has an onset on it cannot be
// known at the beat itself; every event is held back by a fixed `delay` and
// released in time order, already classified (docs/plan.md, "Fusion").
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace tactus {

enum class Kind : uint8_t { Beat, Onset, BeatOnset };
const char* kind_name(Kind k);  // "beat", "onset", "beat+onset"

// the bands an onset was heard in, a bit each: low is the kick (and the
// bass), mid the clap, snare and rim, high the hats
enum Band : uint8_t { Low = 1, Mid = 2, High = 4 };
const char* bands_name(uint8_t bands);  // "low+high", "" for none

// What a hit was, by name: the user's six (2026-12-04). Bits, as one hit can
// be several -- a clap and a snare are often layered, a hat often lands on a
// kick. Perc is every other percussive hit: rims, toms, shakers, glitches.
// A hit with none (0) is something else: the bassline, a stab, a chord.
// Named by the physics of the hit for now (Detector, "names"); a trained
// classifier is to fill the same names later (plan.md, phase 6).
enum Hit : uint8_t { Kick = 1, Clap = 2, Snare = 4, Hat = 8, OpenHat = 16, Perc = 32 };
const char* hits_name(uint8_t hits);  // "kick+hat", "" for none

struct Event {
  Kind kind = Kind::Beat;
  double time = 0;       // s from the stream's first sample: the grid's for a
                         // bare beat, the hit's for an onset or beat+onset
  double bpm = 0;        // the tempo at the time
  int beat = -1;         // position in the bar, 0.., for a beat; -1 for an onset
  float strength = 0;    // 0..1, the onset's; 0 for a bare beat
  uint8_t bands = 0;     // Band bits of the onset; 0 for a bare beat
  float confidence = 0;  // the beat tracker's, 0..1
  // how LOUD each band -- low, mid, high -- got over the hit's first `delay`,
  // in dB against that band's loudest (Config::level_fall): 0 as loud as the
  // loudest kicks, -6 half as loud; -60 for a bare beat. Strength says how
  // sudden a hit was against the last minute's; level says how loud it was
  // against the track. A kick is near 0 in the low band, the bassline
  // between kicks far below (a median 30 dB down on test_104), where strength
  // cannot tell them apart: in a breakdown the bass's rises become the
  // biggest of the minute, and with sidechain compression the bass swells
  // back between the kicks. The user's call, 2026-12-04
  float level[3] = {-60, -60, -60};
  uint8_t hits = 0;      // Hit bits: what it was, by name; 0 for a bare beat
  // where the hit sits in frequency, Hz: the centre of the power that
  // arrived in the bands it fired in, on a log scale, each octave weighted
  // alike -- on the bench a kick ~85, a snare ~200, a rim ~570, a hat
  // ~10000. One number for a glitch to mangle a picture by. 0 for a bare
  // beat
  float centre = 0;
  // how far each band fell, dB, from the hit's peak to the end of its hold:
  // a click falls far, a ringing or open hit hardly at all
  float decay[3] = {0, 0, 0};
};

struct State {
  double time = 0;       // s, just after the newest sample seen
  double bpm = 0;
  double phase = 0;      // 0..1 through the current beat, 0 on it
  int beat = -1;         // the current beat's position in the bar
  float confidence = 0;
  bool locked = false;
  float envelope[3] = {0, 0, 0};  // low, mid, high: level, 0..1 (-60..0 dBFS)
  float flux[3] = {0, 0, 0};      // low, mid, high: how much each rose this frame
};

struct Config {
  double sample_rate = 48000;

  // the beat tracker: the tempo range it may move in, and how a DJ set
  // behaves -- 118-132 covers the 120-130 of the music it is for
  double bpm_min = 118, bpm_max = 132;
  int beats_per_bar = 4;
  float confidence_decay = 0.008f;  // per beat with no onset to steer it:
                                    // ~23 bars from sure to the release floor
  float min_confidence = 0.25f;     // beats less sure than this are not released
  uint8_t pll_bands = Low;          // which bands' onsets steer the beat
  float min_steer = 0.15f;          // ...and how strong one must be to

  // fusion: how far an onset may sit from a beat and still be ON it, and how
  // long every event is held so that is known when it is released; delay
  // must cover tolerance plus the onset's own detection latency. On the bench
  // (2026-12-03) 40 ms lost nothing, 35 ms 0.3% of hit beats, 30 ms 3%
  double tolerance = 0.025;
  double delay = 0.040;

  // onset picking, per band: a peak in the band's spectral flux above
  // `floor` + `sensitivity` x its mean over the last half second
  float sensitivity = 1.5f;
  float floor = 0.08f;
  double min_gap = 0.060;        // s between two onsets in one band
  float silence = -50.0f;        // dBFS a band must be above to have an onset
  double onset_shift = 0.0;      // s added to every onset's time (calibration)

  // the yardstick of Event::level: each band's loudest, falling this many dB
  // a minute -- slow, as the loudest kicks of a track hardly change
  float level_fall = 3.0f;

  // names: a kick is a low hit within kick_db of the loudest
  float kick_db = -6.0f;
};

class Detector {
 public:
  explicit Detector(const Config& c = Config());
  ~Detector();
  Detector(const Detector&) = delete;
  Detector& operator=(const Detector&) = delete;

  // Takes `n` samples -- stereo, or mono with `right` null -- and writes the
  // events they release to `out`, at most `max`, returning how many. Events
  // that do not fit stay held and come out, in order, on the next call. Never
  // allocates, locks or waits: safe inside an audio callback. The beat is
  // tracked on the mid signal, (left + right) / 2.
  size_t process(const float* left, const float* right, size_t n, Event* out, size_t max);
  size_t process(const float* mono, size_t n, Event* out, size_t max) {
    return process(mono, nullptr, n, out, max);
  }
  // end of the stream: releases what is still held, as many as fit; call
  // until it returns 0
  size_t flush(Event* out, size_t max);

  // the same, appending to a vector: for offline work, as a vector allocates
  void process(const float* left, const float* right, size_t n, std::vector<Event>& out);
  void process(const float* mono, size_t n, std::vector<Event>& out) { process(mono, nullptr, n, out); }
  void flush(std::vector<Event>& out);

  // the state after the newest frame; read it on the thread that calls
  // process() (to show it elsewhere, copy it out from there)
  const State& state() const;
  const Config& config() const;
  int hop() const;     // samples per analysis frame (10 ms)
  int window() const;  // samples each frame looks at
  // events lost because more were held back at once than the queues hold
  // (64 beats, 64 onsets): 0 in any music, but counted rather than silent
  size_t dropped() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace tactus
