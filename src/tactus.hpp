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
// A beat is a PREDICTION: a phase-locked loop (pll.hpp) steered by the
// kicks a trained network hears (hitnet.hpp; Config::steer) knows when the
// next one is due, and keeps time through a
// breakdown with no hits at all. An onset is a DETECTION, known only a frame
// or two after it happens. So whether a beat has an onset on it cannot be
// known at the beat itself; every event is held back by a fixed `delay` and
// released in time order, already classified (docs/plan.md, "Fusion").
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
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
// Kick is named by the trained network (hitnet.hpp), with Config::steer
// Network; the rest still by the physics of the hit (Detector, "names"), as
// kick is with Onsets.
enum Hit : uint8_t { Kick = 1, Clap = 2, Snare = 4, Hat = 8, OpenHat = 16, Perc = 32 };
const char* hits_name(uint8_t hits);  // "kick+hat", "" for none

// The section layer (plan.md, phase 3): what starts on a beat, a bit each.
// Bar on its "1"; Phrase on every eighth bar's (house changes on 8 and 16
// bars), counted from the last drop; Breakdown once the kick has been out a
// whole bar; Build when a breakdown fills up (a bar with clearly more hits
// than its quietest); Drop on the kick's return -- the beat it lands on
// becomes "1", and starts a phrase.
enum Mark : uint8_t { Bar = 1, Phrase = 2, Breakdown = 4, Build = 8, Drop = 16 };
const char* marks_name(uint8_t marks);  // "bar+phrase+drop", "" for none

// where the music is: None (no kick heard yet), Groove (the kick in),
// Breakdown (the kick out), Build (a breakdown filling up), Drop (the
// phrase after the kick's return from a breakdown of a few bars or more;
// then the groove again)
enum class Section : uint8_t { None, Groove, Breakdown, Build, Drop };
const char* section_name(Section s);  // "none", "groove" ...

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

  // the section layer, on a beat (bare or with an onset): its number since
  // the stream began, the bar it is in (a phrase every Config::phrase_bars
  // from the last drop), and what starts on it (Mark bits). -1, -1, 0 on an
  // onset -- but for a drop heard while no beats go out (a breakdown long
  // enough for the beat to be let go): marked on the kick itself
  long index = -1;
  int bar = -1;
  uint8_t marks = 0;
  // for a Breakdown or Build mark, when that section began -- a breakdown
  // at the first beat with no kick, a bar before it was known; for a Drop,
  // when the kick went out, so time - since is how long it was gone: a bar
  // or two before a phrase (minimal house's kick drops), or a breakdown
  double since = 0;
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

  // the section layer, as of the last event out
  int bar = -1;            // the bar the beat is in (Event::bar's count)
  int phrase = -1;         // and the phrase: bar / Config::phrase_bars
  Section section = Section::None;
  double section_since = 0;  // s, when it began (Event::since)
  // 0..1: how much is going on -- the kick's presence over the last two
  // bars, with the hits' count, each against the busiest stretch heard
  // (falling 10% a minute), eased over a second: ~1 in the groove, low in a
  // breakdown, rising through a build
  float intensity = 0;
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

  // what steers the beat (docs/training_notes.md, step 6.3):
  // - Network: the trained network's hits (hitnet.hpp), heard every 5 ms
  //   alongside the onsets -- each kick a full vote, each clap clap_weight
  //   of one: enough to settle a broken kick pattern (as many kicks on the
  //   "&" as on the beat), too little to move the beat in a breakdown of
  //   claps alone. On the pilot, a tracker steered so put the beat right
  //   99% of the time and on the offbeat 0%.
  // - Onsets: as before step 6, the onsets of the bands in pll_bands. In a
  //   full mix the low band's include the bassline, and the beat often sat
  //   half a beat late (the pilot: 45% right, 21% on the offbeat).
  enum class Steer : uint8_t { Network, Onsets };
  Steer steer = Steer::Network;
  float net_threshold = 0.5f;  // a hit where the network's answer peaks above this
  float clap_weight = 0.25f;
  double net_gap = 0.100;      // s between two of the network's kicks (or claps)
  double net_shift = 0.0018;   // s added to the network's hit times: on the pilot its kicks
                               // came 1.8 ms before the answer key's (sd 2.4 ms)
  // the phase check (Network only; pll.hpp, PhaseCheck; training_notes
  // 6.7): once a bar, the last phase_bars bars' kicks (a vote each) and
  // backbeat claps (backbeat_weight votes: a clap with another two beats
  // away and none one beat away) weighed on the beat against the "&"; on
  // twice the evidence, and 8 votes, the beat moves half a beat. It undoes a
  // loop that locked half a beat out on a broken kick pattern. OFF by
  // default (2026-12-06): on the held-out library it put the four flipped
  // tracks right and moved as many right ones wrong -- 98% of beats right
  // without it, 96% with it
  bool phase_check = false;
  int phase_bars = 8;
  float backbeat_weight = 2.0f;
  uint8_t pll_bands = Low;     // Onsets: which bands' onsets steer the beat
  float min_steer = 0.15f;     // ...and how strong one must be to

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

  // sections: whole bars with no kick that make a breakdown; how many more
  // hits than its quietest bar a breakdown's bar needs to be a build (both:
  // build_ratio times as many, and build_more more); bars in a phrase; bars
  // the kick must have been out for its return to be a Drop section (a
  // shorter kick drop is marked Drop and goes back to the groove), and bars
  // the drop lasts before it is the groove again
  int breakdown_bars = 1;
  float build_ratio = 1.8f;
  int build_more = 3;
  int phrase_bars = 8;
  float drop_after_bars = 3;
  int drop_bars = 8;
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
  // the network's weights from a file (train/export.py's .bin, as
  // HitNet::load reads) instead of the built-in ones: to try a newly trained
  // network without rebuilding. Before the first process(): it allocates.
  // False, and the built-in network kept, if the file will not load
  bool load_net(const std::string& path, std::string& err);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace tactus
