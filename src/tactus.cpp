// tactus.cpp -- the detector: the frontend's onsets steer the beat, and the
// two are fused into classified events. See tactus.hpp.
#include "tactus.hpp"

#include "frontend.hpp"
#include "pll.hpp"
#include "ring.hpp"

#include <algorithm>
#include <array>
#include <string>

namespace tactus {

namespace {

// onsets in different bands this close together are one hit (a kick and a
// hat that peak a frame apart)
constexpr double kMerge = 0.015;

OnsetPick pick_from(const Config& c) {
  OnsetPick p;
  p.sensitivity = c.sensitivity;
  p.floor = c.floor;
  p.min_gap = c.min_gap;
  p.shift = c.onset_shift;
  p.silence = c.silence;
  p.level_fall = c.level_fall;
  return p;
}

PllConfig pll_from(const Config& c) {
  PllConfig p;
  p.bpm_min = c.bpm_min;
  p.bpm_max = c.bpm_max;
  p.beats_per_bar = c.beats_per_bar;
  p.confidence_decay = c.confidence_decay;
  return p;
}

}  // namespace

const char* kind_name(Kind k) {
  switch (k) {
    case Kind::Beat: return "beat";
    case Kind::Onset: return "onset";
    case Kind::BeatOnset: return "beat+onset";
  }
  return "?";
}

const char* bands_name(uint8_t bands) {
  static const char* names[8] = {"", "low", "mid", "low+mid", "high", "low+high", "mid+high", "low+mid+high"};
  return names[bands & 7];
}

const char* hits_name(uint8_t hits) {
  static const std::array<std::string, 64> names = [] {
    const char* one[6] = {"kick", "clap", "snare", "hat", "ohat", "perc"};
    std::array<std::string, 64> t;
    for (int h = 0; h < 64; ++h)
      for (int i = 0; i < 6; ++i)
        if (h & (1 << i)) t[h] += (t[h].empty() ? "" : "+") + std::string(one[i]);
    return t;
  }();
  return names[hits & 63].c_str();
}

// an onset while it is held: the event, and what its name is read from
struct Held {
  Event e;
  float strength[3] = {0, 0, 0};  // per band
  float centre[3] = {0, 0, 0};    // Hz, where in each band it rose
  float flat[3] = {0, 0, 0};      // how noise-like its rise was, per band
  float peak_db[3] = {-120, -120, -120}, end_db[3] = {-120, -120, -120};
};

struct Detector::Impl {
  Config cfg;
  Frontend frontend;
  Pll pll;
  State state;
  Ring<Event, 64> beats;  // held back until released
  Ring<Held, 64> onsets;
  PllBeat ticked[8];
  size_t dropped = 0;
  double horizon = -1e300;        // everything at or before it may go out

  // where release() writes during one process() or flush() call
  Event* out = nullptr;
  size_t out_max = 0, out_n = 0;

  explicit Impl(const Config& c) : cfg(c), frontend(c.sample_rate, pick_from(c)), pll(pll_from(c)) {}

  template <class T>
  void hold(Ring<T, 64>& ring, const T& e) {
    if (!ring.push_back(e)) ++dropped;
  }

  // The names, from the physics of the hit: a stand-in, rough on purpose
  // (the user: "it doesn't need to be exact"), until a trained classifier
  // fills the same names (plan.md, phase 6). Read on the bench's labelled
  // kit (bench/synth.py) and test_104, 2026-12-04 -- plan.md, "Hit names":
  // - KICK: a low hit within kick_db of the band's loudest, with an attack
  //   that rose as noise across the mids (a bass note's rises as a tone) --
  //   or one right up at the loudest (within 3 dB), whatever its attack.
  // - CLAP and SNARE, together (physics cannot tell them apart; they are
  //   often layered anyway): a BRIGHT hit (rising around 2 kHz or above)
  //   prominent in the mids and the highs, that does not vanish like a
  //   click -- test_104's backbeat, on 92% and 87% of alternate beats and
  //   3% of the others; or a prominent mid hit that rose as NOISE and goes
  //   on ringing (the bench's long clap and snare). A kick's click is noise
  //   too, but gone at once.
  // - HAT and OPEN HAT: a hit in the highs, louder there than in the mids
  //   (unless a kick owns the mids); an open hat rings through the hold, a
  //   closed one falls 4-25 dB (more than that is a click). Not asked to
  //   rise as noise: a closed hat landing in an open one's ring rises in
  //   only some bins, and tones up there are rare.
  // - PERC: what is left that is percussive: a mid or high hit, not a pure
  //   tone, falling fast, and not faint. Stabs and chords are tonal and
  //   ring, the bassline is low: they get no name.
  uint8_t name(const Held& h) const {
    const Event& e = h.e;
    const float* lv = e.level;
    const float* fl = h.flat;
    const float dec_mid = std::max(0.0f, h.peak_db[1] - h.end_db[1]);
    const float dec_high = std::max(0.0f, h.peak_db[2] - h.end_db[2]);
    uint8_t hits = 0;
    if ((e.bands & Low) && lv[0] >= cfg.kick_db && (fl[1] >= 0.5f || lv[0] >= -3.0f)) hits |= Kick;
    const bool kick = hits & Kick;
    const bool bright = h.centre[1] >= 2000.0f && lv[1] >= -8.0f && lv[2] >= -11.0f && dec_high <= 8.0f;
    const bool ringing_noise = fl[1] >= 0.8f && lv[1] >= -12.0f && dec_high <= 4.0f;
    if ((e.bands & Mid) && (bright || ringing_noise)) hits |= Clap | Snare;
    const bool clapsnare = hits & Clap;
    if ((e.bands & High) && !clapsnare && (kick || lv[2] >= lv[1] + 6.0f)) {
      if (dec_high < 4.0f && !kick)
        hits |= OpenHat;
      else if (dec_high >= 4.0f && dec_high <= 25.0f)
        hits |= Hat;
    }
    if (!hits && (e.bands & (Mid | High)) && fl[1] >= 0.3f && (dec_mid >= 3.0f || dec_high >= 4.0f) &&
        std::max(lv[1], lv[2]) >= -25.0f)
      hits |= Perc;
    return hits;
  }

  // an onset leaving the hold: its decay and its names
  Event finish(const Held& h) const {
    Event e = h.e;
    for (int b = 0; b < 3; ++b) {
      e.decay[b] = std::max(0.0f, h.peak_db[b] - h.end_db[b]);
    }
    e.hits = name(h);
    return e;
  }

  void on_frame() {
    const Frame& f = frontend.frame();
    const Onset& o = frontend.onset();

    if (o.bands) {
      // the onset steers the beat if it is in a band that may, and is a real
      // hit there: a faint one (a tail, a leak) a little off the grid would
      // otherwise unlock the tracker and swing it on the next real kick
      if (o.bands & cfg.pll_bands) {
        float s = 0;
        for (int b = 0; b < 3; ++b)
          if (cfg.pll_bands & (1u << b)) s = std::max(s, o.strength[b]);
        if (s >= cfg.min_steer) pll.update(o.time, s);
      }
      if (!onsets.empty() && o.time - onsets.back().e.time <= kMerge) {
        Held& last = onsets.back();
        if (o.max_strength() > last.e.strength) last.e.centre = o.whole;
        last.e.bands |= o.bands;
        last.e.strength = std::max(last.e.strength, o.max_strength());
        for (int b = 0; b < 3; ++b) {
          if (o.strength[b] > last.strength[b]) {
            last.strength[b] = o.strength[b];
            last.centre[b] = o.centre[b];
            last.flat[b] = o.flat[b];
          }
          last.peak_db[b] = std::max(last.peak_db[b], o.db[b]);
        }
      } else {
        Held h;
        h.e.kind = Kind::Onset;
        h.e.time = o.time;
        h.e.bpm = pll.bpm();
        h.e.strength = o.max_strength();
        h.e.bands = o.bands;
        h.e.confidence = static_cast<float>(pll.confidence());
        h.e.centre = o.whole;
        for (int b = 0; b < 3; ++b) {
          h.strength[b] = o.strength[b];
          h.centre[b] = o.centre[b];
          h.flat[b] = o.flat[b];
          h.peak_db[b] = h.end_db[b] = o.db[b];
        }
        hold(onsets, h);
      }
    }

    // each held onset takes the loudest each band got over its first
    // `delay` -- the time it is held anyway, so measuring costs no latency
    for (size_t i = 0; i < onsets.size(); ++i) {
      Held& h = onsets.at(i);
      if (f.time > h.e.time + cfg.delay) continue;
      for (int b = 0; b < 3; ++b) {
        h.e.level[b] = std::max(h.e.level[b], f.level[b]);
        h.peak_db[b] = std::max(h.peak_db[b], f.db[b]);
        h.end_db[b] = f.db[b];
      }
    }

    const int n = pll.tick(f.time, ticked, 8);
    for (int i = 0; i < n; ++i) {
      const PllBeat& b = ticked[i];
      if (b.confidence < cfg.min_confidence) continue;
      Event e;
      e.kind = Kind::Beat;
      e.time = b.time;
      e.bpm = b.bpm;
      e.beat = b.in_bar;
      e.confidence = static_cast<float>(b.confidence);
      hold(beats, e);
    }

    horizon = f.time - cfg.delay;
    release();

    state.time = f.time;
    state.bpm = pll.bpm();
    const double phase = 1.0 - (pll.next_beat() - f.time) / pll.period();
    state.phase = std::clamp(phase, 0.0, std::nextafter(1.0, 0.0));
    state.beat = pll.beat_in_bar();
    state.confidence = static_cast<float>(pll.confidence());
    state.locked = pll.locked();
    for (int b = 0; b < 3; ++b) {
      state.envelope[b] = f.envelope[b];
      state.flux[b] = f.flux[b];
    }
  }

  // releases, in time order, everything at or before the horizon, while
  // there is room in `out`. A beat claims the onsets within `tolerance`
  // either side of it and goes out as beat+onset; an onset with no beat that
  // near goes out alone. Nothing at or before the horizon can still change:
  // its onsets were detected by now (delay covers tolerance plus detection
  // latency), and beats are known before they happen.
  void release() {
    while (out_n < out_max && (!beats.empty() || !onsets.empty())) {
      // an onset clear of any beat goes out alone
      if (!onsets.empty() && (beats.empty() || onsets.front().e.time < beats.front().time - cfg.tolerance)) {
        if (onsets.front().e.time > horizon) return;
        out[out_n++] = finish(onsets.front());
        onsets.pop_front();
        continue;
      }
      if (beats.front().time > horizon) return;

      Event beat = beats.front();
      beats.pop_front();
      bool claimed = false;
      float strongest = -1;
      while (!onsets.empty() && onsets.front().e.time <= beat.time + cfg.tolerance) {
        const Event o = finish(onsets.front());
        if (o.strength > strongest) {
          strongest = o.strength;
          beat.time = o.time;  // the hit's time, not the grid's
          beat.centre = o.centre;
          for (int b = 0; b < 3; ++b) beat.decay[b] = o.decay[b];
        }
        beat.strength = std::max(beat.strength, o.strength);
        for (int b = 0; b < 3; ++b) beat.level[b] = std::max(beat.level[b], o.level[b]);
        beat.hits |= o.hits;
        beat.bands |= o.bands;
        claimed = true;
        onsets.pop_front();
      }
      if (claimed) beat.kind = Kind::BeatOnset;
      out[out_n++] = beat;
    }
  }

  void begin(Event* o, size_t max) {
    out = o;
    out_max = max;
    out_n = 0;
  }
};

Detector::Detector(const Config& c) : impl_(new Impl(c)) {}
Detector::~Detector() = default;

size_t Detector::process(const float* left, const float* right, size_t n, Event* out, size_t max) {
  Impl& d = *impl_;
  d.begin(out, max);
  d.release();  // anything due that did not fit last time
  while (n > 0) {
    const size_t taken = d.frontend.feed(left, right, n);
    left += taken;
    if (right) right += taken;
    n -= taken;
    if (d.frontend.ready()) d.on_frame();
  }
  return d.out_n;
}

size_t Detector::flush(Event* out, size_t max) {
  Impl& d = *impl_;
  d.begin(out, max);
  d.horizon = 1e300;
  d.release();
  return d.out_n;
}

void Detector::process(const float* left, const float* right, size_t n, std::vector<Event>& out) {
  // a frame at a time, so a fixed buffer is always enough
  Event buf[64];
  const size_t step = static_cast<size_t>(hop());
  for (size_t at = 0; at < n; at += step) {
    const size_t k = std::min(step, n - at);
    const size_t got = process(left + at, right ? right + at : nullptr, k, buf, 64);
    out.insert(out.end(), buf, buf + got);
  }
}

void Detector::flush(std::vector<Event>& out) {
  Event buf[64];
  while (const size_t got = flush(buf, 64)) out.insert(out.end(), buf, buf + got);
}

const State& Detector::state() const { return impl_->state; }
const Config& Detector::config() const { return impl_->cfg; }
int Detector::hop() const { return impl_->frontend.hop(); }
int Detector::window() const { return impl_->frontend.window(); }
size_t Detector::dropped() const { return impl_->dropped; }

}  // namespace tactus
