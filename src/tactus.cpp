// tactus.cpp -- the detector: the frontend's onsets steer the beat, and the
// two are fused into classified events. See tactus.hpp.
#include "tactus.hpp"

#include "frontend.hpp"
#include "pll.hpp"
#include "ring.hpp"

#include <algorithm>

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

struct Detector::Impl {
  Config cfg;
  Frontend frontend;
  Pll pll;
  State state;
  Ring<Event, 64> beats, onsets;  // held back until released
  PllBeat ticked[8];
  size_t dropped = 0;
  double horizon = -1e300;        // everything at or before it may go out

  // where release() writes during one process() or flush() call
  Event* out = nullptr;
  size_t out_max = 0, out_n = 0;

  explicit Impl(const Config& c) : cfg(c), frontend(c.sample_rate, pick_from(c)), pll(pll_from(c)) {}

  void hold(Ring<Event, 64>& ring, const Event& e) {
    if (!ring.push_back(e)) ++dropped;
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
      if (!onsets.empty() && o.time - onsets.back().time <= kMerge) {
        Event& last = onsets.back();
        last.bands |= o.bands;
        last.strength = std::max(last.strength, o.max_strength());
      } else {
        Event e;
        e.kind = Kind::Onset;
        e.time = o.time;
        e.bpm = pll.bpm();
        e.strength = o.max_strength();
        e.bands = o.bands;
        e.confidence = static_cast<float>(pll.confidence());
        hold(onsets, e);
      }
    }

    // each held onset takes the loudest each band got over its first
    // `delay` -- the time it is held anyway, so measuring costs no latency
    for (size_t i = 0; i < onsets.size(); ++i) {
      Event& e = onsets.at(i);
      if (f.time > e.time + cfg.delay) continue;
      for (int b = 0; b < 3; ++b) e.level[b] = std::max(e.level[b], f.level[b]);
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
      if (!onsets.empty() && (beats.empty() || onsets.front().time < beats.front().time - cfg.tolerance)) {
        if (onsets.front().time > horizon) return;
        out[out_n++] = onsets.front();
        onsets.pop_front();
        continue;
      }
      if (beats.front().time > horizon) return;

      Event beat = beats.front();
      beats.pop_front();
      bool claimed = false;
      float strongest = -1;
      while (!onsets.empty() && onsets.front().time <= beat.time + cfg.tolerance) {
        const Event& o = onsets.front();
        if (o.strength > strongest) {
          strongest = o.strength;
          beat.time = o.time;  // the hit's time, not the grid's
        }
        beat.strength = std::max(beat.strength, o.strength);
        for (int b = 0; b < 3; ++b) beat.level[b] = std::max(beat.level[b], o.level[b]);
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
