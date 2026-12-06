// tactus.cpp -- the detector: the frontend's onsets steer the beat, and the
// two are fused into classified events. See tactus.hpp.
#include "tactus.hpp"


#include "frontend.hpp"
#include "hitnet.hpp"
#include "mel.hpp"
#include "pll.hpp"
#include "ring.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>

namespace tactus {

namespace {

// onsets in different bands this close together are one hit (a kick and a
// hat that peak a frame apart)
constexpr double kMerge = 0.015;
// how near an onset must be to a kick the network heard to be named kick
constexpr double kKickNear = 0.020;
// a kick this near a beat (a fraction of one) after a breakdown is the drop
constexpr double kNearBeat = 0.15;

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

PhaseCheckConfig phase_from(const Config& c) {
  PhaseCheckConfig p;
  p.beats = static_cast<double>(c.phase_bars) * c.beats_per_bar;
  p.backbeat = c.backbeat_weight;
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

const char* marks_name(uint8_t marks) {
  static const std::array<std::string, 32> names = [] {
    const char* one[5] = {"bar", "phrase", "breakdown", "build", "drop"};
    std::array<std::string, 32> t;
    for (int m = 0; m < 32; ++m)
      for (int i = 0; i < 5; ++i)
        if (m & (1 << i)) t[m] += (t[m].empty() ? "" : "+") + std::string(one[i]);
    return t;
  }();
  return names[marks & 31].c_str();
}

const char* section_name(Section s) {
  switch (s) {
    case Section::None: return "none";
    case Section::Groove: return "groove";
    case Section::Breakdown: return "breakdown";
    case Section::Build: return "build";
    case Section::Drop: return "drop";
  }
  return "?";
}

namespace {
long floor_div(long a, long b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }
}  // namespace

// The section layer (plan.md, phase 3), fed every event as it goes out, in
// time order: counts each bar's kicks and hits, decides the section at each
// bar line (and the drop at its kick), and marks the beats. Its bar numbers
// are the detector's: beat `index` is beat mod(index - origin, bpb) of bar
// floor((index - origin) / bpb) + shift, and a drop moves origin and shift
// so its beat is "1" of a phrase.
struct Sections {
  const Config& cfg;
  long origin = 0;
  int shift = 0;

  Section section = Section::None, before_drop = Section::None;
  double since = 0, before_since = 0;
  bool have_bar = false;
  double bar_start = 0;
  int bar_kicks = 0, bar_hits = 0;
  int kickless = 0;          // bars in a row with no kick
  double first_kickless = 0;
  double missed = -1;        // the first beat with no kick since the last kick
  int quiet = 0;             // the breakdown's quietest bar's hits
  int drop_bars = -1;        // bars since the last drop mark (-1: none to check)
  double last_beat = -1e9;   // the last beat out
  long last_index = -1;      // and its number
  int kick_run = 0;          // beats in a row with a kick in them, to the last
  long run_start = -1;       // the first of them
  long drop_at = -1;         // a drop's beat not yet out: its bar line is the drop's

  // intensity: per beat of the last eight, a kick in it and how many hits
  int kicked[8] = {}, hits[8] = {}, at = 0, beat_kicks = 0, beat_hits = 0;
  float kick_peak = 2, hit_peak = 4, target = 0;
  double peak_time = 0;

  explicit Sections(const Config& c) : cfg(c) {}

  int bpb() const { return std::max(1, cfg.beats_per_bar); }
  int pb() const { return std::max(1, cfg.phrase_bars); }
  int in_bar(long i) const { return i < 0 ? -1 : static_cast<int>(((i - origin) % bpb() + bpb()) % bpb()); }
  int bar_of(long i) const { return i < 0 ? -1 : static_cast<int>(floor_div(i - origin, bpb())) + shift; }

  // beat `index` is "1" of a new phrase (and `e`, if it is that beat)
  void rebar(long index, Event& e) {
    int to = bar_of(index) + (in_bar(index) != 0 ? 1 : 0);
    to = (std::max(0, to) + pb() - 1) / pb() * pb();
    origin = index;
    shift = to;
    if (e.index == index) e.beat = 0, e.bar = to;
  }

  void see(Event& e) {
    const bool beat = e.kind != Kind::Onset;
    const bool kick = (e.hits & Kick) != 0;
    const bool hit = e.kind != Kind::Beat;
    const bool down = section == Section::Breakdown || section == Section::Build;
    // the drop: the kick back, on a beat. Or NEAR one, within kNearBeat of
    // the grid either side: the beat coasts through a breakdown with nothing
    // to steer it, and a tempo that moved before it leaves the grid a few
    // tens of ms out by the end -- more than a beat's claim -- so the first
    // kick back goes out as an onset (the bench: 39 ms, the drop dated a
    // beat late). The beat it is near is "1", the drop dated at the kick.
    // A 16th off the beat is not near: a build's kicks on the "a" stay
    // kicks. Off the beat (a grid that drifted through the breakdown on the
    // bass) only once it is in a third beat in a row -- a build brings
    // single kicks and pairs, and each must not drop -- and "1" is then the
    // first of them. On its own while the beat is let go (a breakdown long
    // enough for its confidence to run out)
    bool drop = false;
    long anchor = -1;
    if (kick && down) {
      const double gone = (e.time - last_beat) * std::max(1.0, e.bpm) / 60.0;  // beats since the last
      if (beat) drop = true, anchor = e.index;
      else if (e.time - last_beat > 2.0) drop = true;
      else if (last_index >= 0 && gone <= kNearBeat) drop = true, anchor = last_index;
      else if (last_index >= 0 && gone >= 1 - kNearBeat && gone <= 1 + kNearBeat) drop = true, anchor = last_index + 1;
      else if (kick_run >= 2 && beat_kicks == 0) drop = true, anchor = run_start;
      if (anchor > last_index) drop_at = anchor;  // its beat is still to come
    }
    if (beat) per_beat(e);
    if (anchor >= 0) rebar(anchor, e);
    if (beat) {
      if (e.beat == 0) {
        close_bar(e, drop || e.index == drop_at);
        if (e.index >= drop_at) drop_at = -1;
        e.marks |= Bar;
        if (e.bar % pb() == 0) e.marks |= Phrase;
      }
      last_beat = e.time;
      last_index = e.index;
      if (kick) missed = -1;
      else if (missed < 0) missed = e.time;
    }
    if (drop) {
      before_drop = section;
      before_since = since;
      const double bar_s = 60.0 * bpb() / std::max(1.0, e.bpm);
      section = e.time - before_since >= cfg.drop_after_bars * bar_s ? Section::Drop : Section::Groove;
      since = e.time;
      drop_bars = 0;
      kickless = 0;
      e.marks |= Drop;
      e.since = before_since;  // when the kick went out
    }
    if (e.marks & (Breakdown | Build)) e.since = since;
    if (kick) ++bar_kicks, ++beat_kicks, missed = -1;
    if (hit) ++bar_hits, ++beat_hits;
  }

  // at a bar line: the bar just ended decides what comes next
  void close_bar(Event& e, bool dropping) {
    const int kicks = bar_kicks, n = bar_hits;
    bar_kicks = bar_hits = 0;
    const double started = bar_start;
    bar_start = e.time;
    if (!have_bar) {  // the first bar line: what came before was part of a bar
      have_bar = true;
      return;
    }
    if (dropping) return;  // the drop decides on its own
    switch (section) {
      case Section::None:
        if (kicks >= 2) section = Section::Groove, since = started;
        break;
      case Section::Drop:
      case Section::Groove:
        if (drop_bars >= 0 && ++drop_bars == 1 && kicks < 2) {  // a lone kick, not the drop: back as it was
          section = before_drop;
          since = before_since;
          drop_bars = -1;
          break;
        }
        if (section == Section::Drop && drop_bars >= cfg.drop_bars) section = Section::Groove, since = e.time;
        if (kicks > 0) {
          kickless = 0;
          break;
        }
        if (kickless++ == 0) first_kickless = started;
        if (kickless >= std::max(1, cfg.breakdown_bars)) {
          section = Section::Breakdown;
          // from the beat the kick first went missing, if that was this
          // stretch's (not a beat let go long before)
          since = missed >= 0 && missed >= first_kickless - 60.0 * cfg.beats_per_bar / std::max(1.0, e.bpm)
                      ? std::min(missed, first_kickless)
                      : first_kickless;
          e.marks |= Breakdown;
          quiet = n;
          kickless = 0;
        }
        break;
      case Section::Breakdown:
        quiet = std::min(quiet, n);
        if (n >= std::max(quiet + cfg.build_more, static_cast<int>(std::ceil(quiet * cfg.build_ratio)))) {
          section = Section::Build;
          since = started;
          e.marks |= Build;
        }
        break;
      case Section::Build:
        break;
    }
  }

  // each beat closes the last one's stretch: a kick in it or not, and the
  // last eight beats' kicks and hits against their busiest
  void per_beat(const Event& e) {
    const double t = e.time;
    if (beat_kicks > 0) {
      if (kick_run++ == 0) run_start = last_index;
    } else {
      kick_run = 0;
    }
    kicked[at] = beat_kicks > 0;
    hits[at] = beat_hits;
    at = (at + 1) % 8;
    beat_kicks = beat_hits = 0;
    int k = 0, h = 0;
    for (int i = 0; i < 8; ++i) k += kicked[i], h += hits[i];
    const float fall = static_cast<float>(std::pow(0.9, std::max(0.0, t - peak_time) / 60.0));
    peak_time = t;
    kick_peak = std::max({kick_peak * fall, static_cast<float>(k), 2.0f});
    hit_peak = std::max({hit_peak * fall, static_cast<float>(h), 4.0f});
    target = 0.75f * k / kick_peak + 0.25f * h / hit_peak;
  }
};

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

  Sections sections;

  // the network (Config::steer Network): its input, the last kFrames mel
  // frames in a ring, and for its kick and clap the last two answers and
  // when it last heard one
  Mel mel;
  HitNet net;
  std::array<float, static_cast<size_t>(HitNet::kFrames) * Mel::kBands> heard{};
  float back2[2] = {0, 0}, back1[2] = {0, 0};
  // per output, the peak waiting out net_gap: a larger one within it takes
  // its place (as the training's peak picking keeps the larger), so a small
  // false peak just before a kick cannot shut the kick out
  struct Peak {
    double t = 0;
    float v = 0;
    bool open = false;
  } waiting[2];
  // the kicks it heard, by when each began, kept until an onset claims one
  // or they are a second old: what names an onset kick
  Ring<double, 16> net_kicks;
  // the phase check (Config::phase_check): the network's kicks and claps as
  // they steer, weighed once a bar
  PhaseCheck phase;
  long phase_checked = -1;  // the beat it last weighed on
  double newest = -1e300;  // when a hit the newest answer is about began

  explicit Impl(const Config& c)
      : cfg(c), frontend(c.sample_rate, pick_from(c)), pll(pll_from(c)), sections(cfg), mel(c.sample_rate),
        phase(phase_from(c)) {}

  // samples into the network's ear, `n` of them, the same the frontend took
  void listen(const float* left, const float* right, size_t n) {
    for (size_t at = 0; at < n;) {
      at += mel.feed(left + at, right ? right + at : nullptr, n - at);
      if (mel.ready()) hear();
    }
  }

  // a mel frame: the network's answers, and a kick or a clap where one
  // peaked a frame ago -- above net_threshold, at least as high as the frame
  // before and higher than this one, net_gap after the last. It answers
  // look_ms() after a hit began, so the hit is dated that much earlier; the
  // beat tracker takes a hit in the past (it matches it to the beat it was
  // nearest), so the lateness costs the beat nothing
  void hear() {
    constexpr int K = HitNet::kFrames, B = Mel::kBands;
    const long f = mel.frames() - 1;
    std::copy(mel.frame(), mel.frame() + B, heard.begin() + (f % K) * B);
    if (f < K - 1) return;
    const float* frames[K];
    for (int i = 0; i < K; ++i) frames[i] = heard.data() + ((f - (K - 1) + i) % K) * B;
    float p[HitNet::kOutputs];
    net.run(frames, p);
    newest = mel.time() - net.look_ms() / 1000.0 + cfg.net_shift;
    const double at_peak = newest - mel.hop() / cfg.sample_rate;  // the frame before
    const int which[2] = {HitNet::Kick, HitNet::Clap};
    for (int j = 0; j < 2; ++j) {
      Peak& w = waiting[j];
      const float a = back2[j], b = back1[j], c = p[which[j]];
      if (b >= cfg.net_threshold && b >= a && b > c) {
        // between frames: the top of the parabola through the three answers
        // (half a frame at most either way), so a kick's time does not step
        // in whole 5 ms frames. On 101 library tracks: 97.2 -> 97.3% of beats
        // right (Hood Rat 79 -> 88%). It does not cure the bench's drift
        // through a tempo ramp: that is the loop's lag (training_notes 6.4)
        const float curve = a - 2 * b + c;
        const double off = curve < 0 ? std::clamp(0.5 * (a - c) / curve, -0.5, 0.5) : 0.0;
        const double peak = at_peak + off * mel.hop() / cfg.sample_rate;
        if (w.open && peak - w.t < cfg.net_gap) {
          if (b > w.v) {  // the larger takes its place
            if (j == 0) unhear(w.t);
            w.t = peak;
            w.v = b;
            if (j == 0) hear_kick(peak);
          }
        } else {
          if (w.open) steer(j, w.t);
          w = {peak, b, true};
          if (j == 0) hear_kick(peak);
        }
      }
      // a peak that has waited out the gap steers the beat
      if (w.open && newest - w.t >= cfg.net_gap) {
        steer(j, w.t);
        w.open = false;
      }
      back2[j] = b;
      back1[j] = c;
    }
  }

  void steer(int j, double t) {
    pll.update(t, j == 0 ? 1.0 : cfg.clap_weight);
    if (j == 0) phase.kick(t);
    else phase.clap(t);
  }

  // a kick heard, for an onset to be named by; and one taken back
  void hear_kick(double t) {
    while (!net_kicks.empty() && (net_kicks.full() || net_kicks.front() < t - 1.0)) net_kicks.pop_front();
    net_kicks.push_back(t);
  }
  void unhear(double t) {
    for (size_t i = 0; i < net_kicks.size(); ++i)
      if (net_kicks.at(i) == t) net_kicks.at(i) = -1e300;
  }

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
  //
  // With the network (Config::steer Network), KICK is the network's instead
  // (heard_kick): on 42 library tracks it never heard, 93% of the answer
  // key's kicks named, 88% of its kicks real, where the physics named 14%,
  // 32% real (docs/training_notes.md, step 6.3).
  uint8_t name(const Held& h, bool net_kick) const {
    const Event& e = h.e;
    const float* lv = e.level;
    const float* fl = h.flat;
    const float dec_mid = std::max(0.0f, h.peak_db[1] - h.end_db[1]);
    const float dec_high = std::max(0.0f, h.peak_db[2] - h.end_db[2]);
    uint8_t hits = 0;
    if (cfg.steer == Config::Steer::Network ? net_kick
                                             : (e.bands & Low) && lv[0] >= cfg.kick_db && (fl[1] >= 0.5f || lv[0] >= -3.0f))
      hits |= Kick;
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

  // whether the network heard a kick begin within kKickNear of `t`, the
  // front onset's time: one it has -- each names one onset, the nearest
  // (none still held is nearer) -- or one it is hearing now: its newest
  // answer over the threshold, about a hit then, its peak not confirmed yet
  // (the hold, 40 ms, is only a few ms longer than the network takes)
  bool heard_kick(double t) {
    for (size_t i = 0; i < net_kicks.size(); ++i) {
      const double k = net_kicks.at(i), d = std::fabs(k - t);
      if (d > kKickNear) continue;
      bool nearer = false;
      for (size_t o = 1; o < onsets.size() && !nearer; ++o) nearer = std::fabs(onsets.at(o).e.time - k) < d;
      if (nearer) continue;
      net_kicks.at(i) = -1e300;  // claimed
      return true;
    }
    return back1[0] >= cfg.net_threshold && std::fabs(newest - t) <= kKickNear;
  }

  // an onset leaving the hold: its decay and its names
  Event finish(const Held& h) {
    Event e = h.e;
    for (int b = 0; b < 3; ++b) {
      e.decay[b] = std::max(0.0f, h.peak_db[b] - h.end_db[b]);
    }
    e.hits = name(h, cfg.steer == Config::Steer::Network && heard_kick(e.time));
    return e;
  }

  void on_frame() {
    const Frame& f = frontend.frame();
    const Onset& o = frontend.onset();

    if (o.bands) {
      // the onset steers the beat if it is in a band that may, and is a real
      // hit there: a faint one (a tail, a leak) a little off the grid would
      // otherwise unlock the tracker and swing it on the next real kick
      if (cfg.steer == Config::Steer::Onsets && (o.bands & cfg.pll_bands)) {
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
    // the phase check, on each bar's first beat once the loop is sure
    if (n > 0 && cfg.phase_check && cfg.steer == Config::Steer::Network && pll.sure()) {
      const long b = pll.beat_index();
      if (b != phase_checked && b % cfg.beats_per_bar == 0) {
        phase_checked = b;
        if (phase.wants_move(pll, f.time)) pll.shift_half();
      }
    }
    for (int i = 0; i < n; ++i) {
      const PllBeat& b = ticked[i];
      if (b.confidence < cfg.min_confidence) continue;
      Event e;
      e.kind = Kind::Beat;
      e.time = b.time;
      e.bpm = b.bpm;
      e.index = b.index;
      e.beat = sections.in_bar(b.index);
      e.bar = sections.bar_of(b.index);
      e.confidence = static_cast<float>(b.confidence);
      hold(beats, e);
    }

    horizon = f.time - cfg.delay;
    release();

    state.time = f.time;
    state.bpm = pll.bpm();
    const double phase = 1.0 - (pll.next_beat() - f.time) / pll.period();
    state.phase = std::clamp(phase, 0.0, std::nextafter(1.0, 0.0));
    state.beat = sections.in_bar(pll.beat_index());
    state.bar = sections.bar_of(pll.beat_index());
    state.phrase = state.bar < 0 ? -1 : state.bar / sections.pb();
    state.section = sections.section;
    state.section_since = sections.since;
    // a beat let go (a long breakdown) has nothing going on in it to count
    const float target = f.time - sections.last_beat > 4.0 ? 0.0f : sections.target;
    const float k = 1.0f - std::exp(-static_cast<float>(frontend.hop() / cfg.sample_rate));
    state.intensity += (target - state.intensity) * k;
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
        Event o = finish(onsets.front());
        sections.see(o);
        out[out_n++] = o;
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
      sections.see(beat);
      // a drop renumbered the bar: any beat still held follows it
      for (size_t i = 0; i < beats.size(); ++i) {
        beats.at(i).beat = sections.in_bar(beats.at(i).index);
        beats.at(i).bar = sections.bar_of(beats.at(i).index);
      }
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

bool Detector::load_net(const std::string& path, std::string& err) {
  HitNet net;
  if (!net.load(path, err)) return false;
  impl_->net = std::move(net);
  return true;
}

size_t Detector::process(const float* left, const float* right, size_t n, Event* out, size_t max) {
  Impl& d = *impl_;
  d.begin(out, max);
  d.release();  // anything due that did not fit last time
  while (n > 0) {
    const size_t taken = d.frontend.feed(left, right, n);
    if (d.cfg.steer == Config::Steer::Network) d.listen(left, right, taken);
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
