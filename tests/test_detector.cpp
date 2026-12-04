// test_detector.cpp -- the detector against a groove made here, so the test
// needs no files: 124 bpm, a kick on every beat with hats on the offbeats,
// then four bars of hats alone (a breakdown), then the kick again.
//
// What must hold: the beat locks to the grid and holds through the
// breakdown; a kicked beat comes out as beat+onset with the low band, an
// empty one as a bare beat, and an offbeat hat as an onset in the high band.
#include "tactus.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

constexpr double kRate = 48000, kBpm = 124, kPi = 3.14159265358979323846;
constexpr int kBars = 24, kBreakFrom = 12, kBreakTo = 16;  // bars 12-15 have no kick

int failures = 0;

void check(bool ok, const char* what) {
  std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++failures;
}

void add(std::vector<float>& x, const std::vector<float>& hit, double at) {
  const size_t start = static_cast<size_t>(std::lround(at * kRate));
  for (size_t i = 0; i < hit.size() && start + i < x.size(); ++i) x[start + i] += hit[i];
}

}  // namespace

int main() {
  const double beat = 60.0 / kBpm;
  std::vector<float> x(static_cast<size_t>((kBars * 4 + 2) * beat * kRate), 0.0f);

  std::vector<float> kick(static_cast<size_t>(0.3 * kRate));
  double phase = 0;
  for (size_t i = 0; i < kick.size(); ++i) {
    const double t = i / kRate;
    phase += 2 * kPi * (50 + 110 * std::exp(-t / 0.03)) / kRate;
    const double fade = std::min(1.0, (kick.size() - i) / (0.02 * kRate));  // no click at its end
    kick[i] = static_cast<float>(0.8 * std::sin(phase) * std::exp(-t / 0.12) * fade);
  }
  std::mt19937 rng(7);
  std::normal_distribution<float> noise(0, 1);
  std::vector<float> hat(static_cast<size_t>(0.06 * kRate));
  float last = 0;
  for (size_t i = 0; i < hat.size(); ++i) {
    const float n = noise(rng);
    hat[i] = static_cast<float>(0.15 * (n - last) * std::exp(-(i / kRate) / 0.015));
    last = n;
  }

  for (int b = 0; b < kBars * 4; ++b) {
    const int bar = b / 4;
    if (bar < kBreakFrom || bar >= kBreakTo) add(x, kick, b * beat);
    add(x, hat, (b + 0.5) * beat);
  }

  tactus::Detector d;
  std::vector<tactus::Event> events;
  for (size_t at = 0; at < x.size(); at += 256) d.process(x.data() + at, std::min<size_t>(256, x.size() - at), events);
  d.flush(events);

  // judge from bar 4 on: the first bars are the tracker finding the tempo
  int kicked = 0, kicked_right = 0, empty = 0, empty_right = 0, hats = 0, hats_right = 0;
  float kick_low_min = 0, hat_low_max = -60;  // Event::level, the low band's
  int kicks_named = 0, hats_named = 0;         // Event::hits
  double worst = 0;
  const bool verbose = std::getenv("TACTUS_VERBOSE") != nullptr;
  for (const tactus::Event& e : events) {
    if (verbose)
      std::printf("%8.3f %-10s beat %5.2f  off %+6.1f ms  %s  conf %.2f bpm %.2f\n", e.time, tactus::kind_name(e.kind),
                  e.time / beat, (e.time / beat - std::round(e.time / beat)) * beat * 1000, tactus::bands_name(e.bands),
                  e.confidence, e.bpm);
    if (e.time < 4 * 4 * beat) continue;
    const double pos = e.time / beat;
    const double off = (pos - std::round(pos)) * beat;
    const bool on_beat = std::fabs(off) < 0.03;
    const bool on_half = std::fabs((pos - std::floor(pos) - 0.5) * beat) < 0.03;
    const int bar = static_cast<int>(std::round(pos)) / 4;
    const bool in_break = bar >= kBreakFrom && bar < kBreakTo;
    if (e.kind != tactus::Kind::Onset) {
      worst = std::max(worst, std::fabs(off));
      if (in_break) {
        ++empty;
        empty_right += on_beat && e.kind == tactus::Kind::Beat;
      } else {
        ++kicked;
        kicked_right += on_beat && e.kind == tactus::Kind::BeatOnset && (e.bands & tactus::Low);
        if (e.kind == tactus::Kind::BeatOnset) kick_low_min = std::min(kick_low_min, e.level[0]);
        kicks_named += on_beat && (e.hits & tactus::Kick);
      }
    } else if (on_half) {
      ++hats;
      hats_right += (e.bands & tactus::High) != 0;
      hats_named += (e.hits & (tactus::Hat | tactus::OpenHat)) && !(e.hits & tactus::Kick);
      // after the breakdown the kick's tail still rings under the hat
      if (!in_break) hat_low_max = std::max(hat_low_max, e.level[0]);
    }
  }
  const int expected_kicked = (kBars - 4 - (kBreakTo - kBreakFrom)) * 4;
  const int expected_empty = (kBreakTo - kBreakFrom) * 4;
  const int expected_hats = (kBars - 4) * 4;

  std::printf("kicked beats %d/%d right, empty beats %d/%d right, hats %d/%d high, worst beat %.1f ms, %.2f bpm\n",
              kicked_right, expected_kicked, empty_right, expected_empty, hats_right, expected_hats, worst * 1000,
              d.state().bpm);
  check(kicked_right >= expected_kicked - 2, "a kick on the beat is beat+onset, low band");
  check(empty_right >= expected_empty - 1, "the breakdown's beats come out bare, on the grid");
  check(hats_right >= expected_hats - 4, "an offbeat hat is an onset, high band");
  check(worst < 0.03, "every beat within 30 ms of the grid");
  check(std::fabs(d.state().bpm - kBpm) < 0.5, "the tempo is 124 within half a bpm");
  std::printf("low level: kicks %.1f dB at the quietest, offbeat hats %.1f dB at the loudest\n", kick_low_min, hat_low_max);
  check(kick_low_min > -3, "every kick's low level within 3 dB of the loudest");
  check(hat_low_max < kick_low_min - 10, "an offbeat hat's low level well under the kicks'");
  std::printf("names: %d/%d kicks named kick, %d/%d offbeat hats named a hat\n", kicks_named, expected_kicked,
              hats_named, expected_hats);
  check(kicks_named >= expected_kicked - 2, "a kick is named kick");
  check(hats_named >= expected_hats - 4, "an offbeat hat is named a hat, and not a kick");
  return failures ? 1 : 0;
}
