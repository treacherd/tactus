// test_phase.cpp -- the phase check (pll.hpp, PhaseCheck) on hits made here:
// the beat loop and the check driven as the detector drives them, a hit at a
// time, the check weighed on each bar's first beat once the loop is sure (Pll::sure).
//
// What must hold:
// - a loop locked half a beat out on a broken kick pattern (as many kicks
//   on the "&" as on the beat), with claps on 2 and 4, is moved onto the
//   beat, once, and stays there;
// - a loop on the beat of four to the floor with claps on 2 and 4 never moves;
// - nor does one whose track has a clap-like sound on every "&" (one beat
//   apart: not a backbeat), with the kick on the beat;
// - with the kicks alone on that broken pattern, the check cannot choose and
//   leaves the loop where it is.
#include "pll.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

constexpr double kBpm = 124, kBeat = 60.0 / kBpm;

int failures = 0;

void check(bool ok, const char* what) {
  std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++failures;
}

struct Hit {
  double t;
  bool kick;
};

// where the loop's grid sits against the true one, in beats: 0 on the beat,
// 1/2 on the "&"
double offset(const tactus::Pll& pll) {
  const double q = pll.next_beat() / kBeat;
  return std::fabs(q - std::floor(q + 0.5));
}

struct Run {
  int moves = 0;
  double offset_at_end = 0;
};

// the hits in time order through the loop and the check, as the detector
// takes them: the loop ticked up to each hit, the check weighed on a bar's
// first beat, then the hit steers (a kick a full vote, a clap a quarter)
Run run(std::vector<Hit> hits) {
  std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) { return a.t < b.t; });
  tactus::Pll pll;
  tactus::PhaseCheck phase;
  tactus::PllBeat ticked[8];
  long checked = -1;
  Run r;
  for (const Hit& h : hits) {
    if (pll.tick(h.t, ticked, 8) > 0 && pll.sure()) {
      const long b = pll.beat_index();
      if (b != checked && b % 4 == 0) {
        checked = b;
        if (phase.wants_move(pll, h.t)) pll.shift_half(), ++r.moves;
      }
    }
    pll.update(h.t, h.kick ? 1.0 : 0.25);
    if (h.kick) phase.kick(h.t);
    else phase.clap(h.t);
  }
  r.offset_at_end = offset(pll);
  return r;
}

// `bars` bars from bar `from`, a hit at each of `at` (beats into the bar)
void bars(std::vector<Hit>& hits, int from, int bars, std::initializer_list<double> at, bool kick) {
  for (int b = from; b < from + bars; ++b)
    for (double x : at) hits.push_back({(b * 4 + x) * kBeat + 1.0, kick});
}

}  // namespace

int main() {
  // 1. Kicks on the "&" for 8 bars: the loop locks there. Then a broken
  // pattern (kicks on 1, the "&" of 2, 3, the "&" of 4) with claps on 2 and 4
  // for 24 bars: the claps say where the beat is
  {
    std::vector<Hit> hits;
    bars(hits, 0, 8, {0.5, 1.5, 2.5, 3.5}, true);
    bars(hits, 8, 24, {0, 1.5, 2, 3.5}, true);
    bars(hits, 8, 24, {1, 3}, false);
    const Run r = run(hits);
    std::printf("  broken kicks, claps on 2 and 4: %d move(s), ends %.2f beat out\n", r.moves, r.offset_at_end);
    check(r.moves == 1, "a loop half a beat out on a broken kick pattern is moved once");
    check(r.offset_at_end < 0.1, "...and ends on the beat");
  }
  // 2. Four to the floor with claps on 2 and 4: the loop is right all along
  {
    std::vector<Hit> hits;
    bars(hits, 0, 32, {0, 1, 2, 3}, true);
    bars(hits, 0, 32, {1, 3}, false);
    const Run r = run(hits);
    check(r.moves == 0 && r.offset_at_end < 0.1, "four to the floor with claps on 2 and 4: never moved");
  }
  // 3. Kicks on the beat, a clap-like sound on every "&": one beat apart, so
  // never a backbeat, and the loop stays
  {
    std::vector<Hit> hits;
    bars(hits, 0, 32, {0, 1, 2, 3}, true);
    bars(hits, 0, 32, {0.5, 1.5, 2.5, 3.5}, false);
    const Run r = run(hits);
    check(r.moves == 0 && r.offset_at_end < 0.1, "a \"clap\" on every \"&\": never moved");
  }
  // 4. The broken pattern of 1 with no claps: the kicks split evenly, the
  // check cannot choose, and the loop stays where it locked (on the "&")
  {
    std::vector<Hit> hits;
    bars(hits, 0, 8, {0.5, 1.5, 2.5, 3.5}, true);
    bars(hits, 8, 24, {0, 1.5, 2, 3.5}, true);
    const Run r = run(hits);
    check(r.moves == 0 && r.offset_at_end > 0.4, "broken kicks alone: undecided, left where it locked");
  }
  // 5. shift_half: the next beat a beat and a half after the last, never sooner
  {
    tactus::Pll pll;
    tactus::PllBeat ticked[8];
    for (int i = 0; i < 16; ++i) {
      pll.tick(1.0 + i * kBeat, ticked, 8);
      pll.update(1.0 + i * kBeat, 1.0);
    }
    pll.tick(1.0 + 15.2 * kBeat, ticked, 8);
    const double before = pll.next_beat();
    pll.shift_half();
    check(std::fabs(pll.next_beat() - before - pll.period() / 2) < 1e-9, "shift_half moves the next beat half a beat later");
  }
  std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
  return failures ? 1 : 0;
}
