// test_mel.cpp -- the network's input (mel.hpp), on its own: what the
// trained network relies on, checked without Python (train/frontend.py
// checks it against the training's numbers on real tracks):
//
//   1. a tone lands in the band that holds its frequency
//   2. the same tone reads the same at 44.1 and 48 kHz: its power over all
//      bands within 0.1 dB, its band within 0.5 dB (the bands either side
//      differ more: a pure tone falls on bins of different widths)
//   3. the frames do not depend on the block sizes it is fed in
//   4. the frame count and times are the training's: frame i covers samples
//      [i*hop, i*hop + window)
//   5. feed() never allocates (counted by replacing operator new)
#include "mel.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>

namespace {
std::atomic<bool> counting{false};
std::atomic<long> allocations{0};
}  // namespace

void* operator new(std::size_t n) {
  if (counting.load(std::memory_order_relaxed)) allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

constexpr double kPi = 3.14159265358979323846;
int failures = 0;

void check(bool ok, const char* what) {
  std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++failures;
}

std::vector<float> tone(double rate, double hz, double seconds, double amp) {
  std::vector<float> x(static_cast<size_t>(seconds * rate));
  for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(amp * std::sin(2 * kPi * hz * i / rate));
  return x;
}

// every frame, feeding `x` in blocks of the sizes in `blocks`, round and round
std::vector<std::vector<float>> run(double rate, const std::vector<float>& x, const std::vector<size_t>& blocks,
                                    bool count_allocations = false) {
  tactus::Mel mel(rate);
  std::vector<std::vector<float>> frames;
  frames.reserve(x.size() / static_cast<size_t>(mel.hop()) + 1);
  std::vector<float> one(tactus::Mel::kBands);
  size_t at = 0, b = 0;
  while (at < x.size()) {
    const size_t n = std::min(blocks[b++ % blocks.size()], x.size() - at);
    for (size_t used = 0; used < n;) {
      if (count_allocations) counting = true;
      used += mel.feed(x.data() + at + used, nullptr, n - used);
      counting = false;
      if (mel.ready()) frames.emplace_back(mel.frame(), mel.frame() + tactus::Mel::kBands);
    }
    at += n;
  }
  return frames;
}

int loudest(const std::vector<float>& f) {
  return static_cast<int>(std::max_element(f.begin(), f.end()) - f.begin());
}

}  // namespace

int main() {
  const std::vector<size_t> whole = {1u << 30};
  // 1. a 1 kHz tone: on the training's mel scale (64 bands, 30 Hz-16 kHz,
  //    Slaney) band 16 runs 931-1045 Hz
  const auto f44 = run(44100, tone(44100, 1000, 2, 0.3), whole);
  const int peak = loudest(f44.back());
  check(peak == 16, "a 1 kHz tone lands in band 16 (931-1045 Hz)");
  const auto low = run(44100, tone(44100, 60, 2, 0.3), whole);
  check(loudest(low.back()) <= 1, "a 60 Hz tone lands in band 0-1");

  // 2. the same tone at 48 kHz
  const auto f48 = run(48000, tone(48000, 1000, 2, 0.3), whole);
  auto total = [](const std::vector<float>& f) {
    double e = 0;
    for (float v : f) e += std::pow(10.0, v / 10);
    return 10 * std::log10(e);
  };
  const double apart_total = std::fabs(total(f48.back()) - total(f44.back()));
  const double apart_peak = std::fabs(f48.back()[peak] - f44.back()[peak]);
  std::printf("      1 kHz, 44.1 against 48 kHz: all bands %.3f dB apart, its band %.3f dB\n", apart_total, apart_peak);
  check(apart_total < 0.1 && apart_peak < 0.5, "the same tone reads the same at 44.1 and 48 kHz");

  // 3. odd block sizes against the whole at once
  std::vector<float> noise(static_cast<size_t>(3 * 44100));
  unsigned s = 1;
  for (float& v : noise) {
    s = s * 1664525u + 1013904223u;
    v = static_cast<float>((s >> 8) / 16777216.0 - 0.5) * 0.4f;
  }
  const auto a = run(44100, noise, whole);
  const auto b = run(44100, noise, {1, 7, 220, 333, 64, 4096});
  bool same = a.size() == b.size();
  for (size_t i = 0; same && i < a.size(); ++i) same = a[i] == b[i];
  check(same, "the frames do not depend on the block sizes");

  // 4. frame count: 1 + (n - window) / hop, as the training's
  tactus::Mel m44(44100), m48(48000);
  check(m44.hop() == 220 && m44.window() == 1024 && m44.fft_size() == 1024, "44.1 kHz: hop 220, window 1024, fft 1024");
  check(m48.hop() == 240 && m48.window() == 1115 && m48.fft_size() == 2048, "48 kHz: hop 240, window 1115, fft 2048");
  check(a.size() == 1 + (noise.size() - 1024) / 220, "frame i covers [i*hop, i*hop + window)");

  // 5. no allocation in feed(), however it is fed
  allocations = 0;
  run(44100, noise, {1, 7, 220, 333, 64, 4096}, true);
  std::printf("      allocations in feed(): %ld\n", allocations.load());
  check(allocations == 0, "feed() never allocates");

  std::printf("%s\n", failures ? "FAILED" : "all passed");
  return failures ? 1 : 0;
}
