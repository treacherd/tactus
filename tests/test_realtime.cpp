// test_realtime.cpp -- what a program running tactus in its audio callback
// relies on:
//
//   1. process() never allocates memory (counted by replacing operator new
//      for this test binary)
//   2. an output buffer too small for what is due loses nothing: the rest
//      comes out, in order, on later calls
//   3. stereo in is the same as its mid, (left + right) / 2, in mono
#include "tactus.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <random>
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

constexpr double kRate = 48000, kBpm = 125, kPi = 3.14159265358979323846;
int failures = 0;

void check(bool ok, const char* what) {
  std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++failures;
}

// a minute of groove: a centred kick on the beat, a hat hard left on the offbeat
void groove(std::vector<float>& left, std::vector<float>& right) {
  const double beat = 60.0 / kBpm;
  const size_t n = static_cast<size_t>(60 * kRate);
  left.assign(n, 0.0f);
  right.assign(n, 0.0f);
  std::mt19937 rng(3);
  std::normal_distribution<float> noise(0, 1);
  for (double t = 0; t < 59; t += beat) {
    const size_t k = static_cast<size_t>(t * kRate);
    double phase = 0;
    for (size_t i = 0; i < static_cast<size_t>(0.25 * kRate) && k + i < n; ++i) {
      const double s = i / kRate;
      phase += 2 * kPi * (50 + 110 * std::exp(-s / 0.03)) / kRate;
      const float v = static_cast<float>(0.7 * std::sin(phase) * std::exp(-s / 0.1) * std::min(1.0, (0.25 - s) / 0.01));
      left[k + i] += v;
      right[k + i] += v;
    }
    const size_t h = static_cast<size_t>((t + beat / 2) * kRate);
    float last = 0;
    for (size_t i = 0; i < static_cast<size_t>(0.05 * kRate) && h + i < n; ++i) {
      const float x = noise(rng);
      left[h + i] += static_cast<float>(0.2 * (x - last) * std::exp(-(i / kRate) / 0.012));
      last = x;
    }
  }
}

std::vector<tactus::Event> run(const float* l, const float* r, size_t n, size_t block, size_t max) {
  tactus::Detector d;
  std::vector<tactus::Event> all;
  std::vector<tactus::Event> buf(max);
  for (size_t at = 0; at < n; at += block) {
    const size_t k = std::min(block, n - at);
    const size_t got = d.process(l + at, r ? r + at : nullptr, k, buf.data(), max);
    all.insert(all.end(), buf.begin(), buf.begin() + static_cast<long>(got));
  }
  while (const size_t got = d.flush(buf.data(), max)) all.insert(all.end(), buf.begin(), buf.begin() + static_cast<long>(got));
  return all;
}

bool same(const std::vector<tactus::Event>& a, const std::vector<tactus::Event>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (a[i].kind != b[i].kind || a[i].time != b[i].time || a[i].bands != b[i].bands) return false;
  return true;
}

}  // namespace

int main() {
  std::vector<float> left, right;
  groove(left, right);
  const size_t n = left.size();

  // 1. no allocation once running, in a callback's small blocks
  {
    tactus::Detector d;
    tactus::Event out[64];
    size_t events = 0;
    const size_t warm = static_cast<size_t>(kRate);  // the first second, uncounted
    for (size_t at = 0; at < n; at += 128) {
      if (at >= warm) counting = true;
      events += d.process(left.data() + at, right.data() + at, std::min<size_t>(128, n - at), out, 64);
    }
    counting = false;
    std::printf("%ld allocations in %zu calls of process(), %zu events\n", allocations.load(), (n - warm) / 128,
                events);
    check(allocations.load() == 0, "process() never allocates");
    check(events > 100, "and it still finds the music");
  }

  // 2. a buffer of one: nothing lost, nothing reordered
  {
    const auto roomy = run(left.data(), right.data(), n, 256, 64);
    const auto tight = run(left.data(), right.data(), n, 256, 1);
    check(!roomy.empty() && same(roomy, tight), "an output buffer of 1 gives the same events as one of 64");
  }

  // 3. stereo is its mid
  {
    std::vector<float> mid(n);
    for (size_t i = 0; i < n; ++i) mid[i] = 0.5f * (left[i] + right[i]);
    const auto stereo = run(left.data(), right.data(), n, 256, 64);
    const auto mono = run(mid.data(), nullptr, n, 256, 64);
    check(same(stereo, mono), "stereo in gives what its mid gives in mono");
  }
  return failures ? 1 : 0;
}
