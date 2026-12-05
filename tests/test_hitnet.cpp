// test_hitnet.cpp -- the trained network (hitnet.hpp) on its own, as a
// program running it on the audio thread relies on (train/export.py checks
// its answers against PyTorch's on real tracks):
//
//   1. the built-in weights are there and are this network's shape
//   2. a kick, in silence, makes the kick output rise once it has been heard
//      for look_ms(), and silence alone does not
//   3. the same frames give the same answers, run after run
//   4. a file that is not a network is refused, and the weights stay
//   5. run() never allocates (counted by replacing operator new)
#include "hitnet.hpp"
#include "mel.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <string>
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

constexpr double kRate = 44100, kPi = 3.14159265358979323846;
int failures = 0;

void check(bool ok, const char* what) {
  std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++failures;
}

// kicks on the beat at 125 bpm over a soft noise floor: a sine falling from
// 160 to 50 Hz, as test_detector's
std::vector<float> kicks(double seconds, std::vector<double>& at) {
  std::vector<float> x(static_cast<size_t>(seconds * kRate));
  unsigned s = 7;
  for (float& v : x) {
    s = s * 1664525u + 1013904223u;
    v = static_cast<float>((s >> 8) / 16777216.0 - 0.5) * 0.002f;
  }
  for (double t = 1.0; t < seconds - 0.5; t += 0.48) {
    at.push_back(t);
    const size_t k = static_cast<size_t>(t * kRate);
    double phase = 0;
    for (size_t i = 0; i < static_cast<size_t>(0.25 * kRate) && k + i < x.size(); ++i) {
      const double u = i / kRate;
      phase += 2 * kPi * (50 + 110 * std::exp(-u / 0.03)) / kRate;
      x[k + i] += static_cast<float>(0.8 * std::sin(phase) * std::exp(-u / 0.12) * std::min(1.0, (0.25 - u) / 0.01));
    }
  }
  return x;
}

// the kick output for every frame
std::vector<float> kick_output(tactus::HitNet& net, const std::vector<float>& x, bool count_allocations) {
  constexpr int K = tactus::HitNet::kFrames, B = tactus::Mel::kBands;
  tactus::Mel mel(kRate);
  std::vector<float> ring(static_cast<size_t>(K) * B), out;
  out.reserve(x.size() / static_cast<size_t>(mel.hop()) + 1);
  const float* frames[K];
  float answer[tactus::HitNet::kOutputs];
  for (size_t at = 0; at < x.size();) {
    at += mel.feed(x.data() + at, nullptr, x.size() - at);
    if (!mel.ready()) continue;
    const long f = mel.frames() - 1;
    std::copy(mel.frame(), mel.frame() + B, ring.begin() + (f % K) * B);
    float kick = 0;
    if (f >= K - 1) {
      for (int i = 0; i < K; ++i) frames[i] = ring.data() + ((f - (K - 1) + i) % K) * B;
      if (count_allocations) counting = true;
      net.run(frames, answer);
      counting = false;
      kick = answer[tactus::HitNet::Kick];
    }
    out.push_back(kick);
  }
  return out;
}

}  // namespace

int main() {
  tactus::HitNet net;
  check(net.ok(), "the built-in network loads");
  std::printf("      it answers %.0f ms after a hit starts\n", net.look_ms());

  std::vector<double> at;
  const std::vector<float> x = kicks(10, at);
  const std::vector<float> p = kick_output(net, x, false);
  // a kick at t is heard look_ms later by the frame ending then: frame index
  // (t + look) * rate - window) / hop, give or take a frame
  tactus::Mel mel(kRate);
  int heard = 0, quiet = 0, quiet_frames = 0;
  for (double t : at) {
    const long e = std::lround(((t + net.look_ms() / 1000) * kRate - mel.window()) / mel.hop());
    float best = 0;
    for (long i = e - 2; i <= e + 2; ++i) best = std::max(best, p[static_cast<size_t>(i)]);
    heard += best > 0.5f;
  }
  for (size_t i = 0; i < static_cast<size_t>((0.9 * kRate - mel.window()) / mel.hop()); ++i) {
    if (i >= static_cast<size_t>(tactus::HitNet::kFrames)) {
      ++quiet_frames;
      quiet += p[i] > 0.5f;
    }
  }
  std::printf("      kicks heard %d of %zu; frames of the quiet first 0.9 s called kick: %d of %d\n", heard, at.size(),
              quiet, quiet_frames);
  check(heard >= static_cast<int>(at.size()) - 1, "a kick in quiet makes the kick output rise, look_ms() after it");
  check(quiet == 0, "quiet alone is no kick");

  check(kick_output(net, x, false) == p, "the same audio gives the same answers");

  std::string err;
  const char* bad = "test_hitnet_not_a_network.bin";
  if (std::FILE* f = std::fopen(bad, "wb")) {
    std::fputs("not a network", f);
    std::fclose(f);
  }
  const bool refused = !net.load(bad, err);
  std::remove(bad);
  std::printf("      %s\n", err.c_str());
  check(refused && net.ok() && kick_output(net, x, false) == p, "a file that is not a network is refused; the weights stay");

  allocations = 0;
  kick_output(net, x, true);
  std::printf("      allocations in run(): %ld\n", allocations.load());
  check(allocations == 0, "run() never allocates");

  std::printf("%s\n", failures ? "FAILED" : "all passed");
  return failures ? 1 : 0;
}
