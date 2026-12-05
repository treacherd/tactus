// mel.cpp -- see mel.hpp.
#include "mel.hpp"

#include "frontend.hpp"  // fft()

#include <algorithm>
#include <cmath>

namespace tactus {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kRefRate = 44100;    // the rate the network was trained at
constexpr int kRefWindow = 1024;      // its window, samples
constexpr double kFmin = 30, kFmax = 16000;
constexpr double kPriorDb = -10.6;    // where the level starts: the pilot's median track, dBFS RMS
constexpr double kShortSeconds = 3;   // the last few seconds' power, which the level follows...
constexpr double kRiseSeconds = 10;   // ...up, with this time constant...
constexpr double kFallDbPerMin = 2;   // ...and down by at most this
constexpr double kSilence = 1e-6;     // mean square below which a stretch is not counted (-60 dBFS)
constexpr double kTargetPower = 0.01; // RMS 0.1, as the training's
constexpr double kFloor = 1e-10;      // added before the log, as the training's

// Slaney's mel scale, as librosa's (htk=False): linear to 1 kHz, then log
double hz_to_mel(double f) {
  const double f_sp = 200.0 / 3, min_log_hz = 1000, min_log_mel = min_log_hz / f_sp, logstep = std::log(6.4) / 27;
  return f >= min_log_hz ? min_log_mel + std::log(f / min_log_hz) / logstep : f / f_sp;
}
double mel_to_hz(double m) {
  const double f_sp = 200.0 / 3, min_log_hz = 1000, min_log_mel = min_log_hz / f_sp, logstep = std::log(6.4) / 27;
  return m >= min_log_mel ? min_log_hz * std::exp(logstep * (m - min_log_mel)) : f_sp * m;
}

int periodic_sum_window(int n, std::vector<float>* out, double* sumsq) {
  if (out) out->resize(static_cast<size_t>(n));
  double s2 = 0;
  for (int i = 0; i < n; ++i) {
    const double w = 0.5 - 0.5 * std::cos(2 * kPi * i / n);  // periodic Hann, as librosa's
    if (out) (*out)[static_cast<size_t>(i)] = static_cast<float>(w);
    s2 += w * w;
  }
  *sumsq = s2;
  return n;
}

}  // namespace

Mel::Mel(double sample_rate) : rate_(sample_rate) {
  hop_ = static_cast<int>(rate_ / 200);  // 220 at 44.1 kHz, 240 at 48
  window_ = static_cast<int>(std::lround(kRefWindow * rate_ / kRefRate));
  nfft_ = 1;
  while (nfft_ < window_) nfft_ <<= 1;
  double sumsq = 0, ref_sumsq = 0;
  periodic_sum_window(window_, &hann_, &sumsq);
  periodic_sum_window(kRefWindow, nullptr, &ref_sumsq);
  scale_ = static_cast<float>((kRefWindow * ref_sumsq) / (nfft_ * sumsq));

  const double dt = hop_ / rate_;
  short_ = std::pow(10.0, kPriorDb / 10);
  level_db_ = kPriorDb;
  a_short_ = 1 - std::exp(-dt / kShortSeconds);
  a_rise_ = 1 - std::exp(-dt / kRiseSeconds);
  fall_ = kFallDbPerMin / 60 * dt;
  ring_.assign(static_cast<size_t>(window_), 0.0f);
  next_end_ = window_;
  fft_.resize(static_cast<size_t>(nfft_));
  power_.assign(static_cast<size_t>(nfft_ / 2 + 1), 0.0f);
  out_.assign(kBands, 0.0f);

  // the filters, as librosa.filters.mel(norm="slaney"): triangles between
  // kBands + 2 points evenly spaced in mel, each scaled to unit area in Hz
  std::vector<double> edge(kBands + 2);
  const double m0 = hz_to_mel(kFmin), m1 = hz_to_mel(kFmax);
  for (int i = 0; i < kBands + 2; ++i) edge[static_cast<size_t>(i)] = mel_to_hz(m0 + (m1 - m0) * i / (kBands + 1));
  const int bins = nfft_ / 2 + 1;
  for (int b = 0; b < kBands; ++b) {
    const double f0 = edge[static_cast<size_t>(b)], f1 = edge[static_cast<size_t>(b + 1)],
                 f2 = edge[static_cast<size_t>(b + 2)];
    const double norm = 2.0 / (f2 - f0);
    int first = -1, last = -1;
    const size_t at = weights_.size();
    for (int k = 0; k < bins; ++k) {
      const double f = k * rate_ / nfft_;
      const double w = std::max(0.0, std::min((f - f0) / (f1 - f0), (f2 - f) / (f2 - f1)));
      if (w <= 0) {
        if (first >= 0) break;
        continue;
      }
      if (first < 0) first = k;
      last = k;
      weights_.push_back(static_cast<float>(w * norm));
    }
    if (first < 0) first = last = 0, weights_.push_back(0.0f);  // a band narrower than a bin: silent, as librosa's
    lo_.push_back(first);
    hi_.push_back(last + 1);
    at_.push_back(static_cast<int>(at));
  }
}

double Mel::time() const { return static_cast<double>(next_end_ - hop_) / rate_; }

float Mel::level_db() const { return static_cast<float>(level_db_); }

size_t Mel::feed(const float* left, const float* right, size_t n) {
  ready_ = false;
  const size_t take = static_cast<size_t>(std::min<long long>(static_cast<long long>(n), next_end_ - count_));
  for (size_t i = 0; i < take; ++i) {
    const float x = right ? 0.5f * (left[i] + right[i]) : left[i];
    ring_[ring_at_] = x;
    ring_at_ = ring_at_ + 1 == ring_.size() ? 0 : ring_at_ + 1;
    new_sumsq_ += static_cast<double>(x) * x;
  }
  new_count_ += static_cast<long long>(take);
  count_ += static_cast<long long>(take);
  if (count_ == next_end_) {
    analyse();
    next_end_ += hop_;
    ready_ = true;
  }
  return take;
}

void Mel::analyse() {
  // the level: the last few seconds' power (the samples since the last
  // frame, unless silent), followed up quickly and down slowly
  const double ms = new_count_ ? new_sumsq_ / static_cast<double>(new_count_) : 0;
  new_sumsq_ = 0;
  new_count_ = 0;
  if (ms >= kSilence) short_ += (ms - short_) * a_short_;
  const double s_db = 10 * std::log10(short_);
  level_db_ = s_db > level_db_ ? level_db_ + (s_db - level_db_) * a_rise_ : std::max(s_db, level_db_ - fall_);
  const float gain = static_cast<float>(kTargetPower / std::pow(10.0, level_db_ / 10)) * scale_;

  // the window's samples, oldest first, into the FFT (zero-padded)
  for (int i = 0; i < window_; ++i) {
    const size_t j = (ring_at_ + static_cast<size_t>(i)) % ring_.size();
    fft_[static_cast<size_t>(i)] = {ring_[j] * hann_[static_cast<size_t>(i)], 0.0f};
  }
  for (int i = window_; i < nfft_; ++i) fft_[static_cast<size_t>(i)] = {0.0f, 0.0f};
  fft(fft_);
  for (size_t k = 0; k < power_.size(); ++k) power_[k] = std::norm(fft_[k]);

  for (int b = 0; b < kBands; ++b) {
    const float* w = weights_.data() + at_[static_cast<size_t>(b)];
    double e = 0;
    for (int k = lo_[static_cast<size_t>(b)]; k < hi_[static_cast<size_t>(b)]; ++k) e += *w++ * power_[static_cast<size_t>(k)];
    out_[static_cast<size_t>(b)] = static_cast<float>(10 * std::log10(gain * e + kFloor));
  }
  ++frames_;
}

}  // namespace tactus
