// frontend.cpp -- see frontend.hpp.
#include "frontend.hpp"

#include <algorithm>
#include <cmath>

namespace tactus {

namespace {

constexpr double kPi = 3.14159265358979323846;
// band edges, Hz: the kick and bass / the clap, snare and rim / the hats
constexpr double kEdges[4] = {30, 150, 4000, 16000};
constexpr float kLogGain = 10000;          // log1p(kLogGain * magnitude)
constexpr double kRecent = 0.5;          // s of flux the threshold averages
constexpr double kEnvelopeRelease = 0.1; // s for the envelope to fall by 1/e
constexpr double kPeakRelease = 60;      // s for a band's onset reference to fall by 1/e

}  // namespace

float Onset::max_strength() const {
  return std::max(strength[0], std::max(strength[1], strength[2]));
}

Frontend::Frontend(double sample_rate, const OnsetPick& pick) : rate_(sample_rate), pick_(pick) {
  hop_ = static_cast<int>(std::lround(rate_ / 100));
  window_ = 1;
  while (window_ < 0.021 * rate_) window_ <<= 1;

  hann_.resize(window_);
  double sum = 0;
  for (int i = 0; i < window_; ++i) {
    hann_[i] = static_cast<float>(0.5 - 0.5 * std::cos(2 * kPi * i / window_));
    sum += hann_[i];
  }
  mag_scale_ = static_cast<float>(2.0 / sum);  // a full-scale sine reads 1

  history_.assign(window_, 0.0f);
  incoming_.assign(hop_, 0.0f);
  fft_.resize(window_);
  log_mag_.assign(window_ / 2 + 1, 0.0f);
  prev_log_mag_ = log_mag_;
  mag_ = log_mag_;
  prev_mag_ = log_mag_;

  const double nyquist = rate_ / 2;
  for (int b = 0; b < 3; ++b) {
    const double lo = kEdges[b], hi = std::min(kEdges[b + 1], nyquist);
    band_lo_[b] = std::max(1, static_cast<int>(std::lround(lo * window_ / rate_)));
    band_hi_[b] = std::max(band_lo_[b] + 1, static_cast<int>(std::lround(hi * window_ / rate_)));
    band_hi_[b] = std::min(band_hi_[b], window_ / 2 + 1);
    band_[b].recent.assign(static_cast<size_t>(std::lround(kRecent * 100)), 0.0f);
  }
}

size_t Frontend::feed(const float* left, const float* right, size_t n) {
  ready_ = false;
  const size_t take = std::min(n, static_cast<size_t>(hop_) - filled_);
  if (right) {
    for (size_t i = 0; i < take; ++i) incoming_[filled_ + i] = 0.5f * (left[i] + right[i]);
  } else {
    std::copy(left, left + take, incoming_.begin() + static_cast<long>(filled_));
  }
  filled_ += take;
  samples_ += static_cast<long long>(take);
  if (filled_ == static_cast<size_t>(hop_)) {
    std::copy(history_.begin() + hop_, history_.end(), history_.begin());
    std::copy(incoming_.begin(), incoming_.end(), history_.end() - hop_);
    filled_ = 0;
    analyse();
    ready_ = true;
  }
  return take;
}

void Frontend::analyse() {
  frame_.time = static_cast<double>(samples_) / rate_;
  onset_ = Onset{};

  for (int i = 0; i < window_; ++i) fft_[i] = {history_[i] * hann_[i], 0.0f};
  fft(fft_);
  std::vector<float>& mag = mag_;
  for (size_t k = 0; k < log_mag_.size(); ++k) {
    mag[k] = std::abs(fft_[k]) * mag_scale_;
    log_mag_[k] = std::log1p(kLogGain * mag[k]);
  }

  const double hop_s = hop_ / rate_;
  const double candidate_time = frame_.time - hop_s;  // the frame before this one
  const float release = static_cast<float>(std::exp(-hop_s / kEnvelopeRelease));
  const float peak_release = static_cast<float>(std::exp(-hop_s / kPeakRelease));
  const float fall = static_cast<float>(pick_.level_fall / 60.0 / 60.0 * hop_s);  // envelope units (60 dB) a frame

  float cand_db[3], cand_centre[3], cand_flat[3];
  double whole_w[3] = {0, 0, 0}, whole_lf[3] = {0, 0, 0};  // this frame's power rise, per octave, per band
  const double bin_hz = rate_ / window_;
  for (int b = 0; b < 3; ++b) {
    Band& band = band_[b];
    const int lo = band_lo_[b], hi = band_hi_[b];

    // SuperFlux: each bin against the LOUDEST of its neighbours in the last
    // frame, so energy moving between bins -- a kick's pitch falling through
    // the low band, a vibrato -- is not mistaken for a new onset
    float flux = 0, power = 0, rise_hz = 0;
    double log_sum = 0, lin_sum = 0;  // the rise's flatness
    const int top = static_cast<int>(log_mag_.size()) - 1;
    for (int k = lo; k < hi; ++k) {
      if (frames_ > 0) {
        const float before = std::max(prev_log_mag_[k], std::max(prev_log_mag_[std::max(k - 1, 0)],
                                                                  prev_log_mag_[std::min(k + 1, top)]));
        const float rise = std::max(0.0f, log_mag_[k] - before);
        flux += rise;
        rise_hz += rise * static_cast<float>(k * bin_hz);
        log_sum += std::log(rise + 1e-3);
        lin_sum += rise + 1e-3;
        // across the spectrum, by the POWER that arrived (a kick's thump
        // outweighs its click); a bin's weight falls as 1/k, so each octave
        // (k bins wide at bin k) counts alike and a hat's hundred bins do not
        // outvote a kick's two
        const float power_rise = std::max(0.0f, mag[k] * mag[k] - prev_mag_[k] * prev_mag_[k]);
        whole_w[b] += power_rise / k;
        whole_lf[b] += power_rise / k * std::log(k * bin_hz);
      }
      power += mag[k] * mag[k];
    }
    cand_db[b] = band.level_prev;
    cand_centre[b] = band.centre_prev;
    cand_flat[b] = band.flat_prev;
    band.centre_prev = flux > 0 ? rise_hz / flux : 0.0f;
    const int bins = hi - lo;
    band.flat_prev = frames_ > 0 ? static_cast<float>(std::exp(log_sum / bins) / (lin_sum / bins)) : 0.0f;
    flux /= static_cast<float>(hi - lo);
    frame_.flux[b] = flux;

    // the envelope: the band's level (a Hann-windowed sine spreads its power
    // over ~1.5 bins' worth), -60..0 dBFS onto 0..1, rising at once and
    // falling with `release`
    const float level = std::sqrt(power / 1.5f);
    const float db = 20.0f * std::log10(level + 1e-9f);
    frame_.db[b] = db;
    const float now = std::clamp((db + 60.0f) / 60.0f, 0.0f, 1.0f);
    band.envelope = std::max(now, band.envelope * release);
    frame_.envelope[b] = band.envelope;

    // the level against the band's loudest: the yardstick a kick is told
    // from the bassline by. Within a track the loudest kicks hardly change,
    // so the reference falls only slowly (level_fall dB a minute): a set's
    // next track, mixed in a little quieter, rescales within its own length
    band.loudest = std::max(band.envelope, band.loudest - fall);
    frame_.level[b] = band.loudest > 0 ? std::min(0.0f, (band.envelope - band.loudest) * 60.0f) : -60.0f;

    // the candidate is the previous frame: an onset if it stands above the
    // threshold, rose from the frame before it, and this frame fell back
    const float mean = band.sum / static_cast<float>(band.recent.size());
    const float threshold = pick_.floor + pick_.sensitivity * mean;
    const float c = band.flux_prev;
    // ...and only if the band was audible then: in near silence the
    // threshold sinks with the level and the noise floor's flicker passes it
    if (frames_ >= 2 && band.level_prev > pick_.silence && c > threshold && c > band.flux_prev2 && c >= flux &&
        candidate_time - band.last_onset >= pick_.min_gap) {
      // strength: how much LOUDER the band got (linear amplitude, from the
      // frame before the candidate to now) against the biggest such rise of
      // the last minute or so. Not the log flux the onset was found by: that
      // makes a rise out of near-silence -- a rim's click leaking into the
      // empty low band in a breakdown -- as big as a kick, and the kick must
      // read ~1 and the leak ~0
      const float rise = std::max(0.0f, level - band.level_prev2);
      band.peak = std::max(band.peak, rise);
      onset_.bands |= static_cast<uint8_t>(1u << b);
      onset_.strength[b] = band.peak > 0 ? std::clamp(rise / band.peak, 0.0f, 1.0f) : 0.0f;
      band.last_onset = candidate_time;
    }
    band.peak *= peak_release;

    band.sum += c - band.recent[band.at];
    band.recent[band.at] = c;
    band.at = (band.at + 1) % band.recent.size();
    band.flux_prev2 = band.flux_prev;
    band.flux_prev = flux;
    band.level_prev = db;
    band.level_prev2 = band.level_prev1;
    band.level_prev1 = level;
  }

  if (onset_.bands) {
    onset_.time = candidate_time - window_ / (2 * rate_) + pick_.shift;
    for (int b = 0; b < 3; ++b) {
      onset_.db[b] = cand_db[b];
      onset_.centre[b] = cand_centre[b];
      onset_.flat[b] = cand_flat[b];
    }
    // only the bands that fired: an open hat over a bass note is the hat
    double w = 0, lf = 0;
    for (int b = 0; b < 3; ++b)
      if (onset_.bands & (1u << b)) w += whole_w_prev_[b], lf += whole_lf_prev_[b];
    onset_.whole = w > 0 ? static_cast<float>(std::exp(lf / w)) : 0.0f;
  }
  for (int b = 0; b < 3; ++b) whole_w_prev_[b] = whole_w[b], whole_lf_prev_[b] = whole_lf[b];
  std::swap(log_mag_, prev_log_mag_);
  std::swap(mag_, prev_mag_);
  ++frames_;
}

void fft(std::vector<std::complex<float>>& a) {
  const size_t n = a.size();
  for (size_t i = 1, j = 0; i < n; ++i) {
    size_t bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) std::swap(a[i], a[j]);
  }
  for (size_t len = 2; len <= n; len <<= 1) {
    const double angle = -2 * kPi / static_cast<double>(len);
    const std::complex<double> step(std::cos(angle), std::sin(angle));
    for (size_t i = 0; i < n; i += len) {
      std::complex<double> w(1, 0);
      for (size_t j = 0; j < len / 2; ++j) {
        const std::complex<float> u = a[i + j];
        const std::complex<float> v = a[i + j + len / 2] * std::complex<float>(w);
        a[i + j] = u + v;
        a[i + j + len / 2] = u - v;
        w *= step;
      }
    }
  }
}

}  // namespace tactus
