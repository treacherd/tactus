// pll.cpp -- see pll.hpp; the reasoning for each step is audio_dmx's pll.py,
// except the integral term (freq_gain), which is this port's own.
#include "pll.hpp"

#include <algorithm>
#include <cmath>

namespace tactus {

Pll::Pll(const PllConfig& c, double start) : c_(c), period_(mid_period()), next_(start) {}

void Pll::update(double t, double strength) {
  const double n = std::round((t - next_) / period_);
  const double predicted = next_ + n * period_;
  const double error = t - predicted;
  last_error_ = error;

  if (std::fabs(error) > period_ * c_.phase_tolerance) {
    if (strength >= c_.relock_strength && ++streak_ >= c_.relock_streak) reacquire(t);
    return;
  }
  streak_ = 0;

  const double w = std::clamp(strength, 0.0, 1.0);
  const double phase_gain = locked_ ? c_.phase_gain_locked : c_.phase_gain_acquiring;
  const double period_gain = locked_ ? c_.period_gain_locked : c_.period_gain_acquiring;
  const double freq_gain = locked_ ? c_.freq_gain_locked : c_.freq_gain_acquiring;

  // nudge the next-beat pointer rather than jumping it to the matched beat,
  // which can be one already passed (n < 0)
  next_ += phase_gain * error * w;

  // the period from the time between accepted onsets, not from the trend in
  // phase error, which the phase correction itself keeps suppressing
  if (have_prev_) {
    const double between = std::round((t - prev_onset_) / period_);
    if (between >= 1) {
      const double implied = (t - prev_onset_) / between;
      period_ = clamp_period(period_ + period_gain * (implied - period_) * w);
    }
  }
  // an onset later than predicted means the beats are slower than thought
  period_ = clamp_period(period_ + freq_gain * error * w);
  have_prev_ = true;
  prev_onset_ = t;

  confidence_ = std::min(1.0, confidence_ + c_.confidence_gain * w);
  update_locked();
}

void Pll::shift_half() {
  next_ += period_ / 2;
  have_prev_ = false;
  streak_ = 0;
  last_error_ = 0;
}

int Pll::tick(double now, PllBeat* out, int max) {
  int n = 0;
  while (next_ <= now) {
    ++index_;
    if (n < max) out[n++] = {next_, index_, beat_in_bar(), bpm(), confidence_};
    next_ += period_;
    confidence_ = std::max(0.0, confidence_ - c_.confidence_decay);
    update_locked();
  }
  return n;
}

int Pll::beat_in_bar() const {
  if (index_ < 0) return -1;
  return static_cast<int>(index_ % c_.beats_per_bar);
}

void Pll::update_locked() {
  const bool phase_ok = std::fabs(last_error_) <= period_ * c_.lock_phase_error;
  locked_ = confidence_ >= c_.lock_confidence && phase_ok;
}

void Pll::reacquire(double t) {
  period_ = mid_period();
  next_ = t + period_;
  confidence_ = 0;
  locked_ = false;
  streak_ = 0;
  have_prev_ = false;
}

double Pll::mid_period() const { return 60.0 / ((c_.bpm_min + c_.bpm_max) / 2); }

double Pll::clamp_period(double p) const {
  return std::clamp(p, 60.0 / c_.bpm_max, 60.0 / c_.bpm_min);
}

PhaseCheck::Weight PhaseCheck::weigh(const Pll& pll, double now) const {
  const double period = pll.period(), from = now - c_.beats * period, ref = pll.next_beat();
  Weight w;
  // where in the beat a hit sits on the loop's grid, -1/2..1/2
  // returns whether the hit sat on the beat or the "&" (and so voted)
  auto vote = [&](double t, double votes) {
    const double q = (t - ref) / period;
    const double place = std::fabs(q - std::floor(q + 0.5));
    if (place < c_.on) w.on += votes;
    else if (place > c_.off) w.off += votes;
    else return false;
    return true;
  };
  for (size_t i = 0; i < kicks_.size(); ++i) {
    const double t = kicks_.at(i);
    if (t < from || t > now) continue;
    const double on0 = w.on;
    if (vote(t, 1.0)) {
      w.kicks += 1;
      if (w.on > on0) w.kicks_on += 1;
      else w.kicks_off += 1;
    }
  }
  for (size_t i = 0; i < claps_.size(); ++i) {
    const double t = claps_.at(i);
    if (t < from || t > now) continue;
    bool two = false, one = false;
    for (size_t j = 0; j < claps_.size(); ++j) {
      if (j == i) continue;
      const double d = std::fabs(claps_.at(j) - t) / period;
      if (std::fabs(d - 2) < c_.near) two = true;
      if (std::fabs(d - 1) < c_.near) one = true;
    }
    if (two && !one) vote(t, c_.backbeat);
  }
  return w;
}

bool PhaseCheck::wants_move(const Pll& pll, double now) const {
  const Weight w = weigh(pll, now);
  return w.kicks >= c_.kicks && w.off >= c_.ratio * w.on && w.off >= c_.min;
}

}  // namespace tactus
