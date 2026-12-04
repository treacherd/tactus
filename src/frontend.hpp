// frontend.hpp -- audio in, analysis frames and onsets out.
//
// Everything runs on one clock: a frame every 10 ms (the hop). Each frame
// looks at the last ~21 ms of audio (the window, a power of two: 1024 at
// 44.1 or 48 kHz), takes its spectrum, and measures three bands -- low, mid,
// high -- two ways: how much the band ROSE since the last frame (spectral
// flux, on a log scale, rises only), which is where onsets show; and how loud
// it is now (the envelope), the held value beside the trigger.
//
// An onset is a peak in a band's flux above an adaptive threshold, in a band
// loud enough to have one (above `silence`). Seeing
// that it is a peak needs the next frame, so an onset is reported one frame
// late, stamped with its own frame's time less half a window (the middle of
// what that frame heard).
#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tactus {

struct OnsetPick {
  float sensitivity = 1.5f;
  float floor = 0.08f;
  double min_gap = 0.060;
  double shift = 0.0;
  float silence = -50.0f;  // dBFS a band must be above to have an onset
  float level_fall = 3.0f;  // dB a minute a band's loudest falls by (Config)
};

struct Onset {
  double time = 0;
  uint8_t bands = 0;            // Band bits, tactus.hpp
  float strength[3] = {0, 0, 0};  // per band, 0..1: its rise in level against
                                  // the band's biggest of the last minute
  // what the onset's own frame (the candidate) heard, per band: its level,
  // dBFS, and where in the band it rose, Hz (the rise's centre of mass)
  float db[3] = {-120, -120, -120};
  float centre[3] = {0, 0, 0};
  // how noise-like the rise was, per band, 0..1: the rise's spectral
  // flatness -- near 1 when every bin rose (a clap, a hat), near 0 when a
  // few did (a tone, a stab's harmonics)
  float flat[3] = {0, 0, 0};
  float whole = 0;  // where the POWER arrived in the bands that fired, Hz:
                    // its centre on a log scale, each octave weighted alike
  float max_strength() const;
};

struct Frame {
  double time = 0;              // s, just after the frame's newest sample
  float flux[3] = {0, 0, 0};
  float envelope[3] = {0, 0, 0};
  float level[3] = {-60, -60, -60};  // dB against the band's loudest, <= 0
  float db[3] = {-120, -120, -120};  // dBFS, this frame's, no envelope
};

class Frontend {
 public:
  Frontend(double sample_rate, const OnsetPick& pick);

  // takes samples until a frame is complete or `n` runs out; how many taken.
  // Stereo is folded to mid, (left + right) / 2; `right` null is mono. When a
  // frame completed, ready() is true until the next feed(). Never allocates.
  size_t feed(const float* left, const float* right, size_t n);
  bool ready() const { return ready_; }
  const Frame& frame() const { return frame_; }
  // the onset this frame confirmed, if any (onset().bands != 0)
  const Onset& onset() const { return onset_; }

  int hop() const { return hop_; }
  int window() const { return window_; }

 private:
  void analyse();

  double rate_;
  OnsetPick pick_;
  int hop_, window_;
  std::vector<float> hann_;
  std::vector<float> history_;  // the last `window_` samples
  std::vector<float> incoming_;  // samples since the last frame: hop_ of room
  size_t filled_ = 0;
  std::vector<std::complex<float>> fft_;
  std::vector<float> mag_, prev_mag_, log_mag_, prev_log_mag_;
  int band_lo_[3], band_hi_[3];  // bins [lo, hi)
  float mag_scale_;

  long frames_ = 0;
  long long samples_ = 0;
  bool ready_ = false;
  Frame frame_;
  Onset onset_;

  // per band: flux of the last two frames (the candidate and the one before
  // it), the running mean of recent flux, and when the band last fired
  struct Band {
    float flux_prev2 = 0, flux_prev = 0;
    float level_prev = -120;  // dBFS, the candidate frame's
    float level_prev1 = 0, level_prev2 = 0;  // linear level, last two frames
    float peak = 0;           // the biggest onset's rise, held and slowly let go
    std::vector<float> recent;  // ring
    size_t at = 0;
    float sum = 0;
    double last_onset = -1e9;
    float envelope = 0;
    float loudest = 0;  // the envelope's highest, falling by level_fall a minute
    float centre_prev = 0;  // Hz, where the last frame rose
    float flat_prev = 0;    // how noise-like its rise was
  } band_[3];
  double whole_w_prev_[3] = {0, 0, 0}, whole_lf_prev_[3] = {0, 0, 0};  // the last frame's power rise, per band
};

// in place, size a power of two
void fft(std::vector<std::complex<float>>& a);

}  // namespace tactus
