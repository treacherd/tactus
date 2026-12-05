// mel.hpp -- what the trained network hears: a log-mel spectrogram, 64
// bands from 30 Hz to 16 kHz, a frame every 5 ms, each looking at the last
// 23 ms of audio (docs/training_notes.md, step 6).
//
// The same numbers as the training's (train/frontend.py, which checks this
// against it): frame i covers samples [i*hop, i*hop + window), Hann-windowed;
// its power spectrum through the mel filters (Slaney's mel scale and
// area-normalised filters, as librosa's); 10*log10 of that. At 44.1 kHz it is
// librosa's melspectrogram(n_fft=1024, hop_length=220, center=False) exactly.
// At another rate the window and hop keep their length in TIME (48 kHz: a
// 1115-sample window in a 2048-point FFT, a 240-sample hop), and the power is
// scaled so a tone reads the same at every rate.
//
// The level is evened out as it goes: the step 5 training scaled each track
// to an RMS of 0.1; live, the whole track is not known in advance, so the
// signal is scaled by its RUNNING RMS instead, ignoring silence. It starts at
// a typical track's (-10.6 dBFS, the pilot's median), counted as 10 s already
// heard; is the mean of all it has heard until 30 s; then a 30 s moving
// average (of power). In a DJ set the level carries over from track to track,
// so a quiet intro is lifted only a little, as is a breakdown; an input much
// quieter or louder than a track takes a minute or two to be evened out.
//
// Never allocates after construction: safe on an audio thread.
#pragma once

#include <complex>
#include <cstddef>
#include <vector>

namespace tactus {

class Mel {
 public:
  static constexpr int kBands = 64;

  explicit Mel(double sample_rate);

  // takes samples until a frame is complete or `n` runs out; how many taken.
  // Stereo is folded to mid, (left + right) / 2; `right` null is mono. When a
  // frame completed, ready() is true until the next feed().
  size_t feed(const float* left, const float* right, size_t n);
  bool ready() const { return ready_; }
  // the newest frame: kBands values, dB, lowest band first
  const float* frame() const { return out_.data(); }
  long frames() const { return frames_; }  // frames so far: the newest is frames() - 1
  double time() const;                     // s, just after the newest frame's last sample
  float level_db() const;                  // the running RMS it was evened by, dBFS

  int hop() const { return hop_; }
  int window() const { return window_; }
  int fft_size() const { return nfft_; }

 private:
  void analyse();

  double rate_;
  int hop_, window_, nfft_;
  std::vector<float> hann_;
  std::vector<float> ring_;   // the last `window_` samples
  size_t ring_at_ = 0;        // where the next sample goes
  long long count_ = 0;       // samples taken
  long long next_end_;        // the sample count at which the next frame completes
  double new_sumsq_ = 0;      // power of the samples since the last frame
  long long new_count_ = 0;
  std::vector<std::complex<float>> fft_;
  std::vector<float> power_;
  // the filters, sparse: band b weighs bins [lo_[b], lo_[b] + width) by
  // weights_[at_[b] ...]
  std::vector<int> lo_, hi_, at_;
  std::vector<float> weights_;
  float scale_;               // power scale: 1 at 44.1 kHz, a tone the same at any rate
  double level_;              // running mean square
  long level_updates_ = 0;
  long frames_ = 0;
  bool ready_ = false;
  std::vector<float> out_;
};

}  // namespace tactus
