// hitnet.hpp -- the trained network that names hits (docs/training_notes.md,
// steps 5 and 6): from the last 12 frames of the log-mel spectrogram
// (mel.hpp), the chance that a kick, a clap, a hat or a perc STARTED
// look_ms() before the newest frame's end. Run every frame, its kick output
// peaks once per kick, look_ms() late -- what steers the beat.
//
// The network, as train/trial.py's Net (about 34,000 weights, 4 million
// multiply-adds a run):
//   3 x [convolution over mels x frames, ReLU, max-pool]: 16, 32, 32 filters
//   2 dense layers: 256 -> 64 -> 4, the last through a sigmoid
// Batch normalisation is folded into the convolutions by train/export.py,
// which writes the weights both as a file (load()) and into
// hitnet_weights.cpp, the ones built in.
//
// Never allocates after construction: safe on an audio thread.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace tactus {

class HitNet {
 public:
  static constexpr int kMels = 64, kFrames = 12, kOutputs = 4;
  enum Output { Kick = 0, Clap = 1, Hat = 2, Perc = 3 };

  HitNet();  // with the built-in weights
  // other weights, from a file train/export.py wrote; false and why if it
  // cannot be read or is not this network's shape (the old ones stay)
  bool load(const std::string& path, std::string& err);

  // `frames`: the last kFrames mel frames, oldest first, each kMels values
  // (Mel::frame()). `out`: each name's chance, 0..1. Never allocates.
  void run(const float* const* frames, float out[kOutputs]);

  float look_ms() const { return look_ms_; }  // how late it answers
  bool ok() const { return ok_; }

 private:
  bool parse(const float* data, size_t n, std::string& err);

  bool ok_ = false;
  float mu_ = 0, sd_ = 1, look_ms_ = 0;
  std::vector<float> w_;  // every weight, in the order export.py writes them
  const float *c1w_ = nullptr, *c1b_ = nullptr, *c2w_ = nullptr, *c2b_ = nullptr, *c3w_ = nullptr, *c3b_ = nullptr;
  const float *f1w_ = nullptr, *f1b_ = nullptr, *f2w_ = nullptr, *f2b_ = nullptr;
  // activations, time-major with mels contiguous; the inputs to each
  // convolution carry a zero border (its padding), written once
  std::vector<float> in1_, y1_, in2_, y2_, in3_, y3_, feat_, hid_;
};

}  // namespace tactus
