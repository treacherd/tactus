// wav.hpp -- a WAV file, read whole, for the offline modes (the bench, and
// later the features a network trains on): PCM 8, 16, 24 and 32 bit, float
// 32 and 64; anything else is refused with why. io.hpp reads other formats.
#pragma once

#include <string>
#include <vector>

namespace tactus {

// the first two channels; `right` is empty for a mono file
struct Audio {
  double rate = 0;
  std::vector<float> left, right;
  size_t frames() const { return left.size(); }
  const float* right_or_null() const { return right.empty() ? nullptr : right.data(); }
};

bool read_wav(const std::string& path, Audio& out, std::string& err);

}  // namespace tactus
