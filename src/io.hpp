// io.hpp -- audio in for the tactus command: files, and a live input device.
//
// Not part of the library. A program that links tactus brings its own audio
// and calls Detector::process() from its own callback; this is the same thing
// done for the command, so the detector can be tried at the rig. Both use
// miniaudio when it is built in (CMakeLists.txt): CoreAudio on the Mac,
// WASAPI on Windows, and the MP3 and FLAC decoders.
#pragma once

#include "wav.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace tactus {

// WAV through wav.hpp; MP3, FLAC (and WAV again) through miniaudio if built in
bool read_audio(const std::string& path, Audio& out, std::string& err);

struct InputDevice {
  std::string name;
  int channels = 0;  // inputs, 0 if the system would not say
  bool is_default = false;
};
bool list_inputs(std::vector<InputDevice>& out, std::string& err);

// The audio thread calls this with each block of the two chosen channels.
// It must not block, lock or allocate.
using BlockFn = void (*)(void* user, const float* left, const float* right, size_t n);

class LiveInput {
 public:
  LiveInput();
  ~LiveInput();
  LiveInput(const LiveInput&) = delete;
  LiveInput& operator=(const LiveInput&) = delete;

  // opens the input whose name contains `device` (any case; "" is the
  // system's default) at its own rate, to read inputs `left` and `right`
  // (1-based; 0 for the default: 1 and 2, or 1 alone on a mono device; the
  // same number twice reads that input as mono). False and why if not.
  bool open(const std::string& device, int left, int right, std::string& err);
  // starts calling `fn` from the audio thread; open() first
  bool start(BlockFn fn, void* user, std::string& err);
  void stop();

  double rate() const;
  int channels() const;     // the device's inputs
  int left() const;         // the inputs read, 1-based
  int right() const;
  std::string name() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

bool have_live_input();  // false in a build without miniaudio

}  // namespace tactus
