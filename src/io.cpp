// io.cpp -- see io.hpp. Everything here is miniaudio's when it is built in;
// without it, WAV files only and no live input, each refusal saying so.
#include "io.hpp"

#include <algorithm>
#include <cctype>

#ifdef TACTUS_HAVE_MINIAUDIO
#include "miniaudio.h"
#endif

namespace tactus {

namespace {

std::string lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

#ifdef TACTUS_HAVE_MINIAUDIO
// miniaudio falls back to a silent stand-in device when no real audio system
// answers (a sandbox, a broken driver); that must be an error, not a quiet
// "listening" to nothing
bool real_backend(ma_context& ctx, std::string& err) {
  if (ctx.backend != ma_backend_null) return true;
  err = "no audio system answered (miniaudio fell back to its null device): run from the desktop's own "
        "terminal, logged in at the Mac";
  return false;
}
#endif

bool is_wav(const std::string& path) {
  const size_t dot = path.find_last_of('.');
  const std::string ext = dot == std::string::npos ? "" : lower(path.substr(dot + 1));
  return ext == "wav" || ext == "wave";
}

}  // namespace

#ifdef TACTUS_HAVE_MINIAUDIO

bool have_live_input() { return true; }

bool read_audio(const std::string& path, Audio& out, std::string& err) {
  if (is_wav(path)) return read_wav(path, out, err);

  ma_decoder_config cfg = ma_decoder_config_init(ma_format_f32, 0, 0);  // its own channels and rate
  ma_decoder dec;
  if (ma_decoder_init_file(path.c_str(), &cfg, &dec) != MA_SUCCESS) {
    err = path + ": not a file miniaudio can decode (WAV, MP3, FLAC)";
    return false;
  }
  const ma_uint32 ch = dec.outputChannels;
  out.rate = dec.outputSampleRate;
  out.left.clear();
  out.right.clear();
  std::vector<float> buf(4096 * static_cast<size_t>(ch));
  for (;;) {
    ma_uint64 got = 0;
    const ma_result r = ma_decoder_read_pcm_frames(&dec, buf.data(), 4096, &got);
    for (ma_uint64 i = 0; i < got; ++i) {
      out.left.push_back(buf[i * ch]);
      if (ch >= 2) out.right.push_back(buf[i * ch + 1]);
    }
    if (r != MA_SUCCESS || got < 4096) break;
  }
  ma_decoder_uninit(&dec);
  if (out.left.empty()) {
    err = path + ": decoded to no audio";
    return false;
  }
  return true;
}

bool list_inputs(std::vector<InputDevice>& out, std::string& err) {
  ma_context ctx;
  if (ma_context_init(nullptr, 0, nullptr, &ctx) != MA_SUCCESS) {
    err = "the audio system would not open (miniaudio context)";
    return false;
  }
  if (!real_backend(ctx, err)) {
    ma_context_uninit(&ctx);
    return false;
  }
  ma_device_info* infos = nullptr;
  ma_uint32 count = 0;
  if (ma_context_get_devices(&ctx, nullptr, nullptr, &infos, &count) != MA_SUCCESS) {
    ma_context_uninit(&ctx);
    err = "the audio system would not list its input devices";
    return false;
  }
  // copied first: asking for one device's details may reuse the list's memory
  std::vector<ma_device_id> ids;
  for (ma_uint32 i = 0; i < count; ++i) {
    InputDevice d;
    d.name = infos[i].name;
    d.is_default = infos[i].isDefault != 0;
    out.push_back(d);
    ids.push_back(infos[i].id);
  }
  for (size_t i = 0; i < ids.size(); ++i) {
    ma_device_info info;
    if (ma_context_get_device_info(&ctx, ma_device_type_capture, &ids[i], &info) != MA_SUCCESS) continue;
    for (ma_uint32 f = 0; f < info.nativeDataFormatCount; ++f)
      out[i].channels = std::max(out[i].channels, static_cast<int>(info.nativeDataFormats[f].channels));
  }
  ma_context_uninit(&ctx);
  return true;
}

struct LiveInput::Impl {
  ma_context ctx;
  ma_device dev;
  bool ctx_ok = false, dev_ok = false, started = false;
  BlockFn fn = nullptr;
  void* user = nullptr;
  int left = 0, right = 0;  // 0-based
  std::vector<float> l, r;  // the two inputs, taken apart from the device's
                            // interleaved frames; sized once, in open()

  static void data(ma_device* d, void* /*output*/, const void* input, ma_uint32 frames) {
    Impl& self = *static_cast<Impl*>(d->pUserData);
    const float* x = static_cast<const float*>(input);
    if (!x || !self.fn) return;
    const size_t ch = d->capture.channels;
    const bool mono = self.left == self.right;
    for (size_t done = 0; done < frames;) {
      const size_t n = std::min(static_cast<size_t>(frames) - done, self.l.size());
      for (size_t i = 0; i < n; ++i) {
        self.l[i] = x[(done + i) * ch + static_cast<size_t>(self.left)];
        self.r[i] = x[(done + i) * ch + static_cast<size_t>(self.right)];
      }
      self.fn(self.user, self.l.data(), mono ? nullptr : self.r.data(), n);
      done += n;
    }
  }

  void close() {
    if (dev_ok) ma_device_uninit(&dev);  // stops it, and waits for its thread
    if (ctx_ok) ma_context_uninit(&ctx);
    dev_ok = ctx_ok = started = false;
  }
};

LiveInput::LiveInput() : impl_(new Impl) {}
LiveInput::~LiveInput() { impl_->close(); }

bool LiveInput::open(const std::string& device, int left, int right, std::string& err) {
  Impl& d = *impl_;
  d.close();
  if (ma_context_init(nullptr, 0, nullptr, &d.ctx) != MA_SUCCESS) {
    err = "the audio system would not open (miniaudio context)";
    return false;
  }
  d.ctx_ok = true;
  if (!real_backend(d.ctx, err)) {
    d.close();
    return false;
  }

  ma_device_id chosen;
  bool have_id = false;
  if (!device.empty()) {
    ma_device_info* infos = nullptr;
    ma_uint32 count = 0;
    if (ma_context_get_devices(&d.ctx, nullptr, nullptr, &infos, &count) != MA_SUCCESS) {
      err = "the audio system would not list its input devices";
      d.close();
      return false;
    }
    for (ma_uint32 i = 0; i < count && !have_id; ++i) {
      if (lower(infos[i].name).find(lower(device)) != std::string::npos) {
        chosen = infos[i].id;
        have_id = true;
      }
    }
    if (!have_id) {
      err = "no input device's name contains \"" + device + "\" (tactus live --list shows them)";
      d.close();
      return false;
    }
  }

  ma_device_config c = ma_device_config_init(ma_device_type_capture);
  c.capture.pDeviceID = have_id ? &chosen : nullptr;
  c.capture.format = ma_format_f32;
  c.capture.channels = 0;  // all of the device's inputs: two are picked out of them
  c.sampleRate = 0;        // the device's own rate
  c.performanceProfile = ma_performance_profile_low_latency;
  c.dataCallback = &Impl::data;
  c.pUserData = &d;
  if (ma_device_init(&d.ctx, &c, &d.dev) != MA_SUCCESS) {
    err = "the input device would not open";
    d.close();
    return false;
  }
  d.dev_ok = true;

  const int ch = static_cast<int>(d.dev.capture.channels);
  if (left == 0 && right == 0) {
    left = 1;
    right = ch >= 2 ? 2 : 1;
  }
  if (left < 1 || right < 1 || left > ch || right > ch) {
    err = d.dev.capture.name + std::string(" has ") + std::to_string(ch) + " inputs; asked for " +
          std::to_string(left) + "," + std::to_string(right);
    d.close();
    return false;
  }
  d.left = left - 1;
  d.right = right - 1;
  d.l.assign(4096, 0.0f);
  d.r.assign(4096, 0.0f);
  return true;
}

bool LiveInput::start(BlockFn fn, void* user, std::string& err) {
  Impl& d = *impl_;
  if (!d.dev_ok) {
    err = "no input open";
    return false;
  }
  d.fn = fn;
  d.user = user;
  if (ma_device_start(&d.dev) != MA_SUCCESS) {
    err = "the input device would not start";
    return false;
  }
  d.started = true;
  return true;
}

void LiveInput::stop() { impl_->close(); }

double LiveInput::rate() const { return impl_->dev_ok ? impl_->dev.sampleRate : 0; }
int LiveInput::channels() const { return impl_->dev_ok ? static_cast<int>(impl_->dev.capture.channels) : 0; }
int LiveInput::left() const { return impl_->left + 1; }
int LiveInput::right() const { return impl_->right + 1; }
std::string LiveInput::name() const { return impl_->dev_ok ? impl_->dev.capture.name : ""; }

#else  // no miniaudio

namespace {
const char* kNone = "this build has no miniaudio (CMakeLists.txt, TACTUS_MINIAUDIO_DIR): WAV files only, no live input";
}

bool have_live_input() { return false; }

bool read_audio(const std::string& path, Audio& out, std::string& err) {
  if (is_wav(path)) return read_wav(path, out, err);
  err = path + ": " + kNone;
  return false;
}

bool list_inputs(std::vector<InputDevice>&, std::string& err) {
  err = kNone;
  return false;
}

struct LiveInput::Impl {};
LiveInput::LiveInput() : impl_(new Impl) {}
LiveInput::~LiveInput() = default;
bool LiveInput::open(const std::string&, int, int, std::string& err) {
  err = kNone;
  return false;
}
bool LiveInput::start(BlockFn, void*, std::string& err) {
  err = kNone;
  return false;
}
void LiveInput::stop() {}
double LiveInput::rate() const { return 0; }
int LiveInput::channels() const { return 0; }
int LiveInput::left() const { return 0; }
int LiveInput::right() const { return 0; }
std::string LiveInput::name() const { return ""; }

#endif

}  // namespace tactus
