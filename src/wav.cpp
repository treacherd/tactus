// wav.cpp -- see wav.hpp.
#include "wav.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>

namespace tactus {

namespace {

uint16_t u16(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }
uint32_t u32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

float sample(const uint8_t* p, int bits, bool is_float) {
  if (is_float) {
    if (bits == 32) {
      float f;
      std::memcpy(&f, p, 4);
      return f;
    }
    double d;
    std::memcpy(&d, p, 8);
    return static_cast<float>(d);
  }
  switch (bits) {
    case 8: return (static_cast<int>(p[0]) - 128) / 128.0f;
    case 16: return static_cast<int16_t>(u16(p)) / 32768.0f;
    case 24: {
      int32_t v = static_cast<int32_t>(static_cast<uint32_t>(p[0]) << 8 | static_cast<uint32_t>(p[1]) << 16 |
                                       static_cast<uint32_t>(p[2]) << 24);
      return static_cast<float>(v >> 8) / 8388608.0f;
    }
    default: return static_cast<float>(static_cast<int32_t>(u32(p)) / 2147483648.0);
  }
}

}  // namespace

bool read_wav(const std::string& path, Audio& out, std::string& err) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    err = "cannot open " + path;
    return false;
  }
  const std::vector<uint8_t> d((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (d.size() < 12 || std::memcmp(d.data(), "RIFF", 4) != 0 || std::memcmp(d.data() + 8, "WAVE", 4) != 0) {
    err = path + " is not a RIFF/WAVE file";
    return false;
  }

  int channels = 0, bits = 0, align = 0;
  bool is_float = false, have_fmt = false;
  const uint8_t* data = nullptr;
  size_t data_size = 0;
  for (size_t at = 12; at + 8 <= d.size();) {
    const uint8_t* chunk = d.data() + at;
    const size_t size = u32(chunk + 4);
    const uint8_t* body = chunk + 8;
    const size_t room = d.size() - (at + 8);
    if (std::memcmp(chunk, "fmt ", 4) == 0 && size >= 16 && room >= 16) {
      uint16_t tag = u16(body);
      if (tag == 0xFFFE && size >= 26 && room >= 26) tag = u16(body + 24);  // EXTENSIBLE
      channels = u16(body + 2);
      out.rate = u32(body + 4);
      align = u16(body + 12);
      bits = u16(body + 14);
      is_float = tag == 3;
      if (tag != 1 && tag != 3) {
        err = path + ": format " + std::to_string(tag) + " is neither PCM nor float";
        return false;
      }
      have_fmt = true;
    } else if (std::memcmp(chunk, "data", 4) == 0) {
      data = body;
      data_size = size > room ? room : size;  // a truncated file reads to its end
      break;
    }
    at += 8 + size + (size & 1);
  }
  if (!have_fmt || !data) {
    err = path + ": no fmt or no data chunk";
    return false;
  }
  const bool ok_bits = is_float ? (bits == 32 || bits == 64) : (bits == 8 || bits == 16 || bits == 24 || bits == 32);
  if (channels < 1 || !ok_bits || align != channels * bits / 8 || out.rate <= 0) {
    err = path + ": " + std::to_string(channels) + " channels of " + std::to_string(bits) + " bit is not read here";
    return false;
  }

  const size_t frames = data_size / static_cast<size_t>(align);
  const int width = bits / 8;
  out.left.resize(frames);
  out.right.assign(channels >= 2 ? frames : 0, 0.0f);
  for (size_t i = 0; i < frames; ++i) {
    const uint8_t* p = data + i * align;
    out.left[i] = sample(p, bits, is_float);
    if (channels >= 2) out.right[i] = sample(p + width, bits, is_float);
  }
  return true;
}

}  // namespace tactus
