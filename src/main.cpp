// main.cpp -- the tactus command.
//
//   tactus file IN [options]      run the detector over a file (WAV; MP3 and
//                                 FLAC with miniaudio) as if live; events as
//                                 JSON lines on stdout
//   tactus live [options]         the same from an input device, or from a
//                                 file played in real time (--from), with the
//                                 detector on the audio thread as a program
//                                 that links tactus would run it
//   tactus mel IN OUT             the trained network's input (mel.hpp) for a
//                                 file, as float32 frames of 64 bands, to check
//                                 against the training's (train/frontend.py)
//   tactus net IN OUT [--weights F] the trained network's answers (hitnet.hpp)
//                                 every frame, as float32 kick, clap, hat,
//                                 perc, to check against PyTorch
//                                 (train/export.py)
//   tactus version
#include "hitnet.hpp"
#include "io.hpp"
#include "mel.hpp"
#include "spsc.hpp"
#include "tactus.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr const char* kVersion = "0.2.0";

void usage() {
  std::fprintf(stderr,
               "usage: tactus file IN [options]\n"
               "       tactus live [--device NAME] [--channels L,R] [--seconds S] [--from FILE] [options]\n"
               "       tactus live --list\n"
               "       tactus mel IN OUT\n"
               "       tactus net IN OUT [--weights FILE]\n"
               "       tactus version\n"
               "\n"
               "options: --state  --bpm MIN:MAX  --delay S  --tolerance S  --shift S\n"
               "         --sensitivity K  --floor F  --decay D  --steer network|onsets\n"
               "         --weights FILE (file only: the network's, export.py's .bin, not the built-in)\n"
               "         --phase-check on|off (default off; on: the beat moves half a beat when the kicks\n"
               "           and the claps on 2 and 4 of the last 8 bars say it is on the \"&\")\n"
               "\n"
               "file: runs the detector over IN in 256-sample blocks, as if live, and prints one\n"
               "JSON line per event (beat, onset, beat+onset); --state adds the continuous state\n"
               "every 10 ms. A summary goes to stderr.\n"
               "live: the same from an input device (NAME: any part of its name; default the\n"
               "system's), reading inputs L and R (1-based; default 1,2), until Ctrl-C or S\n"
               "seconds. --from FILE plays a file in real time through the same path instead.\n"
               "--steer: what steers the beat: the trained network's kicks and claps (default),\n"
               "or the low band's onsets, as before.\n");
}

void print_event(const tactus::Event& e) {
  std::printf("{\"t\":%.4f,\"kind\":\"%s\",\"bpm\":%.2f,\"beat\":%d,\"strength\":%.3f,\"bands\":\"%s\",\"conf\":%.3f,"
              "\"level\":[%.1f,%.1f,%.1f],\"hits\":\"%s\",\"centre\":%.0f,\"decay\":[%.1f,%.1f,%.1f],"
              "\"index\":%ld,\"bar\":%d,\"marks\":\"%s\",\"since\":%.4f}\n",
              e.time, tactus::kind_name(e.kind), e.bpm, e.beat, e.strength, tactus::bands_name(e.bands),
              e.confidence, e.level[0], e.level[1], e.level[2], tactus::hits_name(e.hits), e.centre, e.decay[0],
              e.decay[1], e.decay[2], e.index, e.bar, tactus::marks_name(e.marks), e.since);
}

void print_state(const tactus::State& s) {
  std::printf("{\"t\":%.4f,\"kind\":\"state\",\"bpm\":%.2f,\"phase\":%.3f,\"beat\":%d,\"conf\":%.3f,"
              "\"locked\":%s,\"env\":[%.3f,%.3f,%.3f],\"flux\":[%.3f,%.3f,%.3f],"
              "\"bar\":%d,\"phrase\":%d,\"section\":\"%s\",\"since\":%.4f,\"intensity\":%.3f}\n",
              s.time, s.bpm, s.phase, s.beat, s.confidence, s.locked ? "true" : "false", s.envelope[0],
              s.envelope[1], s.envelope[2], s.flux[0], s.flux[1], s.flux[2], s.bar, s.phrase,
              tactus::section_name(s.section), s.section_since, s.intensity);
}

bool number(const char* s, double& out) {
  char* end = nullptr;
  out = std::strtod(s, &end);
  return end && end != s && *end == '\0';
}

// what both modes take; the rest is each mode's own
struct Options {
  tactus::Config cfg;
  bool with_state = false;
  std::string input;   // file: the file
  bool list = false;   // live
  std::string device, from;
  int left = 0, right = 0;
  double seconds = 0;
  std::string weights;  // the network's, from a file (export.py's .bin)
};

bool parse(int argc, char** argv, int first, bool live, Options& o) {
  for (int i = first; i < argc; ++i) {
    const std::string a = argv[i];
    const bool has_value = i + 1 < argc;
    double v = 0;
    if (a == "--weights" && has_value) {
      o.weights = argv[++i];
    } else if (a == "--steer" && has_value) {
      const std::string v = argv[++i];
      if (v != "network" && v != "onsets") {
        std::fprintf(stderr, "tactus: --steer is network or onsets\n");
        return false;
      }
      o.cfg.steer = v == "network" ? tactus::Config::Steer::Network : tactus::Config::Steer::Onsets;
    } else if (a == "--phase-check" && has_value) {
      const std::string v = argv[++i];
      if (v != "on" && v != "off") {
        std::fprintf(stderr, "tactus: --phase-check is on or off\n");
        return false;
      }
      o.cfg.phase_check = v == "on";
    } else if (a == "--state") {
      o.with_state = true;
    } else if (a == "--bpm" && has_value) {
      if (std::sscanf(argv[++i], "%lf:%lf", &o.cfg.bpm_min, &o.cfg.bpm_max) != 2 || o.cfg.bpm_min >= o.cfg.bpm_max) {
        std::fprintf(stderr, "tactus: --bpm wants MIN:MAX, as 118:132\n");
        return false;
      }
    } else if (has_value && number(argv[i + 1], v) &&
               (a == "--delay" || a == "--tolerance" || a == "--shift" || a == "--sensitivity" ||
                a == "--floor" || a == "--decay" || (live && a == "--seconds"))) {
      ++i;
      if (a == "--delay") o.cfg.delay = v;
      if (a == "--tolerance") o.cfg.tolerance = v;
      if (a == "--shift") o.cfg.onset_shift = v;
      if (a == "--sensitivity") o.cfg.sensitivity = static_cast<float>(v);
      if (a == "--floor") o.cfg.floor = static_cast<float>(v);
      if (a == "--decay") o.cfg.confidence_decay = static_cast<float>(v);
      if (a == "--seconds") o.seconds = v;
    } else if (live && a == "--list") {
      o.list = true;
    } else if (live && a == "--device" && has_value) {
      o.device = argv[++i];
    } else if (live && a == "--from" && has_value) {
      o.from = argv[++i];
    } else if (live && a == "--channels" && has_value) {
      if (std::sscanf(argv[++i], "%d,%d", &o.left, &o.right) != 2 || o.left < 1 || o.right < 1) {
        std::fprintf(stderr, "tactus: --channels wants L,R from 1, as 1,2 (the same twice for mono)\n");
        return false;
      }
    } else if (!live && o.input.empty() && a[0] != '-') {
      o.input = a;
    } else {
      std::fprintf(stderr, "tactus: unknown or incomplete option %s\n", a.c_str());
      usage();
      return false;
    }
  }
  if (o.cfg.delay <= o.cfg.tolerance) {
    std::fprintf(stderr, "tactus: --delay (%.3f) must be longer than --tolerance (%.3f)\n", o.cfg.delay,
                 o.cfg.tolerance);
    return false;
  }
  return true;
}

// ── file ─────────────────────────────────────────────────────────────────

int run_file(int argc, char** argv) {
  Options o;
  if (!parse(argc, argv, 2, false, o)) return 2;
  if (o.input.empty()) {
    usage();
    return 2;
  }
  tactus::Audio audio;
  std::string err;
  if (!tactus::read_audio(o.input, audio, err)) {
    std::fprintf(stderr, "tactus: %s\n", err.c_str());
    return 1;
  }
  o.cfg.sample_rate = audio.rate;

  const auto started = std::chrono::steady_clock::now();
  tactus::Detector detector(o.cfg);
  if (!o.weights.empty() && !detector.load_net(o.weights, err)) {
    std::fprintf(stderr, "tactus: %s\n", err.c_str());
    return 1;
  }
  tactus::Event events[64];
  size_t counts[3] = {0, 0, 0};
  auto emit = [&](size_t n) {
    for (size_t i = 0; i < n; ++i) {
      print_event(events[i]);
      ++counts[static_cast<int>(events[i].kind)];
    }
  };

  // as a program would: fixed blocks into a fixed buffer. With --state, one
  // block a frame, so the state is printed every 10 ms
  const size_t block = o.with_state ? static_cast<size_t>(detector.hop()) : 256;
  const float* right = audio.right_or_null();
  for (size_t at = 0; at < audio.frames(); at += block) {
    const size_t n = std::min(block, audio.frames() - at);
    emit(detector.process(audio.left.data() + at, right ? right + at : nullptr, n, events, 64));
    if (o.with_state) print_state(detector.state());
  }
  while (const size_t n = detector.flush(events, 64)) emit(n);

  const double seconds = audio.frames() / audio.rate;
  const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  const tactus::State& s = detector.state();
  std::fprintf(stderr,
               "tactus: %.1f s at %.0f Hz %s (window %d, hop %d): %zu beat, %zu beat+onset, %zu onset; "
               "ends at %.2f bpm, confidence %.2f; %.0fx real time%s\n",
               seconds, audio.rate, right ? "stereo" : "mono", detector.window(), detector.hop(), counts[0],
               counts[2], counts[1], s.bpm, s.confidence, took > 0 ? seconds / took : 0.0,
               detector.dropped() ? "; EVENTS DROPPED (queues full)" : "");
  return 0;
}

// ── mel: the network's input, frame by frame, for checking ─────────────────

int run_mel(int argc, char** argv) {
  if (argc != 4) {
    usage();
    return 2;
  }
  tactus::Audio audio;
  std::string err;
  if (!tactus::read_audio(argv[2], audio, err)) {
    std::fprintf(stderr, "tactus: %s\n", err.c_str());
    return 1;
  }
  std::FILE* out = std::fopen(argv[3], "wb");
  if (!out) {
    std::fprintf(stderr, "tactus: cannot write %s\n", argv[3]);
    return 1;
  }
  tactus::Mel mel(audio.rate);
  const float* right = audio.right_or_null();
  const size_t block = 256;  // as a program would feed it
  for (size_t at = 0; at < audio.frames(); at += block) {
    const size_t n = std::min(block, audio.frames() - at);
    for (size_t used = 0; used < n;) {
      used += mel.feed(audio.left.data() + at + used, right ? right + at + used : nullptr, n - used);
      if (mel.ready() && std::fwrite(mel.frame(), sizeof(float), tactus::Mel::kBands, out) != tactus::Mel::kBands) {
        std::fprintf(stderr, "tactus: write failed\n");
        std::fclose(out);
        return 1;
      }
    }
  }
  std::fclose(out);
  std::fprintf(stderr, "{\"rate\":%.0f,\"hop\":%d,\"window\":%d,\"fft\":%d,\"frames\":%ld,\"level_db\":%.2f}\n",
               audio.rate, mel.hop(), mel.window(), mel.fft_size(), mel.frames(), mel.level_db());
  return 0;
}

// ── net: the network's answers, frame by frame, for checking ──────────────

int run_net(int argc, char** argv) {
  if (argc != 4 && !(argc == 6 && std::strcmp(argv[4], "--weights") == 0)) {
    usage();
    return 2;
  }
  tactus::HitNet net;
  std::string err;
  if (argc == 6 && !net.load(argv[5], err)) {
    std::fprintf(stderr, "tactus: %s\n", err.c_str());
    return 1;
  }
  if (!net.ok()) {
    std::fprintf(stderr, "tactus: no network\n");
    return 1;
  }
  tactus::Audio audio;
  if (!tactus::read_audio(argv[2], audio, err)) {
    std::fprintf(stderr, "tactus: %s\n", err.c_str());
    return 1;
  }
  std::FILE* out = std::fopen(argv[3], "wb");
  if (!out) {
    std::fprintf(stderr, "tactus: cannot write %s\n", argv[3]);
    return 1;
  }
  constexpr int K = tactus::HitNet::kFrames, B = tactus::Mel::kBands;
  tactus::Mel mel(audio.rate);
  std::vector<float> ring(static_cast<size_t>(K) * B);  // the last K frames
  const float* frames[K];
  float answer[tactus::HitNet::kOutputs];
  double took = 0, slowest = 0;
  long runs = 0;
  const float* right = audio.right_or_null();
  const size_t block = 256;
  bool ok = true;
  for (size_t at = 0; ok && at < audio.frames(); at += block) {
    const size_t n = std::min(block, audio.frames() - at);
    for (size_t used = 0; ok && used < n;) {
      used += mel.feed(audio.left.data() + at + used, right ? right + at + used : nullptr, n - used);
      if (!mel.ready()) continue;
      const long f = mel.frames() - 1;  // this frame's number
      std::copy(mel.frame(), mel.frame() + B, ring.begin() + (f % K) * B);
      std::fill(answer, answer + tactus::HitNet::kOutputs, 0.0f);
      if (f >= K - 1) {
        for (int i = 0; i < K; ++i) frames[i] = ring.data() + ((f - (K - 1) + i) % K) * B;  // oldest first
        const auto t0 = std::chrono::steady_clock::now();
        net.run(frames, answer);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        took += us;
        slowest = std::max(slowest, us);
        ++runs;
      }
      ok = std::fwrite(answer, sizeof(float), tactus::HitNet::kOutputs, out) == tactus::HitNet::kOutputs;
    }
  }
  std::fclose(out);
  if (!ok) {
    std::fprintf(stderr, "tactus: write failed\n");
    return 1;
  }
  std::fprintf(stderr, "{\"rate\":%.0f,\"frames\":%ld,\"look_ms\":%.1f,\"us_per_run\":%.1f,\"us_slowest\":%.1f}\n",
               audio.rate, mel.frames(), net.look_ms(), runs ? took / runs : 0.0, slowest);
  return 0;
}

// ── live ─────────────────────────────────────────────────────────────────

volatile std::sig_atomic_t g_stop = 0;
void on_signal(int) { g_stop = 1; }

// what the audio thread hands the printing thread
struct Message {
  bool is_state = false;
  tactus::Event event;
  tactus::State state;
};

// shared between the two threads; the audio thread owns the detector
struct Live {
  std::unique_ptr<tactus::Detector> detector;
  tactus::Spsc<Message, 8192> queue;
  bool with_state = false;
  double last_state = -1;
  std::atomic<long long> silent_frames{0};  // in a row of exact digital zero
  std::atomic<long> lost{0};                // messages the queue had no room for
  size_t counts[3] = {0, 0, 0};             // the printing thread's
};

// the audio thread: exactly what a program linking tactus does in its callback
void on_block(void* user, const float* left, const float* right, size_t n) {
  Live& live = *static_cast<Live*>(user);
  bool silent = true;
  for (size_t i = 0; i < n && silent; ++i) silent = left[i] == 0.0f && (!right || right[i] == 0.0f);
  if (silent)
    live.silent_frames.fetch_add(static_cast<long long>(n), std::memory_order_relaxed);
  else
    live.silent_frames.store(0, std::memory_order_relaxed);

  tactus::Event events[64];
  const size_t got = live.detector->process(left, right, n, events, 64);
  for (size_t i = 0; i < got; ++i) {
    Message m;
    m.event = events[i];
    if (!live.queue.push(m)) live.lost.fetch_add(1, std::memory_order_relaxed);
  }
  const tactus::State& s = live.detector->state();
  if (live.with_state && s.time - live.last_state >= 0.0099) {
    Message m;
    m.is_state = true;
    m.state = s;
    if (!live.queue.push(m)) live.lost.fetch_add(1, std::memory_order_relaxed);
    live.last_state = s.time;
  }
}

void drain(Live& live) {
  Message m;
  while (live.queue.pop(m)) {
    if (m.is_state) {
      print_state(m.state);
    } else {
      print_event(m.event);
      ++live.counts[static_cast<int>(m.event.kind)];
    }
  }
  std::fflush(stdout);
}

int run_live(int argc, char** argv) {
  Options o;
  if (!parse(argc, argv, 2, true, o)) return 2;
  std::string err;

  if (o.list) {
    std::vector<tactus::InputDevice> devices;
    if (!tactus::list_inputs(devices, err)) {
      std::fprintf(stderr, "tactus: %s\n", err.c_str());
      return 1;
    }
    for (const auto& d : devices)
      std::printf("%s%s (%d inputs)\n", d.is_default ? "* " : "  ", d.name.c_str(), d.channels);
    return 0;
  }

  auto live = std::make_unique<Live>();
  live->with_state = o.with_state;
  tactus::LiveInput input;
  tactus::Audio file;
  double rate = 0;
  std::string source;

  if (!o.from.empty()) {
    if (!tactus::read_audio(o.from, file, err)) {
      std::fprintf(stderr, "tactus: %s\n", err.c_str());
      return 1;
    }
    rate = file.rate;
    source = o.from + " (played in real time)";
  } else {
    if (!input.open(o.device, o.left, o.right, err)) {
      std::fprintf(stderr, "tactus: %s\n", err.c_str());
      return 1;
    }
    rate = input.rate();
    source = input.name() + ", inputs " + std::to_string(input.left()) + "," + std::to_string(input.right()) +
             " of " + std::to_string(input.channels());
  }
  o.cfg.sample_rate = rate;
  live->detector = std::make_unique<tactus::Detector>(o.cfg);
  std::fprintf(stderr, "tactus: listening to %s at %.0f Hz; Ctrl-C stops\n", source.c_str(), rate);

  std::signal(SIGINT, on_signal);
  std::thread feeder;
  if (!o.from.empty()) {
    // a stand-in for the audio thread: the file in 256-frame blocks, each on
    // the clock, through the same on_block
    feeder = std::thread([&]() {
      const auto t0 = std::chrono::steady_clock::now();
      const float* right = file.right_or_null();
      for (size_t at = 0; at < file.frames() && !g_stop; at += 256) {
        const size_t n = std::min<size_t>(256, file.frames() - at);
        on_block(live.get(), file.left.data() + at, right ? right + at : nullptr, n);
        std::this_thread::sleep_until(t0 + std::chrono::duration<double>((at + n) / rate));
      }
      g_stop = 1;
    });
  } else if (!input.start(on_block, live.get(), err)) {
    std::fprintf(stderr, "tactus: %s\n", err.c_str());
    return 1;
  }

  const auto t0 = std::chrono::steady_clock::now();
  bool warned = false;
  while (!g_stop) {
    drain(*live);
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (o.seconds > 0 && elapsed >= o.seconds) break;
    if (!warned && live->silent_frames.load() > 2 * rate) {
      std::fprintf(stderr,
                   "tactus: the input has been exact digital silence for 2 s. On the Mac that is what a "
                   "program without microphone permission is given: System Settings > Privacy & Security > "
                   "Microphone, and allow the terminal this runs in.\n");
      warned = true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  g_stop = 1;
  if (feeder.joinable()) feeder.join();
  input.stop();
  drain(*live);

  std::fprintf(stderr, "tactus: %zu beat, %zu beat+onset, %zu onset; %.2f bpm at the end%s%s\n", live->counts[0],
               live->counts[2], live->counts[1], live->detector->state().bpm,
               live->lost.load() ? "; MESSAGES LOST (the printing fell behind)" : "",
               live->detector->dropped() ? "; EVENTS DROPPED (queues full)" : "");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && std::strcmp(argv[1], "file") == 0) return run_file(argc, argv);
  if (argc >= 2 && std::strcmp(argv[1], "live") == 0) return run_live(argc, argv);
  if (argc >= 2 && std::strcmp(argv[1], "mel") == 0) return run_mel(argc, argv);
  if (argc >= 2 && std::strcmp(argv[1], "net") == 0) return run_net(argc, argv);
  if (argc >= 2 && std::strcmp(argv[1], "version") == 0) {
    std::printf("tactus %s%s\n", kVersion, tactus::have_live_input() ? "" : " (no miniaudio: WAV only, no live)");
    return 0;
  }
  usage();
  return 2;
}
