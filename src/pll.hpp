// pll.hpp -- the beat: a phase-locked loop over onsets.
//
// A port of side_projects/audio_dmx/src/audio_dmx/core/pll.py (BeatPLL), the
// same maths and the same reasons, which its comments give at length. It
// tracks a period (s a beat) and the time of the next beat; tick() predicts
// beats even through passages with no onsets, and update() pulls the
// prediction onto the onsets as they arrive. A run of onsets far off the
// grid re-acquires (a track change); a single stray one does not.
#pragma once

namespace tactus {

struct PllConfig {
  double bpm_min = 118, bpm_max = 132;
  int beats_per_bar = 4;
  double phase_tolerance = 0.18;   // fraction of a beat an onset may sit off the grid
  double phase_gain_locked = 0.12, period_gain_locked = 0.015;
  double phase_gain_acquiring = 0.5, period_gain_acquiring = 0.2;
  // the phase error fed into the period as well (an integral term, which
  // audio_dmx's loop lacks): without it a period even 1 bpm off leaves every
  // predicted beat a steady 30 ms early or late, which no phase gain removes
  double freq_gain_locked = 0.01, freq_gain_acquiring = 0.05;
  double confidence_gain = 0.15;   // per on-grid onset, by its strength
  double confidence_decay = 0.008; // per beat
  double lock_confidence = 0.6;
  double lock_phase_error = 0.08;  // fraction of a beat, also needed to lock
  // re-acquiring: STRONG off-grid onsets in a row, with no on-grid one
  // between. audio_dmx re-acquired on 4 of any strength, which in a DJ set --
  // where the grid carries on through every beatmatched mix -- threw the beat
  // away at the first breakdown with a few stray hits, then locked half a beat
  // out onto the offbeat bass when the kick came back
  int relock_streak = 8;
  double relock_strength = 0.5;
};

struct PllBeat {
  double time;
  long index;         // beats since the start
  int in_bar;         // 0..beats_per_bar-1
  double bpm;
  double confidence;
};

class Pll {
 public:
  explicit Pll(const PllConfig& c = PllConfig(), double start = 0);

  // folds an onset at `t` (s), of strength 0..1, into phase and period
  void update(double t, double strength);
  // advances the predicted grid to `now`, writing the beats it crosses to
  // `out` (at most `max`; more are passed over) and returning how many
  int tick(double now, PllBeat* out, int max);

  double bpm() const { return 60.0 / period_; }
  double period() const { return period_; }
  double next_beat() const { return next_; }
  double confidence() const { return confidence_; }
  bool locked() const { return locked_; }
  long beat_index() const { return index_; }
  int beat_in_bar() const;

 private:
  void update_locked();
  void reacquire(double t);
  double mid_period() const;
  double clamp_period(double p) const;

  PllConfig c_;
  double period_;
  double next_;
  double confidence_ = 0;
  bool locked_ = false;
  long index_ = -1;
  int streak_ = 0;
  double last_error_ = 0;
  bool have_prev_ = false;
  double prev_onset_ = 0;
};

}  // namespace tactus
