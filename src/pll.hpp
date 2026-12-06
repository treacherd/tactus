// pll.hpp -- the beat: a phase-locked loop over onsets.
//
// A port of side_projects/audio_dmx/src/audio_dmx/core/pll.py (BeatPLL), the
// same maths and the same reasons, which its comments give at length. It
// tracks a period (s a beat) and the time of the next beat; tick() predicts
// beats even through passages with no onsets, and update() pulls the
// prediction onto the onsets as they arrive. A run of onsets far off the
// grid re-acquires (a track change); a single stray one does not.
#pragma once

#include "ring.hpp"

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
  // moves the grid half a beat later (the phase check): the next beat comes
  // a beat and a half after the last, never sooner than a beat. The tempo
  // and the confidence stay; the period's last onset is forgotten, as the
  // beats between it and the next one would be miscounted by half
  void shift_half();
  // advances the predicted grid to `now`, writing the beats it crosses to
  // `out` (at most `max`; more are passed over) and returning how many
  int tick(double now, PllBeat* out, int max);

  double bpm() const { return 60.0 / period_; }
  double period() const { return period_; }
  double next_beat() const { return next_; }
  double confidence() const { return confidence_; }
  bool locked() const { return locked_; }
  // confident enough to lock, whatever the last onset's error: what the
  // phase check waits for (locked() also wants the last onset on the grid,
  // and on a broken kick pattern the last is as often off it)
  bool sure() const { return confidence_ >= c_.lock_confidence; }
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

// The phase check (docs/training_notes.md, 6.5-6.7). The loop keeps the
// phase it locked to first: a hit on its grid resets the relock streak. On a
// track whose kicks fall on the "&" as often as on the beat, either phase
// looks right to it, so it can sit half a beat out for good. Each bar this
// weighs the last `beats` beats' evidence, placed on the loop's grid, for
// its phase ("on", within `on` of a beat) against half a beat over ("off",
// beyond `off`): every kick a vote, and a BACKBEAT clap -- one with another
// clap two beats away and none one beat away, as on 2 and 4 -- `backbeat`
// votes. A clap on every "&" or every beat does not pass, nor a roll. The
// loop moves when the "&" has `ratio` times the evidence and `min` votes,
// and only while the window holds `kicks` kicks.
// Claps already steer the loop at a quarter vote; a quarter cannot outvote
// a broken kick pattern, two backbeat votes can.
struct PhaseCheckConfig {
  double beats = 32;        // the window: 8 bars of 4
  double backbeat = 2.0;    // a backbeat clap's votes (a kick's: 1)
  double ratio = 2.0, min = 8.0;
  // kicks the window must hold, on the beat or on the "&", for the check to
  // judge at all: without a kick pattern (a breakdown) the loop coasts, its
  // grid drifts, and claps alone moved it wrongly on real tracks (6.7)
  double kicks = 8.0;
  double on = 0.1, off = 0.4;  // |place in the beat|, in beats
  double near = 0.1;        // beats: "two beats away" means within this of 2
};

class PhaseCheck {
 public:
  explicit PhaseCheck(const PhaseCheckConfig& c = PhaseCheckConfig()) : c_(c) {}

  void kick(double t) { keep(kicks_, t); }
  void clap(double t) { keep(claps_, t); }

  struct Weight {
    double on = 0, off = 0;
    double kicks = 0;  // the kicks among them, on the beat or the "&"
    double kicks_on = 0, kicks_off = 0;
  };
  // the evidence over the window before `now`, on `pll`'s grid
  Weight weigh(const Pll& pll, double now) const;
  // whether the "&" wins: the loop should move half a beat
  bool wants_move(const Pll& pll, double now) const;

 private:
  // all a window can hold at 132 bpm with a hit every 100 ms is ~145
  static constexpr size_t kHeld = 256;
  static void keep(Ring<double, kHeld>& r, double t) {
    if (r.full()) r.pop_front();
    r.push_back(t);
  }
  PhaseCheckConfig c_;
  Ring<double, kHeld> kicks_, claps_;
};

}  // namespace tactus
