// spsc.hpp -- a fixed-size queue between exactly two threads: one pushes
// (the audio thread), one pops (the rest of the program). No locks and no
// allocation, so the audio thread never waits on the other.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>

namespace tactus {

template <class T, size_t N>
class Spsc {
 public:
  // the pushing thread only; false, and nothing queued, when full
  bool push(const T& v) {
    const size_t tail = tail_.load(std::memory_order_relaxed);
    const size_t next = (tail + 1) % N;
    if (next == head_.load(std::memory_order_acquire)) return false;
    items_[tail] = v;
    tail_.store(next, std::memory_order_release);
    return true;
  }
  // the popping thread only; false when empty
  bool pop(T& v) {
    const size_t head = head_.load(std::memory_order_relaxed);
    if (head == tail_.load(std::memory_order_acquire)) return false;
    v = items_[head];
    head_.store((head + 1) % N, std::memory_order_release);
    return true;
  }

 private:
  std::array<T, N> items_{};
  std::atomic<size_t> head_{0}, tail_{0};
};

}  // namespace tactus
