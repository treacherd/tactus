// ring.hpp -- a fixed-size queue: all its memory is inside it, so pushing
// and popping never allocate. What the detector holds events back in, so
// process() is safe on an audio thread.
#pragma once

#include <array>
#include <cstddef>

namespace tactus {

template <class T, size_t N>
class Ring {
 public:
  bool empty() const { return count_ == 0; }
  bool full() const { return count_ == N; }
  size_t size() const { return count_; }
  T& front() { return items_[head_]; }
  const T& front() const { return items_[head_]; }
  T& back() { return items_[(head_ + count_ - 1) % N]; }
  T& at(size_t i) { return items_[(head_ + i) % N]; }  // 0 the front
  const T& at(size_t i) const { return items_[(head_ + i) % N]; }
  void pop_front() {
    head_ = (head_ + 1) % N;
    --count_;
  }
  // false, and nothing changes, when full
  bool push_back(const T& v) {
    if (count_ == N) return false;
    items_[(head_ + count_) % N] = v;
    ++count_;
    return true;
  }

 private:
  std::array<T, N> items_{};
  size_t head_ = 0, count_ = 0;
};

}  // namespace tactus
