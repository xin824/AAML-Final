// Per-op profiler for TFLM (MicroProfilerInterface).
// Host: ticks = nanoseconds (steady_clock).  RISC-V: ticks = mcycle.
// Usage: OpProfiler prof; MicroInterpreter interp(..., nullptr, &prof);
//        prof.Reset(); interp.Invoke(); prof.Print();
#ifndef PLATFORM_SW_APP_OP_PROFILER_H_
#define PLATFORM_SW_APP_OP_PROFILER_H_

#include <stdint.h>
#include "tensorflow/lite/micro/micro_profiler_interface.h"

class OpProfiler : public tflite::MicroProfilerInterface {
 public:
  static const int kMaxTags = 48;
  static const int kMaxDepth = 8;

  uint32_t BeginEvent(const char* tag) override;
  void EndEvent(uint32_t handle) override;

  void Reset();
  // Print a per-op-type table (count, total ticks, share), sorted by total.
  void Print(const char* tick_unit) const;
  uint64_t Total() const;

 private:
  struct Entry {
    const char* tag;
    uint32_t count;
    uint64_t ticks;
  };
  int FindOrAdd(const char* tag);

  Entry entries_[kMaxTags] = {};
  int num_entries_ = 0;
  int stack_tag_[kMaxDepth] = {};
  uint64_t stack_start_[kMaxDepth] = {};
  int depth_ = 0;
};

#endif  // PLATFORM_SW_APP_OP_PROFILER_H_
