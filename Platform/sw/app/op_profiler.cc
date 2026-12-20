#include "op_profiler.h"

#include <stdio.h>
#include <string.h>

#if defined(__riscv)
static inline uint64_t now_ticks() {
  uint32_t hi, lo, hi2;
  do {
    asm volatile("csrr %0, mcycleh" : "=r"(hi));
    asm volatile("csrr %0, mcycle" : "=r"(lo));
    asm volatile("csrr %0, mcycleh" : "=r"(hi2));
  } while (hi != hi2);
  return ((uint64_t)hi << 32) | lo;
}
#else
#include <chrono>
static inline uint64_t now_ticks() {
  return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
#endif

int OpProfiler::FindOrAdd(const char* tag) {
  for (int i = 0; i < num_entries_; ++i) {
    if (entries_[i].tag == tag || strcmp(entries_[i].tag, tag) == 0) return i;
  }
  if (num_entries_ >= kMaxTags) return kMaxTags - 1;
  entries_[num_entries_].tag = tag;
  entries_[num_entries_].count = 0;
  entries_[num_entries_].ticks = 0;
  return num_entries_++;
}

uint32_t OpProfiler::BeginEvent(const char* tag) {
  npu_op_begin();
  int d = depth_ < kMaxDepth ? depth_ : kMaxDepth - 1;
  stack_tag_[d] = FindOrAdd(tag ? tag : "?");
  depth_++;
  stack_start_[d] = now_ticks();
  return (uint32_t)d;
}

void OpProfiler::EndEvent(uint32_t handle) {
  uint64_t t = now_ticks();
  int d = (int)handle;
  Entry& e = entries_[stack_tag_[d]];
  e.count++;
  e.ticks += t - stack_start_[d];
  if (depth_ > 0) depth_--;
}

void OpProfiler::Reset() {
  num_entries_ = 0;
  depth_ = 0;
}

uint64_t OpProfiler::Total() const {
  uint64_t s = 0;
  for (int i = 0; i < num_entries_; ++i) s += entries_[i].ticks;
  return s;
}

// newlib-nano printf has no %llu: print 64-bit values by hand.
static void print_u64(uint64_t v, int width) {
  char buf[24];
  int n = 0;
  do {
    buf[n++] = (char)('0' + (int)(v % 10));
    v /= 10;
  } while (v && n < 23);
  for (int i = n; i < width; ++i) putchar(' ');
  while (n) putchar(buf[--n]);
}

void OpProfiler::Print(const char* unit) const {
  int idx[kMaxTags];
  for (int i = 0; i < num_entries_; ++i) idx[i] = i;
  for (int i = 0; i < num_entries_; ++i)
    for (int j = i + 1; j < num_entries_; ++j)
      if (entries_[idx[j]].ticks > entries_[idx[i]].ticks) {
        int t = idx[i]; idx[i] = idx[j]; idx[j] = t;
      }
  uint64_t total = Total();
  printf("%-20s %6s %16s %7s\n", "op", "count", unit, "share");
  for (int k = 0; k < num_entries_; ++k) {
    const Entry& e = entries_[idx[k]];
    unsigned permille = total ? (unsigned)((e.ticks * 1000) / total) : 0;
    printf("%-20s %6u ", e.tag, (unsigned)e.count);
    print_u64(e.ticks, 16);
    printf(" %4u.%u%%\n", permille / 10, permille % 10);
  }
  printf("%-20s %6s ", "TOTAL", "");
  print_u64(total, 16);
  printf("\n");
}
