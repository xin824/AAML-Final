#include "npu_driver.h"

#include <stdio.h>
#include <string.h>

#include "cfu.h"

#ifndef NPU_ENABLE
#define NPU_ENABLE 1
#endif

// Poll budget before the driver gives up (protects against a hung NPU on the
// board; one poll is a few cycles, so this is far above any real job).
#ifndef NPU_POLL_LIMIT
#define NPU_POLL_LIMIT 0x7fffffffu
#endif

static NpuStats g_stats;

#ifdef NPU_JOB_PROF
// Per-shape job timing (diagnostics only): mcycle from START to DONE.
static inline uint32_t prof_now() {
  uint32_t v;
  asm volatile("csrr %0, mcycle" : "=r"(v));
  return v;
}
struct ProfShape { uint32_t m, n, k, b, count; uint64_t cycles; };
static ProfShape g_prof[16];
static int g_prof_n;
static void prof_add(const NpuDesc* d, uint32_t cyc) {
  const uint32_t* v = d->w;
  int i = 0;
  for (; i < g_prof_n; ++i)
    if (g_prof[i].m == v[NPU_D_M] && g_prof[i].n == v[NPU_D_N] &&
        g_prof[i].k == v[NPU_D_K] && g_prof[i].b == v[NPU_D_BATCH]) break;
  if (i == g_prof_n) {
    if (g_prof_n == 16) return;
    g_prof[i] = ProfShape{v[NPU_D_M], v[NPU_D_N], v[NPU_D_K], v[NPU_D_BATCH], 0, 0};
    ++g_prof_n;
  }
  g_prof[i].count++;
  g_prof[i].cycles += cyc;
}
extern "C" void npu_prof_reset(void) { g_prof_n = 0; }
extern "C" void npu_prof_print(void) {
  uint64_t t = 0;
  printf("NPU jobs:   M    N    K  B count  cycles\n");
  for (int i = 0; i < g_prof_n; ++i) {
    const ProfShape& p = g_prof[i];
    t += p.cycles;
    printf("NPUJOB %4lu %4lu %4lu %2lu %5lu %lu\n", (unsigned long)p.m,
           (unsigned long)p.n, (unsigned long)p.k, (unsigned long)p.b,
           (unsigned long)p.count, (unsigned long)p.cycles);
  }
  printf("NPUJOB total %lu\n", (unsigned long)t);
}
#endif
#ifndef NPU_TRACE_DEFAULT
#define NPU_TRACE_DEFAULT 0
#endif
// .data, not .sbss: must not depend on crt0 clearing small zero-init vars.
static int g_trace __attribute__((section(".data"))) = NPU_TRACE_DEFAULT;

extern "C" {

int npu_enabled(void) { return NPU_ENABLE; }

void npu_set_trace(int on) { g_trace = on; }

const NpuStats* npu_stats(void) { return &g_stats; }
void npu_stats_reset(void) { memset(&g_stats, 0, sizeof(g_stats)); }

uint32_t npu_addr(const void* p) {
  uintptr_t a = (uintptr_t)p;
#if UINTPTR_MAX > 0xffffffffu
  if (a >> 32) return 0;  // host only: the NPU ABI has 32-bit addresses
#endif
  return (uint32_t)a;
}

uint32_t npu_start(const NpuDesc* d) {
  return cfu_raw_op(NPU_FUNCT3, NPU_FUNCT7_START, (CfuWord)d, NPU_DESC_BYTES);
}

uint32_t npu_status(void) {
  return cfu_raw_op(NPU_FUNCT3, NPU_FUNCT7_STATUS, 0, 0);
}

int npu_desc_build(NpuDesc* d, const NpuGemmParams* p, const void* w,
                   const NpuQparam* q) {
  memset(d, 0, sizeof(*d));
  uint32_t* v = d->w;
  v[NPU_D_VERSION] = NPU_DESC_VERSION;
  v[NPU_D_FLAGS] = p->flags;
  v[NPU_D_W_ADDR] = npu_addr(w);
  v[NPU_D_Q_ADDR] = npu_addr(q);
  v[NPU_D_M] = (uint32_t)p->m;
  v[NPU_D_N] = (uint32_t)p->n;
  v[NPU_D_K] = (uint32_t)p->k;
  v[NPU_D_BATCH] = (uint32_t)p->batch;
  v[NPU_D_X_ROW_STRIDE] = (uint32_t)p->x_row_stride;
  v[NPU_D_W_ROW_STRIDE] = (uint32_t)p->w_row_stride;
  v[NPU_D_Y_ROW_STRIDE] = (uint32_t)p->y_row_stride;
  v[NPU_D_X_BATCH_STRIDE] = (uint32_t)p->x_batch_stride;
  v[NPU_D_W_BATCH_STRIDE] = (uint32_t)p->w_batch_stride;
  v[NPU_D_Y_BATCH_STRIDE] = (uint32_t)p->y_batch_stride;
  v[NPU_D_X_OFFSET] = (uint32_t)p->x_offset;
  v[NPU_D_W_OFFSET] = (uint32_t)p->w_offset;
  v[NPU_D_Y_ZERO_POINT] = (uint32_t)p->y_zero_point;
  v[NPU_D_CLAMP_MIN] = (uint32_t)p->clamp_min;
  v[NPU_D_CLAMP_MAX] = (uint32_t)p->clamp_max;
  if ((w && !v[NPU_D_W_ADDR]) || !v[NPU_D_Q_ADDR] || ((uintptr_t)d & 3u) ||
      ((uintptr_t)q & 3u)) {
    printf("npu: descriptor/W/Qparams address not usable (desc=%p w=%p q=%p)\n",
           (void*)d, w, (const void*)q);
    return -1;
  }
  return 0;
}

int npu_ln_desc_build(NpuDesc* d, const NpuLnParams* p) {
  memset(d, 0, sizeof(*d));
  const void* tables[] = {p->addx,   p->subtab,  p->mul128, p->addtab,
                          p->sqall,  p->t127all, p->t129all, p->small};
  uint32_t addr[8];
  for (int i = 0; i < 8; ++i) {
    addr[i] = npu_addr(tables[i]);
    if (i == 0 && !p->fused_add) addr[i] = 0;
    else if (!addr[i] || (addr[i] & 3u)) return -1;
  }
  if (p->rows < 1 || p->rows > 125 || p->n < 1 || p->n > 512 || p->sub_rows < 1 ||
      p->sub_rows > 256 || p->x_stride < p->n || p->y_stride < p->n ||
      (p->other_stride != 0 && p->other_stride < p->n) || ((uintptr_t)d & 3u))
    return -1;
  uint32_t* v = d->w;
  v[NPU_D_VERSION] = NPU_DESC_VERSION;
  v[NPU_D_FLAGS] = NPU_FLAG_LAYERNORM | (p->fused_add ? NPU_FLAG_LN_ADD : 0u);
  v[NPU_LN_D_SMALL_ADDR] = addr[7];
  v[NPU_D_M] = (uint32_t)p->rows;
  v[NPU_D_N] = (uint32_t)p->n;
  v[NPU_LN_D_SUB_ROWS] = (uint32_t)p->sub_rows;
  v[NPU_D_X_ROW_STRIDE] = (uint32_t)p->x_stride;
  v[NPU_LN_D_OTHER_STRIDE] = p->fused_add ? (uint32_t)p->other_stride : 0u;
  v[NPU_D_Y_ROW_STRIDE] = (uint32_t)p->y_stride;
  v[NPU_LN_D_ADDX_ADDR] = addr[0];
  v[NPU_LN_D_SUB_ADDR] = addr[1];
  v[NPU_LN_D_MUL_ADDR] = addr[2];
  v[NPU_LN_D_ADD_ADDR] = addr[3];
  v[NPU_LN_D_SQ_ADDR] = addr[4];
  v[NPU_LN_D_T127_ADDR] = addr[5];
  v[NPU_LN_D_T129_ADDR] = addr[6];
  return 0;
}

int npu_sm_desc_build(NpuDesc* d, const NpuSoftmaxParams* p) {
  memset(d, 0, sizeof(*d));
  const uint32_t tables = npu_addr(p->tables);
  if (!tables || (tables & 3u) || p->rows < 1 || p->rows > 65535 || p->n < 1 ||
      p->n > 256 || p->x_stride < p->n || p->y_stride < p->n || ((uintptr_t)d & 3u))
    return -1;
  uint32_t* v = d->w;
  v[NPU_D_VERSION] = NPU_DESC_VERSION;
  v[NPU_D_FLAGS] = NPU_FLAG_SOFTMAX;
  v[NPU_SM_D_TABLE_ADDR] = tables;
  v[NPU_D_M] = (uint32_t)p->rows;
  v[NPU_D_N] = (uint32_t)p->n;
  v[NPU_D_X_ROW_STRIDE] = (uint32_t)p->x_stride;
  v[NPU_D_Y_ROW_STRIDE] = (uint32_t)p->y_stride;
  return 0;
}

static void print_desc(const char* why, const NpuDesc* d, uint32_t code) {
  const uint32_t* v = d->w;
  printf("npu: %s (code 0x%lx) desc@%p flags=%lu M=%lu N=%lu K=%lu batch=%lu "
         "X=0x%08lx W=0x%08lx Y=0x%08lx Q=0x%08lx\n",
         why, (unsigned long)code, (const void*)d, (unsigned long)v[NPU_D_FLAGS],
         (unsigned long)v[NPU_D_M], (unsigned long)v[NPU_D_N],
         (unsigned long)v[NPU_D_K], (unsigned long)v[NPU_D_BATCH],
         (unsigned long)v[NPU_D_X_ADDR], (unsigned long)v[NPU_D_W_ADDR],
         (unsigned long)v[NPU_D_Y_ADDR], (unsigned long)v[NPU_D_Q_ADDR]);
}

int npu_run(NpuDesc* d, const void* x, const void* w, void* y) {
  d->w[NPU_D_X_ADDR] = npu_addr(x);
  d->w[NPU_D_Y_ADDR] = npu_addr(y);
  if (w) d->w[NPU_D_W_ADDR] = npu_addr(w);
  const int has_w = !(d->w[NPU_D_FLAGS] & NPU_FLAG_SOFTMAX);  // one input only
  if (!d->w[NPU_D_X_ADDR] || !d->w[NPU_D_Y_ADDR] || (has_w && !d->w[NPU_D_W_ADDR])) {
    print_desc("X/W/Y address not usable", d, 0);
    return -1;
  }
  if (g_trace) print_desc("start", d, 0);

  // v1 is synchronous, so the NPU should never be busy here; retry anyway.
#ifdef NPU_JOB_PROF
  const uint32_t prof_t0 = prof_now();
#endif
  uint32_t r;
  uint32_t tries = 0;
  while ((r = npu_start(d)) == NPU_START_REJECT_BUSY) {
    ++g_stats.busy_retries;
    if (++tries == NPU_POLL_LIMIT) {
      print_desc("START rejected: NPU stays busy", d, r);
      return -1;
    }
  }
  if (r != NPU_START_ACCEPTED) {
    print_desc("START failed", d, r);
    return -1;
  }
  if (g_trace) printf("npu: accepted\n");

  uint32_t s;
  uint32_t polls = 0;
  for (;;) {
    s = npu_status();
    uint32_t state = s & 0xffu;
    if (state == NPU_STATE_DONE) break;
    if (state == NPU_STATE_ERROR || state == NPU_STATE_IDLE) {
      print_desc(state == NPU_STATE_IDLE ? "STATUS went IDLE without DONE"
                                         : "STATUS = ERROR",
                 d, s);
      return -1;
    }
    if (++polls == NPU_POLL_LIMIT) {
      print_desc("timeout waiting for DONE", d, s);
      return -1;
    }
  }
#ifdef NPU_JOB_PROF
  prof_add(d, prof_now() - prof_t0);
#endif
  if (g_trace) printf("npu: done polls=%lu\n", (unsigned long)polls);
  ++g_stats.jobs;
  g_stats.macs += (uint64_t)d->w[NPU_D_M] * d->w[NPU_D_N] * d->w[NPU_D_K] *
                  d->w[NPU_D_BATCH];
  return 0;
}

}  // extern "C"
