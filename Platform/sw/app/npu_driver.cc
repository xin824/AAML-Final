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

#if defined(NPU_JOB_PROF) || defined(NPU_DDR_DIAG)
// Job timing (diagnostics only): mcycle from START to DONE.
static inline uint32_t prof_now() {
  uint32_t v;
  asm volatile("csrr %0, mcycle" : "=r"(v));
  return v;
}
#endif
#ifdef NPU_JOB_PROF
// LayerNorm jobs all have K = 0: each op is told apart by its small-table
// block (tag) and printed with its order of first appearance.
struct ProfShape { uint32_t m, n, k, b, tag, count; uint64_t cycles; };
static ProfShape g_prof[32];
static int g_prof_n;
static void prof_add(const NpuDesc* d, uint32_t cyc) {
  const uint32_t* v = d->w;
  const uint32_t tag = (v[NPU_D_FLAGS] & NPU_FLAG_LAYERNORM) ? v[NPU_LN_D_SMALL_ADDR] : 0u;
  int i = 0;
  for (; i < g_prof_n; ++i)
    if (g_prof[i].m == v[NPU_D_M] && g_prof[i].n == v[NPU_D_N] &&
        g_prof[i].k == v[NPU_D_K] && g_prof[i].b == v[NPU_D_BATCH] && g_prof[i].tag == tag)
      break;
  if (i == g_prof_n) {
    if (g_prof_n == 32) return;
    g_prof[i] = ProfShape{v[NPU_D_M], v[NPU_D_N], v[NPU_D_K], v[NPU_D_BATCH], tag, 0, 0};
    ++g_prof_n;
  }
  g_prof[i].count++;
  g_prof[i].cycles += cyc;
}
extern "C" void npu_prof_reset(void) { g_prof_n = 0; }
extern "C" void npu_prof_print(void) {
  uint64_t t = 0;
  printf("NPU jobs:   M    N    K  B count  cycles\n");
  int ln = 0;
  for (int i = 0; i < g_prof_n; ++i) {
    const ProfShape& p = g_prof[i];
    t += p.cycles;
    printf("NPUJOB %4lu %4lu %4lu %2lu %5lu %lu", (unsigned long)p.m,
           (unsigned long)p.n, (unsigned long)p.k, (unsigned long)p.b,
           (unsigned long)p.count, (unsigned long)p.cycles);
    if (p.tag) printf(" LN%d", ln++);
    printf("\n");
  }
  printf("NPUJOB total %lu\n", (unsigned long)t);
}
#endif
#ifdef NPU_DDR_DIAG
// DDR access-pattern diagnostics (not part of the normal build): log the
// GEMM jobs of the first inference with the DDR bank of X, W and Y, then,
// after all tests, replay one FFN1 and one 125x512x512 FC with W and Y moved
// to other banks or another Y row stride (timing only: the replays write to
// unused heap memory, or to the activation buffer the job already wrote).
// The MIG maps BANK_ROW_COLUMN: bank = DDR offset bits [27:25] (32 MiB each),
// and one DDR row holds 2 KiB.
struct DiagJob { uint32_t flags, m, n, k, b, x, w, y, ys, cyc; };
static DiagJob g_dj[100];
static int g_dj_n, g_dj_full;
static NpuDesc g_d_ffn1[8], g_d_fc512, g_d_run;
static int g_d_ffn1_n, g_d_fc512_n;
static unsigned bank_of(uint32_t a) { return ((a - 0x60000000u) >> 25) & 7u; }
static void diag_log(const NpuDesc* d, uint32_t cyc) {
  if (g_dj_full) return;
  const uint32_t* v = d->w;
  if (v[NPU_D_FLAGS] & (NPU_FLAG_LAYERNORM | NPU_FLAG_SOFTMAX)) return;
  if (g_dj_n < 100)
    g_dj[g_dj_n++] = DiagJob{v[NPU_D_FLAGS], v[NPU_D_M], v[NPU_D_N], v[NPU_D_K],
                             v[NPU_D_BATCH], v[NPU_D_X_ADDR], v[NPU_D_W_ADDR],
                             v[NPU_D_Y_ADDR], v[NPU_D_Y_ROW_STRIDE], cyc};
  if (v[NPU_D_M] == 125 && v[NPU_D_K] == 512 && v[NPU_D_BATCH] == 1) {
    if (v[NPU_D_N] == 2048 && g_d_ffn1_n < 8) memcpy(&g_d_ffn1[g_d_ffn1_n++], d, sizeof(*d));
    if (v[NPU_D_N] == 512 && !g_d_fc512_n) { memcpy(&g_d_fc512, d, sizeof(*d)); g_d_fc512_n = 1; }
  }
}
extern "C" void npu_diag_inference_done(void) { g_dj_full = 1; }
static uint32_t diag_run(NpuDesc* d) {
  const uint32_t t0 = prof_now();
  uint32_t r;
  while ((r = npu_start(d)) == NPU_START_REJECT_BUSY) {}
  if (r != NPU_START_ACCEPTED) return 0xffffffffu;
  for (;;) {
    const uint32_t st = npu_status() & 0xffu;
    if (st == NPU_STATE_DONE) break;
    if (st == NPU_STATE_ERROR || st == NPU_STATE_IDLE) return 0xfffffffeu;
  }
  return prof_now() - t0;
}
static void diag_case(const char* name, const NpuDesc* base, uint32_t w, uint32_t y,
                      uint32_t ys) {
  g_d_run = *base;
  uint32_t* v = g_d_run.w;
  v[NPU_D_FLAGS] &= ~NPU_FLAG_X_REUSE;  // the replays rewrite DDR: never reuse
  if (w) v[NPU_D_W_ADDR] = w;
  if (y) v[NPU_D_Y_ADDR] = y;
  if (ys) v[NPU_D_Y_ROW_STRIDE] = ys;
  printf("DDRDIAG %-20s W=%08lx(b%u) Y=%08lx(b%u) ys=%4lu", name,
         (unsigned long)v[NPU_D_W_ADDR], bank_of(v[NPU_D_W_ADDR]),
         (unsigned long)v[NPU_D_Y_ADDR], bank_of(v[NPU_D_Y_ADDR]),
         (unsigned long)v[NPU_D_Y_ROW_STRIDE]);
  for (int i = 0; i < 3; ++i) printf(" %lu", (unsigned long)diag_run(&g_d_run));
  printf("\n");
}
extern "C" void npu_ddr_diag(void) {
  printf("\nDDRJOB    M    N    K  B  X  W  Y ystride cycles   (test 0, GEMM jobs)\n");
  for (int i = 0; i < g_dj_n; ++i) {
    const DiagJob& j = g_dj[i];
    printf("DDRJOB %4lu %4lu %4lu %2lu b%u b%u b%u %5lu %lu\n", (unsigned long)j.m,
           (unsigned long)j.n, (unsigned long)j.k, (unsigned long)j.b, bank_of(j.x),
           bank_of(j.w), bank_of(j.y), (unsigned long)j.ys, (unsigned long)j.cyc);
  }
  if (!g_d_ffn1_n || !g_d_fc512_n) {
    printf("DDRDIAG: FFN1 or 125x512x512 job not found\n");
    return;
  }
  const NpuDesc* f0 = &g_d_ffn1[0];
  diag_case("ffn1[0] as run", f0, 0, 0, 0);
  diag_case("ffn1[last] as run", &g_d_ffn1[g_d_ffn1_n - 1], 0, 0, 0);
  diag_case("ffn1 Y->b2", f0, 0, 0x64000000u, 0);
  diag_case("ffn1 W->b1", f0, 0x63600000u, 0, 0);
  diag_case("ffn1 W->b2 Y->b3", f0, 0x64400000u, 0x66000000u, 0);
  diag_case("ffn1 W->b2 Y->b2", f0, 0x64400000u, 0x64000000u, 0);
  diag_case("ffn1 Y->b3 ys=4096", f0, 0, 0x66000000u, 4096);
  diag_case("fc512 as run", &g_d_fc512, 0, 0, 0);
  diag_case("fc512 Y->b3 ys=512", &g_d_fc512, 0, 0x66000000u, 512);
  diag_case("fc512 Y->b3 ys=1024", &g_d_fc512, 0, 0x66000000u, 1024);
  diag_case("fc512 Y->b3 ys=2048", &g_d_fc512, 0, 0x66000000u, 2048);
  printf("DDRDIAG done\n");
}
#endif
#ifndef NPU_TRACE_DEFAULT
#define NPU_TRACE_DEFAULT 0
#endif
// .data, not .sbss: must not depend on crt0 clearing small zero-init vars.
static int g_trace __attribute__((section(".data"))) = NPU_TRACE_DEFAULT;
// X reuse: g_op_seq counts operators (npu_op_begin); g_job_op is g_op_seq of
// the last job that succeeded, 0 if the last job failed or after a barrier.
static uint32_t g_op_seq __attribute__((section(".data"))) = 1;
static uint32_t g_job_op __attribute__((section(".data"))) = 0;

extern "C" {

int npu_enabled(void) { return NPU_ENABLE; }

void npu_op_begin(void) {
  if (++g_op_seq == 0) g_op_seq = 1;  // 0 is never an operator
}

void npu_reuse_barrier(void) { g_job_op = 0; }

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
  const void* tables[] = {p->sqall, p->t127all, p->t129all, p->small};
  uint32_t addr[4];
  for (int i = 0; i < 4; ++i) {
    addr[i] = npu_addr(tables[i]);
    if (!addr[i] || (addr[i] & 3u)) return -1;
  }
  if (p->rows < 1 || p->rows > 125 || p->n < 1 || p->n > 512 || p->x_stride < p->n ||
      p->y_stride < p->n || (p->other_stride != 0 && p->other_stride < p->n) ||
      p->zx < -128 || p->zx > 127 || p->z7 < -128 || p->z7 > 127 || ((uintptr_t)d & 3u) ||
      (p->gather && (!p->fused_add || p->gather_max >= (1u << 28))))
    return -1;
  uint32_t* v = d->w;
  v[NPU_D_VERSION] = NPU_DESC_VERSION;
  v[NPU_D_FLAGS] = NPU_FLAG_LAYERNORM | (p->fused_add ? NPU_FLAG_LN_ADD : 0u) |
                   (p->gather ? NPU_FLAG_LN_GATHER : 0u);
  v[NPU_LN_D_GATHER_MAX] = p->gather ? p->gather_max : 0u;
  v[NPU_LN_D_SMALL_ADDR] = addr[3];
  v[NPU_D_M] = (uint32_t)p->rows;
  v[NPU_D_N] = (uint32_t)p->n;
  v[NPU_D_X_ROW_STRIDE] = (uint32_t)p->x_stride;
  v[NPU_LN_D_OTHER_STRIDE] = p->fused_add ? (uint32_t)p->other_stride : 0u;
  v[NPU_D_Y_ROW_STRIDE] = (uint32_t)p->y_stride;
  v[NPU_LN_D_MUL_ZP] = (uint32_t)(uint8_t)p->zx | ((uint32_t)(uint8_t)p->z7 << 8);
  v[NPU_LN_D_SQ_ADDR] = addr[0];
  v[NPU_LN_D_T127_ADDR] = addr[1];
  v[NPU_LN_D_T129_ADDR] = addr[2];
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
  // X reuse only right after the previous operator's last job (see header).
  uint32_t flags = d->w[NPU_D_FLAGS] & ~NPU_FLAG_X_REUSE;
  if (!(flags & (NPU_FLAG_LAYERNORM | NPU_FLAG_SOFTMAX)) && g_job_op != 0 &&
      g_op_seq == g_job_op + 1) {
    flags |= NPU_FLAG_X_REUSE;
    ++g_stats.x_reuse;
  }
  d->w[NPU_D_FLAGS] = flags;
  g_job_op = 0;  // until this job is DONE
  if (g_trace) print_desc("start", d, 0);

  // v1 is synchronous, so the NPU should never be busy here; retry anyway.
#if defined(NPU_JOB_PROF) || defined(NPU_DDR_DIAG)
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
#if defined(NPU_JOB_PROF) || defined(NPU_DDR_DIAG)
  const uint32_t prof_cyc = prof_now() - prof_t0;
#endif
#ifdef NPU_JOB_PROF
  prof_add(d, prof_cyc);
#endif
#ifdef NPU_DDR_DIAG
  diag_log(d, prof_cyc);
#endif
  if (g_trace) printf("npu: done polls=%lu\n", (unsigned long)polls);
  g_job_op = g_op_seq;
  ++g_stats.jobs;
  g_stats.macs += (uint64_t)d->w[NPU_D_M] * d->w[NPU_D_N] * d->w[NPU_D_K] *
                  d->w[NPU_D_BATCH];
  return 0;
}

}  // extern "C"
