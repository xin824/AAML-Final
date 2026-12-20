// NPU driver (member C).  Implements the HW/SW interface of DESIGN.md v1:
//
//   START  : CUSTOM-0, funct3=3, funct7=0, rs1 = descriptor address, rs2 = 96
//            returns 0 ACCEPTED / 1 REJECT_BUSY / 2 BAD_ARG
//   STATUS : CUSTOM-0, funct3=3, funct7=1
//            [7:0] 0 IDLE / 1 BUSY / 2 DONE / 3 ERROR, [15:8] error code
//
// One descriptor = one whole FC, BATCH_MATMUL, LayerNorm or softmax operator.
// Coherence is done by hardware (DESIGN.md section 6), so the driver issues no
// CBO instructions.
//
// The kernels in tflm_patches only use this header; the instruction itself is
// issued in npu_driver.cc so that USE_SOFTWARE_CFU / host builds can swap the
// hardware for npu_sw_model.cc without touching the kernels.
#ifndef PLATFORM_SW_APP_NPU_DRIVER_H_
#define PLATFORM_SW_APP_NPU_DRIVER_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NPU_FUNCT3 3
#define NPU_FUNCT7_START 0
#define NPU_FUNCT7_STATUS 1

#define NPU_DESC_WORDS 24
#define NPU_DESC_BYTES 96
#define NPU_DESC_VERSION 1

// START return codes
#define NPU_START_ACCEPTED 0
#define NPU_START_REJECT_BUSY 1
#define NPU_START_BAD_ARG 2

// STATUS[7:0]
#define NPU_STATE_IDLE 0
#define NPU_STATE_BUSY 1
#define NPU_STATE_DONE 2
#define NPU_STATE_ERROR 3

// STATUS[15:8] when ERROR
#define NPU_ERR_BAD_DESC 1
#define NPU_ERR_AXI_READ 2
#define NPU_ERR_AXI_WRITE 3
#define NPU_ERR_COHERENCE 4
#define NPU_ERR_LAYERNORM 5  // LAYERNORM: a row's variance has no RSQRT
#define NPU_ERR_GATHER 6     // LAYERNORM gather: a row offset > gather_max

// Descriptor word 1 (flags)
#define NPU_FLAG_W_KN (1u << 0)       // W stored [K][N] (else [N][K])
#define NPU_FLAG_Q_PER_COL (1u << 1)  // one Qparams record per output column
#define NPU_FLAG_LAYERNORM (1u << 2)  // LayerNorm job, see NpuLnParams
#define NPU_FLAG_LN_ADD (1u << 3)     // LAYERNORM: x = ADD(X row, other row)
#define NPU_FLAG_SOFTMAX (1u << 4)    // softmax job, see NpuSoftmaxParams
#define NPU_FLAG_LN_GATHER (1u << 5)  // LAYERNORM: X row r at X + off[r]
// FC/BMM: the CPU wrote no byte of X since the previous job's DONE, so the
// NPU may take X from its W buffer if that job left exactly these rows there
// (DESIGN.md, X reuse). npu_run sets or clears it on every job.
#define NPU_FLAG_X_REUSE (1u << 6)

// Descriptor word indices
enum {
  NPU_D_VERSION = 0,
  NPU_D_FLAGS = 1,
  NPU_D_X_ADDR = 2,
  NPU_D_W_ADDR = 3,
  NPU_D_Y_ADDR = 4,
  NPU_D_Q_ADDR = 5,
  NPU_D_M = 6,
  NPU_D_N = 7,
  NPU_D_K = 8,
  NPU_D_BATCH = 9,
  NPU_D_X_ROW_STRIDE = 10,
  NPU_D_W_ROW_STRIDE = 11,
  NPU_D_Y_ROW_STRIDE = 12,
  NPU_D_X_BATCH_STRIDE = 13,
  NPU_D_W_BATCH_STRIDE = 14,
  NPU_D_Y_BATCH_STRIDE = 15,
  NPU_D_X_OFFSET = 16,
  NPU_D_W_OFFSET = 17,
  NPU_D_Y_ZERO_POINT = 18,
  NPU_D_CLAMP_MIN = 19,
  NPU_D_CLAMP_MAX = 20,
  // 21..23 reserved, must be 0
};

// LAYERNORM descriptor words that differ from the GEMM meaning (DESIGN.md).
enum {
  NPU_LN_D_OTHER_ADDR = NPU_D_W_ADDR,         // residual ADD operand (or X)
  NPU_LN_D_SMALL_ADDR = NPU_D_Q_ADDR,         // small-table block, see below
  NPU_LN_D_OTHER_STRIDE = NPU_D_W_ROW_STRIDE, // 0: one row for all rows
  NPU_LN_D_MUL_ZP = 13,                       // bits 7:0 zx, 15:8 z7 (int8)
  NPU_LN_D_GATHER_MAX = 14,                   // gather: largest valid off[r]
  NPU_LN_D_SQ_ADDR = 17,
  NPU_LN_D_T127_ADDR = 18,
  NPU_LN_D_T129_ADDR = 19,
};

// SOFTMAX descriptor word that differs from the GEMM meaning (DESIGN.md).
enum { NPU_SM_D_TABLE_ADDR = NPU_D_Q_ADDR };

typedef struct {
  uint32_t w[NPU_DESC_WORDS];
} NpuDesc;

// Qparams record: three little-endian int32, 12 bytes.
typedef struct {
  int32_t bias;   // bias' for FC (input zero point folded in), 0 for BMM
  int32_t mult;   // TFLM quantized multiplier
  int32_t shift;  // TFLM shift (>0 left, <0 right)
} NpuQparam;

// Geometry of one job, in elements / bytes, filled by the kernels.
typedef struct {
  uint32_t flags;
  int32_t m, n, k, batch;
  int32_t x_row_stride, w_row_stride, y_row_stride;
  int32_t x_batch_stride, w_batch_stride, y_batch_stride;
  int32_t x_offset, w_offset, y_zero_point, clamp_min, clamp_max;
} NpuGemmParams;

// LayerNorm (custom op AAML_LAYERNORM): the NPU evaluates each row with the
// tables and thresholds the kernel builds in Prepare (aaml_layernorm.cc,
// index v + 128 for an int8 v), so the output equals the CPU kernel's bit by
// bit.
//   x    = fused_add ? QX(x1[X + 128] + x2[other + 128]) : X
//   mean = i - 128 for the largest i with thr1[i] <= sum(x)
//   var  = the same with thr2 and sum(sqall[mean + 128][x + 128])
//   r    = rsqtab[var + 128]   (error if rsqok[var + 128] == 0)
//   t7   = t127all[r + 128][c],  t9 = t129all[mean + 128][t7 + 128]
//   t130 = QS(s1[idx[c]] + s2[t9 + 128]),  t128 = QM((x - zx) * (t7 - z7))
//   y[c] = QA(a1[t128 + 128] + a2[t130 + 128])
// QT(v) = npu_ln_quant(thrT, v, w): i - 128 for the largest i in 1..255 with
// thrT[i] <= v (-128 if none), computed in w-bit two's complement (w = 30,
// and 18 for QM): sums wrap to w bits and thresholds are sign-extended from
// their low w bits. The kernel keeps every value in range, so nothing wraps.
// gather (needs fused_add): X row r starts at X + off[r], off = the int32
// array at NPU_LN_SM_GO of the small-table block (an embedding GATHER fused
// into the LayerNorm: the kernel writes off[r] = id[r] * n before each run);
// a row with off[r] > gather_max (unsigned) ends the job with NPU_ERR_GATHER.
typedef struct {
  int32_t rows, n;                           // rows 1..125, n 1..512
  int32_t x_stride, other_stride, y_stride;  // other_stride 0: one row
  int fused_add;
  int gather;
  uint32_t gather_max;   // < 2^28
  int32_t zx, z7;        // MUL(x, t127) zero points, int8 range
  const int8_t* sqall;   // [256][256]
  const int8_t* t127all; // [256][n]
  const int8_t* t129all; // [256][256]
  const void* small;     // NPU_LN_SMALL_BYTES (_GATHER), offsets NPU_LN_SM_*
} NpuLnParams;
// Small-table block: int32 tables of 256 entries (entry 0 of a threshold
// table is unused), except rsqtab (int8), rsqok (uint8) and idx (uint8 per
// column c < n: the s1 entry of the column). The X tables are read only by a
// fused_add job.
enum {
  NPU_LN_SM_THR1 = 0,
  NPU_LN_SM_THR2 = 1024,
  NPU_LN_SM_RSQ = 2048,
  NPU_LN_SM_OK = 2304,
  NPU_LN_SM_IDX = 2560,
  NPU_LN_SM_S1 = 3072,
  NPU_LN_SM_S2 = 4096,
  NPU_LN_SM_ST = 5120,
  NPU_LN_SM_MT = 6144,
  NPU_LN_SM_A1 = 7168,
  NPU_LN_SM_A2 = 8192,
  NPU_LN_SM_AT = 9216,
  NPU_LN_SM_X1 = 10240,
  NPU_LN_SM_X2 = 11264,
  NPU_LN_SM_XT = 12288,
  NPU_LN_SMALL_BYTES = 13312,
  NPU_LN_SM_GO = 13312,            // gather: int32 off[rows]
  NPU_LN_SMALL_BYTES_GATHER = 14336,
};

// QT of the LayerNorm job (see above).
static inline int32_t npu_ln_quant(const int32_t* thr, int32_t v, int w) {
  const int sh = 32 - w;
  const int32_t x = (int32_t)((uint32_t)v << sh) >> sh;
  int i = 0;
  for (int step = 128; step > 0; step >>= 1)
    if ((int32_t)((uint32_t)thr[i + step] << sh) >> sh <= x) i += step;
  return i - 128;
}

// Softmax over each row of n int8 values with the arithmetic of TFLM's int8
// reference softmax; exp() comes from the tables the kernel builds in Prepare
// (softmax.cc), so the output equals the CPU kernel's bit by bit.
//   y = lut[x + 128],  k = max(y) - y,  s = sum(exp_acc[k])
//   r = GetReciprocal(s, 12, &bits)
//   out = min(127, RoundingDivideByPOT(SRDHM(exp0[k], r), bits + 23) - 128)
typedef struct {
  int32_t rows, n;             // rows 1..65535, n 1..256
  int32_t x_stride, y_stride;
  const void* tables;          // NPU_SM_TABLE_BYTES: int32 exp0[256], int32
                               // exp_acc[256] (both indexed by k, 0 where the
                               // reference skips the element), int8 lut[256]
} NpuSoftmaxParams;
#define NPU_SM_TABLE_BYTES 2304

// 1 if the kernels should use the NPU (build flag NPU_ENABLE, default 1).
int npu_enabled(void);

// DDR byte address of a buffer as the NPU sees it.  On the board this is the
// pointer itself; on the host it fails (returns 0) for pointers above 4 GiB.
uint32_t npu_addr(const void* p);

// Fills every field except the X/Y addresses (which are only known in Eval).
// w may be NULL when W is an activation (BMM); it is then passed to npu_run.
// Returns 0 on success, -1 if a pointer cannot be expressed as an address.
int npu_desc_build(NpuDesc* d, const NpuGemmParams* p, const void* w,
                   const NpuQparam* q);

// Sets the X/Y (and W, if w != NULL) addresses, issues START and polls STATUS
// until DONE.  Returns 0 on success; on failure prints the reason, returns -1.
// It sets NPU_FLAG_X_REUSE on an FC/BMM job only when the last NPU job
// succeeded in the operator just before this one and this is the operator's
// first job: TFLM runs nothing else in between, and the kernels write no
// tensor byte around npu_run, so the CPU wrote nothing the NPU reads.
int npu_run(NpuDesc* d, const void* x, const void* w, void* y);

// X reuse bookkeeping. npu_op_begin: an operator starts (the TFLM profiler
// hook calls it, op_profiler.h). npu_reuse_barrier: the CPU is about to write
// NPU-visible data outside an operator (e.g. the model inputs before Invoke).
// Without npu_op_begin calls no job ever sets NPU_FLAG_X_REUSE.
void npu_op_begin(void);
void npu_reuse_barrier(void);

// Builds a LAYERNORM descriptor; run it with npu_run(d, x, other (or x), y).
// Returns -1 (without a message) if the NPU cannot run this shape or a table
// is not word aligned, so the caller can keep the CPU path.
int npu_ln_desc_build(NpuDesc* d, const NpuLnParams* p);

// Same for a SOFTMAX descriptor; run it with npu_run(d, x, NULL, y).
int npu_sm_desc_build(NpuDesc* d, const NpuSoftmaxParams* p);

// Raw instructions (exposed for tests).
uint32_t npu_start(const NpuDesc* d);
uint32_t npu_status(void);

// Print every descriptor before START (debug).
void npu_set_trace(int on);

// Simple statistics since boot / last reset.
typedef struct {
  uint32_t jobs;
  uint32_t busy_retries;
  uint32_t x_reuse;  // jobs started with NPU_FLAG_X_REUSE
  uint64_t macs;
} NpuStats;
const NpuStats* npu_stats(void);
void npu_stats_reset(void);

#ifdef __cplusplus
}
#endif

#endif  // PLATFORM_SW_APP_NPU_DRIVER_H_
