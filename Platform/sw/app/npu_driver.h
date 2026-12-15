// NPU driver (member C).  Implements the HW/SW interface of DESIGN.md v1:
//
//   START  : CUSTOM-0, funct3=3, funct7=0, rs1 = descriptor address, rs2 = 96
//            returns 0 ACCEPTED / 1 REJECT_BUSY / 2 BAD_ARG
//   STATUS : CUSTOM-0, funct3=3, funct7=1
//            [7:0] 0 IDLE / 1 BUSY / 2 DONE / 3 ERROR, [15:8] error code
//
// One descriptor = one whole FC or BATCH_MATMUL operator.  Coherence is done
// by hardware (DESIGN.md section 6), so the driver issues no CBO instructions.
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

// Descriptor word 1 (flags)
#define NPU_FLAG_W_KN (1u << 0)       // W stored [K][N] (else [N][K])
#define NPU_FLAG_Q_PER_COL (1u << 1)  // one Qparams record per output column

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
int npu_run(NpuDesc* d, const void* x, const void* w, void* y);

// Raw instructions (exposed for tests).
uint32_t npu_start(const NpuDesc* d);
uint32_t npu_status(void);

// Print every descriptor before START (debug).
void npu_set_trace(int on);

// Simple statistics since boot / last reset.
typedef struct {
  uint32_t jobs;
  uint32_t busy_retries;
  uint64_t macs;
} NpuStats;
const NpuStats* npu_stats(void);
void npu_stats_reset(void);

#ifdef __cplusplus
}
#endif

#endif  // PLATFORM_SW_APP_NPU_DRIVER_H_
