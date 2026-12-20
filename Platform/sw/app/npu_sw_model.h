// Software model of the NPU (member C).  Executes a DESIGN.md v1 descriptor
// exactly as the hardware must: same strides, layout flag, offsets, Qparams,
// TFLM double-rounding requant, zero point and clamp.
//
// It is used
//   * on the host (host_sim), where cfu_raw_op() always maps to software,
//   * on the board with USE_SOFTWARE_CFU=1 (runs the NPU job on the CPU),
//   * as the golden model when generating test vectors for A/B.
#ifndef PLATFORM_SW_APP_NPU_SW_MODEL_H_
#define PLATFORM_SW_APP_NPU_SW_MODEL_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Handles CUSTOM-0 funct3=3 (START / STATUS).
uint32_t npu_sw_model_op(uint32_t funct7, uintptr_t rs1, uintptr_t rs2);

// Runs one descriptor synchronously.  Returns 0 or an NPU_ERR_* code.
uint32_t npu_sw_gemm(const uint32_t* desc);
uint32_t npu_sw_layernorm(const uint32_t* desc);  // NPU_FLAG_LAYERNORM jobs
uint32_t npu_sw_softmax(const uint32_t* desc);    // NPU_FLAG_SOFTMAX jobs

// X reuse (NPU_FLAG_X_REUSE): START emulates the hardware's tag. Counts of
// jobs that took X from the modelled W buffer, and of those whose DDR X the
// CPU had changed since (a driver bug: such a job computes with the old X,
// as the hardware would, and prints a message).
void npu_sw_model_x_reuse(uint32_t* reused, uint32_t* stale);

// TFLM MultiplyByQuantizedMultiplier (double rounding), standalone copy.
int32_t npu_requant(int32_t acc, int32_t mult, int32_t shift);

#ifdef __cplusplus
}
#endif

#endif  // PLATFORM_SW_APP_NPU_SW_MODEL_H_
