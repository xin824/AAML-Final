#include "npu_sw_model.h"

#include "npu_driver.h"

namespace {

uint32_t g_state = NPU_STATE_IDLE;
uint32_t g_error = 0;

inline const int8_t* at(uint32_t base, int64_t off) {
  return reinterpret_cast<const int8_t*>((uintptr_t)base + (intptr_t)off);
}

// gemmlowp::SaturatingRoundingDoublingHighMul (int32)
int32_t srdhm(int32_t a, int32_t b) {
  if (a == b && a == INT32_MIN) return INT32_MAX;
  int64_t ab = (int64_t)a * (int64_t)b;
  int32_t nudge = ab >= 0 ? (1 << 30) : (1 - (1 << 30));
  return (int32_t)((ab + nudge) / (1ll << 31));
}

// gemmlowp::RoundingDivideByPOT (int32)
int32_t rdbpot(int32_t x, int exponent) {
  const int32_t mask = (int32_t)((1ll << exponent) - 1);
  const int32_t remainder = x & mask;
  const int32_t threshold = (mask >> 1) + (x < 0 ? 1 : 0);
  return (x >> exponent) + (remainder > threshold ? 1 : 0);
}

}  // namespace

extern "C" {

int32_t npu_requant(int32_t acc, int32_t mult, int32_t shift) {
  const int left = shift > 0 ? shift : 0;
  const int right = shift > 0 ? 0 : -shift;
  // x * (1 << left) with int32 wrap-around, as in the TFLM reference.
  const int32_t x = (int32_t)((uint32_t)acc << left);
  return rdbpot(srdhm(x, mult), right);
}

uint32_t npu_sw_gemm(const uint32_t* v) {
  if (v[NPU_D_VERSION] != NPU_DESC_VERSION) return NPU_ERR_BAD_DESC;
  if (v[NPU_D_FLAGS] & ~(NPU_FLAG_W_KN | NPU_FLAG_Q_PER_COL)) return NPU_ERR_BAD_DESC;
  for (int i = 21; i < NPU_DESC_WORDS; ++i)
    if (v[i]) return NPU_ERR_BAD_DESC;

  const int32_t M = (int32_t)v[NPU_D_M], N = (int32_t)v[NPU_D_N];
  const int32_t K = (int32_t)v[NPU_D_K], B = (int32_t)v[NPU_D_BATCH];
  const int32_t cmin = (int32_t)v[NPU_D_CLAMP_MIN];
  const int32_t cmax = (int32_t)v[NPU_D_CLAMP_MAX];
  if (M <= 0 || N <= 0 || K <= 0 || B <= 0 || cmin > cmax) return NPU_ERR_BAD_DESC;

  const bool w_kn = v[NPU_D_FLAGS] & NPU_FLAG_W_KN;
  const bool q_per_col = v[NPU_D_FLAGS] & NPU_FLAG_Q_PER_COL;
  const uint32_t X = v[NPU_D_X_ADDR], W = v[NPU_D_W_ADDR];
  const uint32_t Y = v[NPU_D_Y_ADDR], Q = v[NPU_D_Q_ADDR];
  const int64_t xrs = (int32_t)v[NPU_D_X_ROW_STRIDE];
  const int64_t wrs = (int32_t)v[NPU_D_W_ROW_STRIDE];
  const int64_t yrs = (int32_t)v[NPU_D_Y_ROW_STRIDE];
  const int64_t xbs = (int32_t)v[NPU_D_X_BATCH_STRIDE];
  const int64_t wbs = (int32_t)v[NPU_D_W_BATCH_STRIDE];
  const int64_t ybs = (int32_t)v[NPU_D_Y_BATCH_STRIDE];
  const int32_t xo = (int32_t)v[NPU_D_X_OFFSET];
  const int32_t wo = (int32_t)v[NPU_D_W_OFFSET];
  const int32_t yzp = (int32_t)v[NPU_D_Y_ZERO_POINT];
  if (!X || !W || !Y || !Q || (Q & 3u)) return NPU_ERR_BAD_DESC;
  const int32_t* qp = reinterpret_cast<const int32_t*>((uintptr_t)Q);

  // W element (n, k): [N][K] -> n*wrs + k ; [K][N] -> k*wrs + n
  const int64_t w_n_step = w_kn ? 1 : wrs;
  const int64_t w_k_step = w_kn ? wrs : 1;

  for (int32_t b = 0; b < B; ++b) {
    for (int32_t m = 0; m < M; ++m) {
      const int8_t* xr = at(X, b * xbs + m * xrs);
      int8_t* yr = const_cast<int8_t*>(at(Y, b * ybs + m * yrs));
      for (int32_t n = 0; n < N; ++n) {
        const int8_t* wn = at(W, b * wbs + n * w_n_step);
        uint32_t acc = 0;  // INT32 accumulator, wrap-around like the PE array
        for (int32_t k = 0; k < K; ++k)
          acc += (uint32_t)(((int32_t)xr[k] + xo) * ((int32_t)wn[k * w_k_step] + wo));
        const int32_t* q = qp + 3 * (q_per_col ? n : 0);
        acc += (uint32_t)q[0];
        int32_t r = npu_requant((int32_t)acc, q[1], q[2]) + yzp;
        r = r < cmin ? cmin : r > cmax ? cmax : r;
        yr[n] = (int8_t)r;
      }
    }
  }
  return 0;
}

uint32_t npu_sw_model_op(uint32_t funct7, uintptr_t rs1, uintptr_t rs2) {
  if (funct7 == NPU_FUNCT7_START) {
    if (g_state == NPU_STATE_BUSY) return NPU_START_REJECT_BUSY;
    if (rs2 != NPU_DESC_BYTES || (rs1 & 3u) || rs1 == 0) return NPU_START_BAD_ARG;
#if UINTPTR_MAX > 0xffffffffu
    if (rs1 >> 32) return NPU_START_BAD_ARG;
#endif
    // The model finishes the job inside START; STATUS then reports DONE.
    g_error = npu_sw_gemm(reinterpret_cast<const uint32_t*>(rs1));
    g_state = g_error ? NPU_STATE_ERROR : NPU_STATE_DONE;
    return NPU_START_ACCEPTED;
  }
  if (funct7 == NPU_FUNCT7_STATUS) {
    return g_state == NPU_STATE_ERROR ? (NPU_STATE_ERROR | (g_error << 8)) : g_state;
  }
  return 0;
}

}  // extern "C"
