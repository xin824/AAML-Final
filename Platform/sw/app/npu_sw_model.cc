#include "npu_sw_model.h"

#include <stdio.h>
#include <string.h>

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

}  // extern "C"

namespace {
// xrows: X as M packed rows of K bytes instead of DDR (X reuse), or null.
uint32_t gemm(const uint32_t* v, const int8_t* xrows) {
  if (v[NPU_D_VERSION] != NPU_DESC_VERSION) return NPU_ERR_BAD_DESC;
  if (v[NPU_D_FLAGS] & ~(NPU_FLAG_W_KN | NPU_FLAG_Q_PER_COL | NPU_FLAG_X_REUSE))
    return NPU_ERR_BAD_DESC;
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
      const int8_t* xr = xrows ? xrows + m * K : at(X, b * xbs + m * xrs);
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

// X reuse (DESIGN.md): the hardware's tag and the rows its W slot 0 holds
// after the last job, as npu_dispatch.v keeps them.
struct XTag {
  bool valid;
  uint32_t addr, stride, m, k;
};
XTag g_xt;
int8_t g_xt_rows[125 * 512];
uint32_t g_x_reused, g_x_stale;

void xt_capture(uint32_t addr, uint32_t stride, uint32_t m, uint32_t k) {
  g_xt = XTag{true, addr, stride, m, k};
  for (uint32_t r = 0; r < m; ++r) memcpy(g_xt_rows + r * k, at(addr, (int64_t)r * stride), k);
}

// Last byte of rows rows of bytes bytes, stride apart, from base.
uint64_t last_byte(uint32_t base, uint32_t rows, uint32_t stride, uint32_t bytes) {
  return (uint64_t)base + (uint64_t)(rows - 1) * stride + bytes - 1;
}

// One FC/BMM job with the hardware's X reuse rules.
uint32_t gemm_job(const uint32_t* v, const XTag& tag) {
  const uint32_t f = v[NPU_D_FLAGS];
  const uint32_t X = v[NPU_D_X_ADDR], Y = v[NPU_D_Y_ADDR];
  const uint32_t M = v[NPU_D_M], N = v[NPU_D_N], K = v[NPU_D_K];
  const uint32_t xrs = v[NPU_D_X_ROW_STRIDE], yrs = v[NPU_D_Y_ROW_STRIDE];
  // X-stationary with K <= 512: the activations sit in W slot 0 alone.
  const bool xs = (f & NPU_FLAG_Q_PER_COL) && !(f & NPU_FLAG_W_KN) && v[NPU_D_BATCH] == 1 &&
                  M >= 32 && M <= 125 && K >= 1 && K <= 512;
  const bool reuse = xs && (f & NPU_FLAG_X_REUSE) && tag.valid && tag.addr == X &&
                     tag.stride == xrs && tag.m == M && tag.k == K;
  if (reuse) {
    ++g_x_reused;
    for (uint32_t r = 0; r < M; ++r)
      if (memcmp(g_xt_rows + r * K, at(X, (int64_t)r * xrs), K) != 0) {
        ++g_x_stale;
        printf("npu_sw_model: X reuse at X=0x%08lx, but the CPU changed X since\n",
               (unsigned long)X);
        break;
      }
  }
  const uint32_t err = gemm(v, reuse ? g_xt_rows : nullptr);
  const bool apart = last_byte(Y, M, yrs, N) < X || Y > last_byte(X, M, xrs, K);
  if (!err && xs && apart) {
    if (reuse) {
      g_xt = tag;  // W slot 0 unchanged
    } else {
      xt_capture(X, xrs, M, K);
    }
  }
  return err;
}
}  // namespace

extern "C" {

uint32_t npu_sw_gemm(const uint32_t* v) { return gemm(v, nullptr); }

void npu_sw_model_x_reuse(uint32_t* reused, uint32_t* stale) {
  *reused = g_x_reused;
  *stale = g_x_stale;
}

namespace {
// Thresholds as the engine stores them: saturated to 18 bits.
int32_t sat18(int32_t v) { return v < -131072 ? -131072 : v > 131071 ? 131071 : v; }

// Largest i with thr[i] <= sum (binary search, as in aaml_layernorm.cc).
int threshold_index(const int32_t* thr, int32_t sum) {
  int i = 0;
  for (int step = 128; step > 0; step >>= 1)
    if (sat18(thr[i + step]) <= sum) i += step;
  return i;
}
}  // namespace

uint32_t npu_sw_layernorm(const uint32_t* v) {
  const bool fused = v[NPU_D_FLAGS] & NPU_FLAG_LN_ADD;
  const bool gather = v[NPU_D_FLAGS] & NPU_FLAG_LN_GATHER;
  const uint32_t gather_max = v[NPU_LN_D_GATHER_MAX];
  const int32_t rows = (int32_t)v[NPU_D_M], n = (int32_t)v[NPU_D_N];
  const int64_t xs = (int32_t)v[NPU_D_X_ROW_STRIDE];
  const int64_t os = (int32_t)v[NPU_LN_D_OTHER_STRIDE];
  const int64_t ys = (int32_t)v[NPU_D_Y_ROW_STRIDE];
  if (v[NPU_D_VERSION] != NPU_DESC_VERSION ||
      (v[NPU_D_FLAGS] & ~(NPU_FLAG_LAYERNORM | NPU_FLAG_LN_ADD | NPU_FLAG_LN_GATHER)) ||
      (gather && (!fused || (gather_max >> 28))) || (!gather && gather_max) || rows < 1 ||
      rows > 125 || n < 1 || n > 512 || v[NPU_D_K] != 0 || v[NPU_D_BATCH] != 0 ||
      xs < n || ys < n || (os != 0 && os < n) || (v[NPU_LN_D_MUL_ZP] >> 16))
    return NPU_ERR_BAD_DESC;
  for (int i = 15; i < NPU_LN_D_SQ_ADDR; ++i)
    if (v[i]) return NPU_ERR_BAD_DESC;
  for (int i = 20; i < NPU_DESC_WORDS; ++i)
    if (v[i]) return NPU_ERR_BAD_DESC;
  const uint32_t tab[4] = {v[NPU_LN_D_SQ_ADDR], v[NPU_LN_D_T127_ADDR], v[NPU_LN_D_T129_ADDR],
                           v[NPU_LN_D_SMALL_ADDR]};
  for (int i = 0; i < 4; ++i)
    if (!tab[i] || (tab[i] & 3u)) return NPU_ERR_BAD_DESC;
  const uint32_t X = v[NPU_D_X_ADDR], O = v[NPU_LN_D_OTHER_ADDR], Y = v[NPU_D_Y_ADDR];
  if (!X || !Y || (fused && !O)) return NPU_ERR_BAD_DESC;
  const int8_t *sqall = at(tab[0], 0), *t127 = at(tab[1], 0), *t129 = at(tab[2], 0),
               *small = at(tab[3], 0);
  const auto i32 = [&](int off) { return reinterpret_cast<const int32_t*>(small + off); };
  const int32_t* thr1 = i32(NPU_LN_SM_THR1);
  const int32_t* thr2 = i32(NPU_LN_SM_THR2);
  const int8_t* rsqtab = small + NPU_LN_SM_RSQ;
  const uint8_t* rsqok = reinterpret_cast<const uint8_t*>(small) + NPU_LN_SM_OK;
  const uint8_t* idx = reinterpret_cast<const uint8_t*>(small) + NPU_LN_SM_IDX;
  const int32_t zx = (int8_t)(v[NPU_LN_D_MUL_ZP] & 0xff);
  const int32_t z7 = (int8_t)((v[NPU_LN_D_MUL_ZP] >> 8) & 0xff);
  // QT(t1[a] + t2[b]) on the engine's 30-bit adder.
  const auto q30 = [&](int sm1, int a, int b) {
    const int32_t* t1 = i32(sm1);
    return npu_ln_quant(t1 + 512, (int32_t)((uint32_t)t1[a] + (uint32_t)t1[256 + b]), 30);
  };
  const uint32_t* goff = reinterpret_cast<const uint32_t*>(small + NPU_LN_SM_GO);
  static int8_t x[512];
  for (int32_t r = 0; r < rows; ++r) {
    if (gather && goff[r] > gather_max) return NPU_ERR_GATHER;
    const int8_t* xr = gather ? at(X, goff[r]) : at(X, r * xs);
    const int8_t* orow = fused ? at(O, r * os) : nullptr;
    int8_t* yr = const_cast<int8_t*>(at(Y, r * ys));
    int32_t sum = 0, sum2 = 0;
    for (int32_t c = 0; c < n; ++c) {
      x[c] = fused ? (int8_t)q30(NPU_LN_SM_X1, xr[c] + 128, orow[c] + 128) : xr[c];
      sum += x[c];
    }
    const int mean = threshold_index(thr1, sum);
    for (int32_t c = 0; c < n; ++c) sum2 += sqall[mean * 256 + x[c] + 128];
    const int var = threshold_index(thr2, sum2);
    if (!rsqok[var]) return NPU_ERR_LAYERNORM;
    const int8_t* t7 = t127 + (rsqtab[var] + 128) * n;
    const int8_t* t9 = t129 + mean * 256;
    for (int32_t c = 0; c < n; ++c) {
      const int t130 = q30(NPU_LN_SM_S1, idx[c], t9[t7[c] + 128] + 128);
      const int t128 = npu_ln_quant(i32(NPU_LN_SM_MT), (x[c] - zx) * (t7[c] - z7), 18);
      yr[c] = (int8_t)q30(NPU_LN_SM_A1, t128 + 128, t130 + 128);
    }
  }
  return 0;
}

namespace {
// gemmlowp::SaturatingRoundingMultiplyByPOT<exponent>, exponent 1 or 2.
int32_t satshl(int32_t v, int exponent) {
  const int32_t threshold = (1 << (31 - exponent)) - 1;
  return v > threshold ? INT32_MAX : v < -threshold ? INT32_MIN
                                                    : (int32_t)((uint32_t)v << exponent);
}
}  // namespace

uint32_t npu_sw_softmax(const uint32_t* v) {
  const uint32_t rows = v[NPU_D_M], n = v[NPU_D_N];
  const int64_t xs = (int32_t)v[NPU_D_X_ROW_STRIDE], ys = (int32_t)v[NPU_D_Y_ROW_STRIDE];
  const uint32_t X = v[NPU_D_X_ADDR], Y = v[NPU_D_Y_ADDR], T = v[NPU_SM_D_TABLE_ADDR];
  if (v[NPU_D_VERSION] != NPU_DESC_VERSION || v[NPU_D_FLAGS] != NPU_FLAG_SOFTMAX ||
      rows < 1 || rows > 65535 || n < 1 || n > 256 || xs < (int64_t)n ||
      ys < (int64_t)n || !X || !Y || !T || (T & 3u))
    return NPU_ERR_BAD_DESC;
  static const int kUnused[] = {3, 8, 9, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23};
  for (int i : kUnused)
    if (v[i]) return NPU_ERR_BAD_DESC;
  const int32_t* exp0 = reinterpret_cast<const int32_t*>((uintptr_t)T);
  const int32_t* exp_acc = exp0 + 256;
  const int8_t* lut = at(T, 2048);
  for (uint32_t r = 0; r < rows; ++r) {
    const int8_t* x = at(X, r * xs);
    int8_t* out = const_cast<int8_t*>(at(Y, r * ys));
    int max = -128;
    for (uint32_t c = 0; c < n; ++c)
      if (lut[x[c] + 128] > max) max = lut[x[c] + 128];
    uint32_t sum = 0;
    for (uint32_t c = 0; c < n; ++c) sum += (uint32_t)exp_acc[max - lut[x[c] + 128]];
    // 1/sum: Newton-Raphson on d = sum normalised to [0.5, 1) (GetReciprocal).
    int lz = 0;
    while (lz < 31 && !(sum & 0x80000000u)) {
      sum <<= 1;
      ++lz;
    }
    const int32_t d = (int32_t)(sum >> 1);
    uint32_t q = 1515870810u + (uint32_t)srdhm(d, -1010580540);  // 48/17 - 32/17 d
    for (int i = 0; i < 3; ++i) {
      const int32_t u = (int32_t)((1u << 29) - (uint32_t)srdhm(d, (int32_t)q));
      q += (uint32_t)satshl(srdhm((int32_t)q, u), 2);
    }
    const int32_t scale = satshl((int32_t)q, 1);
    for (uint32_t c = 0; c < n; ++c) {
      const int32_t y = rdbpot(srdhm(exp0[max - lut[x[c] + 128]], scale), (35 - lz) & 31) - 128;
      out[c] = (int8_t)(y > 127 ? 127 : y < -128 ? -128 : y);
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
    const uint32_t* v = reinterpret_cast<const uint32_t*>(rs1);
    // The X reuse tag lives from one DONE to the next START.
    const XTag tag = g_xt;
    g_xt.valid = false;
    if (v[NPU_D_FLAGS] & NPU_FLAG_SOFTMAX) {
      g_error = npu_sw_softmax(v);
    } else if (v[NPU_D_FLAGS] & NPU_FLAG_LAYERNORM) {
      g_error = npu_sw_layernorm(v);
      if (!g_error)  // the LayerNorm's Y rows also went to W slot 0
        xt_capture(v[NPU_D_Y_ADDR], v[NPU_D_Y_ROW_STRIDE], v[NPU_D_M], v[NPU_D_N]);
    } else {
      g_error = gemm_job(v, tag);
    }
    g_state = g_error ? NPU_STATE_ERROR : NPU_STATE_DONE;
    return NPU_START_ACCEPTED;
  }
  if (funct7 == NPU_FUNCT7_STATUS) {
    return g_state == NPU_STATE_ERROR ? (NPU_STATE_ERROR | (g_error << 8)) : g_state;
  }
  return 0;
}

}  // extern "C"
