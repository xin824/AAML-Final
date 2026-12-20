// [AAML member C] Fused int8 LayerNorm (custom op "AAML_LAYERNORM").
//
// rewrite_model replaces the 9-op TFLite LayerNorm chain
//   mean = MEAN(x, -1)                 sq  = SQUARED_DIFFERENCE(x, mean)
//   var  = MEAN(sq, -1)                r   = RSQRT(var)
//   t127 = MUL(r, gamma)               t128 = MUL(x, t127)
//   t129 = MUL(mean, t127)             t130 = SUB(beta, t129)
//   y    = ADD(t128, t130)
// by one op.  Inputs: x, gamma, beta, then 8 one-element "carrier" tensors
// holding the quantization of mean, sq, var, r, t127, t128, t129, t130.
//
// Every step uses the same quantization parameters and the same integer /
// float formulas as the TFLM reference kernels, so the result is bit-exact.
// Speed comes from:
//   * no intermediate tensors (one pass over x for each of: sum, sum of
//     squares, output);
//   * SQUARED_DIFFERENCE(x, mean) as a 256-entry table rebuilt when the row
//     mean changes;
//   * t127 = MUL(r, gamma) recomputed only when r changes; MUL(mean, .) as a
//     256-entry table per row;
//   * SUB(beta, t129) as a constant table (rows for the distinct beta values,
//     built in Prepare with the reference formula);
//   * ADD input rescales tabulated; the two per-element requantizations
//     (t128 and the ADD output) use aaml::Apply, which the host build checks
//     against MultiplyByQuantizedMultiplier on every call.
#include <math.h>
#include <string.h>

#include <algorithm>
#include <limits>

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/cppmath.h"
#include "tensorflow/lite/kernels/internal/max.h"
#include "tensorflow/lite/kernels/internal/min.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/aaml_fixedpoint.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_utils.h"
#include "npu_driver.h"

// AAML_LN_LUT selects how much is tabulated in Prepare (Prepare is not timed):
//   0: per-row tables rebuilt in Eval when the row mean / rsqrt changes;
//   1: those tables built for every mean / rsqrt value in Prepare;
//   2: as 1, and the two per-element requantizations become 2D tables;
//   3: as 2, and the two per-row int8 MEANs use thresholds instead of float.
#ifndef AAML_LN_LUT
#define AAML_LN_LUT 3
#endif
// AAML_LN_ARITH (needs AAML_LN_LUT >= 2): compute some steps with integer
// arithmetic instead of a 64 KB table, to keep the random-access tables
// inside the D-cache.  Bit 0: fused residual ADD, bit 1: final ADD,
// bit 2: MUL(x, t127).  Same reference arithmetic, bit-exact.
// AAML_LN_UNROLL: 1 (or 8) = unroll the per-element loops by 4 (or 8) and accumulate the
// row sum while the fused residual ADD builds the row (one pass less).
#ifndef AAML_LN_UNROLL
#define AAML_LN_UNROLL 8
#endif
#if AAML_LN_UNROLL >= 8
#define AAML_UNROLL _Pragma("GCC unroll 8")
#elif AAML_LN_UNROLL
#define AAML_UNROLL _Pragma("GCC unroll 4")
#else
#define AAML_UNROLL
#endif
// AAML_LN_PTR: 1 = hide each centered table base behind an empty asm so the
// compiler keeps it in one register (one add less per lookup), and keep
// beta's SUB row as a pointer (one add less per element).
#ifndef AAML_LN_PTR
#define AAML_LN_PTR 1
#endif
#if AAML_LN_PTR
#define AAML_OPAQUE(p) asm("" : "+r"(p))
#else
#define AAML_OPAQUE(p) (void)0
#endif
#ifndef AAML_LN_ARITH
#define AAML_LN_ARITH 0
#endif
// AAML_LN_NPU (needs AAML_LN_LUT >= 3): evaluate the op on the NPU
// (Platform/hw/srcs/npu_ln.v) with the same tables when the shape fits;
// otherwise LnEvalLut below.  Jobs of fewer than AAML_LN_NPU_MIN_ROWS rows
// stay on the CPU.  A job loads only its 13 KB block of tables and thresholds
// (about 4k cycles), so even the one-row LayerNorms of the CLS-only tail are
// faster on the NPU than on the CPU.
#ifndef AAML_LN_NPU
#define AAML_LN_NPU 1
#endif
#ifndef AAML_LN_NPU_MIN_ROWS
#define AAML_LN_NPU_MIN_ROWS 1
#endif
#define AAML_LN_USE_NPU (AAML_LN_NPU && AAML_LN_LUT >= 3)

namespace tflite {
namespace {

enum { kX = 0, kGamma, kBeta, kQMean, kQSq, kQVar, kQR, kQ127, kQ128, kQ129, kQ130,
       kNumInputs,
       // Fused residual ADD (rewrite_model FuseAddIntoLayerNorm): input kX is
       // then the full-shape ADD operand, plus:
       kAddOther = kNumInputs,  // other ADD operand (full shape or one row)
       kQX,                     // carrier: quantization of x = ADD output
       kSwap,                   // carrier data: 1 if kAddOther is ADD's input 0
       kNumInputsFused,
       // Fused embedding GATHER (rewrite_model FuseGatherIntoLayerNorm): input
       // kX is then the [vocab, n] table, row r of the full ADD operand is
       // table row ids[r], plus:
       kIds = kNumInputsFused,  // int32 ids, one per row
       kNumInputsGather };

struct QP {
  float scale;
  int32_t zp;
};

// int8 MEAN over n elements (reference_ops::QuantizedMeanOrSum, mean case).
struct MeanP {
  float scale, bias;
  int32_t out_zp;
};

// ADD / SUB / SQUARED_DIFFERENCE (left_shift path).
struct BinP {
  int32_t off1, off2, out_off, left_shift;
  int32_t m1, m2, mo;
  int s1, s2, so;
};

struct MulP {
  int32_t z1, z2, zo;
  int32_t m;
  int s;
};

struct RsqrtP {
  int32_t in_off, out_off, m;
  int s;
};

// A requantization step: fast form + the reference parameters (host check).
struct Rq {
  aaml::Requant f;
  int32_t m;
  int s;
};

struct LnData {
  int n;
  MeanP mean1, mean2;
  BinP sqd, sub, add;
  RsqrtP rsq;
  MulP m127, m128, m129;
  Rq rq_sqd, rq_add, rq127, rq128, rq129;
  // int8 -> rescaled int32 tables (index v + 128), built with the reference.
  int32_t sqd_sc1[256];  // SQDIFF input1 (x)
  int32_t add_sc1[256];  // ADD input1 (t128)
  int32_t add_sc2[256];  // ADD input2 (t130)
  // SUB(beta, t129) table: rows for the distinct beta values only.
  int8_t* subtab;        // [nb][256]
  int32_t* sub_row;      // [n] offset of beta[c]'s row + 128
  const int8_t** sub_ptr;  // [n] subtab + sub_row[c] (AAML_LN_PTR)
  int16_t* gz;           // [n] gamma[c] - zp
  // Row caches.
  int last_mean;
  int8_t sqtab[256];     // SQDIFF(x, last_mean), index x + 128
  int last_r;
  int8_t* t127;          // [n] for last_r
  int last_key;          // (r, mean) that t129tab was built for
  int8_t t129tab[256];   // MUL(mean, v), index v + 128
  bool mismatch;         // host only: fast requant differed from reference
  bool fused_add;        // x = ADD(input kX, input kAddOther), see enum
  bool other_row;        // kAddOther is one row broadcast to every row
  bool gather;           // kX is a table indexed by kIds, see enum
  int vocab;             // gather: table rows
  int rows;              // gather: rows (ids); else from kX
  int8_t* addx;          // [kX value + 128][other + 128] = x
  int8_t* xrow;          // [n] current x row
#if AAML_LN_USE_NPU
  NpuDesc* npu_desc;     // NPU LayerNorm job, or nullptr: CPU path
  uint8_t* npu_small;    // its small-table block
#endif
  int32_t ax_scf[256];   // fused ADD: rescaled full operand, index v + 128
  int32_t ax_sco[256];   // fused ADD: rescaled other operand
  Rq rq_x;               // fused ADD output requant
  int32_t zo_x;
#if AAML_LN_LUT >= 1
  int8_t* sqall;         // [mean + 128][x + 128] = SQDIFF(x, mean)
  int8_t* t127all;       // [r + 128][c] = MUL(r, gamma[c])
  int8_t* t129all;       // [mean + 128][v + 128] = MUL(mean, v)
  int8_t rsqtab[256];    // RSQRT(var), index var + 128
  uint8_t rsqok[256];    // 0: var below the input zero point (error)
#endif
#if AAML_LN_LUT >= 2
  int8_t* mul128;        // [t127 + 128][x + 128] = MUL(x, t127)
  int8_t* addtab;        // [t128 + 128][t130 + 128] = ADD(t128, t130)
#endif
#if AAML_LN_LUT >= 3
  // MeanOf(sum) is nondecreasing in sum (int->float is exact below 2^24, and
  // /n, *scale (> 0), +bias, round, +zp, clamp are all monotone), so it is
  // the largest k with thr[k + 128] <= sum.
  int32_t thr1[256], thr2[256];
#endif
};

inline int32_t Clamp8(int32_t v) { return std::min<int32_t>(127, std::max<int32_t>(-128, v)); }

MeanP MakeMean(QP in, QP out) {
  MeanP p;
  p.scale = in.scale / out.scale;
  p.bias = -in.zp * p.scale;
  p.out_zp = out.zp;
  return p;
}

inline int8_t MeanOf(int32_t sum, int n, const MeanP& p) {
  const float float_mean = static_cast<float>(sum) / static_cast<float>(static_cast<size_t>(n));
  float result = TfLiteMin(TfLiteRound(float_mean * p.scale + p.bias) + p.out_zp,
                           static_cast<float>(std::numeric_limits<int8_t>::max()));
  result = TfLiteMax(result, static_cast<float>(std::numeric_limits<int8_t>::min()));
  return static_cast<int8_t>(result);
}

#if AAML_LN_LUT >= 3
// thr[i] = smallest sum in [lo, hi] with MeanOf(sum) >= i - 128 (INT32_MAX if none).
void MakeMeanThresholds(int n, const MeanP& p, int32_t* thr) {
  const int32_t lo = -128 * n, hi = 127 * n;
  thr[0] = std::numeric_limits<int32_t>::min();
  int32_t from = lo;
  for (int i = 1; i < 256; ++i) {
    const int k = i - 128;
    if (MeanOf(hi, n, p) < k) { thr[i] = std::numeric_limits<int32_t>::max(); continue; }
    int32_t a = from, b = hi;  // MeanOf(b) >= k
    while (a < b) {
      const int32_t m = a + (b - a) / 2;
      if (MeanOf(m, n, p) >= k) b = m; else a = m + 1;
    }
    thr[i] = a;
    from = a;
  }
}

inline int8_t MeanFast(int32_t sum, const int32_t* thr) {
  int i = 0;
  for (int step = 128; step > 0; step >>= 1)
    if (thr[i + step] <= sum) i += step;
  return static_cast<int8_t>(i - 128);
}
#endif

// add_common.cc CalculateOpDataAdd (double twice_max_input_scale).
BinP MakeAdd(QP a, QP b, QP o) {
  BinP p;
  p.off1 = -a.zp; p.off2 = -b.zp; p.out_off = o.zp; p.left_shift = 20;
  const double twice_max_input_scale = 2 * static_cast<double>(std::max(a.scale, b.scale));
  const double r1 = static_cast<double>(a.scale) / twice_max_input_scale;
  const double r2 = static_cast<double>(b.scale) / twice_max_input_scale;
  const double ro = twice_max_input_scale / ((1 << p.left_shift) * static_cast<double>(o.scale));
  QuantizeMultiplierSmallerThanOneExp(r1, &p.m1, &p.s1);
  QuantizeMultiplierSmallerThanOneExp(r2, &p.m2, &p.s2);
  QuantizeMultiplierSmallerThanOneExp(ro, &p.mo, &p.so);
  return p;
}

// sub_common.cc CalculateOpDataSub (float twice_max_input_scale).
BinP MakeSub(QP a, QP b, QP o) {
  BinP p;
  p.off1 = -a.zp; p.off2 = -b.zp; p.out_off = o.zp; p.left_shift = 20;
  const float twice_max_input_scale = 2 * std::max(a.scale, b.scale);
  const double r1 = static_cast<double>(a.scale) / static_cast<double>(twice_max_input_scale);
  const double r2 = static_cast<double>(b.scale) / static_cast<double>(twice_max_input_scale);
  const double ro = static_cast<double>(twice_max_input_scale) /
                    ((1 << p.left_shift) * static_cast<double>(o.scale));
  QuantizeMultiplierSmallerThanOneExp(r1, &p.m1, &p.s1);
  QuantizeMultiplierSmallerThanOneExp(r2, &p.m2, &p.s2);
  QuantizeMultiplierSmallerThanOneExp(ro, &p.mo, &p.so);
  return p;
}

// squared_difference.cc PrepareQuantized.
BinP MakeSqDiff(QP a, QP b, QP o) {
  BinP p;
  p.off1 = -a.zp; p.off2 = -b.zp; p.out_off = o.zp; p.left_shift = 7;
  const double twice_max_input_scale = 2.0 * static_cast<double>(std::max(a.scale, b.scale));
  const double r1 = static_cast<double>(a.scale) / twice_max_input_scale;
  double r2 = static_cast<double>(b.scale) / twice_max_input_scale;
  const double ro = (twice_max_input_scale * twice_max_input_scale) /
                    static_cast<double>((1 << p.left_shift * 2) * o.scale);
  QuantizeMultiplierSmallerThanOneExp(r1, &p.m1, &p.s1);
  QuantizeMultiplierSmallerThanOneExp(r2, &p.m2, &p.s2);
  QuantizeMultiplierSmallerThanOneExp(ro, &p.mo, &p.so);
  return p;
}

MulP MakeMul(QP a, QP b, QP o) {
  MulP p;
  p.z1 = a.zp; p.z2 = b.zp; p.zo = o.zp;
  const double real_multiplier = static_cast<double>(a.scale) *
                                 static_cast<double>(b.scale) /
                                 static_cast<double>(o.scale);
  QuantizeMultiplier(real_multiplier, &p.m, &p.s);
  return p;
}

RsqrtP MakeRsqrt(QP in, QP out) {
  RsqrtP p;
  p.in_off = in.zp;
  p.out_off = out.zp;
  const double scale = 1. / static_cast<double>((std::sqrt(in.scale) * out.scale));
  QuantizeMultiplier(scale, &p.m, &p.s);
  return p;
}

inline int32_t BinScale1(int8_t x, const BinP& p) {
  return MultiplyByQuantizedMultiplierSmallerThanOneExp((p.off1 + x) * (1 << p.left_shift),
                                                        p.m1, p.s1);
}
inline int32_t BinScale2(int8_t x, const BinP& p) {
  return MultiplyByQuantizedMultiplierSmallerThanOneExp((p.off2 + x) * (1 << p.left_shift),
                                                        p.m2, p.s2);
}
inline int8_t BinOut(int32_t raw, const BinP& p) {
  return static_cast<int8_t>(
      Clamp8(MultiplyByQuantizedMultiplierSmallerThanOneExp(raw, p.mo, p.so) + p.out_off));
}
inline int8_t SqDiff(int8_t a, int8_t b, const BinP& p) {
  const int32_t d = BinScale1(a, p) - BinScale2(b, p);
  return BinOut(d * d, p);
}
inline int8_t Sub(int8_t a, int8_t b, const BinP& p) {
  return BinOut(BinScale1(a, p) - BinScale2(b, p), p);
}
inline int8_t Mul(int8_t a, int8_t b, const MulP& p) {
  return static_cast<int8_t>(Clamp8(
      p.zo + MultiplyByQuantizedMultiplier((a - p.z1) * (b - p.z2), p.m, p.s)));
}

// elementwise.cc RsqrtEvalQuantized (int8).
inline bool Rsqrt(int8_t i, const RsqrtP& p, int8_t* out) {
  const int32_t value = (i - p.in_off);
  if (value < 0) return false;
  const int32_t kShift = 20;
  if (value == 0) { *out = 127; return true; }
  int32_t inv_sqrt_multiplier;
  int inv_sqrt_shift;
  GetInvSqrtQuantizedMultiplierExp(value, kReverseShift, &inv_sqrt_multiplier, &inv_sqrt_shift);
  const int32_t data = MultiplyByQuantizedMultiplier(static_cast<int32_t>(1), inv_sqrt_multiplier,
                                                     inv_sqrt_shift + kShift);
  const int32_t output = MultiplyByQuantizedMultiplier(data, p.m, p.s - kShift) + p.out_off;
  *out = static_cast<int8_t>(Clamp8(output));
  return true;
}

Rq MakeRq(int32_t m, int s) { return Rq{aaml::MakeRequant(m, s), m, s}; }
Rq MakeRqS1(int32_t m, int s) { return Rq{aaml::MakeRequantSmallerThanOne(m, s), m, s}; }

QP QuantOf(const TfLiteTensor* t) { return QP{t->params.scale, t->params.zero_point}; }

void* LnInit(TfLiteContext* context, const char*, size_t) {
  return context->AllocatePersistentBuffer(context, sizeof(LnData));
}

#if AAML_LN_USE_NPU
// QT for the NPU: thr[i] (i = 1..255) = the smallest v in [lo, hi] with
// g(v) >= i - 128, or hi + 1 if none, for a nondecreasing g. Every
// requantization below is nondecreasing in its integer input (SRDHM with a
// positive multiplier, RoundingDivideByPOT, + zero point and the int8 clamp
// all are, and no shift overflows: the callers check the ranges), so for
// every v in [lo, hi] the largest i with thr[i] <= v gives g(v) = i - 128.
template <typename G>
void MakeQuantThresholds(int32_t lo, int32_t hi, G g, int32_t* thr) {
  thr[0] = lo;
  for (int i = 1; i < 256; ++i) {
    const int k = i - 128;
    if (g(hi) < k) { thr[i] = hi + 1; continue; }
    int32_t a = lo, b = hi;  // g(b) >= k
    while (a < b) {
      const int32_t m = a + (b - a) / 2;
      if (g(m) >= k) b = m; else a = m + 1;
    }
    thr[i] = a;
  }
}

// The engine adds two table entries in 30 bits: keep every entry within
// +-2^28, so no sum (nor hi + 1) leaves the 30-bit range.
bool Fits28(const int32_t* t, int count) {
  for (int i = 0; i < count; ++i)
    if (t[i] < -(1 << 28) || t[i] >= (1 << 28)) return false;
  return true;
}

// thr for QT(t1[a] + t2[b]) with g = BinOut-style requant of the sum.
template <typename G>
void SumThresholds(const int32_t* t1, int n1, const int32_t* t2, G g, int32_t* thr) {
  const int32_t lo = *std::min_element(t1, t1 + n1) + *std::min_element(t2, t2 + 256);
  const int32_t hi = *std::max_element(t1, t1 + n1) + *std::max_element(t2, t2 + 256);
  MakeQuantThresholds(lo, hi, g, thr);
}

// The op becomes an NPU LAYERNORM descriptor (npu_driver.h): the four 2D
// tables (fused ADD, SUB(beta, .), MUL(x, t127), final ADD) are each given by
// two per-operand int32 tables and 255 thresholds; the per-row tables (sqall,
// t127all, t129all) stay in DDR.
TfLiteStatus PrepareNpuLn(TfLiteContext* context, TfLiteNode* node, LnData* d) {
  d->npu_desc = nullptr;
  if (!npu_enabled()) return kTfLiteOk;
  MicroContext* mc = GetMicroContext(context);
  TfLiteTensor* x = mc->AllocateTempInputTensor(node, kX);
  TF_LITE_ENSURE(context, x != nullptr);
  const int n = d->n;
  const int rows = d->gather ? d->rows : static_cast<int>(NumElements(x) / n);
  mc->DeallocateTempTfLiteTensor(x);
  if (rows < AAML_LN_NPU_MIN_ROWS || n > 512) return kTfLiteOk;
  // MUL(x, t127) of v = (x - zx) * (t7 - z7) in [mlo, mhi]: v << left must
  // not overflow in the reference.
  const MulP& mp = d->m128;
  const int32_t a0 = -128 - mp.z1, a1 = 127 - mp.z1, b0 = -128 - mp.z2, b1 = 127 - mp.z2;
  const int32_t mlo = std::min(std::min(a0 * b0, a0 * b1), std::min(a1 * b0, a1 * b1));
  const int32_t mhi = std::max(std::max(a0 * b0, a0 * b1), std::max(a1 * b0, a1 * b1));
  const int left = mp.s > 0 ? mp.s : 0;
  if (left > 30 || (static_cast<int64_t>(std::max(-mlo, mhi)) << left) > std::numeric_limits<int32_t>::max())
    return kTfLiteOk;

  // Gather: off[r] = ids[r] * n (rows <= 125) at NPU_LN_SM_GO, written in Eval.
  const int small_bytes = d->gather ? NPU_LN_SMALL_BYTES_GATHER : NPU_LN_SMALL_BYTES;
  const uint32_t gather_max = d->gather ? static_cast<uint32_t>(d->vocab - 1) * n : 0;
  if (d->gather && gather_max >= (1u << 28)) return kTfLiteOk;
  auto* small = static_cast<uint8_t*>(
      context->AllocatePersistentBuffer(context, small_bytes));
  auto* desc = static_cast<NpuDesc*>(
      context->AllocatePersistentBuffer(context, sizeof(NpuDesc)));
  TF_LITE_ENSURE(context, small != nullptr && desc != nullptr);
  memset(small, 0, small_bytes);
  d->npu_small = small;
  const auto i32 = [&](int off) { return reinterpret_cast<int32_t*>(small + off); };
  memcpy(small + NPU_LN_SM_THR1, d->thr1, 1024);
  memcpy(small + NPU_LN_SM_THR2, d->thr2, 1024);
  memcpy(small + NPU_LN_SM_RSQ, d->rsqtab, 256);
  memcpy(small + NPU_LN_SM_OK, d->rsqok, 256);

  // SUB(beta[c], t129): s1[row of beta[c]] + s2[t129 + 128].
  int sub_rows = 0;
  {
    TfLiteTensor* b = mc->AllocateTempInputTensor(node, kBeta);
    TF_LITE_ENSURE(context, b != nullptr && b->data.int8);
    int32_t* s1 = i32(NPU_LN_SM_S1);
    for (int c = 0; c < n; ++c) {
      const int row = (d->sub_row[c] - 128) / 256;
      small[NPU_LN_SM_IDX + c] = static_cast<uint8_t>(row);
      s1[row] = BinScale1(b->data.int8[c], d->sub);
      sub_rows = std::max(sub_rows, row + 1);
    }
    mc->DeallocateTempTfLiteTensor(b);
  }
  int32_t* s2 = i32(NPU_LN_SM_S2);
  for (int v = -128; v < 128; ++v) s2[v + 128] = -BinScale2(static_cast<int8_t>(v), d->sub);
  // Final ADD(t128, t130).
  memcpy(i32(NPU_LN_SM_A1), d->add_sc1, 1024);
  memcpy(i32(NPU_LN_SM_A2), d->add_sc2, 1024);
  if (!Fits28(i32(NPU_LN_SM_S1), sub_rows) || !Fits28(s2, 256) ||
      !Fits28(i32(NPU_LN_SM_A1), 256) || !Fits28(i32(NPU_LN_SM_A2), 256))
    return kTfLiteOk;
  SumThresholds(i32(NPU_LN_SM_S1), sub_rows, s2,
                [&](int32_t v) { return BinOut(v, d->sub); }, i32(NPU_LN_SM_ST));
  SumThresholds(i32(NPU_LN_SM_A1), 256, i32(NPU_LN_SM_A2),
                [&](int32_t v) { return BinOut(v, d->add); }, i32(NPU_LN_SM_AT));
  MakeQuantThresholds(mlo, mhi, [&](int32_t v) {
    return static_cast<int32_t>(Clamp8(mp.zo + MultiplyByQuantizedMultiplier(v, mp.m, mp.s)));
  }, i32(NPU_LN_SM_MT));
  // Fused residual ADD(X, other), operands as in d->addx.
  if (d->fused_add) {
    memcpy(i32(NPU_LN_SM_X1), d->ax_scf, 1024);
    memcpy(i32(NPU_LN_SM_X2), d->ax_sco, 1024);
    if (!Fits28(d->ax_scf, 256) || !Fits28(d->ax_sco, 256)) return kTfLiteOk;
    SumThresholds(d->ax_scf, 256, d->ax_sco, [&](int32_t v) {
      return static_cast<int32_t>(Clamp8(
          MultiplyByQuantizedMultiplierSmallerThanOneExp(v, d->rq_x.m, d->rq_x.s) + d->zo_x));
    }, i32(NPU_LN_SM_XT));
  }
#if !defined(__riscv)
  // Every entry of the kernel's 2D tables equals the NPU's form.
  const auto q30 = [&](int off, int a, int b) {
    return npu_ln_quant(i32(off) + 512, i32(off)[a] + i32(off)[256 + b], 30);
  };
  for (int a = 0; a < 256; ++a)
    for (int b = 0; b < 256; ++b) {
      TF_LITE_ENSURE(context, q30(NPU_LN_SM_A1, a, b) == d->addtab[a * 256 + b]);
      TF_LITE_ENSURE(context, npu_ln_quant(i32(NPU_LN_SM_MT),
                                           (b - 128 - mp.z1) * (a - 128 - mp.z2), 18) ==
                                  d->mul128[a * 256 + b]);
      if (a < sub_rows)
        TF_LITE_ENSURE(context, q30(NPU_LN_SM_S1, a, b) == d->subtab[a * 256 + b]);
      if (d->fused_add)
        TF_LITE_ENSURE(context, q30(NPU_LN_SM_X1, a, b) == d->addx[a * 256 + b]);
    }
#endif

  NpuLnParams p = {};
  p.rows = rows;
  p.n = n;
  p.x_stride = p.y_stride = n;
  p.other_stride = d->other_row ? 0 : n;
  p.fused_add = d->fused_add ? 1 : 0;
  p.gather = d->gather ? 1 : 0;
  p.gather_max = gather_max;
  p.zx = mp.z1;
  p.z7 = mp.z2;
  p.sqall = d->sqall;
  p.t127all = d->t127all;
  p.t129all = d->t129all;
  p.small = small;
  if (npu_ln_desc_build(desc, &p) == 0) d->npu_desc = desc;
  return kTfLiteOk;
}
#endif

TfLiteStatus LnPrepare(TfLiteContext* context, TfLiteNode* node) {
  const bool gather = NumInputs(node) == kNumInputsGather;
  const bool fused = gather || NumInputs(node) == kNumInputsFused;
  TF_LITE_ENSURE(context, fused || NumInputs(node) == kNumInputs);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 1);
  auto* d = static_cast<LnData*>(node->user_data);
  MicroContext* mc = GetMicroContext(context);
  d->fused_add = fused;
  QP q[kNumInputs];
  int n = 0;
  for (int i = 0; i < kNumInputs; ++i) {
    TfLiteTensor* t = mc->AllocateTempInputTensor(node, i);
    TF_LITE_ENSURE(context, t != nullptr);
    TF_LITE_ENSURE_TYPES_EQ(context, t->type, kTfLiteInt8);
    q[i] = QuantOf(t);
    if (i == kX) n = t->dims->data[t->dims->size - 1];
    if (i == kGamma || i == kBeta) TF_LITE_ENSURE_EQ(context, NumElements(t), n);
    mc->DeallocateTempTfLiteTensor(t);
  }
  TfLiteTensor* out = mc->AllocateTempOutputTensor(node, 0);
  TF_LITE_ENSURE(context, out != nullptr);
  TF_LITE_ENSURE_TYPES_EQ(context, out->type, kTfLiteInt8);
  const QP qo = QuantOf(out);
  const int out_elems = NumElements(out);
  mc->DeallocateTempTfLiteTensor(out);
  d->gather = gather;
  d->vocab = 0;
  d->rows = 0;
  if (gather) {
    // y row r = LayerNorm(ADD(table[ids[r]], other row)).
    TfLiteTensor* ids = mc->AllocateTempInputTensor(node, kIds);
    TfLiteTensor* tab = mc->AllocateTempInputTensor(node, kX);
    TF_LITE_ENSURE(context, ids != nullptr && tab != nullptr && n > 0);
    TF_LITE_ENSURE_TYPES_EQ(context, ids->type, kTfLiteInt32);
    d->rows = static_cast<int>(NumElements(ids));
    d->vocab = static_cast<int>(NumElements(tab) / n);
    TF_LITE_ENSURE(context, d->vocab >= 1 && d->rows >= 1);
    TF_LITE_ENSURE_EQ(context, out_elems, d->rows * n);
    mc->DeallocateTempTfLiteTensor(ids);
    mc->DeallocateTempTfLiteTensor(tab);
  }

  if (fused) {
#if AAML_LN_LUT >= 1
    // x = ADD(a, b) with the reference ADD arithmetic (add_common.cc), as a
    // table indexed [full operand][other operand].
    TfLiteTensor* o = mc->AllocateTempInputTensor(node, kAddOther);
    TfLiteTensor* qx = mc->AllocateTempInputTensor(node, kQX);
    TfLiteTensor* sw = mc->AllocateTempInputTensor(node, kSwap);
    TF_LITE_ENSURE(context, o && qx && sw && sw->data.int8);
    TF_LITE_ENSURE_TYPES_EQ(context, o->type, kTfLiteInt8);
    const QP qf = q[kX], qv = QuantOf(o), qxx = QuantOf(qx);
    const bool swap = sw->data.int8[0] != 0;
    d->other_row = NumElements(o) == n;
    TF_LITE_ENSURE(context, d->other_row || NumElements(o) == out_elems);
    mc->DeallocateTempTfLiteTensor(o);
    mc->DeallocateTempTfLiteTensor(qx);
    mc->DeallocateTempTfLiteTensor(sw);
    const BinP ap = swap ? MakeAdd(qv, qf, qxx) : MakeAdd(qf, qv, qxx);
    d->addx = static_cast<int8_t*>(context->AllocatePersistentBuffer(context, 256 * 256));
    d->xrow = static_cast<int8_t*>(context->AllocatePersistentBuffer(context, n));
    TF_LITE_ENSURE(context, d->addx && d->xrow);
    for (int f = -128; f < 128; ++f)
      for (int v = -128; v < 128; ++v) {
        const int8_t a = static_cast<int8_t>(swap ? v : f), b = static_cast<int8_t>(swap ? f : v);
        d->addx[(f + 128) * 256 + v + 128] = BinOut(BinScale1(a, ap) + BinScale2(b, ap), ap);
      }
    for (int v = -128; v < 128; ++v) {
      const int8_t i = static_cast<int8_t>(v);
      d->ax_scf[v + 128] = swap ? BinScale2(i, ap) : BinScale1(i, ap);
      d->ax_sco[v + 128] = swap ? BinScale1(i, ap) : BinScale2(i, ap);
    }
    d->rq_x = Rq{aaml::MakeRequantSmallerThanOne(ap.mo, ap.so), ap.mo, ap.so};
    d->zo_x = ap.out_off;
#if !defined(__riscv)
    for (int f = 0; f < 256; ++f)  // the arithmetic form equals the table
      for (int v = 0; v < 256; ++v)
        TF_LITE_ENSURE(context, Clamp8(aaml::Apply(d->ax_scf[f] + d->ax_sco[v], d->rq_x.f) +
                                       d->zo_x) == d->addx[f * 256 + v]);
#endif
    q[kX] = qxx;  // the LayerNorm sees x's quantization
#else
    MicroPrintf("AAML_LAYERNORM: fused ADD needs AAML_LN_LUT >= 1");
    return kTfLiteError;
#endif
  }

  d->n = n;
  d->mean1 = MakeMean(q[kX], q[kQMean]);
  d->sqd = MakeSqDiff(q[kX], q[kQMean], q[kQSq]);
  d->mean2 = MakeMean(q[kQSq], q[kQVar]);
  d->rsq = MakeRsqrt(q[kQVar], q[kQR]);
  d->m127 = MakeMul(q[kQR], q[kGamma], q[kQ127]);
  d->m128 = MakeMul(q[kX], q[kQ127], q[kQ128]);
  d->m129 = MakeMul(q[kQMean], q[kQ127], q[kQ129]);
  d->sub = MakeSub(q[kBeta], q[kQ129], q[kQ130]);
  d->add = MakeAdd(q[kQ128], q[kQ130], qo);
  d->rq_sqd = MakeRqS1(d->sqd.mo, d->sqd.so);
  d->rq_add = MakeRqS1(d->add.mo, d->add.so);
  d->rq127 = MakeRq(d->m127.m, d->m127.s);
  d->rq128 = MakeRq(d->m128.m, d->m128.s);
  d->rq129 = MakeRq(d->m129.m, d->m129.s);
  for (int v = -128; v < 128; ++v) {
    const int8_t q = static_cast<int8_t>(v);
    d->sqd_sc1[v + 128] = BinScale1(q, d->sqd);
    d->add_sc1[v + 128] = BinScale1(q, d->add);
    d->add_sc2[v + 128] = BinScale2(q, d->add);
  }
  d->t127 = static_cast<int8_t*>(context->AllocatePersistentBuffer(context, n));
  d->gz = static_cast<int16_t*>(context->AllocatePersistentBuffer(context, n * sizeof(int16_t)));
  TF_LITE_ENSURE(context, d->t127 && d->gz);
  {
    TfLiteTensor* g = mc->AllocateTempInputTensor(node, kGamma);
    TfLiteTensor* b = mc->AllocateTempInputTensor(node, kBeta);
    TF_LITE_ENSURE(context, g != nullptr && b != nullptr && g->data.int8 && b->data.int8);
    for (int c = 0; c < n; ++c) {
      d->gz[c] = static_cast<int16_t>(g->data.int8[c] - d->m127.z2);
    }
    // Distinct beta values -> rows of the SUB table.
    int16_t row_of[256];
    for (int v = 0; v < 256; ++v) row_of[v] = -1;
    int nb = 0;
    for (int c = 0; c < n; ++c) {
      const int v = b->data.int8[c] + 128;
      if (row_of[v] < 0) row_of[v] = static_cast<int16_t>(nb++);
    }
    d->subtab = static_cast<int8_t*>(context->AllocatePersistentBuffer(context, nb * 256));
    d->sub_row = static_cast<int32_t*>(
        context->AllocatePersistentBuffer(context, n * sizeof(int32_t)));
    TF_LITE_ENSURE(context, d->subtab && d->sub_row);
    for (int v = 0; v < 256; ++v) {
      if (row_of[v] < 0) continue;
      int8_t* row = d->subtab + row_of[v] * 256;
      for (int t = 0; t < 256; ++t)
        row[t] = Sub(static_cast<int8_t>(v - 128), static_cast<int8_t>(t - 128), d->sub);
    }
    for (int c = 0; c < n; ++c) d->sub_row[c] = row_of[b->data.int8[c] + 128] * 256 + 128;
#if AAML_LN_PTR
    d->sub_ptr = static_cast<const int8_t**>(
        context->AllocatePersistentBuffer(context, n * sizeof(const int8_t*)));
    TF_LITE_ENSURE(context, d->sub_ptr);
    for (int c = 0; c < n; ++c) d->sub_ptr[c] = d->subtab + d->sub_row[c];
#endif
    mc->DeallocateTempTfLiteTensor(g);
    mc->DeallocateTempTfLiteTensor(b);
  }
#if AAML_LN_LUT >= 1
  {
    TfLiteTensor* g = mc->AllocateTempInputTensor(node, kGamma);
    TF_LITE_ENSURE(context, g != nullptr && g->data.int8);
    d->sqall = static_cast<int8_t*>(context->AllocatePersistentBuffer(context, 256 * 256));
    d->t129all = static_cast<int8_t*>(context->AllocatePersistentBuffer(context, 256 * 256));
    d->t127all = static_cast<int8_t*>(context->AllocatePersistentBuffer(context, 256 * n));
    TF_LITE_ENSURE(context, d->sqall && d->t129all && d->t127all);
    for (int a = -128; a < 128; ++a) {
      int8_t* sq = d->sqall + (a + 128) * 256;
      int8_t* t9 = d->t129all + (a + 128) * 256;
      for (int v = -128; v < 128; ++v) {
        sq[v + 128] = SqDiff(static_cast<int8_t>(v), static_cast<int8_t>(a), d->sqd);
        t9[v + 128] = Mul(static_cast<int8_t>(a), static_cast<int8_t>(v), d->m129);
      }
      int8_t* t7 = d->t127all + (a + 128) * n;
      for (int c = 0; c < n; ++c) t7[c] = Mul(static_cast<int8_t>(a), g->data.int8[c], d->m127);
      int8_t rs = 0;
      d->rsqok[a + 128] = Rsqrt(static_cast<int8_t>(a), d->rsq, &rs) ? 1 : 0;
      d->rsqtab[a + 128] = rs;
    }
    mc->DeallocateTempTfLiteTensor(g);
  }
#endif
#if AAML_LN_LUT >= 2
  d->mul128 = static_cast<int8_t*>(context->AllocatePersistentBuffer(context, 256 * 256));
  d->addtab = static_cast<int8_t*>(context->AllocatePersistentBuffer(context, 256 * 256));
  TF_LITE_ENSURE(context, d->mul128 && d->addtab);
  for (int a = -128; a < 128; ++a) {
    for (int b = -128; b < 128; ++b) {
      d->mul128[(a + 128) * 256 + b + 128] =
          Mul(static_cast<int8_t>(b), static_cast<int8_t>(a), d->m128);
      d->addtab[(a + 128) * 256 + b + 128] =
          BinOut(BinScale1(static_cast<int8_t>(a), d->add) +
                     BinScale2(static_cast<int8_t>(b), d->add),
                 d->add);
    }
  }
#endif
#if AAML_LN_LUT >= 3
  MakeMeanThresholds(n, d->mean1, d->thr1);
  MakeMeanThresholds(n, d->mean2, d->thr2);
#if !defined(__riscv)
  for (int32_t sum = -128 * n; sum <= 127 * n; ++sum) {
    TF_LITE_ENSURE(context, MeanFast(sum, d->thr1) == MeanOf(sum, n, d->mean1));
    TF_LITE_ENSURE(context, MeanFast(sum, d->thr2) == MeanOf(sum, n, d->mean2));
  }
#endif
#endif
  d->last_mean = d->last_r = d->last_key = 0x7fffffff;
  d->mismatch = false;
#if AAML_LN_USE_NPU
  TF_LITE_ENSURE_OK(context, PrepareNpuLn(context, node, d));
#endif
  return kTfLiteOk;
}

// Requantize with the fast form; on the host also compare with the reference.
#if defined(__riscv)
#define AAML_RQ(x, rq, d) aaml::Apply((x), (rq).f)
#else
inline int32_t RqChecked(int32_t x, const Rq& rq, LnData* d) {
  const int32_t v = aaml::Apply(x, rq.f);
  if (v != MultiplyByQuantizedMultiplier(x, rq.m, rq.s)) d->mismatch = true;
  return v;
}
#define AAML_RQ(x, rq, d) RqChecked((x), (rq), (d))
#endif

TfLiteStatus LnEval(TfLiteContext* context, TfLiteNode* node) {
  auto* d = static_cast<LnData*>(node->user_data);
  if (d->fused_add) return kTfLiteError;  // needs LnEvalLut
  const TfLiteEvalTensor* xt = micro::GetEvalInput(context, node, kX);
  TfLiteEvalTensor* yt = micro::GetEvalOutput(context, node, 0);
  const int n = d->n;
  const int rows = ElementCount(*xt->dims) / n;
  const int8_t* x = micro::GetTensorData<int8_t>(xt);
  int8_t* y = micro::GetTensorData<int8_t>(yt);
  const int32_t zx = d->m128.z1, z127 = d->m128.z2, zo128 = d->m128.zo;
  const int32_t zo = d->add.out_off;
  // Local copies: int8 stores may alias *d, which would force reloads.
  const Rq rq_sqd = d->rq_sqd, rq_add = d->rq_add;
  const Rq rq127 = d->rq127, rq128 = d->rq128, rq129 = d->rq129;
  const int32_t sqd_off = d->sqd.out_off;
  const int32_t z127a = d->m127.z1, zo127 = d->m127.zo;
  const int32_t z129a = d->m129.z1, z129b = d->m129.z2, zo129 = d->m129.zo;
  int8_t* const t127w = d->t127;
  const int16_t* const gz = d->gz;
  for (int r = 0; r < rows; ++r, x += n, y += n) {
    // 1. mean = MEAN(x)
    int32_t sum = 0;
    for (int c = 0; c < n; ++c) sum += x[c];
    const int8_t mean = MeanOf(sum, n, d->mean1);
    // 2./3. var = MEAN(SQDIFF(x, mean)) through a per-mean table
    if (mean != d->last_mean) {
      const int32_t m2 = BinScale2(mean, d->sqd);
      for (int v = 0; v < 256; ++v) {
        const int32_t diff = d->sqd_sc1[v] - m2;
        d->sqtab[v] = static_cast<int8_t>(
            Clamp8(AAML_RQ(diff * diff, rq_sqd, d) + sqd_off));
      }
      d->last_mean = mean;
    }
    const int8_t* sqtab = d->sqtab + 128;
    int32_t sum2 = 0;
    for (int c = 0; c < n; ++c) sum2 += sqtab[x[c]];
    const int8_t var = MeanOf(sum2, n, d->mean2);
    // 4. r = RSQRT(var)
    int8_t rs;
    if (!Rsqrt(var, d->rsq, &rs)) {
      MicroPrintf("AAML_LAYERNORM: Rsqrt is only defined for positive values");
      return kTfLiteError;
    }
    // 5. t127 = MUL(r, gamma) (depends on r only)
    if (rs != d->last_r) {
      const int32_t rz = rs - z127a;
      for (int c = 0; c < n; ++c)
        t127w[c] = static_cast<int8_t>(Clamp8(zo127 + AAML_RQ(rz * gz[c], rq127, d)));
      d->last_r = rs;
      d->last_key = 0x7fffffff;
    }
    // 6. t129 = MUL(mean, t127) as a table over the 256 possible t127 values
    const int key = ((rs & 0xff) << 8) | (mean & 0xff);
    if (key != d->last_key) {
      const int32_t mz = mean - z129a;
      for (int v = 0; v < 256; ++v)
        d->t129tab[v] = static_cast<int8_t>(
            Clamp8(zo129 + AAML_RQ(mz * (v - 128 - z129b), rq129, d)));
      d->last_key = key;
    }
    // 7. t130 = SUB(beta, t129); y = ADD(MUL(x, t127), t130)
    const int8_t* t127 = d->t127;
    const int8_t* t129tab = d->t129tab + 128;
    const int8_t* subtab = d->subtab;
    const int32_t* sub_row = d->sub_row;
    const int32_t* add_sc1 = d->add_sc1 + 128;
    const int32_t* add_sc2 = d->add_sc2 + 128;
    for (int c = 0; c < n; ++c) {
      const int32_t t129 = t129tab[t127[c]];
      const int32_t t130 = subtab[sub_row[c] + t129];
      const int32_t t128 =
          Clamp8(zo128 + AAML_RQ((x[c] - zx) * (t127[c] - z127), rq128, d));
      y[c] = static_cast<int8_t>(
          Clamp8(AAML_RQ(add_sc1[t128] + add_sc2[t130], rq_add, d) + zo));
    }
  }
  if (d->mismatch) {
    MicroPrintf("AAML_LAYERNORM: fast requant mismatch");
    return kTfLiteError;
  }
  return kTfLiteOk;
}

#if AAML_LN_LUT >= 1
TfLiteStatus LnEvalLut(TfLiteContext* context, TfLiteNode* node) {
  auto* d = static_cast<LnData*>(node->user_data);
  const TfLiteEvalTensor* xt = micro::GetEvalInput(context, node, kX);
  TfLiteEvalTensor* yt = micro::GetEvalOutput(context, node, 0);
  const int n = d->n;
  const int rows = d->gather ? d->rows : ElementCount(*xt->dims) / n;
  const int8_t* xin = micro::GetTensorData<int8_t>(xt);
  int8_t* y = micro::GetTensorData<int8_t>(yt);
  // Gather: row r of the full ADD operand is table row ids[r].
  const int32_t* ids = nullptr;
  if (d->gather) {
    ids = micro::GetTensorData<int32_t>(micro::GetEvalInput(context, node, kIds));
    for (int r = 0; r < rows; ++r)
      if (ids[r] < 0 || ids[r] >= d->vocab) {
        MicroPrintf("AAML_LAYERNORM: gather index %d out of range", static_cast<int>(ids[r]));
        return kTfLiteError;
      }
  }
#if AAML_LN_USE_NPU
  if (d->npu_desc != nullptr) {
    if (ids) {
      uint32_t* off = reinterpret_cast<uint32_t*>(d->npu_small + NPU_LN_SM_GO);
      for (int r = 0; r < rows; ++r) off[r] = static_cast<uint32_t>(ids[r]) * n;
    }
    const int8_t* other =
        d->fused_add ? micro::GetTensorData<int8_t>(micro::GetEvalInput(context, node, kAddOther))
                     : xin;
    return npu_run(d->npu_desc, xin, other, y) == 0 ? kTfLiteOk : kTfLiteError;
  }
#endif
  const int8_t* subtab = d->subtab;
  const int32_t* sub_row = d->sub_row;
#if AAML_LN_LUT >= 2
  // Centered views: index [a * 256 + b] with a, b in [-128, 127].
  const int8_t* mul128 = d->mul128 + 128 * 256 + 128;
  const int8_t* addtab = d->addtab + 128 * 256 + 128;
  AAML_OPAQUE(mul128);
  AAML_OPAQUE(addtab);
#endif
#if AAML_LN_LUT == 1
  const int32_t zx = d->m128.z1, z127 = d->m128.z2, zo128 = d->m128.zo;
  const int32_t zo = d->add.out_off;
  const Rq rq_add = d->rq_add, rq128 = d->rq128;
  const int32_t* add_sc1 = d->add_sc1 + 128;
  const int32_t* add_sc2 = d->add_sc2 + 128;
#endif
#if AAML_LN_ARITH & 6
  const int32_t zx = d->m128.z1, z127 = d->m128.z2, zo128 = d->m128.zo;
  const int32_t zo = d->add.out_off;
  const Rq rq_add = d->rq_add, rq128 = d->rq128;
  const int32_t* add_sc1 = d->add_sc1 + 128;
  const int32_t* add_sc2 = d->add_sc2 + 128;
#endif
  const int8_t* other = nullptr;
  const int8_t* addx = d->fused_add ? d->addx + 128 * 256 + 128 : nullptr;
  AAML_OPAQUE(addx);
  if (d->fused_add) other = micro::GetTensorData<int8_t>(micro::GetEvalInput(context, node, kAddOther));
  for (int r = 0; r < rows; ++r, y += n) {
    const int8_t* x;
    int32_t sum = 0;
    if (addx) {
      const int8_t* fr = ids ? xin + ids[r] * n : xin + r * n;
      const int8_t* orow = d->other_row ? other : other + r * n;
      int8_t* xr = d->xrow;
#if AAML_LN_ARITH & 1
      const int32_t* scf = d->ax_scf + 128;
      const int32_t* sco = d->ax_sco + 128;
      const Rq rq_x = d->rq_x;
      const int32_t zo_x = d->zo_x;
      for (int c = 0; c < n; ++c)
        xr[c] = static_cast<int8_t>(Clamp8(AAML_RQ(scf[fr[c]] + sco[orow[c]], rq_x, d) + zo_x));
#else
#if AAML_LN_UNROLL
      AAML_UNROLL
      for (int c = 0; c < n; ++c) {
        const int32_t v = addx[fr[c] * 256 + orow[c]];
        xr[c] = static_cast<int8_t>(v);
        sum += v;
      }
#else
      for (int c = 0; c < n; ++c) xr[c] = addx[fr[c] * 256 + orow[c]];
#endif
#endif
      x = xr;
    } else {
      x = ids ? xin + ids[r] * n : xin + r * n;
    }
#if AAML_LN_UNROLL && !(AAML_LN_ARITH & 1)
    if (!addx) {
      AAML_UNROLL
      for (int c = 0; c < n; ++c) sum += x[c];
    }
#else
    for (int c = 0; c < n; ++c) sum += x[c];
#endif
#if AAML_LN_LUT >= 3
    const int8_t mean = MeanFast(sum, d->thr1);
#else
    const int8_t mean = MeanOf(sum, n, d->mean1);
#endif
    const int8_t* sqtab = d->sqall + (mean + 128) * 256 + 128;
    AAML_OPAQUE(sqtab);
    int32_t sum2 = 0;
    AAML_UNROLL
    for (int c = 0; c < n; ++c) sum2 += sqtab[x[c]];
#if AAML_LN_LUT >= 3
    const int8_t var = MeanFast(sum2, d->thr2);
#else
    const int8_t var = MeanOf(sum2, n, d->mean2);
#endif
    if (!d->rsqok[var + 128]) {
      MicroPrintf("AAML_LAYERNORM: Rsqrt is only defined for positive values");
      return kTfLiteError;
    }
    const int8_t rs = d->rsqtab[var + 128];
    const int8_t* t127 = d->t127all + (rs + 128) * n;
    const int8_t* t129tab = d->t129all + (mean + 128) * 256 + 128;
    AAML_OPAQUE(t129tab);
#if AAML_LN_PTR
    const int8_t* const* sub_ptr = d->sub_ptr;
#endif
    AAML_UNROLL
    for (int c = 0; c < n; ++c) {
      const int32_t t7 = t127[c];
#if AAML_LN_PTR
      const int32_t t130 = sub_ptr[c][t129tab[t7]];
#else
      const int32_t t130 = subtab[sub_row[c] + t129tab[t7]];
#endif
#if AAML_LN_LUT == 1
      const int32_t t128 = Clamp8(zo128 + AAML_RQ((x[c] - zx) * (t7 - z127), rq128, d));
      y[c] = static_cast<int8_t>(
          Clamp8(AAML_RQ(add_sc1[t128] + add_sc2[t130], rq_add, d) + zo));
#else
#if AAML_LN_ARITH & 4
      const int32_t t128 = Clamp8(zo128 + AAML_RQ((x[c] - zx) * (t7 - z127), rq128, d));
#else
      const int32_t t128 = mul128[t7 * 256 + x[c]];
#endif
#if AAML_LN_ARITH & 2
      y[c] = static_cast<int8_t>(
          Clamp8(AAML_RQ(add_sc1[t128] + add_sc2[t130], rq_add, d) + zo));
#else
      y[c] = addtab[t128 * 256 + t130];
#endif
#endif
    }
  }
  if (d->mismatch) {
    MicroPrintf("AAML_LAYERNORM: fast requant mismatch");
    return kTfLiteError;
  }
  return kTfLiteOk;
}
#endif

}  // namespace

// Constant-initialized (same fields as micro::RegisterOp), so it is plain
// .data: no function-local-static guard (a guard left non-zero in DDR by a
// previous run skips the init and leaves invoke == nullptr) and no dynamic
// initializer (linker.ld keeps no .init_array, so those never run).
namespace {
TfLiteRegistration g_ln_registration = {
    /*init=*/LnInit,          /*free=*/nullptr,
    /*prepare=*/LnPrepare,
#if AAML_LN_LUT >= 1
    /*invoke=*/LnEvalLut,
#else
    /*invoke=*/LnEval,
#endif
    /*profiling_string=*/nullptr, /*builtin_code=*/0,
    /*custom_name=*/nullptr,  /*version=*/0,
    /*registration_external=*/nullptr};
}  // namespace

TfLiteRegistration* Register_AAML_LAYERNORM() { return &g_ln_registration; }

}  // namespace tflite
