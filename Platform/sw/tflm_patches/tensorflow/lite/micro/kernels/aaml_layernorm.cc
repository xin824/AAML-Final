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

namespace tflite {
namespace {

enum { kX = 0, kGamma, kBeta, kQMean, kQSq, kQVar, kQR, kQ127, kQ128, kQ129, kQ130,
       kNumInputs };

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
  int16_t* gz;           // [n] gamma[c] - zp
  // Row caches.
  int last_mean;
  int8_t sqtab[256];     // SQDIFF(x, last_mean), index x + 128
  int last_r;
  int8_t* t127;          // [n] for last_r
  int last_key;          // (r, mean) that t129tab was built for
  int8_t t129tab[256];   // MUL(mean, v), index v + 128
  bool mismatch;         // host only: fast requant differed from reference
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

TfLiteStatus LnPrepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_EQ(context, NumInputs(node), kNumInputs);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 1);
  auto* d = static_cast<LnData*>(node->user_data);
  MicroContext* mc = GetMicroContext(context);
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
  mc->DeallocateTempTfLiteTensor(out);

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
    mc->DeallocateTempTfLiteTensor(g);
    mc->DeallocateTempTfLiteTensor(b);
  }
  d->last_mean = d->last_r = d->last_key = 0x7fffffff;
  d->mismatch = false;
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

}  // namespace

// Constant-initialized (same fields as micro::RegisterOp), so it is plain
// .data: no function-local-static guard (a guard left non-zero in DDR by a
// previous run skips the init and leaves invoke == nullptr) and no dynamic
// initializer (linker.ld keeps no .init_array, so those never run).
namespace {
TfLiteRegistration g_ln_registration = {
    /*init=*/LnInit,          /*free=*/nullptr,
    /*prepare=*/LnPrepare,    /*invoke=*/LnEval,
    /*profiling_string=*/nullptr, /*builtin_code=*/0,
    /*custom_name=*/nullptr,  /*version=*/0,
    /*registration_external=*/nullptr};
}  // namespace

TfLiteRegistration* Register_AAML_LAYERNORM() { return &g_ln_registration; }

}  // namespace tflite
