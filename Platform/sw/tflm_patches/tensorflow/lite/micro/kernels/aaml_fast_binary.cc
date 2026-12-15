#include "tensorflow/lite/micro/kernels/aaml_fast_binary.h"

#include <stdio.h>
#include <string.h>

#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/kernel_util.h"

// Full 256x256 tables (built in Prepare with the reference function) for
// elementwise ops where neither input is constant along a row.
#ifndef AAML_ADD_LUT
#define AAML_ADD_LUT 1
#endif
#ifndef AAML_MUL_LUT
#define AAML_MUL_LUT 0
#endif

namespace tflite {
namespace aaml {
namespace {

// How an input is indexed inside the [rows][cols] output loop.
enum Mode { kFull = 0, kRowVec = 1, kColVec = 2, kScalar = 3 };

// Numpy-style broadcast of `t` against `out`, right-aligned.
int Classify(const TfLiteTensor* t, const TfLiteTensor* out) {
  const TfLiteIntArray* d = t->dims;
  const TfLiteIntArray* o = out->dims;
  const int on = o->size, tn = d->size;
  if (on < 1 || tn > on) return -1;
  auto td = [&](int i) {
    const int k = i - (on - tn);
    return k < 0 ? 1 : d->data[k];
  };
  bool full = true;
  for (int i = 0; i < on; ++i) full = full && td(i) == o->data[i];
  if (full) return kFull;
  if (NumElements(t) == 1) return kScalar;
  bool row = td(on - 1) == o->data[on - 1];
  for (int i = 0; i < on - 1; ++i) row = row && td(i) == 1;
  if (row) return kRowVec;
  bool col = td(on - 1) == 1;
  for (int i = 0; i < on - 1; ++i) col = col && td(i) == o->data[i];
  if (col) return kColVec;
  return -1;
}

inline int RowBase(int mode, int r, int cols) {
  return mode == kFull ? r * cols : mode == kColVec ? r : 0;
}
inline int Step(int mode) { return (mode == kFull || mode == kRowVec) ? 1 : 0; }

inline int8_t Clamp(int32_t v, const ArithmeticParams& p) {
  v = v < p.quantized_activation_min ? p.quantized_activation_min : v;
  v = v > p.quantized_activation_max ? p.quantized_activation_max : v;
  return static_cast<int8_t>(v);
}

// Computed path for one element (same arithmetic as the reference kernels,
// with the per-input rescaling read from sc1/sc2).
inline int8_t ComputeOne(const FastBinary& f, int8_t a, int8_t b) {
  const ArithmeticParams& p = f.p;
  if (f.kind == kBinMul) {
    const int32_t prod = (p.input1_offset + a) * (p.input2_offset + b);
    return Clamp(p.output_offset + MultiplyByQuantizedMultiplier(
                                       prod, p.output_multiplier, p.output_shift),
                 p);
  }
  const int32_t s1 = f.sc1[a + 128], s2 = f.sc2[b + 128];
  int32_t raw;
  if (f.kind == kBinAdd) {
    raw = s1 + s2;
  } else if (f.kind == kBinSub) {
    raw = s1 - s2;
  } else {
    const int32_t d = s1 - s2;
    raw = d * d;
  }
  return Clamp(MultiplyByQuantizedMultiplierSmallerThanOneExp(
                   raw, p.output_multiplier, p.output_shift) +
                   p.output_offset,
               p);
}

template <int KIND>
void ComputeRow(const FastBinary& f, const int8_t* a, int as, const int8_t* b,
                int bs, int8_t* out, int n) {
  const ArithmeticParams& p = f.p;
  const int32_t* sc1 = f.sc1 + 128;
  const int32_t* sc2 = f.sc2 + 128;
  const int32_t om = p.output_multiplier;
  const int os = p.output_shift;
  const int32_t oo = p.output_offset;
  const int32_t lo = p.quantized_activation_min, hi = p.quantized_activation_max;
  const int32_t o1 = p.input1_offset, o2 = p.input2_offset;
  for (int c = 0; c < n; ++c) {
    const int8_t x = *a, y = *b;
    a += as;
    b += bs;
    int32_t v;
    if (KIND == kBinMul) {
      v = oo + MultiplyByQuantizedMultiplier((o1 + x) * (o2 + y), om, os);
    } else {
      int32_t raw;
      if (KIND == kBinAdd) {
        raw = sc1[x] + sc2[y];
      } else if (KIND == kBinSub) {
        raw = sc1[x] - sc2[y];
      } else {
        const int32_t d = sc1[x] - sc2[y];
        raw = d * d;
      }
      v = MultiplyByQuantizedMultiplierSmallerThanOneExp(raw, om, os) + oo;
    }
    v = v < lo ? lo : v;
    v = v > hi ? hi : v;
    out[c] = static_cast<int8_t>(v);
  }
}

}  // namespace

TfLiteStatus FastBinaryPrepare(TfLiteContext* context, BinKind kind,
                               RefBinFn ref, const ArithmeticParams& p,
                               const TfLiteTensor* input1,
                               const TfLiteTensor* input2,
                               const TfLiteTensor* output, FastBinary* f) {
  memset(f, 0, sizeof(*f));
  f->ok = false;
  if (input1->type != kTfLiteInt8 || input2->type != kTfLiteInt8 ||
      output->type != kTfLiteInt8) {
    return kTfLiteOk;
  }
  const int m1 = Classify(input1, output), m2 = Classify(input2, output);
  if (m1 < 0 || m2 < 0) return kTfLiteOk;
  const int on = output->dims->size;
  f->kind = static_cast<int8_t>(kind);
  f->mode1 = static_cast<int8_t>(m1);
  f->mode2 = static_cast<int8_t>(m2);
  f->cols = output->dims->data[on - 1];
  f->rows = f->cols ? static_cast<int32_t>(NumElements(output) / f->cols) : 0;
  f->p = p;
  f->row_const = Step(m1) == 0 ? 0 : (Step(m2) == 0 ? 1 : -1);

  if (f->row_const >= 0 && f->cols >= 64) {
    // 256x256 table from the reference function.  If the row-constant input
    // is a constant tensor, only the rows for its values are needed.
    const TfLiteTensor* rc_t = f->row_const == 0 ? input1 : input2;
    bool need[256];
    const bool is_const = rc_t->data.int8 != nullptr && IsConstantTensor(rc_t);
    for (int i = 0; i < 256; ++i) need[i] = !is_const;
    if (is_const) {
      const int n = static_cast<int>(NumElements(rc_t));
      for (int i = 0; i < n; ++i) need[rc_t->data.int8[i] + 128] = true;
    }
    f->table = static_cast<int8_t*>(
        context->AllocatePersistentBuffer(context, 256 * 256));
    TF_LITE_ENSURE(context, f->table != nullptr);
    for (int r = 0; r < 256; ++r) {
      if (!need[r]) continue;
      int8_t* row = f->table + r * 256;
      for (int o = 0; o < 256; ++o) {
        const int8_t rc = static_cast<int8_t>(r - 128);
        const int8_t ov = static_cast<int8_t>(o - 128);
        row[o] = f->row_const == 0 ? ref(rc, ov, p) : ref(ov, rc, p);
      }
    }
    f->ok = true;
    return kTfLiteOk;
  }

  f->row_const = -1;
  if (f->cols >= 64 && ((kind == kBinAdd && AAML_ADD_LUT) || (kind == kBinMul && AAML_MUL_LUT))) {
    f->table = static_cast<int8_t*>(context->AllocatePersistentBuffer(context, 256 * 256));
    TF_LITE_ENSURE(context, f->table != nullptr);
    for (int a = 0; a < 256; ++a)
      for (int b = 0; b < 256; ++b)
        f->table[a * 256 + b] =
            ref(static_cast<int8_t>(a - 128), static_cast<int8_t>(b - 128), p);
    f->row_const = 2;  // full table, Eval indexes [in1][in2]
    f->ok = true;
    return kTfLiteOk;
  }
  if (kind != kBinMul) {
    f->sc1 = static_cast<int32_t*>(
        context->AllocatePersistentBuffer(context, 2 * 256 * sizeof(int32_t)));
    TF_LITE_ENSURE(context, f->sc1 != nullptr);
    f->sc2 = f->sc1 + 256;
    for (int i = 0; i < 256; ++i) {
      const int32_t v = i - 128;
      f->sc1[i] = MultiplyByQuantizedMultiplierSmallerThanOneExp(
          (p.input1_offset + v) * (1 << p.left_shift), p.input1_multiplier,
          p.input1_shift);
      f->sc2[i] = MultiplyByQuantizedMultiplierSmallerThanOneExp(
          (p.input2_offset + v) * (1 << p.left_shift), p.input2_multiplier,
          p.input2_shift);
    }
  }
  f->ok = true;
#if !defined(__riscv)
  // Host: prove the computed path equals the reference for every input pair.
  for (int a = -128; a <= 127; ++a)
    for (int b = -128; b <= 127; ++b)
      if (ComputeOne(*f, (int8_t)a, (int8_t)b) != ref((int8_t)a, (int8_t)b, p)) {
        fprintf(stderr, "aaml_fast_binary: kind %d mismatch at (%d,%d), using reference\n",
                kind, a, b);
        f->ok = false;
        return kTfLiteOk;
      }
#endif
  return kTfLiteOk;
}

void FastBinaryEval(const FastBinary& f, const int8_t* in1, const int8_t* in2,
                    int8_t* out) {
  const int cols = f.cols;
  const int s1 = Step(f.mode1), s2 = Step(f.mode2);
  for (int r = 0; r < f.rows; ++r, out += cols) {
    const int8_t* a = in1 + RowBase(f.mode1, r, cols);
    const int8_t* b = in2 + RowBase(f.mode2, r, cols);
    if (f.row_const == 2) {
      const int8_t* t = f.table + 128 * 256 + 128;
      for (int c = 0; c < cols; ++c) out[c] = t[a[c * s1] * 256 + b[c * s2]];
      continue;
    }
    if (f.row_const >= 0) {
      const int8_t* other = f.row_const == 0 ? b : a;
      const int os = f.row_const == 0 ? s2 : s1;
      const int8_t rc = f.row_const == 0 ? *a : *b;
      const int8_t* t = f.table + (rc + 128) * 256 + 128;
      if (os) {
        for (int c = 0; c < cols; ++c) out[c] = t[other[c]];
      } else {
        memset(out, t[*other], cols);
      }
      continue;
    }
    switch (f.kind) {
      case kBinAdd: ComputeRow<kBinAdd>(f, a, s1, b, s2, out, cols); break;
      case kBinSub: ComputeRow<kBinSub>(f, a, s1, b, s2, out, cols); break;
      case kBinSqDiff: ComputeRow<kBinSqDiff>(f, a, s1, b, s2, out, cols); break;
      default: ComputeRow<kBinMul>(f, a, s1, b, s2, out, cols); break;
    }
  }
}

}  // namespace aaml
}  // namespace tflite
