/* Copyright 2021 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensorflow/lite/micro/kernels/softmax.h"

#include <string.h>

#include "npu_driver.h"
#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/kernels/op_macros.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"

// AAML_SOFTMAX_V2: same arithmetic as AamlSoftmaxInt8 with the fixed-point
// multiply and rounding shift written out for non-negative operands
// (exp values and the reciprocal are >= 0), and no per-element branches.
#ifndef AAML_SOFTMAX_V2
#define AAML_SOFTMAX_V2 1
#endif
// AAML_SOFTMAX_REV: 1 = keep the exp tables reversed (index 255 - k), so a
// row's lookups are base[x] with base = rev + 255 - max (no subtract per
// element), walk the rows by pointer, and drop the lower output clamp
// (the scaled exponent is never negative, so the output is >= -128).
#ifndef AAML_SOFTMAX_REV
#define AAML_SOFTMAX_REV 1
#endif
// AAML_SOFTMAX_UNROLL: unroll the v2 per-element loops by 8.
#ifndef AAML_SOFTMAX_UNROLL
#define AAML_SOFTMAX_UNROLL 1
#endif
#if AAML_SOFTMAX_UNROLL
#define AAML_SMX_UNROLL _Pragma("GCC unroll 8")
#else
#define AAML_SMX_UNROLL
#endif

// AAML_SOFTMAX_NPU (needs AAML_SOFTMAX_V2): evaluate the op on the NPU
// (Platform/hw/srcs/npu_softmax.v) with the same tables when the shape fits;
// otherwise AamlSoftmaxInt8V2 below.  Ops of fewer than
// AAML_SOFTMAX_NPU_MIN_SIZE elements stay on the CPU (one NPU job costs about
// 5k cycles besides the rows).
#ifndef AAML_SOFTMAX_NPU
#define AAML_SOFTMAX_NPU 1
#endif
#ifndef AAML_SOFTMAX_NPU_MIN_SIZE
#define AAML_SOFTMAX_NPU_MIN_SIZE 128
#endif
#define AAML_SOFTMAX_USE_NPU (AAML_SOFTMAX_NPU && AAML_SOFTMAX_V2)

namespace tflite {
namespace {

void SoftmaxQuantized(const TfLiteEvalTensor* input, TfLiteEvalTensor* output,
                      const SoftmaxParams& op_data) {
  if (input->type == kTfLiteInt8) {
    if (output->type == kTfLiteInt16) {
      tflite::reference_ops::Softmax(
          op_data, tflite::micro::GetTensorShape(input),
          tflite::micro::GetTensorData<int8_t>(input),
          tflite::micro::GetTensorShape(output),
          tflite::micro::GetTensorData<int16_t>(output));
    } else {
      tflite::reference_ops::Softmax(
          op_data, tflite::micro::GetTensorShape(input),
          tflite::micro::GetTensorData<int8_t>(input),
          tflite::micro::GetTensorShape(output),
          tflite::micro::GetTensorData<int8_t>(output));
    }
  } else {
    tflite::reference_ops::SoftmaxInt16(
        op_data, tflite::micro::GetTensorShape(input),
        tflite::micro::GetTensorData<int16_t>(input),
        tflite::micro::GetTensorShape(output),
        tflite::micro::GetTensorData<int16_t>(output));
  }
}

TfLiteStatus SoftmaxEval(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor* input = tflite::micro::GetEvalInput(context, node, 0);
  TfLiteEvalTensor* output = tflite::micro::GetEvalOutput(context, node, 0);

  TFLITE_DCHECK(node->user_data != nullptr);
  SoftmaxParams op_data = *static_cast<SoftmaxParams*>(node->user_data);

  switch (input->type) {
    case kTfLiteFloat32: {
      tflite::reference_ops::Softmax(
          op_data, tflite::micro::GetTensorShape(input),
          tflite::micro::GetTensorData<float>(input),
          tflite::micro::GetTensorShape(output),
          tflite::micro::GetTensorData<float>(output));
      return kTfLiteOk;
    }
    case kTfLiteInt8:
    case kTfLiteInt16: {
      SoftmaxQuantized(input, output, op_data);
      return kTfLiteOk;
    }
    default:
      MicroPrintf("Type %s (%d) not supported.", TfLiteTypeGetName(input->type),
                  input->type);
      return kTfLiteError;
  }
}

// ---------------------------------------------------------------------------
// [AAML member C] int8 -> int8 softmax with exp() tables.
// input_diff = x - max_in_row only takes the 256 values 0..-255, so
// exp_on_negative_values() and its Rescale<12>() are tabulated in Prepare with
// the same gemmlowp code as reference_ops::Softmax; the reciprocal and the
// final rounding are unchanged.  Bit-exact with the reference.
struct AamlSoftmaxData {
  SoftmaxParams base;  // must stay first (SoftmaxPrepare uses it)
  bool fast;
  bool fused_lut;         // input 1: y = lut[x + 128] (rewrite_model MUL fusion)
  int8_t lut[256];
  uint8_t valid[256];     // index k = -input_diff
  int32_t exp0[256];      // exp_on_negative_values(...).raw()
  int32_t exp_acc[256];   // Rescale<kAccumulationIntegerBits>(...).raw()
  int32_t exp0_rev[256];  // exp0[255 - t]
  int32_t acc_rev[256];   // exp_acc[255 - t]
#if AAML_SOFTMAX_USE_NPU
  NpuDesc* npu_desc;      // NPU softmax job, or nullptr: CPU path
#endif
};

void* AamlSoftmaxInit(TfLiteContext* context, const char* buffer, size_t length) {
  auto* d = static_cast<AamlSoftmaxData*>(
      context->AllocatePersistentBuffer(context, sizeof(AamlSoftmaxData)));
  if (d != nullptr) d->fast = d->fused_lut = false;
  return d;
}

#if AAML_SOFTMAX_USE_NPU
// The op's tables become an NPU softmax descriptor (npu_driver.h).
TfLiteStatus PrepareNpuSoftmax(TfLiteContext* context, TfLiteNode* node, AamlSoftmaxData* d) {
  d->npu_desc = nullptr;
  if (!npu_enabled()) return kTfLiteOk;
  MicroContext* mc = GetMicroContext(context);
  TfLiteTensor* x = mc->AllocateTempInputTensor(node, 0);
  TF_LITE_ENSURE(context, x != nullptr);
  const int n = x->dims->data[x->dims->size - 1];
  const int size = static_cast<int>(NumElements(x));
  mc->DeallocateTempTfLiteTensor(x);
  if (n < 1 || n > 256 || size < AAML_SOFTMAX_NPU_MIN_SIZE) return kTfLiteOk;

  auto* tables = static_cast<uint8_t*>(
      context->AllocatePersistentBuffer(context, NPU_SM_TABLE_BYTES));
  auto* desc = static_cast<NpuDesc*>(
      context->AllocatePersistentBuffer(context, sizeof(NpuDesc)));
  TF_LITE_ENSURE(context, tables != nullptr && desc != nullptr);
  memcpy(tables, d->exp0, 1024);
  memcpy(tables + 1024, d->exp_acc, 1024);
  for (int i = 0; i < 256; ++i)
    tables[2048 + i] = static_cast<uint8_t>(d->fused_lut ? d->lut[i] : i - 128);
  NpuSoftmaxParams p = {};
  p.rows = size / n;
  p.n = p.x_stride = p.y_stride = n;
  p.tables = tables;
  if (npu_sm_desc_build(desc, &p) == 0) d->npu_desc = desc;
  return kTfLiteOk;
}
#endif

TfLiteStatus AamlSoftmaxPrepare(TfLiteContext* context, TfLiteNode* node) {
  auto* d = static_cast<AamlSoftmaxData*>(node->user_data);
  MicroContext* mc = GetMicroContext(context);
  d->fused_lut = NumInputs(node) == 2;
  if (!d->fused_lut) {
    TF_LITE_ENSURE_OK(context, SoftmaxPrepare(context, node));
  } else {
#if AAML_SOFTMAX_V2
    // Softmax of y = lut[x]: parameters from y's quantization (the table).
    TF_LITE_ENSURE(context, node->user_data != nullptr);
    TfLiteTensor* x = mc->AllocateTempInputTensor(node, 0);
    TfLiteTensor* lut = mc->AllocateTempInputTensor(node, 1);
    TfLiteTensor* out = mc->AllocateTempOutputTensor(node, 0);
    TF_LITE_ENSURE(context, x && lut && out);
    TF_LITE_ENSURE(context, x->type == kTfLiteInt8 && lut->type == kTfLiteInt8 &&
                                out->type == kTfLiteInt8 && NumElements(lut) == 256 &&
                                lut->data.int8 != nullptr);
    for (int i = 0; i < 256; ++i) d->lut[i] = lut->data.int8[i];
    TF_LITE_ENSURE_OK(context, CalculateSoftmaxParams(
        context, lut, out, static_cast<TfLiteSoftmaxParams*>(node->builtin_data), &d->base));
    mc->DeallocateTempTfLiteTensor(x);
    mc->DeallocateTempTfLiteTensor(lut);
    mc->DeallocateTempTfLiteTensor(out);
#else
    MicroPrintf("SOFTMAX with a MUL table needs AAML_SOFTMAX_V2");
    return kTfLiteError;
#endif
  }
  TfLiteTensor* input = mc->AllocateTempInputTensor(node, 0);
  TfLiteTensor* output = mc->AllocateTempOutputTensor(node, 0);
  TF_LITE_ENSURE(context, input != nullptr && output != nullptr);
  d->fast = input->type == kTfLiteInt8 && output->type == kTfLiteInt8;
  mc->DeallocateTempTfLiteTensor(input);
  mc->DeallocateTempTfLiteTensor(output);
  if (!d->fast) return kTfLiteOk;

  static const int kScaledDiffIntegerBits = 5;
  static const int kAccumulationIntegerBits = 12;
  using FixedPointScaledDiff = gemmlowp::FixedPoint<int32_t, kScaledDiffIntegerBits>;
  const SoftmaxParams& params = d->base;
  for (int k = 0; k < 256; ++k) {
    const int32_t input_diff = -k;
    d->valid[k] = input_diff >= params.diff_min;
    d->exp0[k] = 0;
    d->exp_acc[k] = 0;
    if (!d->valid[k]) continue;
    const int32_t input_diff_rescaled = MultiplyByQuantizedMultiplierGreaterThanOne(
        input_diff, params.input_multiplier, params.input_left_shift);
    const FixedPointScaledDiff scaled_diff_f8 =
        FixedPointScaledDiff::FromRaw(input_diff_rescaled);
    const auto e = exp_on_negative_values(scaled_diff_f8);
    d->exp0[k] = e.raw();
    d->exp_acc[k] = gemmlowp::Rescale<kAccumulationIntegerBits>(e).raw();
  }
  for (int t = 0; t < 256; ++t) {
    d->exp0_rev[t] = d->exp0[255 - t];
    d->acc_rev[t] = d->exp_acc[255 - t];
  }
#if AAML_SOFTMAX_USE_NPU
  TF_LITE_ENSURE_OK(context, PrepareNpuSoftmax(context, node, d));
#endif
  return kTfLiteOk;
}

void AamlSoftmaxInt8(const AamlSoftmaxData& d, const TfLiteEvalTensor* input,
                     TfLiteEvalTensor* output) {
  static const int kAccumulationIntegerBits = 12;
  using FixedPoint0 = gemmlowp::FixedPoint<int32_t, 0>;
  const RuntimeShape shape = tflite::micro::GetTensorShape(input);
  const int trailing_dim = shape.DimensionsCount() - 1;
  const int depth = shape.Dims(trailing_dim);
  const int outer_size = shape.FlatSize() / depth;
  const int8_t* in = tflite::micro::GetTensorData<int8_t>(input);
  int8_t* out = tflite::micro::GetTensorData<int8_t>(output);
  for (int i = 0; i < outer_size; ++i, in += depth, out += depth) {
    int8_t max_in_row = std::numeric_limits<int8_t>::min();
    for (int c = 0; c < depth; ++c) max_in_row = std::max(max_in_row, in[c]);
    int32_t sum_raw = 0;  // FixedPointAccum addition is a plain int32 add
    for (int c = 0; c < depth; ++c) {
      const int k = max_in_row - in[c];
      if (d.valid[k]) sum_raw += d.exp_acc[k];
    }
    int num_bits_over_unit;
    const FixedPoint0 shifted_scale = FixedPoint0::FromRaw(GetReciprocal(
        sum_raw, kAccumulationIntegerBits, &num_bits_over_unit));
    const int exponent = num_bits_over_unit + 31 - 8;
    for (int c = 0; c < depth; ++c) {
      const int k = max_in_row - in[c];
      if (d.valid[k]) {
        const int32_t unsat_output = gemmlowp::RoundingDivideByPOT(
            (shifted_scale * FixedPoint0::FromRaw(d.exp0[k])).raw(), exponent);
        const int32_t shifted_output = unsat_output - 128;
        out[c] = static_cast<int8_t>(
            std::max(std::min(shifted_output, (int32_t)127), (int32_t)-128));
      } else {
        out[c] = -128;
      }
    }
  }
}

#if AAML_SOFTMAX_V2
void AamlSoftmaxInt8V2(const AamlSoftmaxData& d, const TfLiteEvalTensor* input,
                       TfLiteEvalTensor* output) {
  static const int kAccumulationIntegerBits = 12;
  const RuntimeShape shape = tflite::micro::GetTensorShape(input);
  const int trailing_dim = shape.DimensionsCount() - 1;
  const int depth = shape.Dims(trailing_dim);
  const int outer_size = shape.FlatSize() / depth;
  const int8_t* in = tflite::micro::GetTensorData<int8_t>(input);
  int8_t* out = tflite::micro::GetTensorData<int8_t>(output);
  const int32_t* exp0 = d.exp0;      // 0 where !valid
  const int32_t* exp_acc = d.exp_acc;
  const int8_t* const lut = d.fused_lut ? d.lut + 128 : nullptr;
  static int8_t yrow[1024];
  const int8_t* row_in = in;
  for (int i = 0; i < outer_size; ++i, row_in += depth, out += depth) {
    int32_t mx = -128;
    const int8_t* in;
    if (lut != nullptr && depth <= 1024) {
      AAML_SMX_UNROLL
      for (int c = 0; c < depth; ++c) {
        const int32_t v = lut[row_in[c]];
        yrow[c] = static_cast<int8_t>(v);
        mx = v > mx ? v : mx;
      }
      in = yrow;
    } else {
      in = row_in;
      AAML_SMX_UNROLL
      for (int c = 0; c < depth; ++c) mx = in[c] > mx ? in[c] : mx;
    }
    int32_t sum_raw = 0;
#if AAML_SOFTMAX_REV
    // exp_acc[mx - x] == acc_rev[255 - mx + x]; index stays in [0, 255].
    const int32_t* acc_base = d.acc_rev + 255 - mx;
    const int8_t* const in_end = in + depth;
    {
      const int8_t* p = in;
      AAML_SMX_UNROLL
      for (; p != in_end; ++p) sum_raw += acc_base[*p];
    }
#else
    AAML_SMX_UNROLL
    for (int c = 0; c < depth; ++c) sum_raw += exp_acc[mx - in[c]];
#endif
    int num_bits_over_unit;
    const int32_t scale = GetReciprocal(sum_raw, kAccumulationIntegerBits, &num_bits_over_unit);
    const int e = num_bits_over_unit + 31 - 8;
    const int32_t mask = static_cast<int32_t>((1ll << e) - 1);
    const int32_t half = mask >> 1;
    const int64_t s64 = scale;
#if AAML_SOFTMAX_REV
    const int32_t* e0_base = d.exp0_rev + 255 - mx;
    {
      const int8_t* p = in;
      int8_t* o = out;
      AAML_SMX_UNROLL
      for (; p != in_end; ++p, ++o) {
        const int32_t h = static_cast<int32_t>((s64 * e0_base[*p] + (1ll << 30)) >> 31);
        int32_t v = (h >> e) + ((h & mask) > half) - 128;
        *o = static_cast<int8_t>(v > 127 ? 127 : v);
      }
    }
    continue;
#endif
    AAML_SMX_UNROLL
    for (int c = 0; c < depth; ++c) {
      // SaturatingRoundingDoublingHighMul for a, b >= 0 (no saturation case).
      const int32_t h = static_cast<int32_t>((s64 * exp0[mx - in[c]] + (1ll << 30)) >> 31);
      // RoundingDivideByPOT for h >= 0.
      int32_t v = (h >> e) + ((h & mask) > half) - 128;
      v = v > 127 ? 127 : v;
      out[c] = static_cast<int8_t>(v < -128 ? -128 : v);
    }
  }
}
#endif

TfLiteStatus AamlSoftmaxEval(TfLiteContext* context, TfLiteNode* node) {
  const auto* d = static_cast<const AamlSoftmaxData*>(node->user_data);
  if (d->fast) {
#if AAML_SOFTMAX_V2
    const TfLiteEvalTensor* in = tflite::micro::GetEvalInput(context, node, 0);
    TfLiteEvalTensor* outt = tflite::micro::GetEvalOutput(context, node, 0);
    TF_LITE_ENSURE(context, !d->fused_lut ||
                                tflite::micro::GetTensorShape(in).Dims(
                                    tflite::micro::GetTensorShape(in).DimensionsCount() - 1) <= 1024);
#if AAML_SOFTMAX_USE_NPU
    if (d->npu_desc != nullptr) {
      TF_LITE_ENSURE(context, npu_run(d->npu_desc, tflite::micro::GetTensorData<int8_t>(in),
                                      nullptr,
                                      tflite::micro::GetTensorData<int8_t>(outt)) == 0);
    } else
#endif
      AamlSoftmaxInt8V2(*d, in, outt);
#if !defined(__riscv)
    {  // host: compare with the previous (reference-structured) version
      const int n = tflite::micro::GetTensorShape(in).FlatSize();
      static int8_t ref[1 << 20];
      static int8_t yin[1 << 20];
      TF_LITE_ENSURE(context, n <= (int)sizeof(ref));
      TfLiteEvalTensor tmp = *outt;
      tmp.data.data = ref;
      TfLiteEvalTensor ytmp = *in;
      if (d->fused_lut) {  // the reference sees the MUL output
        for (int i = 0; i < n; ++i)
          yin[i] = d->lut[tflite::micro::GetTensorData<int8_t>(in)[i] + 128];
        ytmp.data.data = yin;
      }
      AamlSoftmaxInt8(*d, &ytmp, &tmp);
      for (int i = 0; i < n; ++i)
        if (ref[i] != tflite::micro::GetTensorData<int8_t>(outt)[i]) {
          MicroPrintf("AAML softmax v2 mismatch at %d", i);
          return kTfLiteError;
        }
    }
#endif
#else
    AamlSoftmaxInt8(*d, tflite::micro::GetEvalInput(context, node, 0),
                    tflite::micro::GetEvalOutput(context, node, 0));
#endif
    return kTfLiteOk;
  }
  if (d->fused_lut) return kTfLiteError;
  return SoftmaxEval(context, node);
}

}  // namespace

TfLiteRegistration Register_SOFTMAX() {
  return tflite::micro::RegisterOp(AamlSoftmaxInit, AamlSoftmaxPrepare,
                                   AamlSoftmaxEval);
}

}  // namespace tflite
