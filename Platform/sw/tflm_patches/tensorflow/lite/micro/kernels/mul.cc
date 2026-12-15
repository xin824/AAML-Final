/* Copyright 2022 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/lite/micro/kernels/mul.h"

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/reference/mul.h"
#include "tensorflow/lite/kernels/internal/reference/process_broadcast_shapes.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tensorflow/lite/micro/micro_log.h"

#include "tensorflow/lite/micro/kernels/aaml_fast_binary.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/reference/sub.h"

namespace tflite {

TfLiteStatus MulEval(TfLiteContext* context, TfLiteNode* node) {
  TFLITE_DCHECK(node->builtin_data != nullptr);
  auto* params = reinterpret_cast<TfLiteMulParams*>(node->builtin_data);

  TFLITE_DCHECK(node->user_data != nullptr);
  const OpDataMul* data = static_cast<const OpDataMul*>(node->user_data);

  const TfLiteEvalTensor* input1 =
      tflite::micro::GetEvalInput(context, node, kMulInput1Tensor);
  const TfLiteEvalTensor* input2 =
      tflite::micro::GetEvalInput(context, node, kMulInput2Tensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kMulOutputTensor);

  switch (input1->type) {
    case kTfLiteInt8:
    case kTfLiteInt16:
    case kTfLiteInt32:
      EvalMulQuantizedReference(context, node, data, input1, input2, output);
      break;
    case kTfLiteFloat32:
      EvalMulFloatReference(context, node, params, data, input1, input2,
                            output);
      break;
    default:
      MicroPrintf("Type %s (%d) not supported.",
                  TfLiteTypeGetName(input1->type), input1->type);
      return kTfLiteError;
  }

  return kTfLiteOk;
}


// ---------------------------------------------------------------------------
// [AAML member C] fast int8 path, see aaml_fast_binary.h.  The original
// OpData is the first member, so the original Prepare/Eval work unchanged.
namespace {
struct AamlMulData {
  OpDataMul base;
  aaml::FastBinary fast;
};

int8_t AamlMulRef(int8_t a, int8_t b, const ArithmeticParams& p) {
  int8_t r;
  reference_integer_ops::MulElementwise(1, p, &a, &b, &r);
  return r;
}

void* AamlMulInit(TfLiteContext* context, const char* buffer, size_t length) {
  auto* d = static_cast<AamlMulData*>(
      context->AllocatePersistentBuffer(context, sizeof(AamlMulData)));
  if (d != nullptr) d->fast.ok = false;
  return d;
}

TfLiteStatus AamlMulPrepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_OK(context, MulPrepare(context, node));
  auto* d = static_cast<AamlMulData*>(node->user_data);
  MicroContext* mc = GetMicroContext(context);
  TfLiteTensor* input1 = mc->AllocateTempInputTensor(node, 0);
  TfLiteTensor* input2 = mc->AllocateTempInputTensor(node, 1);
  TfLiteTensor* output = mc->AllocateTempOutputTensor(node, 0);
  TF_LITE_ENSURE(context, input1 != nullptr && input2 != nullptr && output != nullptr);
  if (output->type == kTfLiteInt8 && input1->type == kTfLiteInt8) {
    const OpDataMul* data = &d->base;
    tflite::ArithmeticParams op_params = {};
    op_params.quantized_activation_min = data->output_activation_min;
    op_params.quantized_activation_max = data->output_activation_max;
    op_params.input1_offset = -data->input1_zero_point;
    op_params.input2_offset = -data->input2_zero_point;
    op_params.output_offset = data->output_zero_point;
    op_params.output_multiplier = data->output_multiplier;
    op_params.output_shift = data->output_shift;
    TF_LITE_ENSURE_OK(context, aaml::FastBinaryPrepare(
                                   context, aaml::kBinMul, AamlMulRef, op_params,
                                   input1, input2, output, &d->fast));
  }
  mc->DeallocateTempTfLiteTensor(input1);
  mc->DeallocateTempTfLiteTensor(input2);
  mc->DeallocateTempTfLiteTensor(output);
  return kTfLiteOk;
}

TfLiteStatus AamlMulEval(TfLiteContext* context, TfLiteNode* node) {
  const auto* d = static_cast<const AamlMulData*>(node->user_data);
  if (d->fast.ok) {
    const TfLiteEvalTensor* input1 = tflite::micro::GetEvalInput(context, node, 0);
    const TfLiteEvalTensor* input2 = tflite::micro::GetEvalInput(context, node, 1);
    TfLiteEvalTensor* output = tflite::micro::GetEvalOutput(context, node, 0);
    aaml::FastBinaryEval(d->fast, tflite::micro::GetTensorData<int8_t>(input1),
                         tflite::micro::GetTensorData<int8_t>(input2),
                         tflite::micro::GetTensorData<int8_t>(output));
    return kTfLiteOk;
  }
  return MulEval(context, node);
}
}  // namespace

TfLiteRegistration Register_MUL() {
  return tflite::micro::RegisterOp(AamlMulInit, AamlMulPrepare, AamlMulEval);
}

}  // namespace tflite
