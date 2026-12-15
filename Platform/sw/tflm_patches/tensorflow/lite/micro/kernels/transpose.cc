/* Copyright 2020 The TensorFlow Authors. All Rights Reserved.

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
#include "tensorflow/lite/kernels/internal/reference/transpose.h"

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace tflite {
namespace {

constexpr int kInputTensor = 0;
constexpr int kPermTensor = 1;
constexpr int kOutputTensor = 0;

struct TransposeContext {
  TransposeContext(TfLiteContext* context, TfLiteNode* node) {
    micro_context = GetMicroContext(context);
    input = micro_context->AllocateTempInputTensor(node, kInputTensor);
    perm = micro_context->AllocateTempInputTensor(node, kPermTensor);
    output = micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  }
  ~TransposeContext() {
    micro_context->DeallocateTempTfLiteTensor(input);
    micro_context->DeallocateTempTfLiteTensor(perm);
    micro_context->DeallocateTempTfLiteTensor(output);
  }
  MicroContext* micro_context;
  TfLiteTensor* input;
  TfLiteTensor* perm;
  TfLiteTensor* output;
};

#ifndef AAML_TRANSPOSE_FAST
#define AAML_TRANSPOSE_FAST 1
#endif

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_EQ(context, NumInputs(node), 2);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 1);

  TransposeContext op_context(context, node);

  // Ensure validity of input tensor.
  TF_LITE_ENSURE_MSG(context, NumDimensions(op_context.input) <= 6,
                     "Transpose op only supports 1D-5D input arrays.");
  TF_LITE_ENSURE_TYPES_EQ(context, op_context.input->type,
                          op_context.output->type);

  int dims = NumDimensions(op_context.input);
  const int32_t* perm_data = GetTensorData<int32_t>(op_context.perm);
#if AAML_TRANSPOSE_FAST
  // rewrite_model folds RESHAPEs into (0,2,1,3) transposes: one side may then
  // be a reshaped (non-4D) view of the same bytes.
  if (op_context.input->type == kTfLiteInt8 && NumElements(op_context.perm) == 4 &&
      perm_data[0] == 0 && perm_data[1] == 2 && perm_data[2] == 1 && perm_data[3] == 3 &&
      NumElements(op_context.input) == NumElements(op_context.output) &&
      (NumDimensions(op_context.input) == 4 || NumDimensions(op_context.output) == 4)) {
    return kTfLiteOk;
  }
#endif

  // Ensure validity of the permutations tensor as a 1D tensor.
  TF_LITE_ENSURE_EQ(context, NumDimensions(op_context.perm), 1);
  TF_LITE_ENSURE_EQ(context, op_context.perm->dims->data[0], dims);
  for (int idx = 0; idx < dims; ++idx) {
    TF_LITE_ENSURE_MSG(context, (perm_data[idx] >= 0 && perm_data[idx] < dims),
                       "Transpose op permutations array is out of bounds.");
  }

  return kTfLiteOk;
}

// [AAML member C] int8 4D transpose with perm (0, 2, 1, 3): the innermost
// dimension stays contiguous, so whole rows are copied (32-bit words when
// aligned).  Same result as reference_ops::Transpose.
#if AAML_TRANSPOSE_FAST
bool TransposeSwap12Int8(const TfLiteEvalTensor* input, const TransposeParams& params,
                         TfLiteEvalTensor* output) {
  if (input->type != kTfLiteInt8 || params.perm_count != 4 ||
      params.perm[0] != 0 || params.perm[1] != 2 || params.perm[2] != 1 || params.perm[3] != 3)
    return false;
  // 4D input view: the input's dims, or (folded RESHAPE) the output's with
  // dims 1 and 2 swapped back.
  int d0, d1, d2, d3;
  if (input->dims->size == 4) {
    d0 = input->dims->data[0]; d1 = input->dims->data[1];
    d2 = input->dims->data[2]; d3 = input->dims->data[3];
  } else if (output->dims->size == 4) {
    d0 = output->dims->data[0]; d1 = output->dims->data[2];
    d2 = output->dims->data[1]; d3 = output->dims->data[3];
  } else {
    return false;
  }
  const int8_t* in = tflite::micro::GetTensorData<int8_t>(input);
  int8_t* out = tflite::micro::GetTensorData<int8_t>(output);
  const bool words = (d3 % 4) == 0 && (reinterpret_cast<uintptr_t>(in) % 4) == 0 &&
                     (reinterpret_cast<uintptr_t>(out) % 4) == 0;
  // out[a][j][i][:] = in[a][i][j][:]
  for (int a = 0; a < d0; ++a) {
    for (int j = 0; j < d2; ++j) {
      for (int i = 0; i < d1; ++i) {
        const int8_t* src = in + ((a * d1 + i) * d2 + j) * d3;
        if (words) {
          const int32_t* s32 = reinterpret_cast<const int32_t*>(src);
          int32_t* o32 = reinterpret_cast<int32_t*>(out);
          for (int k = 0; k < d3 / 4; ++k) o32[k] = s32[k];
        } else {
          for (int k = 0; k < d3; ++k) out[k] = src[k];
        }
        out += d3;
      }
    }
  }
  return true;
}
#endif

TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor* perm_tensor =
      tflite::micro::GetEvalInput(context, node, kPermTensor);
  const int32_t* perm_data = perm_tensor->data.i32;
  const int size = perm_tensor->dims->data[0];
  TransposeParams params;
  params.perm_count = size;
  for (int i = 0; i < size; ++i) {
    params.perm[i] = perm_data[i];
  }

  // Transpose kernel only does rearranging values not numeric evaluations
  // on each cell. It's safe to implement per size of scalar type and this
  // trick keeps the total code size in a reasonable range.
  const TfLiteEvalTensor* input =
      tflite::micro::GetEvalInput(context, node, kInputTensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kOutputTensor);
#if AAML_TRANSPOSE_FAST
  if (TransposeSwap12Int8(input, params, output)) return kTfLiteOk;
#endif
  switch (input->type) {
    case kTfLiteFloat32:
      reference_ops::Transpose(params, tflite::micro::GetTensorShape(input),
                               tflite::micro::GetTensorData<float>(input),
                               tflite::micro::GetTensorShape(output),
                               tflite::micro::GetTensorData<float>(output));
      break;
    case kTfLiteInt8:
      reference_ops::Transpose(params, tflite::micro::GetTensorShape(input),
                               tflite::micro::GetTensorData<int8_t>(input),
                               tflite::micro::GetTensorShape(output),
                               tflite::micro::GetTensorData<int8_t>(output));
      break;
    default:
      MicroPrintf(
          "Type %s is currently not supported by Transpose. "
          "Only float32 and int8 is supported",
          TfLiteTypeGetName(input->type));
      return kTfLiteError;
  }

  return kTfLiteOk;
}

}  // namespace

TfLiteRegistration Register_TRANSPOSE() {
  return tflite::micro::RegisterOp(nullptr, Prepare, Eval);
}
}  // namespace tflite
