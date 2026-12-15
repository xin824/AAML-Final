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

#include "tensorflow/lite/kernels/internal/reference/reduce.h"

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mean.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/reduce.h"
#include "tensorflow/lite/micro/micro_utils.h"

#include "tensorflow/lite/kernels/internal/cppmath.h"
#include "tensorflow/lite/kernels/internal/max.h"
#include "tensorflow/lite/kernels/internal/min.h"

namespace tflite {

// [AAML member C] int8 MEAN over the last axis (LayerNorm statistics).
// The reference walks every element through a generic N-d index
// (ReducedOutputOffset); here each row is summed directly, then the SAME
// float formula as reference_ops::QuantizedMeanOrSum is applied per row, so
// the result is bit-exact.  Anything else uses the reference path.
static bool AamlFastMeanLastAxis(TfLiteContext* context, TfLiteNode* node,
                                 const OpDataReduce* d) {
  const TfLiteEvalTensor* input = tflite::micro::GetEvalInput(context, node, 0);
  const TfLiteEvalTensor* axis = tflite::micro::GetEvalInput(context, node, 1);
  TfLiteEvalTensor* output = tflite::micro::GetEvalOutput(context, node, 0);
  if (input->type != kTfLiteInt8 || output->type != kTfLiteInt8) return false;
  // Same-quantization MEAN takes reference_ops::Mean (different rounding).
  if (d->input_zp == d->output_zp && d->input_scale == d->output_scale) return false;
  if (ElementCount(*axis->dims) != 1) return false;
  const int rank = input->dims->size;
  if (rank < 1) return false;
  int ax = tflite::micro::GetTensorData<int32_t>(axis)[0];
  if (ax < 0) ax += rank;
  if (ax != rank - 1) return false;
  const int n = input->dims->data[rank - 1];
  if (n <= 0) return false;
  const int rows = ElementCount(*input->dims) / n;
  if (ElementCount(*output->dims) != rows) return false;

  const int8_t* x = tflite::micro::GetTensorData<int8_t>(input);
  int8_t* y = tflite::micro::GetTensorData<int8_t>(output);
  const float scale = d->input_scale / d->output_scale;
  const int32_t input_zero_point = d->input_zp;
  const int32_t output_zero_point = d->output_zp;
  const float bias = -input_zero_point * scale;
  const size_t num_elements_in_axis = static_cast<size_t>(n);
  for (int r = 0; r < rows; ++r, x += n) {
    int32_t sum = 0;
    for (int c = 0; c < n; ++c) sum += x[c];
    float float_mean = static_cast<float>(sum) /
                       static_cast<float>(num_elements_in_axis);
    float result = TfLiteMin(
        TfLiteRound(float_mean * scale + bias) + output_zero_point,
        static_cast<float>(std::numeric_limits<int8_t>::max()));
    result = TfLiteMax(result,
                       static_cast<float>(std::numeric_limits<int8_t>::min()));
    y[r] = static_cast<int8_t>(result);
  }
  return true;
}


void* InitReduce(TfLiteContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpDataReduce));
}

TfLiteStatus PrepareMax(TfLiteContext* context, TfLiteNode* node) {
  return PrepareMaxHelper(context, node,
                          static_cast<OpDataReduce*>(node->user_data));
}

TfLiteStatus PrepareMeanOrSum(TfLiteContext* context, TfLiteNode* node) {
  return PrepareMeanOrSumHelper(context, node,
                                static_cast<OpDataReduce*>(node->user_data));
}

TfLiteStatus EvalMean(TfLiteContext* context, TfLiteNode* node) {
  if (AamlFastMeanLastAxis(context, node,
                           static_cast<OpDataReduce*>(node->user_data))) {
    return kTfLiteOk;
  }
  return EvalMeanHelper(context, node,
                        static_cast<OpDataReduce*>(node->user_data));
}

TfLiteStatus EvalMax(TfLiteContext* context, TfLiteNode* node) {
  OpDataReduce* op_data = static_cast<OpDataReduce*>(node->user_data);
  return EvalMaxHelper(context, node, op_data);
}

TfLiteStatus EvalSum(TfLiteContext* context, TfLiteNode* node) {
  return EvalSumHelper(context, node,
                       static_cast<OpDataReduce*>(node->user_data));
}

TfLiteRegistration Register_MEAN() {
  return tflite::micro::RegisterOp(InitReduce, PrepareMeanOrSum, EvalMean);
}

TfLiteRegistration Register_REDUCE_MAX() {
  return tflite::micro::RegisterOp(InitReduce, PrepareMax, EvalMax);
}
/*
TfLiteRegistration Register_SUM() {
  return tflite::micro::RegisterOp(InitReduce, PrepareMeanOrSum, EvalSum);
}
*/
TfLiteRegistration Register_SUM() {
  return {/*init=*/InitReduce,
          /*free=*/nullptr,
          /*prepare=*/PrepareMeanOrSum,
          /*invoke=*/EvalSum,
          /*profiling_string=*/nullptr,
          /*builtin_code=*/0,
          /*custom_name=*/nullptr,
          /*version=*/0};
}


}  // namespace tflite
