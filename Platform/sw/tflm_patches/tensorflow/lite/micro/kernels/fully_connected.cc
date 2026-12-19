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

#include "tensorflow/lite/micro/kernels/fully_connected.h"

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/reference/fully_connected.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "npu_driver.h"

namespace tflite {
namespace {

// [AAML C] OpDataFullyConnected stays the first member so every existing
// static_cast<OpDataFullyConnected*>(node->user_data) keeps working.
struct OpDataFcNpu {
  OpDataFullyConnected base;
  bool use_npu;
  NpuDesc* desc;  // built in Prepare; X/Y filled in Eval
};

void* Init(TfLiteContext* context, const char* buffer, size_t length) {
  TFLITE_DCHECK(context->AllocatePersistentBuffer != nullptr);
  auto* d = static_cast<OpDataFcNpu*>(
      context->AllocatePersistentBuffer(context, sizeof(OpDataFcNpu)));
  if (d != nullptr) {
    d->use_npu = false;
    d->desc = nullptr;
  }
  return d;
}

// [AAML C] Prepare-time setup for the NPU (not timed: runs in AllocateTensors).
//   bias'[n] = bias[n] + input_offset * sum_k W[n][k]   (DESIGN.md section 3)
// so the NPU runs plain int8 x int8 with x_offset = w_offset = 0, and one
// {bias', mult, shift} record per output column.
TfLiteStatus PrepareNpu(TfLiteContext* context, const TfLiteTensor* input,
                        const TfLiteTensor* filter, const TfLiteTensor* bias,
                        const TfLiteTensor* output, OpDataFcNpu* d) {
  d->use_npu = false;
  if (!npu_enabled()) return kTfLiteOk;
  if (input->type != kTfLiteInt8 || filter->type != kTfLiteInt8 ||
      output->type != kTfLiteInt8 || d->base.filter_zero_point != 0 ||
      filter->data.int8 == nullptr || NumDimensions(filter) != 2 ||
      (bias != nullptr &&
       (bias->type != kTfLiteInt32 || bias->data.i32 == nullptr))) {
    return kTfLiteOk;  // stays on the CPU reference path
  }
  const int n_out = filter->dims->data[0];
  const int k = filter->dims->data[1];
  const int out_rank = NumDimensions(output);
  if (out_rank < 1 || output->dims->data[out_rank - 1] != n_out ||
      NumElements(input) % k != 0) {
    return kTfLiteOk;
  }
  const int m = static_cast<int>(NumElements(input) / k);
  if (NumElements(output) != static_cast<int64_t>(m) * n_out) return kTfLiteOk;

  auto* q = static_cast<NpuQparam*>(
      context->AllocatePersistentBuffer(context, sizeof(NpuQparam) * n_out));
  d->desc = static_cast<NpuDesc*>(
      context->AllocatePersistentBuffer(context, sizeof(NpuDesc)));
  TF_LITE_ENSURE(context, q != nullptr && d->desc != nullptr);

  const int32_t input_offset = -d->base.input_zero_point;
  // Keep the input centered in hardware so a zero activation can be skipped.
  const bool centered_ffn2 =
      m >= 32 && k == 2048 && n_out == 512 && input_offset == 128;
  const int8_t* w = filter->data.int8;
  for (int n = 0; n < n_out; ++n) {
    int32_t wsum = 0;
    for (int i = 0; i < k; ++i) wsum += w[n * k + i];
    const int32_t b = bias != nullptr ? bias->data.i32[n] : 0;
    // Same int32 wrap-around arithmetic as the reference accumulator.
    q[n].bias = static_cast<int32_t>(static_cast<uint32_t>(b) +
                                     static_cast<uint32_t>(centered_ffn2 ? 0 : input_offset) *
                                         static_cast<uint32_t>(wsum));
    q[n].mult = d->base.output_multiplier;
    q[n].shift = d->base.output_shift;
  }

  NpuGemmParams p = {};
  p.flags = NPU_FLAG_Q_PER_COL;
  p.m = m;
  p.n = n_out;
  p.k = k;
  p.batch = 1;
  p.x_row_stride = k;
  p.w_row_stride = k;
  p.y_row_stride = n_out;
  p.x_offset = centered_ffn2 ? input_offset : 0;
  p.w_offset = 0;
  p.y_zero_point = d->base.output_zero_point;
  p.clamp_min = d->base.output_activation_min;
  p.clamp_max = d->base.output_activation_max;
  d->use_npu = npu_desc_build(d->desc, &p, w, q) == 0;
  return kTfLiteOk;
}

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  TFLITE_DCHECK(node->user_data != nullptr);
  TFLITE_DCHECK(node->builtin_data != nullptr);

  auto* data = static_cast<OpDataFullyConnected*>(node->user_data);
  const auto params =
      static_cast<const TfLiteFullyConnectedParams*>(node->builtin_data);

  TfLiteTensor* input =
      micro_context->AllocateTempInputTensor(node, kFullyConnectedInputTensor);
  TF_LITE_ENSURE(context, input != nullptr);
  TfLiteTensor* filter = micro_context->AllocateTempInputTensor(
      node, kFullyConnectedWeightsTensor);
  TF_LITE_ENSURE(context, filter != nullptr);
  TfLiteTensor* bias =
      micro_context->AllocateTempInputTensor(node, kFullyConnectedBiasTensor);
  TfLiteTensor* output = micro_context->AllocateTempOutputTensor(
      node, kFullyConnectedOutputTensor);
  TF_LITE_ENSURE(context, output != nullptr);
  TF_LITE_ENSURE_TYPES_EQ(context, input->type, output->type);

  if (filter->type == kTfLiteInt4) {
    int filter_size =
        RuntimeShape(filter->dims->size,
                     reinterpret_cast<const int32_t*>(filter->dims->data))
            .FlatSize();
    context->RequestScratchBufferInArena(context, filter_size,
                                         &data->filter_buffer_index);
  }

  TF_LITE_ENSURE_OK(context, CalculateOpDataFullyConnected(
                                 context, params->activation, input->type,
                                 input, filter, bias, output, data));
  TF_LITE_ENSURE_OK(context,
                    PrepareNpu(context, input, filter, bias, output,
                               static_cast<OpDataFcNpu*>(node->user_data)));

  micro_context->DeallocateTempTfLiteTensor(input);
  micro_context->DeallocateTempTfLiteTensor(filter);
  if (bias != nullptr) {
    micro_context->DeallocateTempTfLiteTensor(bias);
  }
  micro_context->DeallocateTempTfLiteTensor(output);
  return kTfLiteOk;
}

TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
  TFLITE_DCHECK(node->builtin_data != nullptr);
  const auto* params =
      static_cast<const TfLiteFullyConnectedParams*>(node->builtin_data);

  const TfLiteEvalTensor* input =
      tflite::micro::GetEvalInput(context, node, kFullyConnectedInputTensor);
  const TfLiteEvalTensor* filter =
      tflite::micro::GetEvalInput(context, node, kFullyConnectedWeightsTensor);
  const TfLiteEvalTensor* bias =
      tflite::micro::GetEvalInput(context, node, kFullyConnectedBiasTensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kFullyConnectedOutputTensor);

  TFLITE_DCHECK(node->user_data != nullptr);

  const auto& data =
      *(static_cast<const OpDataFullyConnected*>(node->user_data));

  // Checks in Prepare ensure input, output and filter types are all the same.
  switch (input->type) {
    case kTfLiteFloat32: {
      tflite::reference_ops::FullyConnected(
          FullyConnectedParamsFloat(params->activation),
          tflite::micro::GetTensorShape(input),
          tflite::micro::GetTensorData<float>(input),
          tflite::micro::GetTensorShape(filter),
          tflite::micro::GetTensorData<float>(filter),
          tflite::micro::GetTensorShape(bias),
          tflite::micro::GetOptionalTensorData<float>(bias),
          tflite::micro::GetTensorShape(output),
          tflite::micro::GetTensorData<float>(output));
      break;
    }

    case kTfLiteInt8: {
      switch (filter->type) {
        case kTfLiteInt8: {
          const auto* npu = static_cast<const OpDataFcNpu*>(node->user_data);
          if (npu->use_npu) {
            if (npu_run(npu->desc, tflite::micro::GetTensorData<int8_t>(input), nullptr,
                        tflite::micro::GetTensorData<int8_t>(output)) != 0) {
              return kTfLiteError;
            }
            break;
          }
          tflite::reference_integer_ops::FullyConnected(
              FullyConnectedParamsQuantized(data),
              tflite::micro::GetTensorShape(input),
              tflite::micro::GetTensorData<int8_t>(input),
              tflite::micro::GetTensorShape(filter),
              tflite::micro::GetTensorData<int8_t>(filter),
              tflite::micro::GetTensorShape(bias),
              tflite::micro::GetOptionalTensorData<int32_t>(bias),
              tflite::micro::GetTensorShape(output),
              tflite::micro::GetTensorData<int8_t>(output));
          break;
        }
        case kTfLiteInt4: {
          int8_t* unpacked_filter_data = static_cast<int8_t*>(
              context->GetScratchBuffer(context, data.filter_buffer_index));
          tflite::reference_integer_ops::FullyConnectedWithPackedInt4Weights(
              FullyConnectedParamsQuantized(data),
              tflite::micro::GetTensorShape(input),
              tflite::micro::GetTensorData<int8_t>(input),
              tflite::micro::GetTensorShape(filter),
              tflite::micro::GetTensorData<int8_t>(filter),
              unpacked_filter_data, tflite::micro::GetTensorShape(bias),
              tflite::micro::GetOptionalTensorData<int32_t>(bias),
              tflite::micro::GetTensorShape(output),
              tflite::micro::GetTensorData<int8_t>(output));
          break;
        }
        default: {
          MicroPrintf("Filter type %s (%d) not supported.",
                      TfLiteTypeGetName(filter->type), input->type);
          return kTfLiteError;
        }
      }
      break;
    }

    case kTfLiteInt16: {
      switch (filter->type) {
        case kTfLiteInt8: {
          tflite::reference_integer_ops::FullyConnected(
              FullyConnectedParamsQuantized(data),
              tflite::micro::GetTensorShape(input),
              tflite::micro::GetTensorData<int16_t>(input),
              tflite::micro::GetTensorShape(filter),
              tflite::micro::GetTensorData<int8_t>(filter),
              tflite::micro::GetTensorShape(bias),
              tflite::micro::GetOptionalTensorData<int64_t>(bias),
              tflite::micro::GetTensorShape(output),
              tflite::micro::GetTensorData<int16_t>(output));
          break;
        }
        default: {
          MicroPrintf("Filter type %s (%d) not supported.",
                      TfLiteTypeGetName(filter->type), input->type);
          return kTfLiteError;
        }
      }
      break;
    }

    default: {
      MicroPrintf("Input type %s (%d) not supported.",
                  TfLiteTypeGetName(input->type), input->type);
      return kTfLiteError;
    }
  }
  return kTfLiteOk;
}

}  // namespace

TfLiteRegistration Register_FULLY_CONNECTED() {
  return tflite::micro::RegisterOp(Init, Prepare, Eval);
}

}  // namespace tflite
