#include "fixtures.h"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/batch_matmul.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h"
#include "tensorflow/lite/schema/schema_generated.h"

#ifdef TFLITE_SINGLE_ROUNDING
#if TFLITE_SINGLE_ROUNDING
#error "The project template uses double rounding."
#endif
#endif

namespace {

Fixture Noise(std::string name, int m, int n, int k, bool fc, uint32_t seed) {
  Fixture f{std::move(name), m, n, k, fc};
  std::mt19937 rng(seed);
  f.x.resize(m * k);
  f.w.resize(n * k);
  for (auto& x : f.x) x = static_cast<int>(rng() % 256) - 128;
  for (auto& w : f.w) w = static_cast<int>(rng() % 256) - 128;
  return f;
}

const tflite::QuantizationParameters& Quant(const tflite::Tensor& tensor) {
  if (!tensor.quantization() || !tensor.quantization()->scale() ||
      !tensor.quantization()->zero_point()) {
    throw std::runtime_error("expected quantized tensor in model");
  }
  return *tensor.quantization();
}

// Import the template's first scale (also for FC's per-channel weight metadata).
// FC uses real weights/biases. Activations are deterministic operator inputs,
// not inference captures; BMM's RHS is an activation too.
void ApplyModelParams(const tflite::Model& model, Fixture& f) {
  const auto& graph = *model.subgraphs()->Get(0);
  const auto tensor = [&](int index) { return graph.tensors()->Get(index); };
  for (const auto* op : *graph.operators()) {
    const auto code = model.operator_codes()->Get(op->opcode_index())->builtin_code();
    if (code != (f.fc ? tflite::BuiltinOperator_FULLY_CONNECTED
                      : tflite::BuiltinOperator_BATCH_MATMUL)) {
      continue;
    }
    const auto& x = *tensor(op->inputs()->Get(0));
    const auto& w = *tensor(op->inputs()->Get(1));
    const auto& y = *tensor(op->outputs()->Get(0));
    if (x.type() != tflite::TensorType_INT8 || w.type() != tflite::TensorType_INT8 ||
        y.type() != tflite::TensorType_INT8 ||
        x.shape()->Get(x.shape()->size() - 1) != f.k ||
        y.shape()->Get(y.shape()->size() - 1) != f.n) {
      continue;
    }
    const auto& xq = Quant(x);
    const auto& wq = Quant(w);
    const auto& yq = Quant(y);
    f.x_offset = -xq.zero_point()->Get(0);
    f.w_offset = -wq.zero_point()->Get(0);
    f.zero_point = yq.zero_point()->Get(0);
    const double scale = static_cast<double>(xq.scale()->Get(0)) *
                         wq.scale()->Get(0) / yq.scale()->Get(0);
    tflite::QuantizeMultiplier(scale, &f.multiplier, &f.shift);
    if (f.fc) {
      const auto* bytes = model.buffers()->Get(w.buffer())->data();
      if (!bytes || bytes->size() != f.w.size() || f.w_offset != 0) {
        throw std::runtime_error("unexpected FC weights");
      }
      for (size_t i = 0; i < f.w.size(); ++i) {
        f.w[i] = static_cast<int>(bytes->Get(i) ^ 0x80) - 128;
      }
      if (op->inputs()->size() > 2 && op->inputs()->Get(2) >= 0) {
        const auto& bias = *tensor(op->inputs()->Get(2));
        const auto* bias_bytes = model.buffers()->Get(bias.buffer())->data();
        if (!bias_bytes || bias_bytes->size() != f.n * sizeof(int32_t)) {
          throw std::runtime_error("unexpected FC bias");
        }
        f.original_bias.resize(f.n);
        for (int c = 0; c < f.n; ++c) {
          f.original_bias[c] = flatbuffers::ReadScalar<int32_t>(bias_bytes->Data() + 4 * c);
        }
      }
      const auto activation =
          op->builtin_options_as_FullyConnectedOptions()->fused_activation_function();
      if (activation == tflite::ActivationFunctionType_RELU) {
        f.clamp_min = f.zero_point;
      } else if (activation != tflite::ActivationFunctionType_NONE) {
        throw std::runtime_error("unsupported activation for " + f.name);
      }
    }
    return;
  }
  throw std::runtime_error("no matching model operator for " + f.name);
}

int32_t Int32(int64_t x) {
  if (x < std::numeric_limits<int32_t>::min() ||
      x > std::numeric_limits<int32_t>::max()) {
    throw std::runtime_error("fixture exceeds the template's INT32 path");
  }
  return static_cast<int32_t>(x);
}

tflite::RuntimeShape MatrixShape(int32_t rows, int32_t cols) {
  const int32_t dims[] = {rows, cols};
  return tflite::RuntimeShape(2, dims);
}

}  // namespace

std::vector<Fixture> MakeFixtures(const std::string& model_path) {
  std::ifstream file(model_path, std::ios::binary);
  const std::vector<uint8_t> model_data((std::istreambuf_iterator<char>(file)), {});
  flatbuffers::Verifier verifier(model_data.data(), model_data.size());
  if (!tflite::VerifyModelBuffer(verifier)) throw std::runtime_error("invalid model");
  const auto& model = *tflite::GetModel(model_data.data());

  Fixture hand{"hand_fc_bias", 1, 2, 3, true};
  hand.x = {2, -3, 4};
  hand.w = {-2, 5, -1, 6, -2, 3};
  hand.original_bias = {7, -9};
  hand.x_offset = 3;
  hand.zero_point = 4;
  hand.shift = -1;
  Fixture relu = hand;
  relu.name = "hand_fc_no_bias_relu";
  relu.original_bias.clear();
  relu.x_offset = -4;
  relu.zero_point = relu.clamp_min = -3;
  relu.shift = 1;
  relu.multiplier = 3 << 29;

  Fixture ties{"bmm_rounding_ties", 1, 8, 1, false};
  ties.x = {1};
  ties.w = {-5, -3, -2, -1, 1, 2, 3, 5};
  ties.shift = -1;
  Fixture extremes{"bmm_signed_extremes", 2, 2, 2, false};
  extremes.x = {127, 127, -128, 127};
  extremes.w = {-128, -128, 127, -128};
  extremes.x_offset = 128;
  extremes.w_offset = -127;
  extremes.zero_point = 13;
  Fixture reverse = extremes;
  reverse.name = "bmm_signed_extremes_reversed";
  std::swap(reverse.x, reverse.w);
  std::swap(reverse.x_offset, reverse.w_offset);
  reverse.shift = -31;

  std::vector<Fixture> fixtures{hand, relu, ties, extremes, reverse};
  fixtures.push_back(Noise("fc_projection", 125, 512, 512, true, 0xa010));
  fixtures.push_back(Noise("ffn1", 125, 2048, 512, true, 0xa011));
  fixtures.push_back(Noise("ffn2", 125, 512, 2048, true, 0xa012));
  fixtures.push_back(Noise("fc_classifier", 1, 2, 512, true, 0xa013));
  fixtures.push_back(Noise("qk", 125, 125, 64, false, 0xa014));
  fixtures.push_back(Noise("pv", 125, 64, 125, false, 0xa015));
  fixtures.push_back(Noise("pv_one_row", 1, 64, 125, false, 0xa016));
  for (size_t i = 5; i < fixtures.size(); ++i) ApplyModelParams(model, fixtures[i]);

  // Insensitive INT8 saturation must not hide an error in the full K sum.
  auto large = Noise("bmm_long_k_nonzero_offsets", 9, 17, 2048, false, 0xa017);
  large.x_offset = 128;
  large.w_offset = 128;
  large.shift = -20;
  fixtures.push_back(std::move(large));
  return fixtures;
}

Expected Reference(const Fixture& f) {
  Expected result;
  result.qparams.resize(f.fc ? f.n : 1, {0, f.multiplier, f.shift});
  if (f.fc) {
    for (int c = 0; c < f.n; ++c) {
      const auto row = f.w.begin() + c * f.k;
      const int64_t correction = f.x_offset * std::accumulate(row, row + f.k, int64_t{0});
      const int32_t bias = f.original_bias.empty() ? 0 : f.original_bias[c];
      result.qparams[c].bias = Int32(bias + correction);
    }
  }

  result.raw.resize(f.m * f.n);
  result.biased.resize(f.m * f.n);
  result.y.resize(f.m * f.n);
  const auto x_shape = MatrixShape(f.m, f.k);
  const auto w_shape = MatrixShape(f.n, f.k);
  const auto y_shape = MatrixShape(f.m, f.n);
  tflite::FullyConnectedParams p{};
  p.input_offset = f.x_offset;
  p.weights_offset = f.w_offset;
  p.output_offset = f.zero_point;
  p.output_multiplier = f.multiplier;
  p.output_shift = f.shift;
  p.quantized_activation_min = f.clamp_min;
  p.quantized_activation_max = f.clamp_max;
  if (f.fc) {
    tflite::reference_integer_ops::FullyConnected(
        p, x_shape, f.x.data(), w_shape, f.w.data(), tflite::RuntimeShape(1, f.n),
        f.original_bias.empty() ? nullptr : f.original_bias.data(), y_shape, result.y.data());
  } else {
    // Match EvalInt8 in the patched operator: RHS is passed first, so its
    // storage is [N][K] and the reference writes row-major [M][N].
    tflite::reference_ops::BatchMatMul<int8_t, int32_t>(
        p, w_shape, f.w.data(), MatrixShape(f.k, f.m), f.x.data(), y_shape, result.y.data());
  }

  for (int r = 0; r < f.m; ++r) {
    for (int c = 0; c < f.n; ++c) {
      int64_t raw = 0, centered = 0;
      for (int k = 0; k < f.k; ++k) {
        const int x = f.x[r * f.k + k];
        const int w = f.w[c * f.k + k];
        const int product = (x + f.x_offset) * (w + f.w_offset);
        raw += f.fc ? x * w : product;
        centered += product;
      }
      const int i = r * f.n + c;
      result.raw[i] = Int32(raw);
      result.biased[i] = Int32(centered + (f.original_bias.empty() ? 0 : f.original_bias[c]));
      const auto& q = result.qparams[f.fc ? c : 0];
      if (raw + q.bias != result.biased[i]) throw std::runtime_error("FC bias fold");
      Int32(static_cast<int64_t>(result.biased[i]) * (int64_t{1} << std::max(0, q.shift)));
      const int32_t scaled = tflite::MultiplyByQuantizedMultiplier(result.biased[i], q.multiplier, q.shift);
      if (std::clamp(scaled + f.zero_point, f.clamp_min, f.clamp_max) != result.y[i]) {
        throw std::runtime_error("template operator/epilogue disagree for " + f.name);
      }
    }
  }
  return result;
}
