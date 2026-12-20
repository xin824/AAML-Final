// rewrite_model: offline, input-independent graph rewrites for BERT-Medium.
//
//   rewrite_model <in.tflite> <out.tflite> [--no-const-attn] [--no-cls]
//                 [--no-identity] [--no-layernorm] [--no-add-ln]
//                 [--no-softmax-mul] [--no-reshape-fold] [--no-bmm-fold]
//                 [--no-gather-ln]
//
// Passes 1) and 2) are described here; the later ones (identity ops,
// LayerNorm fusion, ADD -> LayerNorm, GATHER -> LayerNorm, MUL -> SOFTMAX,
// RESHAPE folding, TRANSPOSE -> BATCH_MATMUL) have their own comments below.
//
// 1) Constant-attention layers.  If the softmax input can only ever take ONE
//    int8 value (proved by exhaustively evaluating the int8 ADD/SUB/MUL chain
//    with the same TFLM reference arithmetic, for every possible input), the
//    softmax output is a constant matrix P (all entries v).  Then:
//      - Q/K FULLY_CONNECTED, their RESHAPE/TRANSPOSE, Q.K^T BATCH_MATMUL,
//        scale MUL, mask ADDs and SOFTMAX are removed;
//      - P.V is computed for ONE row with a constant P [1,H,1,S];
//      - TRANSPOSE/RESHAPE/out-proj FC run on that one row, and the residual
//        ADD broadcasts it to all rows (every row of P.V was identical).
// 2) CLS-only tail.  The model output only reads row 0 (STRIDED_SLICE before
//    the pooler).  After the last residual ADD of the attention block, a
//    STRIDED_SLICE keeps row 0 of the residual input, so the rest of the last
//    layer (LayerNorm, FFN, LayerNorm) runs on 1 row.
//
// Both rewrites depend only on the model's quantization parameters and graph
// structure, never on input values.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "flatbuffers/flatbuffers.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"
#include "tensorflow/lite/kernels/internal/reference/sub.h"
#include "tensorflow/lite/schema/schema_generated.h"

using namespace tflite;

static std::unique_ptr<ModelT> M;
static SubGraphT* G;
static std::vector<int> producer;                 // tensor -> op index
static std::vector<std::vector<int>> consumers;   // tensor -> op indices

#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "CHECK failed: %s  ", #c); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); exit(1); } } while (0)

static BuiltinOperator Code(const OperatorT& op) {
  const auto& c = M->operator_codes[op.opcode_index];
  return (BuiltinOperator)std::max<int>(c->builtin_code, c->deprecated_builtin_code);
}
static BuiltinOperator Code(int op) { return Code(*G->operators[op]); }
static TensorT* T(int t) { return G->tensors[t].get(); }
static float Scale(int t) { return T(t)->quantization->scale[0]; }
static int Zp(int t) { return (int)T(t)->quantization->zero_point[0]; }
static std::vector<uint8_t>& Data(int t) { return M->buffers[T(t)->buffer]->data; }
static bool IsConst(int t) { return t >= 0 && !Data(t).empty(); }

static void Rebuild() {
  producer.assign(G->tensors.size(), -1);
  consumers.assign(G->tensors.size(), {});
  for (size_t i = 0; i < G->operators.size(); ++i) {
    for (int t : G->operators[i]->outputs) producer[t] = (int)i;
    for (int t : G->operators[i]->inputs) if (t >= 0) consumers[t].push_back((int)i);
  }
}

static int OnlyConsumer(int t) {
  CHECK(consumers[t].size() == 1, "tensor %d has %zu consumers", t, consumers[t].size());
  return consumers[t][0];
}

// ---------------------------------------------------------------------------
// Exact int8 evaluation of ADD / SUB / MUL (same params as TFLM *_common.cc).
// ---------------------------------------------------------------------------
static void ActRange(ActivationFunctionType act, int out, int32_t* lo, int32_t* hi) {
  *lo = -128; *hi = 127;
  if (act == ActivationFunctionType_NONE) return;
  if (act == ActivationFunctionType_RELU) { *lo = std::max(*lo, Zp(out)); return; }
  CHECK(false, "unsupported fused activation %d", (int)act);
}

static int8_t EvalBinary(int op_idx, int8_t a, int8_t b) {
  const OperatorT& op = *G->operators[op_idx];
  int in1 = op.inputs[0], in2 = op.inputs[1], out = op.outputs[0];
  ArithmeticParams p = {};
  const int32_t one[1] = {1};
  RuntimeShape s(1, one);  // NB: RuntimeShape({1}) would mean "rank 1, dims unset"
  int8_t r = 0;
  BuiltinOperator code = Code(op);
  if (code == BuiltinOperator_ADD || code == BuiltinOperator_SUB) {
    p.input1_offset = -Zp(in1);
    p.input2_offset = -Zp(in2);
    p.output_offset = Zp(out);
    p.left_shift = 20;
    double twice_max;
    if (code == BuiltinOperator_ADD) {
      twice_max = 2 * (double)std::max(Scale(in1), Scale(in2));
    } else {  // sub_common.cc keeps this one in float
      const float tm = 2 * std::max(Scale(in1), Scale(in2));
      twice_max = (double)tm;
    }
    QuantizeMultiplierSmallerThanOneExp((double)Scale(in1) / twice_max, &p.input1_multiplier, &p.input1_shift);
    QuantizeMultiplierSmallerThanOneExp((double)Scale(in2) / twice_max, &p.input2_multiplier, &p.input2_shift);
    QuantizeMultiplierSmallerThanOneExp(twice_max / ((1 << p.left_shift) * (double)Scale(out)),
                                        &p.output_multiplier, &p.output_shift);
    ActivationFunctionType act = code == BuiltinOperator_ADD
                                     ? op.builtin_options.AsAddOptions()->fused_activation_function
                                     : op.builtin_options.AsSubOptions()->fused_activation_function;
    ActRange(act, out, &p.quantized_activation_min, &p.quantized_activation_max);
    if (code == BuiltinOperator_ADD) reference_integer_ops::Add(p, s, &a, s, &b, s, &r);
    else reference_ops::Sub(p, s, &a, s, &b, s, &r);
    return r;
  }
  CHECK(code == BuiltinOperator_MUL, "op %d is not ADD/SUB/MUL", op_idx);
  ActRange(op.builtin_options.AsMulOptions()->fused_activation_function, out,
           &p.quantized_activation_min, &p.quantized_activation_max);
  QuantizeMultiplier((double)Scale(in1) * (double)Scale(in2) / (double)Scale(out),
                     &p.output_multiplier, &p.output_shift);
  p.input1_offset = -Zp(in1);
  p.input2_offset = -Zp(in2);
  p.output_offset = Zp(out);
  reference_integer_ops::Mul(p, s, &a, s, &b, s, &r);
  return r;
}

// Superset of the int8 values tensor t can take, for ANY model input.
static std::set<int> Possible(int t) {
  std::set<int> all;
  for (int v = -128; v <= 127; ++v) all.insert(v);
  if (T(t)->type != TensorType_INT8) return all;
  if (IsConst(t)) {
    std::set<int> s;
    for (uint8_t b : Data(t)) s.insert((int)(int8_t)b);
    return s;
  }
  int op = producer[t];
  if (op < 0) return all;
  BuiltinOperator c = Code(op);
  if (c != BuiltinOperator_ADD && c != BuiltinOperator_SUB && c != BuiltinOperator_MUL) return all;
  const OperatorT& o = *G->operators[op];
  if (T(o.inputs[0])->type != TensorType_INT8 || T(o.inputs[1])->type != TensorType_INT8) return all;
  std::set<int> A = Possible(o.inputs[0]), B = Possible(o.inputs[1]), R;
  for (int a : A)
    for (int b : B) R.insert(EvalBinary(op, (int8_t)a, (int8_t)b));
  if (getenv("REWRITE_DEBUG")) {
    printf("  op%d %s: |A|=%zu |B|=%zu -> {", op, EnumNameBuiltinOperator(c), A.size(), B.size());
    int k = 0;
    for (int r : R) { if (k++ < 8) printf("%d ", r); }
    printf("%s} (%zu)\n", R.size() > 8 ? "..." : "", R.size());
  }
  return R;
}

// Value of every softmax output when all N inputs are equal (diff == 0
// everywhere, so only N and the output quantization matter).
static int8_t ConstSoftmaxValue(int sm_op, int n) {
  const OperatorT& op = *G->operators[sm_op];
  int in = op.inputs[0], out = op.outputs[0];
  CHECK(Zp(out) == -128 && Scale(out) == 1.f / 256, "unexpected softmax output quant");
  SoftmaxParams p = {};
  int32_t mult; int shift;
  PreprocessSoftmaxScaling(op.builtin_options.AsSoftmaxOptions()->beta, Scale(in), 5, &mult, &shift);
  p.input_multiplier = mult;
  p.input_left_shift = shift;
  p.diff_min = -CalculateInputRadius(5, shift, 31);
  std::vector<int8_t> x(n, 0), y(n);
  const int32_t dims[2] = {1, n};
  RuntimeShape s(2, dims);
  reference_ops::Softmax(p, s, x.data(), s, y.data());
  for (int i = 1; i < n; ++i) CHECK(y[i] == y[0], "softmax not uniform");
  return y[0];
}

// ---------------------------------------------------------------------------
static int AddBuffer(const std::vector<uint8_t>& bytes) {
  std::unique_ptr<BufferT> b(new BufferT());
  b->data = bytes;
  M->buffers.push_back(std::move(b));
  return (int)M->buffers.size() - 1;
}

static int AddTensor(const std::string& name, TensorType type, std::vector<int> shape,
                     const std::vector<uint8_t>& bytes, int quant_like = -1) {
  std::unique_ptr<TensorT> t(new TensorT());
  t->name = name;
  t->type = type;
  t->shape = shape;
  t->buffer = bytes.empty() ? 0 : AddBuffer(bytes);
  if (quant_like >= 0) {
    t->quantization.reset(new QuantizationParametersT());
    t->quantization->scale = T(quant_like)->quantization->scale;
    t->quantization->zero_point = T(quant_like)->quantization->zero_point;
  }
  G->tensors.push_back(std::move(t));
  return (int)G->tensors.size() - 1;
}

static std::vector<uint8_t> Int32Bytes(const std::vector<int32_t>& v) {
  std::vector<uint8_t> b(v.size() * 4);
  memcpy(b.data(), v.data(), b.size());
  return b;
}

static std::set<int> removed;
static std::map<int, std::vector<std::unique_ptr<OperatorT>>> insert_before;

// Remove `op` and, walking upstream, every RESHAPE/TRANSPOSE/FC that only feeds
// removed ops.  Stops at (and keeps) anything else.
static void RemoveUpstream(int op) {
  removed.insert(op);
  for (int t : G->operators[op]->inputs) {
    if (t < 0 || IsConst(t)) continue;
    int p = producer[t];
    if (p < 0 || removed.count(p)) continue;
    BuiltinOperator c = Code(p);
    bool feeds_only_removed = true;
    for (int out : G->operators[p]->outputs)
      for (int cons : consumers[out]) if (!removed.count(cons)) feeds_only_removed = false;
    if (!feeds_only_removed) continue;
    if (c == BuiltinOperator_RESHAPE || c == BuiltinOperator_TRANSPOSE) RemoveUpstream(p);
    else if (c == BuiltinOperator_FULLY_CONNECTED) removed.insert(p);  // keep its input
  }
}

struct AttnBlock {
  int softmax, pv, pv_transpose, pv_reshape, out_fc, res_add;
};

static AttnBlock FindBlock(int sm) {
  AttnBlock b;
  b.softmax = sm;
  b.pv = OnlyConsumer(G->operators[sm]->outputs[0]);
  CHECK(Code(b.pv) == BuiltinOperator_BATCH_MATMUL, "softmax consumer is not BMM");
  b.pv_transpose = OnlyConsumer(G->operators[b.pv]->outputs[0]);
  CHECK(Code(b.pv_transpose) == BuiltinOperator_TRANSPOSE, "P.V consumer is not TRANSPOSE");
  b.pv_reshape = OnlyConsumer(G->operators[b.pv_transpose]->outputs[0]);
  CHECK(Code(b.pv_reshape) == BuiltinOperator_RESHAPE, "expected RESHAPE");
  b.out_fc = OnlyConsumer(G->operators[b.pv_reshape]->outputs[0]);
  CHECK(Code(b.out_fc) == BuiltinOperator_FULLY_CONNECTED, "expected out-proj FC");
  b.res_add = OnlyConsumer(G->operators[b.out_fc]->outputs[0]);
  CHECK(Code(b.res_add) == BuiltinOperator_ADD, "expected residual ADD");
  return b;
}

static void RewriteConstAttention(const AttnBlock& b, int layer) {
  OperatorT& sm = *G->operators[b.softmax];
  int sm_in = sm.inputs[0], sm_out = sm.outputs[0];

  // Walk up: SOFTMAX <- ADD(eps) <- ADD(mask) <- MUL(scale) <- BMM(Q.K^T)
  removed.insert(b.softmax);
  int op = producer[sm_in];
  while (op >= 0 && Code(op) != BuiltinOperator_BATCH_MATMUL) {
    BuiltinOperator c = Code(op);
    CHECK(c == BuiltinOperator_ADD || c == BuiltinOperator_MUL, "unexpected op before softmax");
    CHECK(consumers[G->operators[op]->outputs[0]].size() == 1, "chain tensor used elsewhere");
    removed.insert(op);
    op = producer[G->operators[op]->inputs[0]];
  }
  CHECK(op >= 0, "Q.K^T BMM not found");
  RemoveUpstream(op);  // Q.K^T BMM, then the Q and K TRANSPOSE/RESHAPE/FC paths

  OperatorT& pv = *G->operators[b.pv];
  CHECK(pv.inputs[0] == sm_out, "P must be the LHS of P.V");
  CHECK(!pv.builtin_options.AsBatchMatMulOptions()->adj_x, "adj_x unsupported");
  std::vector<int> pshape = T(sm_out)->shape;  // [1,H,S,S]
  CHECK(pshape.size() == 4, "P rank");
  int H = pshape[1], S = pshape[3];
  int8_t v = ConstSoftmaxValue(b.softmax, S);

  // Constant P [1,H,1,S], all v.
  std::vector<uint8_t> pbytes(H * S, (uint8_t)v);
  int p_const = AddTensor("const_attn_P_layer" + std::to_string(layer), TensorType_INT8,
                          {1, H, 1, S}, pbytes, sm_out);
  pv.inputs[0] = p_const;

  // One-row shapes downstream.
  std::vector<int>& pv_out = T(pv.outputs[0])->shape;  // [1,H,S,D]
  int D = pv_out[3];
  pv_out = {1, H, 1, D};
  T(G->operators[b.pv_transpose]->outputs[0])->shape = {1, 1, H, D};
  OperatorT& rs = *G->operators[b.pv_reshape];
  int rs_shape = AddTensor("const_shape_1x" + std::to_string(H * D) + "_layer" + std::to_string(layer),
                           TensorType_INT32, {2}, Int32Bytes({1, H * D}));
  rs.inputs[1] = rs_shape;
  if (auto* ro = rs.builtin_options.AsReshapeOptions()) ro->new_shape = {1, H * D};
  T(rs.outputs[0])->shape = {1, H * D};
  std::vector<int>& fc_out = T(G->operators[b.out_fc]->outputs[0])->shape;
  fc_out = {1, fc_out.back()};
  printf("layer %d: constant attention (P=%d), removed Q/K/QK^T/softmax, P.V+out-proj on 1 row\n",
         layer, v);
}

static void RewriteClsTail(const AttnBlock& b) {
  // Final STRIDED_SLICE that feeds the pooler.
  int slice = -1;
  for (size_t i = 0; i < G->operators.size(); ++i)
    if (Code((int)i) == BuiltinOperator_STRIDED_SLICE) { CHECK(slice < 0, "several slices"); slice = (int)i; }
  CHECK(slice > b.res_add, "slice must come after the last attention block");
  const OperatorT& so = *G->operators[slice];
  // The slice must take exactly row 0 of a [1,S,C] tensor.
  auto rd = [&](int t) { std::vector<int32_t> v(Data(t).size() / 4); memcpy(v.data(), Data(t).data(), Data(t).size()); return v; };
  std::vector<int32_t> beg = rd(so.inputs[1]), end = rd(so.inputs[2]), str = rd(so.inputs[3]);
  const auto* sopt = so.builtin_options.AsStridedSliceOptions();
  CHECK(beg.size() == 3 && beg[1] == 0 && end[1] == 1 && str[1] == 1 && !(sopt->begin_mask & 2) && !(sopt->end_mask & 2),
        "final slice is not row 0");

  // Residual input of the last attention residual ADD (the [1,S,C] tensor).
  OperatorT& add = *G->operators[b.res_add];
  int which = (T(add.inputs[0])->shape.size() == 3) ? 0 : 1;
  int x = add.inputs[which];
  std::vector<int> xs = T(x)->shape;
  CHECK(xs.size() == 3 && xs[0] == 1, "residual shape");
  int S = xs[1], C = xs[2];

  std::unique_ptr<OperatorT> sl(new OperatorT());
  sl->opcode_index = so.opcode_index;
  int b0 = AddTensor("cls_begin", TensorType_INT32, {3}, Int32Bytes({0, 0, 0}));
  int e0 = AddTensor("cls_end", TensorType_INT32, {3}, Int32Bytes({1, 1, C}));
  int s0 = AddTensor("cls_strides", TensorType_INT32, {3}, Int32Bytes({1, 1, 1}));
  int x0 = AddTensor("cls_residual_row0", TensorType_INT8, {1, 1, C}, {}, x);
  sl->inputs = {x, b0, e0, s0};
  sl->outputs = {x0};
  StridedSliceOptionsT opt;  // all masks 0
  sl->builtin_options.Set(opt);
  insert_before[b.res_add].push_back(std::move(sl));
  add.inputs[which] = x0;

  // Every activation tensor from the residual ADD up to the final slice now
  // has 1 row instead of S.
  int changed = 0;
  for (int i = b.res_add; i < slice; ++i) {
    if (removed.count(i)) continue;
    for (int t : G->operators[i]->outputs)
      for (int& d : T(t)->shape)
        if (d == S) { d = 1; ++changed; }
  }
  printf("CLS-only tail: ops %d..%d now run on 1 row (%d shapes updated)\n", b.res_add, slice - 1, changed);
}

// 3) Identity ops.  An int8 ADD/SUB/MUL whose output equals its variable input
//    for EVERY int8 x and every value the other input can take (Possible()),
//    and whose output has the same shape and quantization as that input, is
//    removed and its consumers read the input directly.  Examples: LayerNorm
//    "+ epsilon" (epsilon quantizes to 0) and the attention-mask ADD (the mask
//    quantizes to real 0).  Ops that then feed nothing are removed too.
static int RemoveIdentityOps() {
  int n = 0;
  std::set<int> graph_out(G->outputs.begin(), G->outputs.end());
  for (size_t i = 0; i < G->operators.size(); ++i) {
    if (removed.count((int)i)) continue;
    BuiltinOperator c = Code((int)i);
    if (c != BuiltinOperator_ADD && c != BuiltinOperator_SUB && c != BuiltinOperator_MUL) continue;
    OperatorT& op = *G->operators[i];
    int out = op.outputs[0];
    if (graph_out.count(out) || T(out)->type != TensorType_INT8) continue;
    for (int vi = 0; vi < 2; ++vi) {
      if (c == BuiltinOperator_SUB && vi != 0) continue;  // x - 0 only
      int var = op.inputs[vi], other = op.inputs[1 - vi];
      if (T(var)->type != TensorType_INT8 || T(other)->type != TensorType_INT8) continue;
      if (T(var)->shape != T(out)->shape || Scale(var) != Scale(out) || Zp(var) != Zp(out)) continue;
      std::set<int> ov = Possible(other);
      if (ov.size() > 16) continue;
      bool identity = true;
      for (int x = -128; x <= 127 && identity; ++x)
        for (int y : ov) {
          int8_t a = (int8_t)(vi == 0 ? x : y), b = (int8_t)(vi == 0 ? y : x);
          if (EvalBinary((int)i, a, b) != (int8_t)x) { identity = false; break; }
        }
      if (!identity) continue;
      removed.insert((int)i);
      for (auto& o : G->operators)
        for (auto& t : o->inputs) if (t == out) t = var;
      for (auto& kv : insert_before)
        for (auto& o : kv.second)
          for (auto& t : o->inputs) if (t == out) t = var;
      ++n;
      break;
    }
  }
  // Dead-op elimination (outputs nobody reads any more).
  for (bool again = true; again;) {
    again = false;
    std::set<int> live;
    for (size_t i = 0; i < G->operators.size(); ++i)
      if (!removed.count((int)i))
        for (int t : G->operators[i]->inputs) live.insert(t);
    for (auto& kv : insert_before)
      for (auto& o : kv.second)
        for (int t : o->inputs) live.insert(t);
    for (size_t i = 0; i < G->operators.size(); ++i) {
      if (removed.count((int)i)) continue;
      bool dead = true;
      for (int t : G->operators[i]->outputs)
        if (live.count(t) || graph_out.count(t)) dead = false;
      if (dead) { removed.insert((int)i); again = true; ++n; }
    }
  }
  return n;
}

// ---------------------------------------------------------------------------
// LayerNorm fusion: the int8 chain
//   mean = MEAN(x,-1); sq = SQDIFF(x,mean); var = MEAN(sq,-1); r = RSQRT(var);
//   t127 = MUL(r,gamma); t128 = MUL(x,t127); t129 = MUL(mean,t127);
//   t130 = SUB(beta,t129); y = ADD(t128,t130)
// becomes one custom AAML_LAYERNORM op (kernel: tflm_patches/.../
// aaml_layernorm.cc).  The intermediate tensors' quantization is passed in
// 1-element int8 constant "carrier" tensors.  Runs after RemoveIdentityOps
// (the "+eps" ADD between MEAN and RSQRT must already be gone).
// ---------------------------------------------------------------------------
static std::vector<std::vector<int>> live_cons;
static void RebuildLive() {
  live_cons.assign(G->tensors.size(), {});
  for (size_t i = 0; i < G->operators.size(); ++i) {
    if (removed.count((int)i)) continue;
    for (int t : G->operators[i]->inputs) if (t >= 0) live_cons[t].push_back((int)i);
  }
  for (auto& kv : insert_before)
    for (auto& o : kv.second)
      for (int t : o->inputs) if (t >= 0) live_cons[t].push_back(-1);
}
static int LiveProducer(int t) {
  // Tensors added by the rewrites (AddTensor) are constants: no producer.
  if (t < 0 || t >= (int)producer.size()) return -1;
  int p = producer[t];
  return (p >= 0 && !removed.count(p)) ? p : -1;
}
static bool ActNone(int op) {
  const OperatorT& o = *G->operators[op];
  switch (Code(op)) {
    case BuiltinOperator_ADD: return o.builtin_options.AsAddOptions()->fused_activation_function == ActivationFunctionType_NONE;
    case BuiltinOperator_SUB: return o.builtin_options.AsSubOptions()->fused_activation_function == ActivationFunctionType_NONE;
    case BuiltinOperator_MUL: return o.builtin_options.AsMulOptions()->fused_activation_function == ActivationFunctionType_NONE;
    default: return true;
  }
}
static bool IsLastAxisMean(int op) {
  if (op < 0 || Code(op) != BuiltinOperator_MEAN) return false;
  const OperatorT& o = *G->operators[op];
  int in = o.inputs[0], ax = o.inputs[1];
  if (!IsConst(ax) || T(ax)->type != TensorType_INT32 || Data(ax).size() != 4) return false;
  int32_t a;
  memcpy(&a, Data(ax).data(), 4);
  int rank = (int)T(in)->shape.size();
  if (a < 0) a += rank;
  // The reference_ops::Mean path (same in/out quantization) rounds differently.
  if (Scale(in) == Scale(o.outputs[0]) && Zp(in) == Zp(o.outputs[0])) return false;
  return a == rank - 1;
}
static bool Int8(int t) { return t >= 0 && T(t)->type == TensorType_INT8 && T(t)->quantization &&
                                 T(t)->quantization->scale.size() == 1; }
static bool OnlyUsedBy(int t, std::set<int> ops) {
  for (int c : live_cons[t]) if (!ops.count(c)) return false;
  return true;
}

static int ln_opcode = -1;
static int FuseLayerNorms() {
  RebuildLive();
  std::set<int> graph_out(G->outputs.begin(), G->outputs.end());
  int fused = 0;
  for (size_t ai = 0; ai < G->operators.size(); ++ai) {
    int add = (int)ai;
    if (removed.count(add) || Code(add) != BuiltinOperator_ADD || !ActNone(add)) continue;
    const OperatorT& A = *G->operators[add];
    // y = ADD(t128, t130), either order
    for (int k = 0; k < 2; ++k) {
      int t128 = A.inputs[k], t130 = A.inputs[1 - k];
      int mul128 = LiveProducer(t128), sub = LiveProducer(t130);
      if (mul128 < 0 || sub < 0 || Code(mul128) != BuiltinOperator_MUL ||
          Code(sub) != BuiltinOperator_SUB || !ActNone(mul128) || !ActNone(sub)) continue;
      int beta = G->operators[sub]->inputs[0], t129 = G->operators[sub]->inputs[1];
      if (!IsConst(beta)) continue;
      int mul129 = LiveProducer(t129);
      if (mul129 < 0 || Code(mul129) != BuiltinOperator_MUL || !ActNone(mul129)) continue;
      // t129 = MUL(mean, t127), t128 = MUL(x, t127): find the shared t127
      int t127 = -1, mean = -1, x = -1;
      for (int i = 0; i < 2 && t127 < 0; ++i)
        for (int j = 0; j < 2; ++j)
          if (G->operators[mul129]->inputs[i] == G->operators[mul128]->inputs[j]) {
            t127 = G->operators[mul129]->inputs[i];
            mean = G->operators[mul129]->inputs[1 - i];
            x = G->operators[mul128]->inputs[1 - j];
            break;
          }
      if (t127 < 0) continue;
      int mean_op = LiveProducer(mean);
      if (!IsLastAxisMean(mean_op) || G->operators[mean_op]->inputs[0] != x) continue;
      int mul127 = LiveProducer(t127);
      if (mul127 < 0 || Code(mul127) != BuiltinOperator_MUL || !ActNone(mul127)) continue;
      int r = -1, gamma = -1;
      for (int i = 0; i < 2; ++i)
        if (IsConst(G->operators[mul127]->inputs[1 - i])) {
          gamma = G->operators[mul127]->inputs[1 - i];
          r = G->operators[mul127]->inputs[i];
        }
      if (r < 0) continue;
      int rsqrt = LiveProducer(r);
      if (rsqrt < 0 || Code(rsqrt) != BuiltinOperator_RSQRT) continue;
      int var = G->operators[rsqrt]->inputs[0];
      int var_op = LiveProducer(var);
      if (!IsLastAxisMean(var_op)) continue;
      int sq = G->operators[var_op]->inputs[0];
      int sqd = LiveProducer(sq);
      if (sqd < 0 || Code(sqd) != BuiltinOperator_SQUARED_DIFFERENCE) continue;
      const auto& si = G->operators[sqd]->inputs;
      if (!((si[0] == x && si[1] == mean) || (si[0] == mean && si[1] == x))) continue;
      int n = T(x)->shape.back();
      std::vector<int> all = {x, gamma, beta, mean, sq, var, r, t127, t128, t129, t130, A.outputs[0]};
      bool ok = true;
      for (int t : all) ok = ok && Int8(t);
      if (!ok) continue;
      int esz = 1;
      for (int t : {gamma, beta}) { esz = 1; for (int d : T(t)->shape) esz *= d; ok = ok && esz == n; }
      ok = ok && T(A.outputs[0])->shape == T(x)->shape;
      // Intermediates must not be used outside the chain.
      std::set<int> chain = {mean_op, sqd, var_op, rsqrt, mul127, mul128, mul129, sub, add};
      for (int t : {mean, sq, var, r, t127, t128, t129, t130})
        ok = ok && !graph_out.count(t) && OnlyUsedBy(t, chain);
      if (!ok) { printf("layernorm at op %d: pattern found but not fusable\n", add); continue; }

      if (ln_opcode < 0) {
        std::unique_ptr<OperatorCodeT> oc(new OperatorCodeT());
        oc->builtin_code = BuiltinOperator_CUSTOM;
        oc->deprecated_builtin_code = (int8_t)BuiltinOperator_CUSTOM;
        oc->custom_code = "AAML_LAYERNORM";
        oc->version = 1;
        M->operator_codes.push_back(std::move(oc));
        ln_opcode = (int)M->operator_codes.size() - 1;
      }
      std::unique_ptr<OperatorT> op(new OperatorT());
      op->opcode_index = ln_opcode;
      op->inputs = {x, gamma, beta};
      for (int t : {mean, sq, var, r, t127, t128, t129, t130})
        op->inputs.push_back(AddTensor(T(t)->name + "/q", TensorType_INT8, {1}, {0}, t));
      op->outputs = {A.outputs[0]};
      for (int o : chain) removed.insert(o);
      insert_before[add].push_back(std::move(op));
      ++fused;
      break;
    }
  }
  return fused;
}

// ---------------------------------------------------------------------------
// ADD -> AAML_LAYERNORM fusion: when the LayerNorm input x = ADD(a, b) is used
// only by the LayerNorm, the op takes a and b instead (inputs 0 and 11) plus a
// carrier with x's quantization (input 12) and computes x row by row.  a must
// have x's shape; b may have x's shape or be one row broadcast to every row.
// ---------------------------------------------------------------------------
static int FuseAddIntoLayerNorm() {
  RebuildLive();
  std::set<int> graph_out(G->outputs.begin(), G->outputs.end());
  int n = 0;
  for (auto& kv : insert_before) {
    for (auto& opp : kv.second) {
      OperatorT& ln = *opp;
      if (ln.opcode_index != ln_opcode || ln.inputs.size() != 11) continue;
      const int x = ln.inputs[0];
      const int add = LiveProducer(x);
      if (add < 0 || Code(add) != BuiltinOperator_ADD || !ActNone(add)) continue;
      if (graph_out.count(x) || live_cons[x].size() != 1) continue;  // only the LN (-1)
      int a = G->operators[add]->inputs[0], b = G->operators[add]->inputs[1];
      if (!Int8(a) || !Int8(b) || !Int8(x)) continue;
      const int cols = T(x)->shape.back();
      auto elems = [](int t) { int e = 1; for (int d : T(t)->shape) e *= d; return e; };
      // Same elements in the same row-major order (e.g. [125,512] vs [1,125,512]).
      auto full = [&](int t) { return T(t)->shape.back() == cols && elems(t) == elems(x); };
      auto rowvec = [&](int t) { return T(t)->shape.back() == cols && elems(t) == cols; };
      bool swap = false;
      if (!full(a)) { if (!full(b)) continue; swap = true; }
      const int fa = swap ? b : a, fb = swap ? a : b;
      if (!(full(fb) || rowvec(fb))) continue;
      // Keep ADD's operand order (a, b): the kernel indexes the table [a][b].
      ln.inputs[0] = fa;
      ln.inputs.push_back(fb);
      ln.inputs.push_back(AddTensor(T(x)->name + "/q", TensorType_INT8, {1}, {0}, x));
      ln.inputs.push_back(AddTensor(T(x)->name + "/swap", TensorType_INT8, {1}, {swap ? 1 : 0}, x));
      removed.insert(add);
      ++n;
      RebuildLive();
    }
  }
  return n;
}

// ---------------------------------------------------------------------------
// GATHER -> AAML_LAYERNORM fusion: when the full ADD operand (input 0) of a
// fused LayerNorm is GATHER(table, ids) along axis 0 (the word embedding),
// used only by the LayerNorm and quantized like the table, the op takes the
// table as input 0 and the int32 ids as input 14: row r of the operand is
// table row ids[r].  GATHER only copies bytes, so this is exact.
// ---------------------------------------------------------------------------
static int FuseGatherIntoLayerNorm() {
  RebuildLive();
  std::set<int> graph_out(G->outputs.begin(), G->outputs.end());
  int n = 0;
  for (auto& kv : insert_before) {
    for (auto& opp : kv.second) {
      OperatorT& ln = *opp;
      if (ln.opcode_index != ln_opcode || ln.inputs.size() != 14) continue;
      const int x = ln.inputs[0];
      const int g = LiveProducer(x);
      if (g < 0 || Code(g) != BuiltinOperator_GATHER) continue;
      const OperatorT& go = *G->operators[g];
      const GatherOptionsT* opt = go.builtin_options.AsGatherOptions();
      if (!opt || opt->axis != 0 || opt->batch_dims != 0 || go.inputs.size() != 2) continue;
      const int tab = go.inputs[0], ids = go.inputs[1];
      if (!IsConst(tab) || !Int8(tab) || !Int8(x) || T(ids)->type != TensorType_INT32) continue;
      if (graph_out.count(x) || live_cons[x].size() != 1) continue;  // only the LN (-1)
      if (T(tab)->shape.size() != 2 || T(tab)->shape[1] != T(x)->shape.back()) continue;
      int xe = 1, ie = 1;
      for (int d : T(x)->shape) xe *= d;
      for (int d : T(ids)->shape) ie *= d;
      if (xe != ie * T(tab)->shape[1]) continue;
      if (Scale(tab) != Scale(x) || Zp(tab) != Zp(x)) continue;
      ln.inputs[0] = tab;
      ln.inputs.push_back(ids);
      removed.insert(g);
      ++n;
      RebuildLive();
    }
  }
  return n;
}

// ---------------------------------------------------------------------------
// MUL -> SOFTMAX fusion: the attention scale y = MUL(x, c) with a constant
// scalar c, read only by SOFTMAX, becomes a 256-entry int8 table y = T[x]
// (computed with the reference MUL arithmetic) passed as SOFTMAX input 1 with
// y's quantization; the softmax kernel (tflm_patches/.../softmax.cc) looks
// values up instead of reading a separate MUL output.
// ---------------------------------------------------------------------------
static int FuseMulIntoSoftmax() {
  RebuildLive();
  std::set<int> graph_out(G->outputs.begin(), G->outputs.end());
  int n = 0;
  for (size_t i = 0; i < G->operators.size(); ++i) {
    if (removed.count((int)i) || Code((int)i) != BuiltinOperator_SOFTMAX) continue;
    OperatorT& sm = *G->operators[i];
    if (sm.inputs.size() != 1) continue;
    const int y = sm.inputs[0];
    const int mul = LiveProducer(y);
    if (mul < 0 || Code(mul) != BuiltinOperator_MUL || !ActNone(mul)) continue;
    if (graph_out.count(y) || live_cons[y].size() != 1 || !Int8(y)) continue;
    const OperatorT& M = *G->operators[mul];
    int vi = -1;
    for (int k = 0; k < 2; ++k) {
      const int c = M.inputs[1 - k];
      if (IsConst(c) && Data(c).size() == 1 && Int8(c) && Int8(M.inputs[k]) &&
          T(M.inputs[k])->shape == T(y)->shape)
        vi = k;
    }
    if (vi < 0) continue;
    const int x = M.inputs[vi];
    const int8_t cv = (int8_t)Data(M.inputs[1 - vi])[0];
    std::vector<uint8_t> lut(256);
    for (int v = -128; v < 128; ++v)
      lut[v + 128] = (uint8_t)EvalBinary(mul, vi == 0 ? (int8_t)v : cv, vi == 0 ? cv : (int8_t)v);
    sm.inputs = {x, AddTensor(T(y)->name + "/lut", TensorType_INT8, {256}, lut, y)};
    removed.insert(mul);
    ++n;
    RebuildLive();
  }
  return n;
}

// ---------------------------------------------------------------------------
// RESHAPE folding: a RESHAPE next to a TRANSPOSE with perm (0,2,1,3) only
// changes the tensor's dims, not its bytes.  The transpose kernel
// (tflm_patches/.../transpose.cc) takes its 4D view from whichever side is
// 4D, so
//   RESHAPE(a -> b) -> TRANSPOSE(b)   becomes TRANSPOSE(a), and
//   TRANSPOSE(-> a) -> RESHAPE(a -> b) becomes TRANSPOSE(-> b),
// which removes one full copy of the tensor per RESHAPE.
// ---------------------------------------------------------------------------
static bool IsSwap12(int op) {
  if (op < 0 || Code(op) != BuiltinOperator_TRANSPOSE) return false;
  int p = G->operators[op]->inputs[1];
  if (!IsConst(p) || Data(p).size() != 16) return false;
  int32_t v[4];
  memcpy(v, Data(p).data(), 16);
  return v[0] == 0 && v[1] == 2 && v[2] == 1 && v[3] == 3;
}
static int FoldReshapes() {
  std::set<int> io(G->outputs.begin(), G->outputs.end());
  io.insert(G->inputs.begin(), G->inputs.end());
  int n = 0;
  RebuildLive();
  for (size_t i = 0; i < G->operators.size(); ++i) {
    if (removed.count((int)i) || Code((int)i) != BuiltinOperator_RESHAPE) continue;
    OperatorT& r = *G->operators[i];
    const int a = r.inputs[0], b = r.outputs[0];
    if (!Int8(a) || !Int8(b) || Scale(a) != Scale(b) || Zp(a) != Zp(b)) continue;
    if (io.count(a) || io.count(b)) continue;
    // RESHAPE(a -> b) -> TRANSPOSE(b)
    if (live_cons[b].size() == 1 && IsSwap12(live_cons[b][0]) && T(b)->shape.size() == 4) {
      G->operators[live_cons[b][0]]->inputs[0] = a;
      removed.insert((int)i);
      ++n;
      RebuildLive();
      continue;
    }
    // TRANSPOSE(-> a) -> RESHAPE(a -> b)
    const int t = LiveProducer(a);
    if (IsSwap12(t) && live_cons[a].size() == 1 && T(a)->shape.size() == 4) {
      G->operators[t]->outputs[0] = b;
      producer[b] = t;
      removed.insert((int)i);
      ++n;
      RebuildLive();
    }
  }
  return n;
}

// ---------------------------------------------------------------------------
// TRANSPOSE folding into BATCH_MATMUL: a (0,2,1,3) TRANSPOSE that feeds a
// BATCH_MATMUL operand (and is read only by it), or that is the only reader of
// its result, only reorders [1][T][H][D] <-> [1][H][T][D].  The NPU reads and
// writes such an operand in place with row stride H*D and head (batch) stride
// D, so the TRANSPOSE is removed and the BATCH_MATMUL gets input 2, an int32
// carrier {flags, logical lhs[4], rhs[4], out[4]}: bit i of flags (0 lhs,
// 1 rhs, 2 output) marks an operand stored as [d0][d2][d1][d3] of its logical
// shape (tflm_patches/.../batch_matmul.cc PrepareFolded).
// ---------------------------------------------------------------------------
static int FoldTransposesIntoBmm() {
  std::set<int> io(G->outputs.begin(), G->outputs.end());
  io.insert(G->inputs.begin(), G->inputs.end());
  auto same_q = [](int a, int b) { return Int8(a) && Int8(b) && Scale(a) == Scale(b) && Zp(a) == Zp(b); };
  auto logical4 = [](int t) {
    const std::vector<int>& s = T(t)->shape;
    return s.size() == 4 && s[0] == 1;
  };
  int n = 0;
  RebuildLive();
  for (size_t i = 0; i < G->operators.size(); ++i) {
    if (removed.count((int)i) || Code((int)i) != BuiltinOperator_BATCH_MATMUL) continue;
    OperatorT& op = *G->operators[i];
    const auto* opt = op.builtin_options.AsBatchMatMulOptions();
    if (op.inputs.size() != 2 || opt == nullptr || opt->adj_x) continue;
    const int out = op.outputs[0];
    if (!logical4(op.inputs[0]) || !logical4(op.inputs[1]) || !logical4(out)) continue;
    std::vector<int32_t> carrier = {0};
    for (int t : {op.inputs[0], op.inputs[1], out})
      carrier.insert(carrier.end(), T(t)->shape.begin(), T(t)->shape.end());
    int flags = 0;
    for (int k = 0; k < 2; ++k) {
      const int t = op.inputs[k], tr = LiveProducer(t);
      if (!IsSwap12(tr) || io.count(t) || live_cons[t].size() != 1) continue;
      const int src = G->operators[tr]->inputs[0];
      if (!same_q(src, t)) continue;
      op.inputs[k] = src;
      removed.insert(tr);
      flags |= 1 << k;
    }
    if (!io.count(out) && live_cons[out].size() == 1 && IsSwap12(live_cons[out][0])) {
      const int tr = live_cons[out][0], dst = G->operators[tr]->outputs[0];
      if (same_q(out, dst)) {
        op.outputs[0] = dst;
        producer[dst] = (int)i;
        removed.insert(tr);
        flags |= 4;
      }
    }
    if (flags == 0) continue;
    carrier[0] = flags;
    op.inputs.push_back(AddTensor(T(out)->name + "/fold", TensorType_INT32, {13}, Int32Bytes(carrier)));
    n += (flags & 1) + ((flags >> 1) & 1) + ((flags >> 2) & 1);
    RebuildLive();
  }
  return n;
}

// Drop tensors no operator uses (TFLM would still reserve arena for them) and
// buffers no tensor uses (the removed Q/K weights), then renumber.
static void Compact() {
  std::vector<char> used(G->tensors.size(), 0);
  for (auto& op : G->operators) {
    for (int t : op->inputs) if (t >= 0) used[t] = 1;
    for (int t : op->outputs) used[t] = 1;
  }
  for (int t : G->inputs) used[t] = 1;
  for (int t : G->outputs) used[t] = 1;
  std::vector<int> tmap(G->tensors.size(), -1);
  std::vector<std::unique_ptr<TensorT>> tensors;
  for (size_t i = 0; i < G->tensors.size(); ++i)
    if (used[i]) { tmap[i] = (int)tensors.size(); tensors.push_back(std::move(G->tensors[i])); }
  auto remap = [&](std::vector<int32_t>& v) {
    for (auto& t : v) if (t >= 0) { CHECK(tmap[t] >= 0, "dangling tensor %d", t); t = tmap[t]; }
  };
  for (auto& op : G->operators) { remap(op->inputs); remap(op->outputs); }
  remap(G->inputs);
  remap(G->outputs);
  for (auto& sd : M->signature_defs) {
    for (auto& m : sd->inputs) m->tensor_index = tmap[m->tensor_index];
    for (auto& m : sd->outputs) m->tensor_index = tmap[m->tensor_index];
  }
  printf("tensors: %zu -> %zu\n", G->tensors.size(), tensors.size());
  G->tensors = std::move(tensors);

  std::vector<int> bmap(M->buffers.size(), -1);
  std::vector<char> bused(M->buffers.size(), 0);
  bused[0] = 1;  // buffer 0 is the conventional empty buffer
  for (auto& t : G->tensors) bused[t->buffer] = 1;
  for (auto& md : M->metadata) bused[md->buffer] = 1;
  std::vector<std::unique_ptr<BufferT>> buffers;
  for (size_t i = 0; i < M->buffers.size(); ++i)
    if (bused[i]) { bmap[i] = (int)buffers.size(); buffers.push_back(std::move(M->buffers[i])); }
  for (auto& t : G->tensors) t->buffer = bmap[t->buffer];
  for (auto& md : M->metadata) md->buffer = bmap[md->buffer];
  printf("buffers: %zu -> %zu\n", M->buffers.size(), buffers.size());
  M->buffers = std::move(buffers);
}

int main(int argc, char** argv) {
  CHECK(argc >= 3, "usage: rewrite_model in.tflite out.tflite [--no-const-attn] [--no-cls]");
  bool do_const = true, do_cls = true, do_ident = true, do_ln = true, do_reshape = true,
       do_addln = true, do_smxmul = true, do_bmmfold = true, do_gatherln = true;
  for (int i = 3; i < argc; ++i) {
    if (!strcmp(argv[i], "--no-const-attn")) do_const = false;
    else if (!strcmp(argv[i], "--no-cls")) do_cls = false;
    else if (!strcmp(argv[i], "--no-identity")) do_ident = false;
    else if (!strcmp(argv[i], "--no-layernorm")) do_ln = false;
    else if (!strcmp(argv[i], "--no-reshape-fold")) do_reshape = false;
    else if (!strcmp(argv[i], "--no-add-ln")) do_addln = false;
    else if (!strcmp(argv[i], "--no-softmax-mul")) do_smxmul = false;
    else if (!strcmp(argv[i], "--no-bmm-fold")) do_bmmfold = false;
    else if (!strcmp(argv[i], "--no-gather-ln")) do_gatherln = false;
  }
  std::ifstream f(argv[1], std::ios::binary);
  std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  CHECK(!buf.empty(), "cannot read %s", argv[1]);
  M = UnPackModel(buf.data());
  CHECK(M->subgraphs.size() == 1, "expected one subgraph");
  G = M->subgraphs[0].get();
  Rebuild();

  std::vector<AttnBlock> blocks;
  for (size_t i = 0; i < G->operators.size(); ++i)
    if (Code((int)i) == BuiltinOperator_SOFTMAX) blocks.push_back(FindBlock((int)i));
  printf("found %zu attention blocks\n", blocks.size());

  for (size_t l = 0; l < blocks.size(); ++l) {
    std::set<int> vals = Possible(G->operators[blocks[l].softmax]->inputs[0]);
    printf("layer %zu: softmax input can take %zu value(s)\n", l + 1, vals.size());
    if (do_const && vals.size() == 1) RewriteConstAttention(blocks[l], (int)l + 1);
  }
  if (do_cls) RewriteClsTail(blocks.back());
  if (do_ident) printf("identity / dead ops removed: %d\n", RemoveIdentityOps());
  if (do_ln) printf("layernorms fused: %d\n", FuseLayerNorms());
  if (do_ln && do_addln) printf("ADDs fused into layernorms: %d\n", FuseAddIntoLayerNorm());
  if (do_ln && do_addln && do_gatherln)
    printf("GATHERs fused into layernorms: %d\n", FuseGatherIntoLayerNorm());
  if (do_smxmul) printf("MULs fused into softmax: %d\n", FuseMulIntoSoftmax());
  if (do_reshape) printf("reshapes folded into transposes: %d\n", FoldReshapes());
  if (do_bmmfold) printf("transposes folded into batch matmuls: %d\n", FoldTransposesIntoBmm());

  // Emit the new operator list.
  std::vector<std::unique_ptr<OperatorT>> ops;
  for (size_t i = 0; i < G->operators.size(); ++i) {
    auto it = insert_before.find((int)i);
    if (it != insert_before.end()) for (auto& o : it->second) ops.push_back(std::move(o));
    if (!removed.count((int)i)) ops.push_back(std::move(G->operators[i]));
  }
  printf("operators: %zu -> %zu\n", G->operators.size(), ops.size());
  G->operators = std::move(ops);
  Compact();

  // TFLM's flatbuffers copy has no implicit default allocator.
  static flatbuffers::DefaultAllocator alloc;
  flatbuffers::FlatBufferBuilder fbb(64 << 20, &alloc);
  fbb.Finish(Model::Pack(fbb, M.get()), ModelIdentifier());
  std::ofstream o(argv[2], std::ios::binary);
  o.write((const char*)fbb.GetBufferPointer(), fbb.GetSize());
  printf("wrote %s (%u bytes)\n", argv[2], fbb.GetSize());
  return 0;
}
