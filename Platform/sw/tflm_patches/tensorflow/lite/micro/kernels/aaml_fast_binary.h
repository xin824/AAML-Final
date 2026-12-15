// [AAML member C] Fast int8 binary elementwise ops (ADD, SUB, MUL,
// SQUARED_DIFFERENCE), bit-exact with the TFLM reference kernels.
//
// Same per-element arithmetic, different loop structure:
//   * the broadcast pattern is resolved once in Prepare to [rows][cols]
//     (no NdArrayDesc index math and no function-pointer call per element);
//   * if one input is constant along a row (a per-row [R,1] value or a
//     scalar), Prepare builds a 256x256 table with the *reference* per-element
//     function, so Eval is one table load per element and only touches a
//     256-byte slice per row (cache friendly);
//   * otherwise ADD/SUB/SQDIFF use 256-entry tables for the input rescaling
//     (a function of one int8 value), and MUL computes directly.
// On the host the computed path is checked against the reference for all
// 65536 input pairs in Prepare.
#ifndef TENSORFLOW_LITE_MICRO_KERNELS_AAML_FAST_BINARY_H_
#define TENSORFLOW_LITE_MICRO_KERNELS_AAML_FAST_BINARY_H_

#include <stdint.h>

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/types.h"

namespace tflite {
namespace aaml {

enum BinKind { kBinAdd = 0, kBinSub = 1, kBinSqDiff = 2, kBinMul = 3 };

// Reference per-element function (exactly what the TFLM kernel computes).
typedef int8_t (*RefBinFn)(int8_t a, int8_t b, const ArithmeticParams& p);

struct FastBinary {
  bool ok;
  int8_t kind;
  int8_t mode1, mode2;  // how each input is indexed (see .cc)
  int8_t row_const;     // -1: none, 0/1: that input is constant along a row, 2: full table
  int32_t rows, cols;
  ArithmeticParams p;
  int32_t* sc1;   // [256] rescaled input1 (ADD/SUB/SQDIFF computed path)
  int32_t* sc2;   // [256] rescaled input2
  int8_t* table;  // [256 row-const value][256 other value]
};

// Call at the end of the op's Prepare with the same ArithmeticParams its Eval
// would build.  Leaves fast->ok = false (reference path) if unsupported.
TfLiteStatus FastBinaryPrepare(TfLiteContext* context, BinKind kind,
                               RefBinFn ref, const ArithmeticParams& p,
                               const TfLiteTensor* input1,
                               const TfLiteTensor* input2,
                               const TfLiteTensor* output, FastBinary* fast);

void FastBinaryEval(const FastBinary& fast, const int8_t* input1,
                    const int8_t* input2, int8_t* output);

}  // namespace aaml
}  // namespace tflite

#endif  // TENSORFLOW_LITE_MICRO_KERNELS_AAML_FAST_BINARY_H_
