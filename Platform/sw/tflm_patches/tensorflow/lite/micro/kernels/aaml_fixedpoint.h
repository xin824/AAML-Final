// [AAML member C] Cheaper, bit-exact forms of the TFLM/gemmlowp requant
// helpers, for a POSITIVE quantized multiplier (always true for TFLM's
// QuantizeMultiplier* outputs).
//
// SaturatingRoundingDoublingHighMul(a, m), m > 0:
//   gemmlowp: ab = a*m; nudge = ab >= 0 ? 2^30 : 1 - 2^30;
//             result = (ab + nudge) / 2^31   (C division, truncates to 0)
//   ab >= 0 : (ab + 2^30) / 2^31 = floor((ab + 2^30) / 2^31)
//   ab <  0 : y = ab + 1 - 2^30 < 0, trunc(y / 2^31) = ceil(y / 2^31)
//             = floor((y + 2^31 - 1) / 2^31) = floor((ab + 2^30) / 2^31)
//   so both cases are (ab + 2^30) >> 31.  (The saturating case needs
//   a == m == INT32_MIN, impossible for m > 0.)
//
// RoundingDivideByPOT(x, e):
//   (x >> e) + (remainder > (mask >> 1) + (x < 0))
//   = (x + 2^(e-1) - (x < 0)) >> e   for e > 0, and x for e == 0,
//   provided x + 2^(e-1) does not overflow (callers' ranges are far below
//   2^31; aaml_fast_binary also checks every input pair on the host).
#ifndef TENSORFLOW_LITE_MICRO_KERNELS_AAML_FIXEDPOINT_H_
#define TENSORFLOW_LITE_MICRO_KERNELS_AAML_FIXEDPOINT_H_

#include <stdint.h>

namespace tflite {
namespace aaml {

struct Requant {
  int32_t mult;   // > 0
  int32_t left;   // left shift applied before the multiply (>= 0)
  int32_t right;  // rounding right shift after the multiply (>= 0)
  int32_t half;   // right ? 1 << (right - 1) : 0
  int32_t adj;    // right ? 1 : 0
};

// shift as in MultiplyByQuantizedMultiplier (> 0 left, < 0 right).
inline Requant MakeRequant(int32_t mult, int shift) {
  Requant r;
  r.mult = mult;
  r.left = shift > 0 ? shift : 0;
  r.right = shift > 0 ? 0 : -shift;
  r.half = r.right ? (1 << (r.right - 1)) : 0;
  r.adj = r.right ? 1 : 0;
  return r;
}

// shift as in MultiplyByQuantizedMultiplierSmallerThanOneExp (<= 0).
inline Requant MakeRequantSmallerThanOne(int32_t mult, int shift) {
  return MakeRequant(mult, shift > 0 ? 0 : shift);
}

inline int32_t Srdhm(int32_t a, int32_t m) {
  return static_cast<int32_t>((static_cast<int64_t>(a) * m + (1ll << 30)) >> 31);
}

inline int32_t Rdbpot(int32_t x, const Requant& r) {
  return (x + r.half - ((x >> 31) & r.adj)) >> r.right;
}

// == MultiplyByQuantizedMultiplier(x, mult, shift)
// == MultiplyByQuantizedMultiplierSmallerThanOneExp(x, mult, shift) (shift<=0)
inline int32_t Apply(int32_t x, const Requant& r) {
  const int32_t shifted = static_cast<int32_t>(static_cast<uint32_t>(x) << r.left);
  return Rdbpot(Srdhm(shifted, r.mult), r);
}

}  // namespace aaml
}  // namespace tflite

#endif  // TENSORFLOW_LITE_MICRO_KERNELS_AAML_FIXEDPOINT_H_
