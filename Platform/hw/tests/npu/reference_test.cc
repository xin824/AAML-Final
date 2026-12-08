#include "fixtures.h"

#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
  if (argc != 2) throw std::runtime_error("usage: reference_test MODEL");
  for (const auto& f : MakeFixtures(argv[1])) {
    const auto out = Reference(f);
    if (f.name == "hand_fc_bias" &&
        (out.raw != std::vector<int32_t>{-23, 30} ||
         out.biased != std::vector<int32_t>{-10, 42} ||
         out.y != std::vector<int8_t>{1, 15})) {
      throw std::runtime_error("hand FC (bias and double rounding)");
    }
    if (f.name == "hand_fc_no_bias_relu" &&
        (out.biased != std::vector<int32_t>{-31, 2} ||
         out.y != std::vector<int8_t>{-3, 0})) {
      throw std::runtime_error("hand FC (no bias and fused ReLU)");
    }
    if (f.name == "bmm_rounding_ties" &&
        out.y != std::vector<int8_t>{-1, -1, -1, 0, 1, 1, 1, 2}) {
      throw std::runtime_error("hand BMM (positive and negative ties)");
    }
    if (f.name == "bmm_signed_extremes" &&
        (out.raw != std::vector<int32_t>{-130050, -65025, -65025, -65025} ||
         out.y != std::vector<int8_t>{-128, -128, -128, -128})) {
      throw std::runtime_error("hand BMM (signed 9-bit extrema)");
    }
    std::cout << "reference PASS " << f.name << " (" << f.m << ',' << f.n << ','
              << f.k << ") mult=" << f.multiplier << " shift=" << f.shift
              << " xoff=" << f.x_offset << " woff=" << f.w_offset << '\n';
  }
}
