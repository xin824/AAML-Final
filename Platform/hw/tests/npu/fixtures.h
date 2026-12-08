#ifndef AAML_NPU_TEST_FIXTURES_H_
#define AAML_NPU_TEST_FIXTURES_H_

#include <cstdint>
#include <string>
#include <vector>

struct QParams {
  int32_t bias, multiplier, shift;
};

struct Fixture {
  std::string name;
  int m, n, k;
  bool fc;
  int32_t x_offset = 0, w_offset = 0, zero_point = 0;
  int32_t clamp_min = -128, clamp_max = 127;
  int32_t multiplier = 1 << 30, shift = 0;
  std::vector<int8_t> x, w;  // [M][K], [N][K], independent of the DDR layout.
  std::vector<int32_t> original_bias;  // Empty means the template receives nullptr.
};

struct Expected {
  std::vector<QParams> qparams;  // FC: per column; BMM: one shared record.
  std::vector<int32_t> raw, biased;
  std::vector<int8_t> y;
};

std::vector<Fixture> MakeFixtures(const std::string& model_path);
Expected Reference(const Fixture& f);

#endif
