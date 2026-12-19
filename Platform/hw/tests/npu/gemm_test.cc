#include "Vnpu_gemm.h"
#include "fixtures.h"

#include <algorithm>
#include <array>
#include <functional>
#include <iostream>
#include <stdexcept>

namespace {

// PE array 7 x 32. A W slot keeps 2048 words per lane: columns have
// 2^kw_log >= K/4 words, so a slab has up to 16 * 2048 / 2^kw_log columns
// (at most 256).
constexpr int kRows = 7, kCols = 32;
int KwLog(int k) {
  int kw = 4;
  while ((4 << kw) < k) ++kw;
  return kw;
}
int SlabCols(int k) { return std::min(256, 16 * 2048 >> KwLog(k)); }

class Bench {
 public:
  Vnpu_gemm dut;

  Bench() {
    dut.sparse_x = 0;
    dut.rst_n = 0;
    Tick();
    Tick();
    dut.rst_n = 1;
    Tick();
  }

  void Tick() {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
    dut.clk = 0;
    dut.eval();
  }

  void Weights(const Fixture& f, const Expected& ref, int slot, int base) {
    dut.w_slot = dut.q_slot = slot;
    for (int col = 0; col < std::min(SlabCols(f.k), f.n - base); ++col) {
      dut.w_col = dut.q_col = col;
      if (f.fc || col == 0) {
        const auto& q = ref.qparams[f.fc ? base + col : 0];
        dut.q_valid = 1;
        dut.q_bias = q.bias;
        dut.q_mult = q.multiplier;
        dut.q_shift = q.shift;
        Tick();
        dut.q_valid = 0;
      }
      for (int k = 0; k < f.k; ++k) {
        dut.w_valid = 1;
        dut.w_cnt = 1;
        dut.w_k = k;
        dut.w_data = f.w[(base + col) * f.k + k];
        Tick();
      }
      for (int k = f.k; k < (f.k + 3) / 4 * 4; ++k) {
        dut.w_k = k;
        dut.w_data = 127;  // Padded locations must never reach a MAC.
        Tick();
      }
      dut.w_valid = 0;
    }
  }

  void Activations(const Fixture& f, int slot, int base) {
    dut.x_slot = slot;
    for (int row = 0; row < std::min(kRows, f.m - base); ++row) {
      dut.x_row = row;
      dut.x_valid = 1;
      dut.x_cnt = 1;
      for (int k = 0; k < f.k; ++k) {
        dut.x_k = k;
        dut.x_data = f.x[(base + row) * f.k + k];
        Tick();
      }
      for (int k = f.k; k < (f.k + 3) / 4 * 4; ++k) {
        dut.x_k = k;
        dut.x_data = 127;
        Tick();
      }
    }
    dut.x_valid = 0;
  }

  void Tile(const Fixture& f, const Expected& ref, int xs, int ws,
            int row, int slab, int group,
            const std::function<void(int)>& drive_loader = {}) {
    const int col = slab + group * kCols;
    const int m = std::min(kRows, f.m - row), n = std::min(kCols, f.n - col);
    if (!dut.tile_ready) throw std::runtime_error("tile not ready");
    dut.tile_x_slot = xs;
    dut.tile_w_slot = ws;
    dut.tile_q_slot = ws;
    dut.tile_swap = 0;
    dut.tile_group = group;
    dut.tile_m = m;
    dut.tile_n = n;
    dut.tile_k = f.k;
    dut.tile_shared_qparams = !f.fc;
    dut.tile_x_offset = f.fc ? 0 : f.x_offset;
    dut.tile_w_offset = f.w_offset;
    dut.tile_zero_point = f.zero_point;
    dut.tile_min = f.clamp_min;
    dut.tile_max = f.clamp_max;
    dut.tile_valid = 1;
    Tick();
    dut.tile_valid = 0;
    int received = 0;
    int stalls = 0;
    bool holding = false;
    std::array<int64_t, 5> held{};
    for (int step = 0; step < f.k + 1200; ++step) {
      // Hold even the first and last outputs of short tiles, then use a
      // changing pattern across the result stream.
      if (drive_loader) drive_loader(step);
      dut.result_ready = stalls >= 7 && step % 11 < 7;
      dut.eval();
      if (drive_loader) {
        // While the tile computes (engine not idle) its X/W/Q slots are
        // locked; afterwards the engine streams results from its own copy,
        // and only the Q slot stays locked until the last result is issued
        // (more than the 7 pipeline stages still to come).
        const bool busy = !dut.tile_ready;
        const bool issuing = received + 7 < m * n;
        if ((dut.x_valid && dut.x_slot == xs && dut.x_ready && busy) ||
            (dut.w_valid && dut.w_slot == ws && dut.w_ready && busy) ||
            (dut.q_valid && dut.q_slot == ws && dut.q_ready && (busy || issuing)) ||
            (dut.x_valid && dut.x_slot != xs && !dut.x_ready) ||
            (dut.w_valid && dut.w_slot != ws && !dut.w_ready) ||
            (dut.q_valid && dut.q_slot != ws && !dut.q_ready)) {
          throw std::runtime_error("slot ownership");
        }
      }
      const std::array<int64_t, 5> data = {
          dut.result_row, dut.result_col, static_cast<int32_t>(dut.result_acc),
          static_cast<int32_t>(dut.result_biased), static_cast<int8_t>(dut.result_data)};
      if (holding && (!dut.result_valid || data != held)) {
        throw std::runtime_error("output changed under backpressure");
      }
      holding = dut.result_valid && !dut.result_ready;
      if (holding) {
        held = data;
        ++stalls;
      }
      if (dut.result_valid && dut.result_ready) {
        if (received >= m * n) throw std::runtime_error("extra tile result");
        const int index = (row + received / n) * f.n + col + received % n;
        if (data != std::array<int64_t, 5>{received / n, received % n,
                                          ref.raw[index], ref.biased[index], ref.y[index]}) {
          std::cerr << f.name << " at (" << row + received / n << ','
                    << col + received % n << "): RTL acc/bias/y " << data[2]
                    << '/' << data[3] << '/' << data[4] << ", expected "
                    << ref.raw[index] << '/' << ref.biased[index] << '/'
                    << +ref.y[index] << '\n';
          throw std::runtime_error("wrong coordinate or value");
        }
        ++received;
      }
      Tick();
      // The engine may take the next tile (tile_ready) while this tile's
      // results still stream; tile_done marks the last result.
      if (dut.tile_done) {
        if (!dut.tile_ready || dut.result_valid || received != m * n || stalls < 7) {
          throw std::runtime_error("early/late tile completion");
        }
        dut.x_valid = dut.w_valid = dut.q_valid = 0;
        return;
      }
    }
    throw std::runtime_error("tile timeout");
  }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) throw std::runtime_error("usage: gemm_test MODEL");
  Bench sim;
  const auto fixtures = MakeFixtures(argv[1]);
  int64_t checked = 0;
  int ws = 0, xs = 0;
  for (const auto& f : fixtures) {
    const auto ref = Reference(f);
    sim.dut.kw_log = KwLog(f.k);
    const int slab_cols = SlabCols(f.k);
    for (int slab = 0; slab < f.n; slab += slab_cols, ws ^= 1) {
      sim.Weights(f, ref, ws, slab);
      for (int row = 0; row < f.m; row += kRows, xs ^= 1) {
        sim.Activations(f, xs, row);
        for (int group = 0; group * kCols < slab_cols && slab + group * kCols < f.n; ++group) {
          sim.Tile(f, ref, xs, ws, row, slab, group);
        }
      }
    }
    checked += f.m * f.n;
    std::cout << "A PASS " << f.name << ": " << f.m * f.n
              << " INT32 raw/biased + INT8 elements\n";
  }

  const auto& current = fixtures[0];  // FC in slot 0.
  const auto& next = fixtures[3];     // BMM in slot 1.
  const auto current_ref = Reference(current), next_ref = Reference(next);
  // One W layout for both slots: the larger of the two column sizes.
  sim.dut.kw_log = std::max(KwLog(current.k), KwLog(next.k));
  sim.Weights(current, current_ref, 0, 0);
  sim.Activations(current, 0, 0);
  sim.Tile(current, current_ref, 0, 0, 0, 0, 0, [&](int cycle) {
    auto& d = sim.dut;
    if (cycle < next.m * next.k) {
      d.x_valid = d.w_valid = d.q_valid = 1;
      d.x_cnt = d.w_cnt = 1;
      d.x_slot = d.w_slot = d.q_slot = 1;
      d.x_row = d.w_col = cycle / next.k;
      d.x_k = d.w_k = cycle % next.k;
      d.x_data = next.x[cycle];
      d.w_data = next.w[cycle];
      d.q_col = 0;
      d.q_bias = next_ref.qparams[0].bias;
      d.q_mult = next_ref.qparams[0].multiplier;
      d.q_shift = next_ref.qparams[0].shift;
    } else if (!d.tile_ready) {
      // Deliberately present illegal writes to slot 0 while the engine
      // computes the tile (its slots are locked until it is idle again).
      d.x_slot = d.w_slot = d.q_slot = 0;
      d.x_data = d.w_data = 99;
      d.q_bias = 10000;
    } else {
      d.x_valid = d.w_valid = d.q_valid = 0;
    }
  });
  sim.Tile(next, next_ref, 1, 1, 0, 0, 0);  // No idle-time writes for this tile.
  sim.Tile(current, current_ref, 0, 0, 0, 0, 0);  // Re-read the original, unchanged slot.
  std::cout << "A PASS concurrent slot loads / active-slot protection / FC-BMM-FC"
            << " (" << checked + 2 * current.m * current.n + next.m * next.n
            << " elements total)\n";
}
