// B/C system test: the CPU-side mock issues the real START/STATUS custom
// instructions; the DDR model answers the NPU's 32-bit AXI bursts with
// random stalls and multiple outstanding transactions; a D-cache model answers
// the NPU's coherence requests. Expected INT8 values come from the TFLM
// reference (fixtures.cc), never from the RTL.
#include "VNPU.h"
#include "fixtures.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"

namespace {

constexpr uint32_t kDdr = 0x60000000;
constexpr uint32_t kDdrSize = 0x400000;
constexpr uint32_t kDesc = kDdr + 0x104;
constexpr uint32_t kLine = 32;

constexpr uint32_t kAccepted = 0, kRejectBusy = 1, kBadArg = 2;
constexpr uint32_t kIdle = 0, kBusy = 1, kDone = 2;
constexpr uint32_t kBadDescriptor = 0x0103, kReadError = 0x0203, kWriteError = 0x0303,
                   kCoherenceError = 0x0403, kLayerNormError = 0x0503,
                   kGatherError = 0x0603;

void Require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

class Sim {
 public:
  VNPU dut;
  std::vector<uint8_t> ddr = std::vector<uint8_t>(kDdrSize);
  std::vector<uint8_t> writes = std::vector<uint8_t>(kDdrSize);  // NPU stores per byte
  std::vector<uint32_t> reads = std::vector<uint32_t>(kDdrSize / 4);
  long cycle = 0;
  int b_responses = 0, max_reads_in_flight = 0, max_writes_in_flight = 0;
  int bursts_read = 0, bursts_written = 0;
  bool allow_reads = true, allow_b = true, hold_coherence = false;
  bool inject_write_error = false, malformed_read = false;
  bool slow_writes = false;  // AW/W ready rarely: back-pressure on result rows
  std::optional<uint32_t> inject_read_error;
  std::optional<int> inject_coherence_error;  // Fail the next request with this op.
  int coherence_delay = 5;

  // CPU D-cache model: 32-byte lines, write-back.
  struct Line {
    std::array<uint8_t, kLine> data;
    bool dirty;
  };
  std::map<uint32_t, Line> cache;
  int coherence_requests[2] = {0, 0};

  Sim() {
    dut.rst_n = 0;
    Tick();
    Tick();
    dut.rst_n = 1;
    Tick();
  }

  void Put(uint32_t addr, uint8_t byte) { ddr.at(addr - kDdr) = byte; }
  uint8_t Get(uint32_t addr) const { return ddr.at(addr - kDdr); }
  void PutWord(uint32_t addr, uint32_t word) {
    for (unsigned b = 0; b < 4; ++b) Put(addr + b, word >> (8 * b));
  }

  // CPU accesses through the D-cache model.
  Line& Fill(uint32_t addr) {
    const uint32_t base = addr & ~(kLine - 1);
    auto it = cache.find(base);
    if (it == cache.end()) {
      Line line{};
      for (uint32_t i = 0; i < kLine; ++i) line.data[i] = Get(base + i);
      line.dirty = false;
      it = cache.emplace(base, line).first;
    }
    return it->second;
  }
  void CpuWrite(uint32_t addr, uint8_t byte) {
    auto& line = Fill(addr);
    line.data[addr % kLine] = byte;
    line.dirty = true;
  }
  uint8_t CpuRead(uint32_t addr) { return Fill(addr).data[addr % kLine]; }
  uint8_t View(uint32_t addr) const {
    const auto it = cache.find(addr & ~(kLine - 1));
    return it == cache.end() ? Get(addr) : it->second.data[addr % kLine];
  }

  void Tick() {
    dut.clk = 0;
    DriveInputs();
    dut.eval();
    Sample();
    dut.clk = 1;
    dut.eval();
    ++cycle;
  }

  uint32_t Command(uint32_t funct7, uint32_t rs1 = 0, uint32_t rs2 = 0) {
    dut.funct3_i = 3;
    dut.funct7_i = funct7;
    dut.rs1_i = rs1;
    dut.rs2_i = rs2;
    dut.NPU_start = 1;
    Tick();
    Require(dut.NPU_done, "instruction reply waited for the job");
    const uint32_t result = dut.NPU_out;
    if (funct7 == 0 && result == kAccepted) {
      ++job;
      cleaned_job = invalidated_job = -1;
    }
    dut.NPU_start = 0;
    Tick();
    Require(!dut.NPU_done, "instruction acknowledgement did not pulse");
    return result;
  }

  uint32_t Start(uint32_t addr = kDesc, uint32_t bytes = 96) { return Command(0, addr, bytes); }
  uint32_t Status() { return Command(1); }

  bool AxiQuiet() const {
    return reads_in_flight.empty() && aw_queue.empty() && b_queue.empty();
  }

  uint32_t Wait(int max_polls = 6000) {
    for (int i = 0; i < max_polls; ++i) {
      for (int step = 0; step < 256; ++step) Tick();
      const uint32_t status = Status();
      if (status != kBusy) {
        Require(AxiQuiet(), "terminal status with AXI traffic pending");
        Require(!coherence_active && !dut.coh_req_o, "terminal status with coherence pending");
        if (status == kDone) {
          Require(cleaned_job == job && invalidated_job == job,
                  "DONE without clean and Y invalidate acknowledgements");
        }
        return status;
      }
    }
    throw std::runtime_error("job timeout");
  }

 private:
  struct ReadBurst {
    uint32_t addr;
    int beats, sent;
    long due;
  };
  struct WriteBurst {
    uint32_t addr;
    int beats, received;
  };
  struct Response {
    long due;
    bool error;
  };
  std::deque<ReadBurst> reads_in_flight;
  std::deque<WriteBurst> aw_queue;
  std::deque<Response> b_queue;
  bool r_presented = false, b_presented = false;
  std::optional<uint64_t> ar_hold, aw_hold, w_hold;
  std::mt19937 rng{12345};
  int job = 0, cleaned_job = -1, invalidated_job = -1;
  bool coherence_active = false, ack_now = false;
  long coherence_due = 0;
  int coherence_op = 0;
  uint32_t coherence_lo = 0, coherence_hi = 0;

  bool Chance(int percent) { return int(rng() % 100) < percent; }

  uint32_t Word(uint32_t addr) const {
    uint32_t word = 0;
    for (unsigned b = 0; b < 4; ++b) word |= uint32_t{Get(addr + b)} << (8 * b);
    return word;
  }

  void DriveInputs() {
    dut.M_AXI_ARREADY = allow_reads && Chance(55);
    dut.M_AXI_AWREADY = Chance(slow_writes ? 8 : 50);
    dut.M_AXI_WREADY = Chance(slow_writes ? 8 : 70);

    // R: the oldest burst, beat by beat; once presented, held until accepted.
    if (!r_presented && !reads_in_flight.empty() && reads_in_flight.front().due <= cycle)
      r_presented = Chance(75);
    if (r_presented) {
      const auto& burst = reads_in_flight.front();
      const uint32_t addr = burst.addr + 4 * std::min(burst.sent, (burst.beats & 0x1ff) - 1);
      const bool malformed = burst.beats & 0x1000;
      const int total = (burst.beats & 0x1ff) + (malformed ? 1 : 0);
      dut.M_AXI_RVALID = 1;
      dut.M_AXI_RDATA = Word(addr);
      dut.M_AXI_RRESP = inject_read_error == addr ? 2 : 0;
      dut.M_AXI_RLAST = burst.sent == total - 1;
    } else {
      dut.M_AXI_RVALID = 0;
      dut.M_AXI_RLAST = 0;
      dut.M_AXI_RRESP = 0;
    }

    if (!b_presented && !b_queue.empty() && b_queue.front().due <= cycle && allow_b)
      b_presented = Chance(80);
    dut.M_AXI_BVALID = b_presented;
    dut.M_AXI_BRESP = b_presented && b_queue.front().error ? 2 : 0;

    // Coherence acknowledgement for the request seen in an earlier cycle.
    ack_now = coherence_active && !hold_coherence && cycle >= coherence_due;
    dut.coh_ack_i = ack_now;
    dut.coh_err_i = 0;
    if (ack_now) {
      coherence_active = false;
      if (inject_coherence_error == coherence_op) {
        dut.coh_err_i = 1;
        inject_coherence_error.reset();
      } else {
        PerformCoherence();
        if (coherence_op == 0) cleaned_job = job;
        else invalidated_job = job;
      }
    }
  }

  void PerformCoherence() {
    for (auto it = cache.begin(); it != cache.end();) {
      const uint32_t base = it->first;
      const bool in_range = base <= coherence_hi && base + kLine - 1 >= coherence_lo;
      if (coherence_op == 0 || in_range) {
        if (it->second.dirty) {
          for (uint32_t i = 0; i < kLine; ++i) Put(base + i, it->second.data[i]);
          it->second.dirty = false;
        }
      }
      if (coherence_op == 1 && in_range) it = cache.erase(it);
      else ++it;
    }
  }

  static void CheckHold(std::optional<uint64_t>& held, bool valid, bool ready, uint64_t signal,
                        const char* name) {
    Require(!held || (valid && *held == signal), std::string("AXI ") + name +
                                                     " changed payload under stall");
    held = valid && !ready ? std::optional<uint64_t>{signal} : std::nullopt;
  }

  void Sample() {
    CheckHold(ar_hold, dut.M_AXI_ARVALID, dut.M_AXI_ARREADY,
              (uint64_t{dut.M_AXI_ARLEN} << 32) | dut.M_AXI_ARADDR, "AR");
    CheckHold(aw_hold, dut.M_AXI_AWVALID, dut.M_AXI_AWREADY,
              (uint64_t{dut.M_AXI_AWLEN} << 32) | dut.M_AXI_AWADDR, "AW");
    CheckHold(w_hold, dut.M_AXI_WVALID, dut.M_AXI_WREADY,
              (uint64_t{dut.M_AXI_WSTRB} << 33) | (uint64_t{dut.M_AXI_WLAST} << 32) |
                  dut.M_AXI_WDATA, "W");

    // Coherence request: level, operands stable until the acknowledgement.
    if (coherence_active) {
      Require(dut.coh_req_o && dut.coh_op_o == coherence_op &&
                  (coherence_op == 0 ||
                   (dut.coh_lo_o == coherence_lo && dut.coh_hi_o == coherence_hi)),
              "coherence request changed before its acknowledgement");
    } else if (dut.coh_req_o && !ack_now) {
      coherence_active = true;
      coherence_op = dut.coh_op_o;
      coherence_lo = dut.coh_lo_o;
      coherence_hi = dut.coh_hi_o;
      coherence_due = cycle + coherence_delay;
      ++coherence_requests[coherence_op];
      Require(AxiQuiet(), "coherence requested with NPU AXI traffic outstanding");
      Require(coherence_op == 1 || cleaned_job != job, "second clean in one job");
      Require(coherence_op == 0 || cleaned_job == job, "Y invalidate before input clean");
      Require(coherence_op == 0 || coherence_lo <= coherence_hi, "empty invalidate range");
    }

    if (dut.M_AXI_RVALID && dut.M_AXI_RREADY) {
      auto& burst = reads_in_flight.front();
      const bool malformed = burst.beats & 0x1000;
      const int total = (burst.beats & 0x1ff) + (malformed ? 1 : 0);
      r_presented = false;
      if (++burst.sent == total) reads_in_flight.pop_front();
    }
    if (dut.M_AXI_ARVALID && dut.M_AXI_ARREADY) {
      const uint32_t addr = dut.M_AXI_ARADDR;
      const int beats = dut.M_AXI_ARLEN + 1;
      Require(cleaned_job == job, "AXI read before the D-cache clean was acknowledged");
      // AXI4 INCR: 1..256 beats, never across a 4 KiB boundary (the NPU's
      // reader issues up to 64; SmartConnect's MAX_BURST_LENGTH is 256).
      Require(dut.M_AXI_ARSIZE == 2 && dut.M_AXI_ARBURST == 1 && addr % 4 == 0 &&
                  beats <= 256 && addr % 4096 + 4 * beats <= 4096 && addr >= kDdr &&
                  addr + 4 * beats <= kDdr + kDdrSize, "invalid AR");
      bool malformed = false;
      for (int i = 0; i < beats; ++i) {
        ++reads.at((addr + 4 * i - kDdr) / 4);
        if (inject_read_error == addr + 4 * i && malformed_read) malformed = true;
      }
      reads_in_flight.push_back({addr, beats | (malformed ? 0x1000 : 0), 0,
                                 cycle + 3 + long(rng() % 12)});
      ++bursts_read;
      max_reads_in_flight = std::max<int>(max_reads_in_flight, reads_in_flight.size());
    }
    if (dut.M_AXI_BVALID && dut.M_AXI_BREADY) {
      b_queue.pop_front();
      b_presented = false;
      ++b_responses;
    }
    if (dut.M_AXI_AWVALID && dut.M_AXI_AWREADY) {
      const uint32_t addr = dut.M_AXI_AWADDR;
      const int beats = dut.M_AXI_AWLEN + 1;
      Require(dut.M_AXI_AWSIZE == 2 && dut.M_AXI_AWBURST == 1 && addr % 4 == 0 &&
                  addr % 4096 + 4 * beats <= 4096 && addr >= kDdr &&
                  addr + 4 * beats <= kDdr + kDdrSize, "invalid AW");
      aw_queue.push_back({addr, beats, 0});
      ++bursts_written;
      max_writes_in_flight = std::max<int>(max_writes_in_flight, aw_queue.size() + b_queue.size());
    }
    if (dut.M_AXI_WVALID && dut.M_AXI_WREADY) {
      auto it = aw_queue.begin();
      while (it != aw_queue.end() && it->received == it->beats) ++it;
      Require(it != aw_queue.end(), "W beat before its AW");
      const uint32_t addr = it->addr + 4 * it->received;
      Require(bool(dut.M_AXI_WLAST) == (it->received + 1 == it->beats), "WLAST mismatch");
      Require(dut.M_AXI_WSTRB != 0, "W beat with no enabled byte");
      for (unsigned b = 0; b < 4; ++b) {
        if (!(dut.M_AXI_WSTRB & (1u << b))) continue;
        Require(++writes.at(addr + b - kDdr) == 1, "duplicate DDR output store");
        if (!inject_write_error) Put(addr + b, dut.M_AXI_WDATA >> (8 * b));
      }
      if (++it->received == it->beats) {
        b_queue.push_back({cycle + 4 + long(rng() % 10), inject_write_error});
        aw_queue.erase(it);
      }
    }
  }
};

// Where one operator's tensors live in DDR. heads > 1 runs the operator as a
// batch: W/X/Y advance by their batch strides (X stride 0 reuses one X).
struct Layout {
  uint32_t desc = kDesc, x, w, q, y;
  uint32_t x_stride, w_stride, y_stride;
  uint32_t x_batch = 0, w_batch = 0, y_batch = 0;
  int heads = 1;
  bool transposed_w = false;
  bool centered_fc = false;
};

Layout DefaultLayout(const Fixture& f, bool transposed_w = false, int heads = 1) {
  Layout l;
  l.x = kDdr + 0xfff;  // Unaligned and crosses 4 KiB.
  l.w = kDdr + 0x40003;
  l.q = kDdr + 0x60004;
  l.y = kDdr + 0x62001;
  l.heads = heads;
  l.transposed_w = transposed_w;
  l.x_stride = f.k;
  l.w_stride = transposed_w ? f.n : f.k + 4;
  l.y_stride = f.n;
  if (heads > 1) {
    // Interleaved [token][head][channel] V and Y; one shared X row block.
    l.w_stride = transposed_w ? f.n * heads : f.k * heads;
    l.w_batch = transposed_w ? f.n : f.k;
    l.y_stride = f.n * heads;
    l.y_batch = f.n;
  }
  return l;
}

struct Job {
  std::vector<uint8_t> expected;  // Final memory as the CPU sees it.
  std::vector<uint8_t> expected_writes;
  uint32_t y_lo, y_hi;
  int elements;
};

uint8_t Canary(uint32_t addr, uint32_t seed) {
  uint32_t v = addr * 2654435761u ^ seed * 40503u;
  v ^= v >> 15;
  return uint8_t(v * 2246822519u >> 24);
}

// C Prepare + test driver: distinct canaries everywhere, X/W at their byte
// strides, 12-byte Q records, the 24-word descriptor, expected Y per head.
Job Stage(Sim& sim, const Fixture& f, const Layout& l, uint32_t seed = 1) {
  for (uint32_t i = 0; i < kDdrSize; ++i) sim.ddr[i] = Canary(i, seed);
  sim.writes.assign(sim.writes.size(), 0);
  sim.reads.assign(sim.reads.size(), 0);
  sim.cache.clear();
  std::vector<uint8_t> owner(kDdrSize);  // Staged bytes must not overlap.
  const auto claim = [&](uint32_t addr, uint8_t who) {
    Require(owner.at(addr - kDdr) == 0 || owner[addr - kDdr] == who,
            "test layout overlaps two tensors");
    owner[addr - kDdr] = who;
  };

  const uint32_t flags = (l.transposed_w ? 1u : 0u) | (f.fc ? 2u : 0u);
  const std::array<uint32_t, 24> desc{
      1, flags, l.x, l.w, l.y, l.q,
      uint32_t(f.m), uint32_t(f.n), uint32_t(f.k), uint32_t(l.heads),
      l.x_stride, l.w_stride, l.y_stride, l.x_batch, l.w_batch, l.y_batch,
      uint32_t(f.fc && !l.centered_fc ? 0 : f.x_offset), uint32_t(f.w_offset), uint32_t(f.zero_point),
      uint32_t(f.clamp_min), uint32_t(f.clamp_max), 0, 0, 0};
  for (size_t i = 0; i < desc.size(); ++i) {
    sim.PutWord(l.desc + 4 * i, desc[i]);
    for (int b = 0; b < 4; ++b) claim(l.desc + 4 * i + b, 1);
  }

  Job job{{}, std::vector<uint8_t>(kDdrSize), l.y, 0, f.m * f.n * l.heads};
  std::vector<int16_t> y(kDdrSize, -1);
  std::vector<int8_t> first_y;
  int distinct_heads = 0;
  for (int b = 0; b < l.heads; ++b) {
    auto head = f;
    for (int r = 0; r < f.m; ++r) {
      for (int d = 0; d < f.k; ++d) {
        // A different P per head when X advances; the same one when shared.
        const int8_t value = l.x_batch ? f.x[((r + b * 7) % f.m) * f.k + d] : f.x[r * f.k + d];
        head.x[r * f.k + d] = value;
        const uint32_t addr = l.x + b * l.x_batch + r * l.x_stride + d;
        if (l.x_batch || b == 0) {
          sim.Put(addr, value);
          claim(addr, 2);
        }
      }
    }
    for (int c = 0; c < f.n; ++c) {
      for (int d = 0; d < f.k; ++d) {
        const int8_t value = f.w[((c + b * 5) % f.n) * f.k + d];  // Distinct per head.
        head.w[c * f.k + d] = value;
        const uint32_t addr = l.w + b * l.w_batch +
                              (l.transposed_w ? d * l.w_stride + c : c * l.w_stride + d);
        sim.Put(addr, value);
        claim(addr, 3);
      }
    }
    const auto out = Reference(head);
    if (b == 0) {
      first_y = out.y;
      for (size_t c = 0; c < out.qparams.size(); ++c) {
        const auto& q = out.qparams[c];
        const int32_t bias = l.centered_fc
                                 ? (f.original_bias.empty() ? 0 : f.original_bias[c])
                                 : q.bias;
        sim.PutWord(l.q + 12 * c, bias);
        sim.PutWord(l.q + 12 * c + 4, q.multiplier);
        sim.PutWord(l.q + 12 * c + 8, q.shift);
        for (int i = 0; i < 12; ++i) claim(l.q + 12 * c + i, 4);
      }
    } else if (out.y != first_y) {
      ++distinct_heads;
    }
    for (int r = 0; r < f.m; ++r) {
      for (int c = 0; c < f.n; ++c) {
        const uint32_t addr = l.y + b * l.y_batch + r * l.y_stride + c;
        claim(addr, 5 + b);
        job.y_hi = std::max(job.y_hi, addr);
        y.at(addr - kDdr) = uint8_t(out.y[r * f.n + c]);
      }
    }
  }
  Require(distinct_heads == l.heads - 1, "test data cannot distinguish heads");
  job.expected = sim.ddr;
  for (uint32_t i = 0; i < kDdrSize; ++i) {
    if (y[i] >= 0) {
      job.expected[i] = uint8_t(y[i]);
      job.expected_writes[i] = 1;
    }
  }
  return job;
}

void Check(Sim& sim, const Job& job, const std::string& name, bool cpu_view = false) {
  for (uint32_t i = 0; i < kDdrSize; ++i) {
    const uint8_t got = cpu_view ? sim.View(kDdr + i) : sim.ddr[i];
    if (got != job.expected[i] || sim.writes[i] != job.expected_writes[i]) {
      std::cerr << name << ": mismatch at 0x" << std::hex << kDdr + i << std::dec
                << " byte/NPU writes " << +got << '/' << +sim.writes[i] << ", expected "
                << +job.expected[i] << '/' << +job.expected_writes[i] << '\n';
      throw std::runtime_error(name + ": memory data or write footprint mismatch");
    }
  }
  std::cout << "B PASS " << name << ": " << job.elements
            << " INT8 bytes, one write each, canaries unchanged\n";
}

void Run(Sim& sim, const Fixture& f, const Layout& l, const std::string& name) {
  const auto job = Stage(sim, f, l);
  Require(sim.Start(l.desc) == kAccepted, name + ": START not accepted");
  const long begin = sim.cycle;
  Require(sim.Wait() == kDone, name + ": status");
  Check(sim, job, name);
  std::cout << "    " << sim.cycle - begin << " cycles\n";
}

// ---- LAYERNORM descriptor (flags bit 2; npu_ln.v). The engine only looks up
// tables, adds, multiplies and compares with thresholds, so random tables,
// thresholds and rows check every index path bit by bit.
struct LnLayout {
  uint32_t desc = kDesc;
  uint32_t x = kDdr + 0x1000, o = kDdr + 0x12000, y = kDdr + 0xd0000;
  uint32_t small = kDdr + 0xc0700, sqall = kDdr + 0x80414,
           t129 = kDdr + 0x90518, t127 = kDdr + 0xa061c;
  int rows = 9, n = 512, nb = 256;   // idx[c] < nb
  uint32_t x_stride = 512, o_stride = 512, y_stride = 512;  // o_stride 0: one row
  bool fused = true;
  int undefined_row = -1;  // this row's variance has rsqok = 0
  // Gather (flags bit 5): X holds a table of `gather` rows (x_stride apart);
  // row r of the job reads table row ids[r] (offset in the small block).
  int gather = 0;
  int bad_gather_row = -1;  // this row's offset is gather_max + 1
};

struct LnTables {
  std::vector<uint8_t> sqall, t127, t129, rsqtab, rsqok, idx;
  std::vector<int32_t> thr1, thr2;
  // Quantization steps QX, QS, QA: t1[256], t2[256], thr[256]; QM: thr[256].
  std::vector<int32_t> x1, x2, xt, s1, s2, st, mt, a1, a2, at;
  int zx = 0, z7 = 0;
};

int8_t S8(uint8_t v) { return int8_t(v); }

// The engine's quantization step in w-bit arithmetic: index i (int8 value
// i - 128) of the largest thr[i] <= v, i >= 1 (thr[0] unused).
int Quant(const std::vector<int32_t>& thr, int32_t v, int w) {
  const auto sx = [w](int32_t a) { return int32_t(uint32_t(a) << (32 - w)) >> (32 - w); };
  int i = 0;
  for (int step = 128; step > 0; step >>= 1)
    if (sx(thr[i + step]) <= sx(v)) i += step;
  return i;
}

// kernel aaml_layernorm.cc MeanFast: largest i with thr[i] <= sum.
int ThresholdIndex(const std::vector<int32_t>& thr, int32_t sum) {
  int i = 0;
  for (int step = 128; step > 0; step >>= 1)
    if (thr[i + step] <= sum) i += step;
  return i;
}

Job StageLn(Sim& sim, const LnLayout& l, LnTables& t, uint32_t seed) {
  std::mt19937 rng(seed);
  const auto byte = [&] { return uint8_t(rng()); };
  for (uint32_t i = 0; i < kDdrSize; ++i) sim.ddr[i] = Canary(i, seed);
  sim.writes.assign(sim.writes.size(), 0);
  sim.reads.assign(sim.reads.size(), 0);
  sim.cache.clear();
  std::vector<uint8_t> owner(kDdrSize);
  const auto put = [&](uint32_t addr, uint8_t value, uint8_t who) {
    Require(owner.at(addr - kDdr) == 0 || owner[addr - kDdr] == who, "LN layout overlap");
    owner[addr - kDdr] = who;
    sim.Put(addr, value);
  };
  const auto table = [&](std::vector<uint8_t>& v, size_t size, uint32_t at, uint8_t who) {
    v.resize(size);
    for (size_t i = 0; i < size; ++i) put(at + i, v[i], who);
  };

  // Structured tables keep row sums spread over the thresholds: x is about
  // a + b / 2, so the residual ADD keeps rows spread.
  const auto noise = [&](int range) { return int32_t(rng() % uint32_t(2 * range + 1)) - range; };
  const auto ramp = [&](int32_t step, int32_t base) {
    std::vector<int32_t> v(256);
    for (int i = 0; i < 256; ++i) v[i] = base + (i - 128) * step + noise(step / 4);
    return v;
  };
  // Thresholds rise about linearly over [lo, hi] (with jitter), a few lie
  // outside it; entry 0 is never read.
  const auto quant_thr = [&](int64_t lo, int64_t hi) {
    std::vector<int32_t> thr(256);
    for (int i = 1; i < 256; ++i)
      thr[i] = int32_t(lo + (hi - lo) * i / 256 + noise(int((hi - lo) / 1024) + 1));
    thr[1] = int32_t(lo - 5);
    thr[255] = int32_t(hi + 7);
    std::sort(thr.begin() + 1, thr.end());
    thr[0] = int32_t(rng());
    return thr;
  };
  const auto sum_thr = [&](const std::vector<int32_t>& a, int na, const std::vector<int32_t>& b) {
    const int64_t lo = int64_t(*std::min_element(a.begin(), a.begin() + na)) +
                       *std::min_element(b.begin(), b.end());
    const int64_t hi = int64_t(*std::max_element(a.begin(), a.begin() + na)) +
                       *std::max_element(b.begin(), b.end());
    return quant_thr(lo, hi);
  };
  t.x1 = ramp(1 << 19, -(1 << 25));
  t.x2 = ramp(1 << 18, 3 << 24);
  t.xt = sum_thr(t.x1, 256, t.x2);
  t.s1.resize(256);
  for (auto& v : t.s1) v = noise((1 << 27) - 1);
  t.s2 = ramp(-(1 << 17), 12345);
  t.st = sum_thr(t.s1, l.nb, t.s2);
  t.zx = int(rng() % 256) - 128;
  t.z7 = int(rng() % 256) - 128;
  {
    const int64_t a0 = -128 - t.zx, a1 = 127 - t.zx, b0 = -128 - t.z7, b1 = 127 - t.z7;
    t.mt = quant_thr(std::min({a0 * b0, a0 * b1, a1 * b0, a1 * b1}),
                     std::max({a0 * b0, a0 * b1, a1 * b0, a1 * b1}));
  }
  t.a1 = ramp(-(1 << 16), -(3 << 25));
  t.a2 = ramp(1 << 20, 1 << 26);
  t.at = sum_thr(t.a1, 256, t.a2);
  t.sqall.resize(65536);
  for (int m = 0; m < 256; ++m)
    for (int x = 0; x < 256; ++x)
      t.sqall[m * 256 + x] = uint8_t(std::clamp(std::abs(x - m) - 128 + int(rng() % 3), -128, 127));
  t.t129.resize(65536);
  t.t127.resize(256 * l.n);
  t.rsqtab.resize(256);
  t.rsqok.assign(256, 1);
  t.idx.resize(l.n);
  for (auto* v : {&t.t129, &t.t127, &t.rsqtab})
    for (auto& b : *v) b = byte();
  for (auto& b : t.idx) b = uint8_t(rng() % l.nb);
  const auto thresholds = [&](int lo, int hi) {
    std::vector<int32_t> thr(256);
    for (auto& v : thr) v = lo + int(rng() % uint32_t(hi - lo + 1));
    std::sort(thr.begin(), thr.end());
    thr[0] = std::numeric_limits<int32_t>::min();
    for (int i = 250; i < 256; ++i) thr[i] = std::numeric_limits<int32_t>::max();
    return thr;
  };
  t.thr1 = thresholds(-70000, 70000);
  t.thr2 = thresholds(-66000, 20000);

  // Rows: biased noise; every fourth row repeats the previous one (row caches).
  std::vector<uint8_t> x(l.rows * l.n), o(l.rows * l.n), y(l.rows * l.n);
  const bool one_other = l.o_stride == 0;
  // Gather: table rows of biased noise; ids cover the last row, repeat every
  // fourth row and otherwise pick any row (also out of order).
  std::vector<uint8_t> tab(size_t(l.gather) * l.n);
  std::vector<uint32_t> ids(l.rows);
  for (int g = 0; g < l.gather; ++g) {
    const int bx = int(rng() % 200) - 100;
    for (int c = 0; c < l.n; ++c) {
      tab[g * l.n + c] = uint8_t(std::clamp(bx + int(rng() % 41) - 20, -128, 127));
      put(l.x + g * l.x_stride + c, tab[g * l.n + c], 2);
    }
  }
  for (int r = 0; r < l.rows; ++r) {
    const int bx = int(rng() % 200) - 100, bo = int(rng() % 200) - 100;
    if (l.gather)
      ids[r] = r == 1 ? uint32_t(l.gather - 1) : r % 4 == 3 ? ids[r - 1] : rng() % l.gather;
    for (int c = 0; c < l.n; ++c) {
      x[r * l.n + c] = l.gather ? tab[ids[r] * l.n + c]
                     : r % 4 == 3 ? x[(r - 1) * l.n + c]
                                  : uint8_t(std::clamp(bx + int(rng() % 41) - 20, -128, 127));
      o[r * l.n + c] = r % 4 == 3 || (one_other && r > 0) ? o[(r - 1) * l.n + c]
                                  : uint8_t(std::clamp(bo + int(rng() % 41) - 20, -128, 127));
      if (!l.gather) put(l.x + r * l.x_stride + c, x[r * l.n + c], 2);
      if (l.fused) put(l.o + r * l.o_stride + c, o[r * l.n + c], 3);
    }
  }
  // Reference: the kernel's arithmetic, row by row.
  for (int r = 0; r < l.rows; ++r) {
    std::vector<uint8_t> row(l.n);
    int32_t sum = 0, sum2 = 0;
    for (int c = 0; c < l.n; ++c) {
      const uint8_t a = x[r * l.n + c], b = o[r * l.n + c];
      row[c] = l.fused ? uint8_t(Quant(t.xt, t.x1[a ^ 0x80] + t.x2[b ^ 0x80], 30) ^ 0x80) : a;
      sum += S8(row[c]);
    }
    const int mean = ThresholdIndex(t.thr1, sum);
    for (int c = 0; c < l.n; ++c) sum2 += S8(t.sqall[mean * 256 + (row[c] ^ 0x80)]);
    const int var = ThresholdIndex(t.thr2, sum2);
    if (r == l.undefined_row) t.rsqok[var] = 0;
    const int rs = t.rsqtab[var] ^ 0x80;
    for (int c = 0; c < l.n; ++c) {
      const uint8_t t7 = t.t127[rs * l.n + c];
      const uint8_t t9 = t.t129[mean * 256 + (t7 ^ 0x80)];
      const int t130 = Quant(t.st, t.s1[t.idx[c]] + t.s2[t9 ^ 0x80], 30);
      const int t128 = Quant(t.mt, (S8(row[c]) - t.zx) * (S8(t7) - t.z7), 18);
      y[r * l.n + c] = uint8_t(Quant(t.at, t.a1[t128] + t.a2[t130], 30) ^ 0x80);
    }
  }

  const uint32_t zp = uint32_t(uint8_t(t.zx)) | uint32_t(uint8_t(t.z7)) << 8;
  const uint32_t gather_max = l.gather ? uint32_t(l.gather - 1) * l.x_stride : 0;
  const std::array<uint32_t, 24> desc{
      1, 4u | (l.fused ? 8u : 0u) | (l.gather ? 32u : 0u), l.x, l.o, l.y, l.small,
      uint32_t(l.rows), uint32_t(l.n), 0, 0, l.x_stride, l.fused ? l.o_stride : 0, l.y_stride,
      zp, gather_max, 0, 0, l.sqall, l.t127, l.t129, 0, 0, 0, 0};
  for (size_t i = 0; i < desc.size(); ++i)
    for (int b = 0; b < 4; ++b) put(l.desc + 4 * i + b, uint8_t(desc[i] >> (8 * b)), 1);
  table(t.sqall, 65536, l.sqall, 8);
  table(t.t127, t.t127.size(), l.t127, 9);
  table(t.t129, 65536, l.t129, 10);
  // Small-table block (DESIGN.md): 13 regions of 1 KB; the X regions (10..12)
  // only for a fused job.
  const auto words = [&](const std::vector<int32_t>& v, uint32_t at) {
    for (int i = 0; i < 256; ++i)
      for (int b = 0; b < 4; ++b) put(at + 4 * i + b, uint8_t(uint32_t(v[i]) >> (8 * b)), 11);
  };
  words(t.thr1, l.small);
  words(t.thr2, l.small + 1024);
  table(t.rsqtab, 256, l.small + 2048, 11);
  table(t.rsqok, 256, l.small + 2304, 11);
  table(t.idx, l.n, l.small + 2560, 11);
  words(t.s1, l.small + 3072);
  words(t.s2, l.small + 4096);
  words(t.st, l.small + 5120);
  words(t.mt, l.small + 6144);
  words(t.a1, l.small + 7168);
  words(t.a2, l.small + 8192);
  words(t.at, l.small + 9216);
  if (l.fused) {
    words(t.x1, l.small + 10240);
    words(t.x2, l.small + 11264);
    words(t.xt, l.small + 12288);
  }
  if (l.gather) {  // region 13: off[r] (entries past the rows are never read)
    std::vector<int32_t> off(256);
    for (int i = 0; i < 256; ++i)
      off[i] = int32_t(i == l.bad_gather_row ? gather_max + 1
                       : i < l.rows          ? ids[i] * l.x_stride
                                             : rng());
    words(off, l.small + 13312);
  }

  Job job{sim.ddr, std::vector<uint8_t>(kDdrSize), l.y, 0, l.rows * l.n};
  for (int r = 0; r < l.rows; ++r)
    for (int c = 0; c < l.n; ++c) {
      const uint32_t addr = l.y + r * l.y_stride + c;
      Require(owner[addr - kDdr] == 0, "LN layout overlap");
      owner[addr - kDdr] = 12;
      job.y_hi = std::max(job.y_hi, addr);
      job.expected[addr - kDdr] = y[r * l.n + c];
      job.expected_writes[addr - kDdr] = 1;
    }
  return job;
}

void RunLn(Sim& sim, const LnLayout& l, const std::string& name, uint32_t seed = 7) {
  LnTables t;
  const auto job = StageLn(sim, l, t, seed);
  Require(sim.Start(l.desc) == kAccepted, name + ": START not accepted");
  const long begin = sim.cycle;
  Require(sim.Wait() == kDone, name + ": status");
  Check(sim, job, name);
  std::cout << "    " << sim.cycle - begin << " cycles\n";
}

// ---- SOFTMAX descriptor (flags bit 4; npu_softmax.v). The expected bytes come
// from TFLM's reference softmax, the table block from the kernel's Prepare code.
struct SmLayout {
  uint32_t desc = kDesc;
  uint32_t x = kDdr + 0x1000, y = kDdr + 0x80000, tab = kDdr + 0xe0000;
  int rows = 9, n = 125;
  uint32_t x_stride = 125, y_stride = 125;
  double input_scale = 0.25;   // softmax input quantization
  bool fused = true;           // a random monotone-free int8 table before it
  int spread = 40;             // row values: max - this .. max
};

Job StageSm(Sim& sim, const SmLayout& l, uint32_t seed) {
  std::mt19937 rng(seed);
  for (uint32_t i = 0; i < kDdrSize; ++i) sim.ddr[i] = Canary(i, seed);
  sim.writes.assign(sim.writes.size(), 0);
  sim.reads.assign(sim.reads.size(), 0);
  sim.cache.clear();
  std::vector<uint8_t> owner(kDdrSize);
  const auto put = [&](uint32_t addr, uint8_t value, uint8_t who) {
    Require(owner.at(addr - kDdr) == 0 || owner[addr - kDdr] == who, "SM layout overlap");
    owner[addr - kDdr] = who;
    sim.Put(addr, value);
  };
  const auto word = [&](uint32_t addr, uint32_t value, uint8_t who) {
    for (int b = 0; b < 4; ++b) put(addr + b, uint8_t(value >> (8 * b)), who);
  };

  tflite::SoftmaxParams params{};
  int shift = 0;
  tflite::PreprocessSoftmaxScaling(1.0, l.input_scale, 5, &params.input_multiplier, &shift);
  params.input_left_shift = shift;
  params.diff_min = -tflite::CalculateInputRadius(5, shift, 31);
  using Diff = gemmlowp::FixedPoint<int32_t, 5>;
  for (int k = 0; k < 256; ++k) {
    int32_t e0 = 0, acc = 0;
    if (-k >= params.diff_min) {
      const auto e = gemmlowp::exp_on_negative_values(
          Diff::FromRaw(tflite::MultiplyByQuantizedMultiplierGreaterThanOne(
              -k, params.input_multiplier, params.input_left_shift)));
      e0 = e.raw();
      acc = gemmlowp::Rescale<12>(e).raw();
    }
    word(l.tab + 4 * k, uint32_t(e0), 4);
    word(l.tab + 1024 + 4 * k, uint32_t(acc), 4);
  }
  std::vector<int8_t> lut(256);
  for (int i = 0; i < 256; ++i) {
    lut[i] = l.fused ? int8_t(rng()) : int8_t(i - 128);
    put(l.tab + 2048 + i, uint8_t(lut[i]), 4);
  }

  std::vector<int8_t> in(l.rows * l.n), y(l.rows * l.n), out(l.rows * l.n);
  for (int r = 0; r < l.rows; ++r) {
    // Row kinds: one value only, full range, a narrow band below a maximum.
    const int top = int(rng() % 256) - 128;
    for (int c = 0; c < l.n; ++c) {
      const int v = r % 5 == 0 ? top : r % 5 == 1 ? int(rng() % 256) - 128
                                                  : top - int(rng() % uint32_t(l.spread));
      in[r * l.n + c] = int8_t(std::max(v, -128));
      y[r * l.n + c] = lut[in[r * l.n + c] + 128];
      put(l.x + r * l.x_stride + c, uint8_t(in[r * l.n + c]), 2);
    }
  }
  tflite::RuntimeShape shape(2);
  shape.SetDim(0, l.rows);
  shape.SetDim(1, l.n);
  tflite::reference_ops::Softmax(params, shape, y.data(), shape, out.data());

  const std::array<uint32_t, 24> desc{1, 16, l.x, 0, l.y, l.tab, uint32_t(l.rows),
                                      uint32_t(l.n), 0, 0, l.x_stride, 0, l.y_stride};
  for (size_t i = 0; i < desc.size(); ++i) word(l.desc + 4 * i, desc[i], 1);
  Job job{sim.ddr, std::vector<uint8_t>(kDdrSize), l.y, 0, l.rows * l.n};
  for (int r = 0; r < l.rows; ++r)
    for (int c = 0; c < l.n; ++c) {
      const uint32_t addr = l.y + r * l.y_stride + c;
      Require(owner.at(addr - kDdr) == 0, "SM Y overlap");
      owner[addr - kDdr] = 5;
      job.expected[addr - kDdr] = uint8_t(out[r * l.n + c]);
      job.expected_writes[addr - kDdr] = 1;
      job.y_hi = std::max(job.y_hi, addr);
    }
  return job;
}

void RunSm(Sim& sim, const SmLayout& l, const std::string& name, uint32_t seed = 7) {
  const auto job = StageSm(sim, l, seed);
  Require(sim.Start(l.desc) == kAccepted, name + ": START not accepted");
  const long begin = sim.cycle;
  Require(sim.Wait() == kDone, name + ": status");
  Check(sim, job, name);
  std::cout << "    " << sim.cycle - begin << " cycles\n";
}

// Every line overlapping [addr, addr+bytes) becomes a dirty cache line that
// holds the staged values while DDR holds garbage: only a clean before the
// NPU reads makes the result right.
void MakeDirty(Sim& sim, uint32_t addr, uint32_t bytes) {
  for (uint32_t base = addr & ~(kLine - 1); base < addr + bytes; base += kLine) {
    for (uint32_t i = 0; i < kLine; ++i) {
      const uint8_t value = sim.CpuRead(base + i);
      sim.CpuWrite(base + i, value);
      sim.Put(base + i, value ^ 0x5a);
    }
  }
}

}  // namespace

// ---- X reuse (flags bit 6, DESIGN.md). An X-stationary FC (per-column
// Qparams, M >= 32, K <= 512) or a LayerNorm leaves its rows in W slot 0;
// the next job, if it is such an FC with bit 6 and exactly those X rows,
// skips loading them. The tests that expect reuse put other bytes into DDR X
// after staging (as a CPU write would) and still expect Y of the old rows.
Fixture XsFc(const Fixture& from, const std::string& name, int m, int n, int k,
             uint8_t x_xor = 0, uint8_t w_xor = 0) {
  Fixture f = from;
  f.name = name;
  f.fc = true;
  f.x_offset = f.w_offset = 0;
  f.m = m;
  f.n = n;
  f.k = k;
  f.x.assign(size_t(m) * k, 0);
  f.w.assign(size_t(n) * k, 0);
  for (int r = 0; r < m; ++r)
    for (int d = 0; d < k; ++d)
      f.x[r * k + d] = int8_t(from.x[(r % from.m) * from.k + d % from.k] ^ x_xor);
  for (int c = 0; c < n; ++c)
    for (int d = 0; d < k; ++d)
      f.w[c * k + d] = int8_t(from.w[(c % from.n) * from.k + d % from.k] ^ w_xor);
  f.original_bias.resize(n);
  return f;
}

Layout XsLayout(const Fixture& f) {
  Layout l;
  l.x = kDdr + 0x1003;
  l.w = kDdr + 0x100001;
  l.q = kDdr + 0x300004;
  l.y = kDdr + 0x310005;
  l.x_stride = f.k + 3;
  l.w_stride = f.k + 5;
  l.y_stride = f.n + 7;
  return l;
}

// X words the NPU read since staging.
int XWordsRead(const Sim& sim, const Layout& l, int m, int k) {
  int words = 0;
  for (int r = 0; r < m; ++r)
    for (uint32_t a = (l.x + r * l.x_stride) & ~3u; a < l.x + r * l.x_stride + k; a += 4)
      words += sim.reads[(a - kDdr) / 4] != 0;
  return words;
}

// Sets descriptor flag bits in DDR (and in job->expected, if given).
void SetFlags(Sim& sim, uint32_t desc, uint32_t set, Job* job = nullptr) {
  uint32_t flags = 0;
  for (int b = 0; b < 4; ++b) flags |= uint32_t(sim.Get(desc + 4 + b)) << (8 * b);
  sim.PutWord(desc + 4, flags | set);
  if (job)
    for (int b = 0; b < 4; ++b) job->expected[desc + 4 + b - kDdr] = sim.Get(desc + 4 + b);
}

// Stages f_y (W, Qparams, expected Y), then puts x_ddr's rows into DDR X;
// runs with flags bit 6 if `reuse`. Returns the job's cycles.
long RunX(Sim& sim, const Fixture& f_y, const std::vector<int8_t>& x_ddr, const Layout& l,
          bool reuse, bool expect_reuse, const std::string& name) {
  auto job = Stage(sim, f_y, l);
  for (int r = 0; r < f_y.m; ++r)
    for (int d = 0; d < f_y.k; ++d) {
      const uint32_t addr = l.x + r * l.x_stride + d;
      sim.Put(addr, uint8_t(x_ddr[r * f_y.k + d]));
      job.expected[addr - kDdr] = uint8_t(x_ddr[r * f_y.k + d]);
    }
  if (reuse) SetFlags(sim, l.desc, 64, &job);
  Require(sim.Start(l.desc) == kAccepted, name + ": START not accepted");
  const long begin = sim.cycle;
  Require(sim.Wait() == kDone, name + ": status");
  const long cycles = sim.cycle - begin;
  Check(sim, job, name);
  const int read = XWordsRead(sim, l, f_y.m, f_y.k);
  Require(expect_reuse ? read == 0 : read > 0,
          name + (expect_reuse ? ": X was read again" : ": X was not read"));
  std::cout << "    " << cycles << " cycles, " << read << " X words read\n";
  return cycles;
}

void XReuseTests(Sim& sim, const Fixture& proj, const Fixture& small_fc) {
  const auto a = XsFc(proj, "x reuse A", 40, 64, 512);
  const auto a_w2 = XsFc(proj, "x reuse A, other W", 40, 64, 512, 0, 0x33);
  const auto b = XsFc(proj, "x reuse B", 40, 64, 512, 0x5a);
  const auto l = XsLayout(a);

  const long load = RunX(sim, a, a.x, l, false, false, "x reuse: A loads its X");
  // Same rows, another W (Q then K of one LayerNorm output): reused, even
  // though DDR now holds B's rows; a reuse job keeps the tag for the next.
  const long reused = RunX(sim, a_w2, b.x, l, true, true, "x reuse: A rows kept, other W");
  RunX(sim, a, b.x, l, true, true, "x reuse: chained third job");
  std::cout << "B PASS X reuse saves " << load - reused << " of " << load << " cycles\n";
  // Bit 6 clear: loads (now B; the tag follows it).
  RunX(sim, b, b.x, l, false, false, "x reuse: bit 6 clear loads X");
  // Any difference in X address, row stride, M or K: loads.
  {
    auto l2 = l;
    l2.x += 64;
    const auto c = XsFc(proj, "c", 40, 64, 512, 0x11);
    RunX(sim, c, c.x, l2, true, false, "x reuse: other X address loads");
    auto l3 = l2;
    l3.x_stride += 4;
    const auto d = XsFc(proj, "d", 40, 64, 512, 0x22);
    RunX(sim, d, d.x, l3, true, false, "x reuse: other X row stride loads");
    const auto e = XsFc(proj, "e", 41, 64, 512, 0x44);
    RunX(sim, e, e.x, l3, true, false, "x reuse: other M loads");
    const auto g = XsFc(proj, "g", 41, 64, 125, 0x66);
    RunX(sim, g, g.x, l3, true, false, "x reuse: other K loads");
    const auto h = XsFc(proj, "h", 41, 64, 125, 0x77);
    RunX(sim, g, h.x, l3, true, true, "x reuse: K = 125 rows kept");
  }
  // Any other job in between drops the tag.
  RunX(sim, a, a.x, l, false, false, "x reuse: A again");
  Run(sim, small_fc, DefaultLayout(small_fc), "W-stationary FC between");
  RunX(sim, b, b.x, l, true, false, "x reuse: after a W-stationary FC, loads");
  RunSm(sim, SmLayout{}, "softmax between", 53);
  RunX(sim, a, a.x, l, true, false, "x reuse: after a softmax, loads");
  {
    // An FC whose Y overlaps its X leaves no tag.
    Stage(sim, b, l);
    sim.PutWord(l.desc + 16, l.x + 7);
    Require(sim.Start(l.desc) == kAccepted && sim.Wait() == kDone, "FC with Y over X");
    RunX(sim, a, a.x, l, true, false, "x reuse: after Y overwrote X, loads");
  }
  // A failed job drops the tag.
  RunX(sim, b, b.x, l, false, false, "x reuse: B again");
  Stage(sim, b, l);
  sim.inject_write_error = true;
  Require(sim.Start() == kAccepted && sim.Wait() == kWriteError, "x reuse: write fault");
  sim.inject_write_error = false;
  RunX(sim, a, a.x, l, true, false, "x reuse: after a write fault, loads");
  // Bit 6 is an FC/BMM flag; bit 7 stays reserved.
  Stage(sim, a, l);
  SetFlags(sim, l.desc, 128);
  Require(sim.Start() == kAccepted && sim.Wait() == kBadDescriptor, "flags bit 7 accepted");
  {
    auto job = Stage(sim, small_fc, DefaultLayout(small_fc));
    SetFlags(sim, kDesc, 64, &job);
    Require(sim.Start() == kAccepted && sim.Wait() == kDone, "bit 6 on a W-stationary FC");
    Check(sim, job, "bit 6 on a W-stationary FC: ignored");
  }
  {
    LnTables t;
    StageLn(sim, LnLayout{}, t, 54);
    SetFlags(sim, kDesc, 64);
    Require(sim.Start() == kAccepted && sim.Wait() == kBadDescriptor, "bit 6 on a LayerNorm");
  }

  // LayerNorm, then an FC on its Y: the LayerNorm wrote its Y bytes into
  // W slot 0 as well, so the FC finds every row already there.
  struct Cut { int rows, n, gather; uint32_t y_stride; };
  for (const Cut cut : {Cut{125, 512, 0, 515}, Cut{40, 125, 0, 125}, Cut{33, 64, 0, 70},
                        Cut{125, 512, 100, 512}}) {
    LnLayout ln;
    ln.rows = cut.rows;
    ln.n = cut.n;
    ln.x_stride = ln.o_stride = cut.n;
    ln.y_stride = cut.y_stride;
    ln.gather = cut.gather;
    const std::string what = "ln " + std::to_string(cut.rows) + "x" + std::to_string(cut.n) +
                             (cut.gather ? " gather" : "");
    RunLn(sim, ln, what + " (X for the next FC)", 55 + cut.n);
    auto f = XsFc(proj, "fc", cut.rows, 64, cut.n);
    for (int r = 0; r < cut.rows; ++r)
      for (int c = 0; c < cut.n; ++c)
        f.x[r * cut.n + c] = int8_t(sim.Get(ln.y + r * ln.y_stride + c));
    Layout lf = XsLayout(f);
    lf.x = ln.y;
    lf.x_stride = ln.y_stride;
    auto other = f.x;
    for (auto& v : other) v = int8_t(v ^ 0x3c);
    RunX(sim, f, other, lf, true, true, "x reuse: FC on " + what + " Y, rows from the ln");
  }
  {
    // A failed LayerNorm leaves no tag (its rows are partly written).
    LnLayout ln;
    ln.rows = 40;
    RunLn(sim, ln, "ln before a failed ln", 60);
    LnTables t;
    ln.undefined_row = 20;
    StageLn(sim, ln, t, 61);
    Require(sim.Start() == kAccepted && sim.Wait() == kLayerNormError, "ln error");
    auto f = XsFc(proj, "fc", 40, 64, 512, 0x29);
    Layout lf = XsLayout(f);
    lf.x = ln.y;
    lf.x_stride = ln.y_stride;
    RunX(sim, f, f.x, lf, true, false, "x reuse: after a failed ln, loads");
  }
  std::cout << "B PASS X reuse: kept rows, tag mismatches, jobs in between, faults, "
               "LayerNorm Y\n";
}

int main(int argc, char** argv) {
  if (argc != 2) throw std::runtime_error("usage: abi_test MODEL");
  const auto fixtures = MakeFixtures(argv[1]);
  const auto get = [&](const std::string& name) -> const Fixture& {
    for (const auto& f : fixtures) if (f.name == name) return f;
    throw std::runtime_error("fixture not found: " + name);
  };
  const auto& fc = get("fc_classifier");
  auto projection = get("fc_projection");
  projection.name = "fc_projection_prefix";
  projection.m = 9;
  projection.n = 125;
  projection.x.resize(projection.m * projection.k);
  projection.w.resize(projection.n * projection.k);
  projection.original_bias.resize(projection.n);
  auto projection_slabs = get("fc_projection");
  projection_slabs.name = "fc_projection_slabs";
  projection_slabs.m = 17;
  projection_slabs.n = 512;
  projection_slabs.x.resize(projection_slabs.m * projection_slabs.k);
  // FFN2 rows with the full K=2048 span.
  auto ffn2 = get("ffn2");
  ffn2.name = "ffn2_prefix";
  ffn2.m = 9;
  ffn2.n = 64;
  ffn2.x.resize(ffn2.m * ffn2.k);
  ffn2.w.resize(ffn2.n * ffn2.k);
  ffn2.original_bias.resize(ffn2.n);
  // FFN1-like N=2048 (32 slabs of per-column Qparams), K cut to 64.
  const auto& ffn1_full = get("ffn1");
  auto ffn1 = ffn1_full;
  ffn1.name = "ffn1_wide";
  ffn1.m = 3;
  ffn1.k = 64;
  ffn1.x.assign(ffn1.m * ffn1.k, 0);
  ffn1.w.assign(ffn1.n * ffn1.k, 0);
  for (int r = 0; r < ffn1.m; ++r)
    for (int d = 0; d < ffn1.k; ++d) ffn1.x[r * ffn1.k + d] = ffn1_full.x[r * ffn1_full.k + d];
  for (int c = 0; c < ffn1.n; ++c)
    for (int d = 0; d < ffn1.k; ++d) ffn1.w[c * ffn1.k + d] = ffn1_full.w[c * ffn1_full.k + d];
  const auto& qk = get("qk");
  const auto& pv = get("pv");
  const auto& single_pv = get("pv_one_row");
  Sim sim;

  // ---- ABI: argument checks, immediate ACCEPTED, busy reject, DONE only
  // after the input clean, every B response and the Y invalidate.
  const auto fc_layout = DefaultLayout(fc);
  auto fc_job = Stage(sim, fc, fc_layout);
  Require(sim.Status() == kIdle, "reset status");
  Require(sim.Start(kDesc + 1) == kBadArg && sim.Start(kDesc, 92) == kBadArg &&
              sim.Start(kDdr - 4) == kBadArg && sim.Status() == kIdle, "START argument checks");
  sim.hold_coherence = true;
  sim.allow_b = false;
  Require(sim.Start() == kAccepted && sim.Status() == kBusy, "immediate ACCEPTED");
  Require(sim.Start(kDesc + 4) == kRejectBusy, "busy did not reject second START");
  for (int i = 0; i < 2000; ++i) sim.Tick();
  Require(sim.bursts_read == 0 && sim.Status() == kBusy && sim.coherence_requests[0] == 1,
          "NPU read DDR before the D-cache clean was acknowledged");
  sim.hold_coherence = false;
  for (int i = 0; i < 20000; ++i) sim.Tick();  // No STATUS polling meanwhile.
  Require(sim.writes[fc_layout.y - kDdr] == 1 && sim.b_responses == 0 &&
              sim.coherence_requests[1] == 0 && sim.Status() == kBusy,
          "work depended on polling, or the Y invalidate preceded the B response");
  sim.hold_coherence = true;
  sim.allow_b = true;
  for (int i = 0; i < 2000; ++i) sim.Tick();
  Require(sim.b_responses == 1 && sim.coherence_requests[1] == 1 && sim.Status() == kBusy,
          "DONE preceded the Y invalidate acknowledgement");
  sim.hold_coherence = false;
  Require(sim.Wait() == kDone && sim.Status() == kDone && sim.Start(kDesc, 95) == kBadArg &&
              sim.Status() == kDone, "DONE not retained");
  Check(sim, fc_job, fc.name);

  // ---- DMA: shapes, layouts, strides, alignment and 4 KiB crossings.
  Run(sim, projection, DefaultLayout(projection), projection.name);
  {
    auto l = DefaultLayout(projection_slabs);
    l.x_stride = 515;  // Odd row stride: rows share words.
    l.q = kDdr + 0x20004;
    l.w = kDdr + 0x90003;  // 512 rows of 516 bytes.
    l.y = kDdr + 0x62ffd;  // Y rows straddle a 4 KiB boundary.
    Run(sim, projection_slabs, l, "fc_projection_slabs, odd strides, 8 slabs");
  }
  {
    auto l = DefaultLayout(ffn2);
    l.w = kDdr + 0x90003;  // 64 rows of 2052 bytes.
    Run(sim, ffn2, l, "ffn2_prefix, K=2048");
  }
  {
    auto l = DefaultLayout(ffn1);
    l.w = kDdr + 0x90003;  // 2048 rows of 68 bytes.
    l.y = kDdr + 0xc0001;
    Run(sim, ffn1, l, "ffn1_wide, N=2048, 32 slabs");
  }
  {
    auto l = DefaultLayout(qk);
    Run(sim, qk, l, "qk, N=125 tight Y stride");
    for (int c = 0; c < qk.n; ++c) {
      const uint32_t begin = (l.w + c * l.w_stride) & ~3u;
      const uint32_t end = (l.w + c * l.w_stride + qk.k - 1) & ~3u;
      for (uint32_t addr = begin; addr <= end; addr += 4)
        Require(sim.reads[(addr - kDdr) / 4] == 1, "W slab was not reused across stripes");
    }
    std::cout << "B PASS W slab read once and reused by all M stripes\n";
  }
  {
    auto l = DefaultLayout(qk, false, 8);  // Q, K as [token][head][64].
    l.x_stride = qk.k * 8;
    l.x_batch = qk.k;
    l.y_stride = 128;  // Y [head][token][128] padded rows.
    l.y_batch = 128 * 125;
    l.y = kDdr + 0x80003;
    Run(sim, qk, l, "qk, 8 interleaved heads, Y row stride 128");
  }
  {
    auto l = DefaultLayout(pv, true, 8);  // V [token][head][64], Y the same.
    l.x_stride = 125;
    l.x_batch = 125 * 125;  // A distinct P per head, tight rows.
    l.y = kDdr + 0x62001;
    Run(sim, pv, l, "pv, 8 heads, interleaved V and Y, P row stride 125");
  }
  {
    auto l = DefaultLayout(pv, true, 8);
    l.x_stride = 128;
    l.x_batch = 128 * 125;
    Run(sim, pv, l, "pv, 8 heads, P row stride 128");
  }
  {
    // Transposed W with aligned words (TFLM's V): 4 columns per cycle.
    auto l = DefaultLayout(pv, true, 8);
    l.w = kDdr + 0x40000;
    l.x_stride = 125;
    l.x_batch = 125 * 125;
    Run(sim, pv, l, "pv, 8 heads, aligned V (4 columns per cycle)");
  }
  {
    // Aligned transposed W edge shapes: a partial last word per row (N % 4),
    // two W slabs (N > S = 256) with 2 heads, S = 64 (K = 2048) with a partial
    // last slab, and an unaligned row stride with an aligned base (one byte
    // per cycle).
    struct Cut { int m, n, k, heads, w_stride; uint32_t w; };
    for (const Cut cut : {Cut{9, 125, 64, 1, 128, 0x40000}, Cut{10, 512, 125, 2, 1024, 0x100000},
                          Cut{8, 125, 2048, 1, 128, 0x100004}, Cut{7, 64, 125, 1, 66, 0x40000}}) {
      Fixture f = pv;
      f.name = "transposed W " + std::to_string(cut.m) + "x" + std::to_string(cut.n) + "x" +
               std::to_string(cut.k) + ", " + std::to_string(cut.heads) + " head(s), W row stride " +
               std::to_string(cut.w_stride);
      f.m = cut.m;
      f.n = cut.n;
      f.k = cut.k;
      f.x.resize(f.m * f.k);
      f.w.resize(f.n * f.k);
      for (size_t i = 0; i < f.x.size(); ++i) f.x[i] = int8_t((i * 2654435761u >> 13) % 255 - 127);
      for (size_t i = 0; i < f.w.size(); ++i) f.w[i] = int8_t((i * 40503u + 7) % 253 - 126);
      Layout l = DefaultLayout(f, true, cut.heads);  // heads > 1: W batch stride N
      l.w = kDdr + cut.w;
      l.w_stride = uint32_t(cut.w_stride);
      Run(sim, f, l, f.name);
    }
  }
  {
    // X-stationary FC (M >= 32): the activations sit in the W buffer, the
    // weight rows stream in stripes of 7 features. Edge shapes: M at the
    // threshold, one row more, M > 64 with K = 2048 (activations in both W
    // slots), N = 125 (last stripe of 6), unaligned rows and odd strides.
    struct Cut { const char* from; int m, n, k; };
    for (const Cut cut : {Cut{"fc_projection", 32, 64, 512}, Cut{"fc_projection", 33, 125, 512},
                          Cut{"ffn2", 100, 64, 2048}, Cut{"qk", 40, 125, 64}}) {
      auto f = get(cut.from);
      f.name = std::string("x-stationary ") + cut.from + " " + std::to_string(cut.m) + "x" +
               std::to_string(cut.n) + "x" + std::to_string(cut.k);
      f.fc = true;                                   // per-column Qparams
      f.x_offset = f.w_offset = 0;                   // as for every FC
      f.m = cut.m;
      f.n = cut.n;
      f.k = cut.k;
      f.x.resize(f.m * f.k);
      f.w.resize(f.n * f.k);
      f.original_bias.resize(f.n);
      Layout l;
      l.x = kDdr + 0x1003;
      l.w = kDdr + 0x100001;
      l.q = kDdr + 0x300004;
      l.y = kDdr + 0x310005;
      l.x_stride = f.k + 3;
      l.w_stride = f.k + 5;
      l.y_stride = f.n + 7;
      Run(sim, f, l, f.name);
    }
  }
  {
    // BERT-Medium's FC shapes at full size (cycles are the job's latency).
    for (const auto* f : {&get("fc_projection"), &get("ffn1"), &get("ffn2")}) {
      Layout l;
      l.x = kDdr + 0x1001;
      l.w = kDdr + 0x100004;
      l.q = kDdr + 0x300000;
      l.y = kDdr + 0x310003;
      l.x_stride = f->k;
      l.w_stride = f->k;
      l.y_stride = f->n;
      Run(sim, *f, l, f->name + " " + std::to_string(f->m) + "x" + std::to_string(f->n) +
                          "x" + std::to_string(f->k));
    }
  }
  Run(sim, single_pv, DefaultLayout(single_pv, true, 8),
      "pv_one_row, 8 heads, X batch stride 0");
  {
    auto l = DefaultLayout(single_pv, true, 8);
    l.w = kDdr + 0x40000;
    Run(sim, single_pv, l, "pv_one_row, 8 heads, aligned V (4 columns per cycle)");
  }
  std::cout << "B INFO max outstanding: " << sim.max_reads_in_flight << " read bursts, "
            << sim.max_writes_in_flight << " write bursts\n";
  Require(sim.max_reads_in_flight >= 2, "read bursts were never pipelined");

  // ---- Coherence: dirty descriptor/inputs, stale Y lines, a dirty line
  // shared by Y and other bytes, polling on tight unaligned Y.
  {
    auto l = DefaultLayout(qk);
    auto job = Stage(sim, qk, l);
    MakeDirty(sim, l.desc, 96);
    MakeDirty(sim, l.x, 64 * 20);
    MakeDirty(sim, l.q, 12);
    MakeDirty(sim, l.w + 77 * l.w_stride, 3 * l.w_stride);
    for (uint32_t a = l.y; a < l.y + 125 * 125; a += 7) sim.CpuRead(a);  // Stale clean Y.
    // Y starts at ...001: byte 0 of its first line and the bytes after the
    // last row share lines with Y. The CPU dirtied them before START.
    sim.CpuWrite(l.y - 1, 0x11);
    job.expected[l.y - 1 - kDdr] = 0x11;
    const uint32_t y_end = l.y + 125 * 125;
    sim.CpuWrite(y_end, 0x22);
    sim.CpuWrite(y_end + 3, 0x33);
    job.expected[y_end - kDdr] = 0x22;
    job.expected[y_end + 3 - kDdr] = 0x33;
    sim.coherence_delay = 300;
    Require(sim.Start() == kAccepted && sim.Wait() == kDone, "coherence job status");
    Check(sim, job, "coherence: dirty inputs, stale Y, shared dirty lines (CPU view)", true);
    Check(sim, job, "coherence: same job, DDR after write-back");
    for (uint32_t a = l.y; a < y_end; ++a)
      Require(sim.CpuRead(a) == job.expected[a - kDdr], "CPU read stale Y");
    std::cout << "B PASS CPU reads new Y; neighbours of Y kept; no software CBO\n";
  }
  {
    // Overlap: Y 32-byte aligned and padded; the CPU keeps working on other
    // lines and reads inputs while the NPU runs, then reads Y after DONE.
    auto l = DefaultLayout(pv, true, 8);
    l.y = kDdr + 0x80000;
    auto job = Stage(sim, pv, l);
    for (uint32_t a = l.y; a < l.y + 125 * 512; a += 32) sim.CpuRead(a);  // Stale Y lines.
    sim.coherence_delay = 40;
    Require(sim.Start() == kAccepted, "overlap START");
    const uint32_t scratch = kDdr + 0xf0000;
    for (int round = 0; sim.Status() == kBusy; ++round) {
      for (int i = 0; i < 64; ++i) {
        const uint32_t addr = scratch + (round * 64 + i) % 8192;
        sim.CpuWrite(addr, uint8_t(round + i));
        job.expected[addr - kDdr] = uint8_t(round + i);
        sim.CpuRead(l.x + (round * 13 + i) % (125 * 125 * 8));
        sim.Tick();
      }
    }
    Require(sim.Wait() == kDone, "overlap status");
    Check(sim, job, "coherence: overlap with CPU work, aligned Y (CPU view)", true);
  }

  // ---- LayerNorm engine.
  {
    LnLayout l;
    l.x += 3; l.o += 1; l.y += 2;  // unaligned rows with odd strides
    l.x_stride = 517; l.o_stride = 513; l.y_stride = 519;
    RunLn(sim, l, "ln fused, full other, unaligned rows");
    l = LnLayout{};
    l.rows = 40; l.o_stride = 0;
    RunLn(sim, l, "ln fused, one other row for all rows", 8);
    l = LnLayout{};
    l.fused = false; l.rows = 5;
    RunLn(sim, l, "ln without residual ADD", 9);
    l = LnLayout{};
    l.n = 125; l.nb = 1; l.rows = 6; l.x_stride = l.o_stride = l.y_stride = 125;
    l.x += 1; l.o += 2; l.y += 3;
    RunLn(sim, l, "ln n=125 (partial words), one SUB row, tight strides", 10);
    for (const int n : {1, 2, 3, 5}) {
      l = LnLayout{};
      l.n = n; l.nb = 37; l.rows = 5;
      l.x_stride = l.o_stride = l.y_stride = uint32_t(n + 3);
      RunLn(sim, l, "ln n=" + std::to_string(n) + ", 37 SUB rows", 11 + n);
    }
    l = LnLayout{};
    l.rows = 125;
    RunLn(sim, l, "ln fused, 125 x 512 (BERT layer size)", 20);
    // One- and two-row jobs (the CLS-only tail runs one-row LayerNorms).
    l = LnLayout{};
    l.rows = 1;
    RunLn(sim, l, "ln fused, one row", 60);
    l = LnLayout{};
    l.rows = 1; l.o_stride = 0;
    RunLn(sim, l, "ln fused, one row, one other row", 61);
    l = LnLayout{};
    l.fused = false; l.rows = 1;
    RunLn(sim, l, "ln without residual ADD, one row", 62);
    l = LnLayout{};
    l.rows = 2;
    RunLn(sim, l, "ln fused, two rows", 63);
    // Fused embedding GATHER: rows read table rows by offset.
    l = LnLayout{};
    l.gather = 100; l.rows = 125;
    RunLn(sim, l, "ln gather, 125 rows from a 100-row table", 64);
    l = LnLayout{};
    l.gather = 60; l.rows = 40; l.x += 3; l.x_stride = 517; l.o_stride = 0;
    RunLn(sim, l, "ln gather, unaligned table, odd stride, one other row", 65);
    l = LnLayout{};
    l.gather = 7; l.rows = 1;
    RunLn(sim, l, "ln gather, one row", 66);
    sim.slow_writes = true;  // the output pipeline stalls on every segment
    RunLn(sim, LnLayout{}, "ln with a slow write channel", 28);
    l = LnLayout{};
    l.fused = false; l.n = 131; l.rows = 7; l.x_stride = l.y_stride = 133;
    RunLn(sim, l, "ln n=131 with a slow write channel", 29);
    sim.slow_writes = false;

    LnTables t;
    l = LnLayout{};
    l.undefined_row = 3;
    StageLn(sim, l, t, 21);
    Require(sim.Start(l.desc) == kAccepted && sim.Wait() == kLayerNormError &&
                sim.Status() == kLayerNormError, "undefined RSQRT not reported");
    RunLn(sim, LnLayout{}, "ln after an undefined-RSQRT error", 22);
    for (const int bad_row : {0, 6}) {
      l = LnLayout{};
      l.gather = 50; l.rows = 12; l.bad_gather_row = bad_row;
      StageLn(sim, l, t, 30 + bad_row);
      Require(sim.Start(l.desc) == kAccepted && sim.Wait() == kGatherError &&
                  sim.Status() == kGatherError, "bad gather offset not reported");
    }
    l = LnLayout{};
    l.gather = 50; l.rows = 12;
    RunLn(sim, l, "ln gather after a gather error", 37);

    // Dirty tables and rows in the CPU cache, stale Y lines (CPU view).
    l = LnLayout{};
    const auto job = StageLn(sim, l, t, 23);
    MakeDirty(sim, l.small, 13312);
    MakeDirty(sim, l.sqall + 1000, 3000);
    MakeDirty(sim, l.x + 512, 1024);
    for (uint32_t a = l.y; a < l.y + 9 * 512; a += 32) sim.CpuRead(a);
    sim.coherence_delay = 200;
    Require(sim.Start(l.desc) == kAccepted && sim.Wait() == kDone, "ln coherence status");
    Check(sim, job, "ln coherence: dirty tables/rows, stale Y (CPU view)", true);
    Check(sim, job, "ln coherence: same job, DDR after write-back");
    sim.coherence_delay = 5;

    // Bad descriptors are rejected before any DDR write.
    const std::array<std::pair<int, uint32_t>, 8> bad{{{1, 4u | 8u | 16u},
        {7, 513}, {8, 1}, {13, 0x10000u}, {15, 4}, {17, l.sqall + 2}, {18, 0x6ffffff0u},
        {12, 511}}};
    for (const auto& [word, value] : bad) {
      StageLn(sim, l, t, 24);
      sim.PutWord(l.desc + 4 * word, value);
      Require(sim.Start(l.desc) == kAccepted && sim.Wait() == kBadDescriptor,
              "bad LN descriptor word " + std::to_string(word) + " accepted");
      for (uint32_t i = 0; i < kDdrSize; ++i)
        Require(sim.writes[i] == 0, "rejected LN job wrote DDR");
    }
    // Gather: unknown flag, gather without the residual ADD, a gather limit
    // of 2^28 or past the end of DDR, and a limit without gather.
    l = LnLayout{};
    l.gather = 50; l.rows = 12;
    const std::array<std::pair<int, uint32_t>, 5> bad_gather{{{1, 4u | 8u | 32u | 64u},
        {1, 4u | 32u}, {14, 1u << 28}, {14, 0x0fffff00u}, {2, 0x6fffff00u}}};
    for (const auto& [word, value] : bad_gather) {
      StageLn(sim, l, t, 38);
      sim.PutWord(l.desc + 4 * word, value);
      Require(sim.Start(l.desc) == kAccepted && sim.Wait() == kBadDescriptor,
              "bad gather LN descriptor word " + std::to_string(word) + " accepted");
      for (uint32_t i = 0; i < kDdrSize; ++i)
        Require(sim.writes[i] == 0, "rejected LN job wrote DDR");
    }
    l = LnLayout{};
    StageLn(sim, l, t, 39);
    sim.PutWord(l.desc + 4 * 14, 4);
    Require(sim.Start(l.desc) == kAccepted && sim.Wait() == kBadDescriptor,
            "LN gather limit without gather accepted");
    std::cout << "B PASS LN descriptor validation, undefined RSQRT, dirty cache, recovery\n";

    // Read / write faults in the engine's table loads and row output.
    StageLn(sim, l, t, 25);
    sim.inject_read_error = l.small + 9000;
    Require(sim.Start(l.desc) == kAccepted && sim.Wait() == kReadError, "LN read fault");
    sim.inject_read_error.reset();
    StageLn(sim, l, t, 26);
    sim.inject_write_error = true;
    Require(sim.Start(l.desc) == kAccepted && sim.Wait() == kWriteError, "LN write fault");
    sim.inject_write_error = false;
    RunLn(sim, LnLayout{}, "ln after read and write faults", 27);
    Run(sim, projection, DefaultLayout(projection), "FC right after a LayerNorm job");
  }

  // ---- Softmax engine.
  {
    SmLayout l;
    RunSm(sim, l, "softmax 9 x 125, fused table", 40);
    l.fused = false; l.input_scale = 0.07; l.spread = 200;
    RunSm(sim, l, "softmax without a table, small scale", 41);
    l = SmLayout{};
    l.x += 1; l.y += 3; l.x_stride = 131; l.y_stride = 127; l.rows = 40; l.input_scale = 1.3;
    RunSm(sim, l, "softmax unaligned rows, odd strides, large scale", 42);
    for (const int n : {1, 2, 3, 4, 5, 15, 16, 17, 64, 255, 256}) {
      l = SmLayout{};
      l.n = n; l.rows = 6; l.x_stride = uint32_t(n + 2); l.y_stride = uint32_t(n + 1);
      RunSm(sim, l, "softmax n=" + std::to_string(n), 50 + n);
    }
    l = SmLayout{};
    l.rows = 1;
    RunSm(sim, l, "softmax one row", 43);
    l.rows = 1000; l.x = kDdr + 0x1000; l.y = kDdr + 0x40000;
    RunSm(sim, l, "softmax 1000 x 125 (BERT layer size)", 44);
    sim.slow_writes = true;
    l.rows = 60;
    RunSm(sim, l, "softmax with a slow write channel", 45);
    sim.slow_writes = false;

    l = SmLayout{};
    const auto job = StageSm(sim, l, 46);
    MakeDirty(sim, l.tab, 2304);
    MakeDirty(sim, l.x + 300, 500);
    for (uint32_t a = l.y; a < l.y + 9 * 125; a += 32) sim.CpuRead(a);
    Require(sim.Start(l.desc) == kAccepted && sim.Wait() == kDone, "sm coherence status");
    Check(sim, job, "softmax coherence: dirty table/rows, stale Y (CPU view)", true);

    const std::array<std::pair<int, uint32_t>, 6> bad{{{1, 16u | 4u}, {1, 17u},
        {7, 257}, {5, l.tab + 2}, {12, 124}, {6, 0}}};
    for (const auto& [word, value] : bad) {
      StageSm(sim, l, 47);
      sim.PutWord(l.desc + 4 * word, value);
      Require(sim.Start(l.desc) == kAccepted && sim.Wait() == kBadDescriptor,
              "bad softmax descriptor word " + std::to_string(word) + " accepted");
    }
    StageSm(sim, l, 48);
    sim.inject_read_error = l.x + 500;
    Require(sim.Start(l.desc) == kAccepted && sim.Wait() == kReadError, "SM read fault");
    sim.inject_read_error.reset();
    StageSm(sim, l, 49);
    sim.inject_write_error = true;
    Require(sim.Start(l.desc) == kAccepted && sim.Wait() == kWriteError, "SM write fault");
    sim.inject_write_error = false;
    RunSm(sim, l, "softmax after read and write faults", 50);
    Run(sim, projection, DefaultLayout(projection), "FC right after a softmax job");
    RunLn(sim, LnLayout{}, "ln after softmax and FC", 51);
    RunSm(sim, l, "softmax after ln", 52);
  }

  XReuseTests(sim, get("fc_projection"), fc);

  // ---- Errors and recovery.
  sim.coherence_delay = 5;
  Stage(sim, fc, fc_layout);
  sim.PutWord(kDesc, 2);  // Unsupported version, discovered over AXI.
  Require(sim.Start() == kAccepted && sim.Wait() == kBadDescriptor &&
              sim.Status() == kBadDescriptor && sim.writes[fc_layout.y - kDdr] == 0 &&
              sim.reads[((fc_layout.w & ~3u) - kDdr) / 4] == 0, "descriptor error/status");
  Stage(sim, fc, fc_layout);
  sim.PutWord(kDesc + 12 * 4, 1);  // Y row stride less than N.
  Require(sim.Start() == kAccepted && sim.Wait() == kBadDescriptor, "stride validation");
  Stage(sim, projection, DefaultLayout(projection));
  sim.PutWord(kDesc + 10 * 4, 0xffffffff);  // Range end would wrap in 32 bits.
  Require(sim.Start() == kAccepted && sim.Wait() == kBadDescriptor, "DDR range validation");
  Stage(sim, fc, fc_layout);
  sim.PutWord(fc_layout.q + 8, uint32_t(-32));
  Require(sim.Start() == kAccepted && sim.Wait() == kBadDescriptor, "shift validation");
  for (const bool malformed : {false, true}) {
    Stage(sim, projection, DefaultLayout(projection));
    sim.inject_read_error = (DefaultLayout(projection).w + 3 * 516) & ~3u;
    sim.malformed_read = malformed;
    Require(sim.Start() == kAccepted && sim.Wait() == kReadError &&
                sim.Status() == kReadError, "AXI read failure not reported/drained");
  }
  sim.inject_read_error.reset();
  sim.malformed_read = false;
  Stage(sim, single_pv, DefaultLayout(single_pv, true, 8));
  sim.inject_write_error = true;
  Require(sim.Start() == kAccepted && sim.Wait() == kWriteError &&
              sim.Status() == kWriteError, "AXI write failure not reported/drained");
  sim.inject_write_error = false;
  for (const int op : {0, 1}) {
    Stage(sim, fc, fc_layout);
    sim.inject_coherence_error = op;
    const int bursts = sim.bursts_read;
    Require(sim.Start() == kAccepted && sim.Wait() == kCoherenceError &&
                sim.Status() == kCoherenceError, "coherence failure not reported");
    Require(op == 1 || sim.bursts_read == bursts, "NPU read DDR after a failed clean");
  }
  const auto recovery = Stage(sim, fc, fc_layout);
  Require(sim.Start() == kAccepted && sim.Wait() == kDone, "restart after errors");
  Check(sim, recovery, "FC restart after errors");
  // A fully zero token tile still needs the bias/epilogue. The tail tile
  // exercises isolated nonzero K positions, including the final K.
  auto sparse_ffn2 = get("ffn2");
  sparse_ffn2.m = 35;
  sparse_ffn2.n = 64;
  sparse_ffn2.x_offset = 128;
  sparse_ffn2.w.resize(sparse_ffn2.n * sparse_ffn2.k);
  sparse_ffn2.original_bias.resize(sparse_ffn2.n);
  sparse_ffn2.x.assign(sparse_ffn2.m * sparse_ffn2.k, -128);
  for (int row = 32; row < sparse_ffn2.m; ++row) {
    const int base = row * sparse_ffn2.k;
    for (int k = row; k < sparse_ffn2.k; k += 97)
      sparse_ffn2.x[base + k] = 50;
    sparse_ffn2.x[base + sparse_ffn2.k - 1] = 127;
  }
  auto sparse_layout = DefaultLayout(sparse_ffn2);
  sparse_layout.x = kDdr + 0x1000;
  sparse_layout.w = kDdr + 0x90003;
  sparse_layout.centered_fc = true;
  Run(sim, sparse_ffn2, sparse_layout, "sparse FFN2, all-zero tile and nonzero tail");

  // Reuse the same mask RAM for a matrix with a different nonzero pattern.
  std::fill(sparse_ffn2.x.begin(), sparse_ffn2.x.end(), -128);
  for (int row = 0; row < 32; ++row) {
    sparse_ffn2.x[row * sparse_ffn2.k + 1] = -10;
    sparse_ffn2.x[row * sparse_ffn2.k + 1024] = 120;
  }
  sim.slow_writes = true;
  Run(sim, sparse_ffn2, sparse_layout, "sparse FFN2, next job with write backpressure");

  std::cout << "B PASS START/STATUS, delayed B and coherence acks, invalid descriptors, "
               "read/write/coherence faults\n";
}
