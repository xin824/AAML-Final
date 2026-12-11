// B/C system test: the CPU-side mock issues the real START/STATUS custom
// instructions; the DDR model answers the NPU's 32-bit AXI bursts with
// random stalls and multiple outstanding transactions; a D-cache model answers
// the NPU's coherence requests. Expected INT8 values come from the TFLM
// reference (fixtures.cc), never from the RTL.
#include "VNPU.h"
#include "fixtures.h"

#include <array>
#include <cstring>
#include <deque>
#include <iostream>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kDdr = 0x60000000;
constexpr uint32_t kDdrSize = 0x100000;
constexpr uint32_t kDesc = kDdr + 0x104;
constexpr uint32_t kLine = 32;

constexpr uint32_t kAccepted = 0, kRejectBusy = 1, kBadArg = 2;
constexpr uint32_t kIdle = 0, kBusy = 1, kDone = 2;
constexpr uint32_t kBadDescriptor = 0x0103, kReadError = 0x0203, kWriteError = 0x0303,
                   kCoherenceError = 0x0403;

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
    dut.M_AXI_AWREADY = Chance(50);
    dut.M_AXI_WREADY = Chance(70);

    // R: the oldest burst, beat by beat; once presented, held until accepted.
    if (!r_presented && !reads_in_flight.empty() && reads_in_flight.front().due <= cycle)
      r_presented = Chance(75);
    if (r_presented) {
      const auto& burst = reads_in_flight.front();
      const uint32_t addr = burst.addr + 4 * std::min(burst.sent, (burst.beats & 0xff) - 1);
      const bool malformed = burst.beats & 0x100;
      const int total = (burst.beats & 0xff) + (malformed ? 1 : 0);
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
      const bool malformed = burst.beats & 0x100;
      const int total = (burst.beats & 0xff) + (malformed ? 1 : 0);
      r_presented = false;
      if (++burst.sent == total) reads_in_flight.pop_front();
    }
    if (dut.M_AXI_ARVALID && dut.M_AXI_ARREADY) {
      const uint32_t addr = dut.M_AXI_ARADDR;
      const int beats = dut.M_AXI_ARLEN + 1;
      Require(cleaned_job == job, "AXI read before the D-cache clean was acknowledged");
      Require(dut.M_AXI_ARSIZE == 2 && dut.M_AXI_ARBURST == 1 && addr % 4 == 0 &&
                  beats <= 16 && addr % 4096 + 4 * beats <= 4096 && addr >= kDdr &&
                  addr + 4 * beats <= kDdr + kDdrSize, "invalid AR");
      bool malformed = false;
      for (int i = 0; i < beats; ++i) {
        ++reads.at((addr + 4 * i - kDdr) / 4);
        if (inject_read_error == addr + 4 * i && malformed_read) malformed = true;
      }
      reads_in_flight.push_back({addr, beats | (malformed ? 0x100 : 0), 0,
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
      uint32_t(f.fc ? 0 : f.x_offset), uint32_t(f.w_offset), uint32_t(f.zero_point),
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
        sim.PutWord(l.q + 12 * c, q.bias);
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
  Run(sim, single_pv, DefaultLayout(single_pv, true, 8),
      "pv_one_row, 8 heads, X batch stride 0");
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
  std::cout << "B PASS START/STATUS, delayed B and coherence acks, invalid descriptors, "
               "read/write/coherence faults\n";
}
