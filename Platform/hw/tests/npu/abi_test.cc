#include "VNPU.h"
#include "fixtures.h"

#include <array>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <vector>

namespace {

constexpr uint32_t kDdr = 0x60000000;
constexpr uint32_t kDesc = kDdr + 0x104;
constexpr uint32_t kX = kDdr + 0xfff;  // Unaligned and crosses 4 KiB.
constexpr uint32_t kW = kDdr + 0x20003;
constexpr uint32_t kQ = kDdr + 0x40004;
constexpr uint32_t kY = kDdr + 0x42001;

constexpr uint32_t kAccepted = 0, kRejectBusy = 1, kBadArg = 2;
constexpr uint32_t kIdle = 0, kBusy = 1, kDone = 2;
constexpr uint32_t kBadDescriptor = 0x0103, kReadError = 0x0203, kWriteError = 0x0303;

void Require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

class Sim {
 public:
  VNPU dut;
  std::vector<uint8_t> ddr = std::vector<uint8_t>(0x80000, 0xa5);
  std::vector<uint8_t> writes = std::vector<uint8_t>(ddr.size());
  std::vector<uint32_t> reads = std::vector<uint32_t>(ddr.size() / 4);
  int cycle = 0;
  int b_responses = 0;
  bool allow_reads = true, allow_b = true;
  bool inject_write_error = false;
  std::optional<uint32_t> inject_read_error;
  bool malformed_read = false;

  Sim() {
    dut.rst_n = 0;
    Tick();
    Tick();
    dut.rst_n = 1;
    Tick();
  }

  void Put(uint32_t addr, uint8_t byte) { ddr.at(addr - kDdr) = byte; }
  void PutWord(uint32_t addr, uint32_t word) {
    for (unsigned b = 0; b < 4; ++b) Put(addr + b, word >> (8 * b));
  }

  void Tick() {
    dut.clk = 0;
    dut.M_AXI_ARREADY = allow_reads && !read && cycle % 7 >= 3;
    // AW and W see different stalls; accept/capture either independently.
    dut.M_AXI_AWREADY = !write_addr && !response && cycle % 7 == 0;
    dut.M_AXI_WREADY = !write_data && !response && cycle % 5 == 1;
    dut.M_AXI_RVALID = read && cycle >= read->due;
    dut.M_AXI_RLAST = !read || read->last;
    dut.M_AXI_RRESP = read && read->error ? 2 : 0;
    dut.M_AXI_RDATA = read ? Word(read->address) : 0;
    dut.M_AXI_BVALID = allow_b && response && cycle >= response->due;
    dut.M_AXI_BRESP = response && response->error ? 2 : 0;
    dut.eval();
    CheckHold(ar_hold, dut.M_AXI_ARVALID, dut.M_AXI_ARREADY, dut.M_AXI_ARADDR);
    CheckHold(aw_hold, dut.M_AXI_AWVALID, dut.M_AXI_AWREADY, dut.M_AXI_AWADDR);
    CheckHold(w_hold, dut.M_AXI_WVALID, dut.M_AXI_WREADY, dut.M_AXI_WDATA,
              (dut.M_AXI_WSTRB << 1) | dut.M_AXI_WLAST);

    if (dut.M_AXI_RVALID && dut.M_AXI_RREADY) {
      if (read->last) read.reset();
      else {
        read->last = true;
        read->due = cycle + 13;
      }
    }
    if (dut.M_AXI_ARVALID && dut.M_AXI_ARREADY) {
      Require(!read && dut.M_AXI_ARLEN == 0 && dut.M_AXI_ARSIZE == 2 &&
                  dut.M_AXI_ARBURST == 1 && dut.M_AXI_ARADDR % 4 == 0, "invalid AR");
      const uint32_t addr = dut.M_AXI_ARADDR;
      ++reads.at((addr - kDdr) / 4);
      const bool fault = inject_read_error == addr;
      read = Read{addr, cycle + 2 + cycle % 5, fault, !fault || !malformed_read};
    }
    if (dut.M_AXI_BVALID && dut.M_AXI_BREADY) {
      response.reset();
      ++b_responses;
    }
    if (dut.M_AXI_AWVALID && dut.M_AXI_AWREADY) {
      Require(!write_addr && dut.M_AXI_AWLEN == 0 && dut.M_AXI_AWSIZE == 2 &&
                  dut.M_AXI_AWBURST == 1 && dut.M_AXI_AWADDR % 4 == 0, "invalid AW");
      write_addr = dut.M_AXI_AWADDR;
    }
    if (dut.M_AXI_WVALID && dut.M_AXI_WREADY) {
      Require(!write_data && dut.M_AXI_WLAST && dut.M_AXI_WSTRB != 0, "invalid W");
      write_data = dut.M_AXI_WDATA;
      strobe = dut.M_AXI_WSTRB;
    }
    if (write_addr && write_data) {
      Require(!response, "overlapping writes");
      response = Response{cycle + 8 + cycle % 7, inject_write_error};
      if (!inject_write_error) {
        for (unsigned b = 0; b < 4; ++b) {
          if (!(strobe & (1 << b))) continue;
          const uint32_t addr = *write_addr + b;
          Put(addr, *write_data >> (8 * b));
          Require(++writes.at(addr - kDdr) == 1, "duplicate DDR output store");
        }
      }
      write_addr.reset();
      write_data.reset();
    }
    dut.clk = 1;
    dut.eval();
    ++cycle;
  }

  // CPU-side mock executes the same custom instruction fields as the real
  // ABI; no calls to this simulator's AXI/DDR internals are needed to poll.
  uint32_t Command(uint32_t funct7, uint32_t rs1 = 0, uint32_t rs2 = 0) {
    dut.funct3_i = 3;
    dut.funct7_i = funct7;
    dut.rs1_i = rs1;
    dut.rs2_i = rs2;
    dut.NPU_start = 1;
    Tick();
    Require(dut.NPU_done, "instruction reply waited for the job");
    const uint32_t result = dut.NPU_out;
    dut.NPU_start = 0;
    Tick();
    Require(!dut.NPU_done, "instruction acknowledgement did not pulse");
    return result;
  }

  uint32_t Start(uint32_t addr = kDesc, uint32_t bytes = 96) { return Command(0, addr, bytes); }
  uint32_t Status() { return Command(1); }

  uint32_t Wait() {
    for (int i = 0; i < 3500; ++i) {
      for (int step = 0; step < 512; ++step) Tick();
      const uint32_t status = Status();
      if (status != kBusy) {
        Require(!read && !response && !write_addr && !write_data,
                "terminal status with AXI traffic pending");
        return status;
      }
    }
    throw std::runtime_error("job timeout");
  }

 private:
  struct Read { uint32_t address; int due; bool error, last; };
  struct Response { int due; bool error; };
  std::optional<Read> read;
  std::optional<Response> response;
  std::optional<uint32_t> write_addr, write_data;
  std::optional<uint64_t> ar_hold, aw_hold, w_hold;
  uint8_t strobe = 0;

  uint32_t Word(uint32_t addr) const {
    uint32_t word = 0;
    for (unsigned b = 0; b < 4; ++b) word |= uint32_t{ddr.at(addr - kDdr + b)} << (8 * b);
    return word;
  }

  static void CheckHold(std::optional<uint64_t>& held, bool valid, bool ready,
                        uint32_t data, uint32_t extra = 0) {
    const uint64_t signal = (uint64_t{extra} << 32) | data;
    Require(!held || (valid && *held == signal), "AXI changed payload under stall");
    held = valid && !ready ? std::optional<uint64_t>{signal} : std::nullopt;
  }
};

struct Job {
  std::vector<uint8_t> expected_ddr, expected_writes;
  int elements;
};

// Act as C Prepare + test driver: put X/W at their actual byte strides, write
// the 12-byte Q records and little-endian 24-word descriptor, leave Y canaries.
Job Stage(Sim& sim, const Fixture& f, bool transposed_w = false, int heads = 1) {
  const uint32_t xs = f.k == 125 && heads > 1 ? 128 : f.k;
  const uint32_t ws = transposed_w ? f.n * heads : f.k + 4;
  const uint32_t ys = f.n * heads;
  const uint32_t wb = transposed_w ? f.n : 0;
  const uint32_t yb = heads > 1 ? f.n : 0;
  const std::array<uint32_t, 24> desc{
      1, static_cast<uint32_t>(transposed_w) | (f.fc ? 2u : 0u),
      kX, kW, kY, kQ,
      uint32_t(f.m), uint32_t(f.n), uint32_t(f.k), uint32_t(heads),
      xs, ws, ys, 0, wb, yb,
      uint32_t(f.fc ? 0 : f.x_offset), uint32_t(f.w_offset), uint32_t(f.zero_point),
      uint32_t(f.clamp_min), uint32_t(f.clamp_max), 0, 0, 0};
  sim.ddr.assign(sim.ddr.size(), 0xa5);
  sim.writes.assign(sim.writes.size(), 0);
  sim.reads.assign(sim.reads.size(), 0);
  for (size_t i = 0; i < desc.size(); ++i) sim.PutWord(kDesc + 4 * i, desc[i]);
  for (int r = 0; r < f.m; ++r) {
    for (int d = 0; d < f.k; ++d) sim.Put(kX + r * xs + d, f.x[r * f.k + d]);
  }

  Job job{{}, std::vector<uint8_t>(sim.ddr.size()), f.m * f.n * heads};
  std::vector<int8_t> y(job.expected_writes.size());
  int distinct_heads = 0;
  std::vector<int8_t> first_y;
  for (int b = 0; b < heads; ++b) {
    auto head = f;
    for (int c = 0; c < f.n; ++c) {
      for (int d = 0; d < f.k; ++d) {
        // Different V for every head; X's batch stride remains zero.
        const int8_t value = f.w[((c + b * 5) % f.n) * f.k + d];
        head.w[c * f.k + d] = value;
        sim.Put(kW + b * wb + (transposed_w ? d * ws + c : c * ws + d), value);
      }
    }
    const auto out = Reference(head);
    if (b == 0) {
      first_y = out.y;
      for (size_t c = 0; c < out.qparams.size(); ++c) {
        const auto& q = out.qparams[c];
        sim.PutWord(kQ + 12 * c, q.bias);
        sim.PutWord(kQ + 12 * c + 4, q.multiplier);
        sim.PutWord(kQ + 12 * c + 8, q.shift);
      }
    } else if (out.y != first_y) {
      ++distinct_heads;
    }
    for (int r = 0; r < f.m; ++r) {
      for (int c = 0; c < f.n; ++c) {
        const size_t index = kY - kDdr + b * yb + r * ys + c;
        job.expected_writes.at(index) = 1;
        y.at(index) = out.y[r * f.n + c];
      }
    }
  }
  Require(distinct_heads == heads - 1, "test data cannot distinguish heads");
  job.expected_ddr = sim.ddr;
  for (size_t i = 0; i < y.size(); ++i) {
    if (job.expected_writes[i]) job.expected_ddr[i] = y[i];
  }
  return job;
}

void CheckResult(const Sim& sim, const Job& job, const std::string& name) {
  for (size_t i = 0; i < sim.ddr.size(); ++i) {
    if (sim.ddr[i] != job.expected_ddr[i] || sim.writes[i] != job.expected_writes[i]) {
      std::cerr << name << ": DDR mismatch at 0x" << std::hex << kDdr + i << std::dec
                << " RTL byte/writes " << +sim.ddr[i] << '/' << +sim.writes[i]
                << ", expected " << +job.expected_ddr[i] << '/'
                << +job.expected_writes[i] << '\n';
      throw std::runtime_error("DDR data or write footprint mismatch");
    }
  }
  std::cout << "B/C PASS " << name << ": " << job.elements
            << " INT8 bytes, one write each, canaries unchanged\n";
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
  const auto& qk = get("qk");
  const auto& pv = get("pv");
  const auto& single_pv = get("pv_one_row");
  Sim sim;
  const auto fc_job = Stage(sim, fc);
  Require(sim.Status() == kIdle, "reset status");
  Require(sim.Start(kDesc + 1) == kBadArg && sim.Start(kDesc, 92) == kBadArg &&
              sim.Start(kDdr - 4) == kBadArg && sim.Status() == kIdle, "START argument checks");

  sim.allow_reads = false;
  sim.allow_b = false;
  Require(sim.Start() == kAccepted && sim.Status() == kBusy, "immediate ACCEPTED");
  Require(sim.Start(kDesc + 4) == kRejectBusy, "busy did not reject second START");
  sim.allow_reads = true;
  // No STATUS during load and compute. Hold the first AXI B response itself.
  for (int i = 0; i < 20000; ++i) sim.Tick();
  Require(sim.writes[kY - kDdr] == 1 && sim.Status() == kBusy && sim.b_responses == 0,
          "work depended on polling or DONE preceded B response");
  sim.allow_b = true;
  for (int i = 0; i < 64 && sim.b_responses == 0; ++i) sim.Tick();
  Require(sim.b_responses == 1, "first B response was not accepted");
  sim.allow_b = false;
  for (int i = 0; i < 64; ++i) sim.Tick();
  Require(sim.writes[kY - kDdr + 1] == 1 && sim.Status() == kBusy &&
              sim.b_responses == 1, "DONE preceded the final B response");
  sim.allow_b = true;
  Require(sim.Wait() == kDone && sim.Status() == kDone && sim.Start(kDesc, 95) == kBadArg &&
              sim.Status() == kDone, "DONE not retained");
  CheckResult(sim, fc_job, fc.name);

  const auto projection_job = Stage(sim, projection);
  Require(sim.Start() == kAccepted && sim.Wait() == kDone, "projection prefix job status");
  CheckResult(sim, projection_job, projection.name);

  const auto qk_job = Stage(sim, qk);
  Require(sim.Start() == kAccepted && sim.Wait() == kDone, "QK job status");
  CheckResult(sim, qk_job, qk.name);
  for (int c = 0; c < qk.n; ++c) {
    const uint32_t begin = (kW + c * (qk.k + 4)) & ~3u;
    const uint32_t end = (kW + c * (qk.k + 4) + qk.k - 1) & ~3u;
    for (uint32_t addr = begin; addr <= end; addr += 4) {
      Require(sim.reads[(addr - kDdr) / 4] == 1, "W slab was not reused across stripes");
    }
  }
  std::cout << "B PASS W slab/stripe reuse verified by AXI read counts\n";

  for (const auto* f : {&pv, &single_pv}) {
    const int heads = f->m == 1 ? 8 : 1;
    const auto job = Stage(sim, *f, true, heads);
    Require(sim.Start() == kAccepted && sim.Wait() == kDone, "PV job status");
    CheckResult(sim, job, heads == 8 ? "pv_one_row, 8 interleaved heads" : f->name);
  }

  Stage(sim, fc);
  sim.PutWord(kDesc, 2); // Unsupported descriptor version, discovered over AXI.
  Require(sim.Start() == kAccepted && sim.Wait() == kBadDescriptor &&
              sim.Status() == kBadDescriptor && sim.writes[kY - kDdr] == 0 &&
              sim.reads[((kW & ~3u) - kDdr) / 4] == 0, "descriptor error/status");

  Stage(sim, fc);
  sim.PutWord(kDesc + 12 * 4, 1); // Y row stride less than N.
  Require(sim.Start() == kAccepted && sim.Wait() == kBadDescriptor, "stride validation");
  Stage(sim, projection);
  sim.PutWord(kDesc + 10 * 4, 0xffffffff); // Multiplication would wrap in 32 bits.
  Require(sim.Start() == kAccepted && sim.Wait() == kBadDescriptor, "DDR range validation");
  Stage(sim, fc);
  sim.PutWord(kQ + 8, uint32_t(-32));
  Require(sim.Start() == kAccepted && sim.Wait() == kBadDescriptor, "shift validation");

  for (const bool malformed : {false, true}) {
    Stage(sim, fc);
    sim.inject_read_error = kW & ~3u;
    sim.malformed_read = malformed;
    Require(sim.Start() == kAccepted && sim.Wait() == kReadError &&
                sim.Status() == kReadError, "AXI read failure not reported/drained");
  }
  sim.inject_read_error.reset();

  Stage(sim, single_pv, true, 8);
  sim.inject_write_error = true;
  Require(sim.Start() == kAccepted && sim.Wait() == kWriteError &&
              sim.Status() == kWriteError, "AXI write failure not reported/drained");
  sim.inject_write_error = false;
  const auto recovery = Stage(sim, fc);
  Require(sim.Start() == kAccepted && sim.Wait() == kDone, "restart after error");
  CheckResult(sim, recovery, "FC restart after errors");
  std::cout << "B/C PASS START/STATUS, delayed B, invalid descriptors, read/write faults\n";
}
