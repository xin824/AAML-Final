// Random-program test of the CPU core (CPU.v: frontend, pipeline, D-cache and
// its NPU coherence port). Each seed generates an RV32IM program that mixes
// back-to-back loads/stores (hits, misses, misaligned), load-use and store-load
// pairs, MUL/DIV, branches, loops, calls/returns, uncached accesses, fence.i
// and NPU instructions. The core runs it against a memory with random latency
// while NPU coherence walks arrive at random times; a small instruction-set
// simulator runs the same program. Registers (stored by the program), all of
// memory, the exact sequence of uncached accesses and the exact sequence of NPU
// instructions must match (an NPU instruction may overtake an earlier load or
// store that is still in flight, so the two sequences are separate).
#include "VCPU.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kRam = 0x60000000, kRamSize = 0x200000;
constexpr uint32_t kData = kRam + 0x100000, kDataSize = 0x80000;  // 512 KiB
constexpr uint32_t kMmio = 0x40000000, kHalt = kMmio + 0x7f0;

uint32_t Hash(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t v = a * 2654435761u ^ (b + 0x9e3779b9u) * 2246822519u ^ c * 3266489917u;
  v ^= v >> 15;
  return v * 668265263u ^ v >> 13;
}

using Log = std::vector<std::array<uint32_t, 4>>;  // write?/funct7, address/rs1, data/rs2, value

// ------------------------------------------------------------- program
struct Program {
  std::vector<uint32_t> code;
};

uint32_t R(int f7, int rs2, int rs1, int f3, int rd, int op) {
  return uint32_t(f7) << 25 | rs2 << 20 | rs1 << 15 | f3 << 12 | rd << 7 | op;
}
uint32_t I(int imm, int rs1, int f3, int rd, int op) {
  return uint32_t(imm & 0xfff) << 20 | rs1 << 15 | f3 << 12 | rd << 7 | op;
}
uint32_t S(int imm, int rs2, int rs1, int f3) {
  return uint32_t(imm >> 5 & 0x7f) << 25 | rs2 << 20 | rs1 << 15 | f3 << 12 | (imm & 31) << 7 | 0x23;
}
uint32_t B(int imm, int rs2, int rs1, int f3) {
  return uint32_t(imm >> 12 & 1) << 31 | (imm >> 5 & 0x3f) << 25 | rs2 << 20 | rs1 << 15 |
         f3 << 12 | (imm >> 1 & 15) << 8 | (imm >> 11 & 1) << 7 | 0x63;
}
uint32_t U(uint32_t imm, int rd, int op) { return (imm & 0xfffff000u) | rd << 7 | op; }
uint32_t J(int imm, int rd) {
  return uint32_t(imm >> 20 & 1) << 31 | (imm >> 1 & 0x3ff) << 21 | (imm >> 11 & 1) << 20 |
         (imm >> 12 & 0xff) << 12 | rd << 7 | 0x6f;
}

// Register use: x1 link; x2, x3 fixed data pointers; x4 moving data pointer;
// x28 jump target; x29 saved link; x30 uncached base; x31 loop counter; the
// rest are free for random results.
class Generator {
 public:
  explicit Generator(uint32_t seed) : rng(seed) {}
  Program Make(int length) {
    Li(2, kData + 0x1000);
    Li(3, kData + 0x40800);
    Li(4, kData + 0x2000);
    Li(30, kMmio);
    for (int r = 5; r < 30; ++r) Li(r, Word());
    Li(31, 0);
    // Functions first (jumped over), so that calls go backwards.
    const size_t skip = Emit(0);
    for (int f = 0; f < 4; ++f) {
      functions.push_back(code.size());
      const bool nested = f == 3;
      if (nested) Emit(I(0, 1, 0, 29, 0x13));  // mv x29, ra
      const int n = 1 + Pick(8);
      for (int i = 0; i < n; ++i) Simple();
      if (nested) {
        Call(functions[Pick(3)]);
        Emit(I(0, 29, 0, 1, 0x13));            // mv ra, x29
      }
      Emit(I(0, 1, 0, 0, 0x67));               // ret
    }
    // A return with a nonzero offset, jalr x0, 4(ra): it skips the
    // instruction after its call. The RAS predicts it as a return, but the
    // core trusts the prediction only for offset 0, so EX must redirect.
    skip_function = code.size();
    for (int i = 0, n = 1 + Pick(4); i < n; ++i) Simple();
    Emit(I(4, 1, 0, 0, 0x67));
    code[skip] = J(int(code.size() - skip) * 4, 0);
    while (int(code.size()) < length) Step();
    // Epilogue: registers to memory, D-cache to DRAM, halt.
    for (int r = 1; r < 32; ++r) Emit(S(1024 + 4 * r, r, 2, 2));
    Emit(0x0000100f);                          // fence.i
    Emit(S(kHalt - kMmio, 0, 30, 2));
    Emit(J(0, 0));
    return {code};
  }

 private:
  std::mt19937 rng;
  std::vector<uint32_t> code;
  std::vector<size_t> functions;
  size_t skip_function = 0;

  uint32_t Word() { return rng(); }
  int Pick(int n) { return int(rng() % uint32_t(n)); }
  size_t Emit(uint32_t w) {
    code.push_back(w);
    return code.size() - 1;
  }
  int Free() { return 5 + Pick(23); }                    // x5..x27
  int Src() { return Pick(8) == 0 ? Pick(32) : Free(); }  // any register can be read
  void Li(int rd, uint32_t v) {
    Emit(U(v + 0x800, rd, 0x37));
    Emit(I(int(v & 0xfff), rd, 0, rd, 0x13));
  }
  void Call(size_t target) { Emit(J(int(target - code.size()) * 4, 1)); }

  int Offset(int bytes) {
    // Few distinct offsets: repeated addresses, same line, same set.
    const int base = Pick(4) == 0 ? Pick(4000) - 2000 : (Pick(6) - 3) * 36;
    return Pick(6) == 0 ? base : base & ~(bytes - 1);
  }
  void Mem() {
    static const int kLoads[] = {0, 1, 2, 4, 5};
    const int ptr = 2 + Pick(3);
    if (Pick(2)) {
      const int f3 = kLoads[Pick(5)];
      Emit(I(Offset(1 << (f3 & 3)), ptr, f3, Pick(20) == 0 ? 0 : Free(), 0x03));
    } else {
      const int f3 = Pick(3);
      Emit(S(Offset(1 << f3), Src(), ptr, f3));
    }
  }
  void Alu() {
    const int rd = Free();
    switch (Pick(4)) {
      case 0: Emit(R(Pick(2) ? 0 : 0x20, Src(), Src(), Pick(2) ? 0 : 5, rd, 0x33)); break;
      case 1: Emit(R(0, Src(), Src(), Pick(8), rd, 0x33)); break;
      case 2: {
        const int f3 = Pick(8);
        const int imm = f3 == 1 ? Pick(32) : f3 == 5 ? Pick(32) | (Pick(2) ? 0x400 : 0)
                                                      : Pick(4096);
        Emit(I(imm, Src(), f3, rd, 0x13));
        break;
      }
      default: Emit(U(Word(), rd, Pick(2) ? 0x37 : 0x17));
    }
  }
  void Simple() {  // straight-line, safe inside loops and functions
    const int p = Pick(100);
    if (p < 52) Mem();
    else if (p < 84) Alu();
    else if (p < 92) Emit(R(1, Src(), Src(), Pick(8), Free(), 0x33));  // MUL/DIV
    else if (p < 95) Emit(R(Pick(2), Src(), Src(), 3, Free(), 0x0b));  // NPU instruction
    else if (p < 97) Emit(Pick(2) ? I(4 * Pick(64), 30, 2, Free(), 0x03)
                                  : S(4 * Pick(64), Src(), 30, 2));    // uncached
    else MovePointer();
  }
  void MovePointer() {
    // x4 = data + guard + (random 18-bit offset), from a register or a load.
    int from = Free();
    if (Pick(2)) Emit(I(Offset(4), 2, 2, from, 0x03));
    Emit(I(14, from, 1, 4, 0x13));   // slli x4, from, 14
    Emit(I(14, 4, 5, 4, 0x13));      // srli x4, x4, 14
    if (Pick(2)) {                   // keep it word aligned half of the time
      Emit(I(2, 4, 5, 4, 0x13));
      Emit(I(2, 4, 1, 4, 0x13));
    }
    Emit(R(0, 2, 4, 0, 4, 0x33));    // add x4, x4, x2
  }
  void Branch(int body) {
    static const int kF3[] = {0, 1, 4, 5, 6, 7};
    const size_t at = Emit(0);
    const int f3 = kF3[Pick(6)], a = Src(), b = Src();
    for (int i = 0; i < body; ++i) Simple();
    code[at] = B(int(code.size() - at) * 4, b, a, f3);
  }
  void Step() {
    const int p = Pick(100);
    if (p < 66) Simple();
    else if (p < 80) Branch(1 + Pick(5));
    else if (p < 84) {                                     // loop
      Emit(I(2 + Pick(5), 0, 0, 31, 0x13));
      const size_t top = code.size();
      const int body = 2 + Pick(10);
      for (int i = 0; i < body; ++i) Pick(6) ? Simple() : Branch(1 + Pick(3));
      Emit(I(-1, 31, 0, 31, 0x13));
      Emit(B(int(top - code.size()) * 4, 0, 31, 1));
    } else if (p < 90) {
      if (Pick(4)) {
        Call(functions[Pick(4)]);
      } else {                                             // returns past the addi
        Call(skip_function);
        const int r = Free();
        Emit(I(1, r, 0, r, 0x13));
      }
    }
    else if (p < 93) {                                     // jal over a few instructions
      const size_t at = Emit(0);
      for (int i = 0, n = 1 + Pick(4); i < n; ++i) Simple();
      code[at] = J(int(code.size() - at) * 4, 0);
    } else if (p < 95) {                                   // indirect jump
      Emit(U(0, 28, 0x17));
      const size_t at = Emit(0);
      Emit(I(0, 28, 0, 0, 0x67));
      const int n = 1 + Pick(4);
      for (int i = 0; i < n; ++i) Simple();
      code[at] = I(int(code.size() - at + 1) * 4, 28, 0, 28, 0x13);
    } else if (p < 96) Emit(0x0000100f);                   // fence.i
    else for (int i = 0; i < 6; ++i) Mem();                // a burst of memory ops
  }
};

// ------------------------------------------------------------- reference
struct Iss {
  std::vector<uint8_t> ram;
  Log log, npu;
  uint32_t x[32] = {0, kRam}, pc = kRam;  // as the boot ROM leaves them
  long instructions = 0;
  bool halted = false;

  uint32_t Load(uint32_t a, int bytes) {
    uint32_t v = 0;
    for (int i = 0; i < bytes; ++i) v |= uint32_t(ram.at(a + i - kRam)) << (8 * i);
    return v;
  }
  void Step() {
    const uint32_t w = Load(pc, 4), a = x[w >> 15 & 31], b = x[w >> 20 & 31];
    const int f3 = w >> 12 & 7, rd = w >> 7 & 31, f7 = w >> 25;
    const int32_t imm_i = int32_t(w) >> 20;
    uint32_t next = pc + 4, v = 0;
    bool wr = true;
    ++instructions;
    switch (w & 0x7f) {
      case 0x37: v = w & 0xfffff000u; break;
      case 0x17: v = pc + (w & 0xfffff000u); break;
      case 0x6f:
        v = next;
        next = pc + (int32_t(w & 0x80000000u) >> 11 | (w & 0xff000) | (w >> 9 & 0x800) | (w >> 20 & 0x7fe));
        break;
      case 0x67: v = next; next = (a + imm_i) & ~1u; break;
      case 0x63: {
        const int32_t sa = int32_t(a), sb = int32_t(b);
        const bool t = f3 == 0 ? a == b : f3 == 1 ? a != b : f3 == 4 ? sa < sb
                       : f3 == 5 ? sa >= sb : f3 == 6 ? a < b : a >= b;
        if (t) next = pc + (int32_t(w & 0x80000000u) >> 19 | (w << 4 & 0x800) | (w >> 20 & 0x7e0) | (w >> 7 & 0x1e));
        wr = false;
        break;
      }
      case 0x03: {
        const uint32_t at = a + imm_i;
        if (at < kRam) {
          v = Hash(at, uint32_t(log.size()), 1);
          log.push_back({0, at, 0, v});
        } else {
          v = Load(at, 1 << (f3 & 3));
          if (f3 == 0) v = uint32_t(int32_t(int8_t(v)));
          if (f3 == 1) v = uint32_t(int32_t(int16_t(v)));
        }
        break;
      }
      case 0x23: {
        const uint32_t at = a + (int32_t(w & 0xfe000000u) >> 20 | (w >> 7 & 31));
        if (at < kRam) {
          if (at == kHalt) halted = true;
          else log.push_back({1, at, b, 0});
        } else {
          for (int i = 0; i < 1 << f3; ++i) ram.at(at + i - kRam) = uint8_t(b >> (8 * i));
        }
        wr = false;
        break;
      }
      case 0x13:
      case 0x33: {
        const bool reg = (w & 0x7f) == 0x33;
        const uint32_t c = reg ? b : uint32_t(imm_i);
        if (reg && f7 == 1) {
          const int64_t sa = int32_t(a), sb = int32_t(b);
          const bool over = a == 0x80000000u && b == 0xffffffffu;
          switch (f3) {
            case 0: v = a * b; break;
            case 1: v = uint32_t(uint64_t(sa * sb) >> 32); break;
            case 2: v = uint32_t(uint64_t(sa * int64_t(uint64_t(b))) >> 32); break;
            case 3: v = uint32_t(uint64_t(a) * b >> 32); break;
            case 4: v = b == 0 ? ~0u : over ? a : uint32_t(int32_t(a) / int32_t(b)); break;
            case 5: v = b == 0 ? ~0u : a / b; break;
            case 6: v = b == 0 ? a : over ? 0 : uint32_t(int32_t(a) % int32_t(b)); break;
            default: v = b == 0 ? a : a % b;
          }
          break;
        }
        switch (f3) {
          case 0: v = reg && (f7 & 0x20) ? a - c : a + c; break;
          case 1: v = a << (c & 31); break;
          case 2: v = int32_t(a) < int32_t(c); break;
          case 3: v = a < c; break;
          case 4: v = a ^ c; break;
          case 5: v = (f7 & 0x20) ? uint32_t(int32_t(a) >> (c & 31)) : a >> (c & 31); break;
          case 6: v = a | c; break;
          default: v = a & c;
        }
        break;
      }
      case 0x0b:
        v = Hash(a, b, uint32_t(npu.size()) * 4 + 2 + f7);
        npu.push_back({uint32_t(f7), a, b, v});
        break;
      case 0x0f: wr = false; break;
      default: throw std::runtime_error("ISS: bad instruction");
    }
    if (wr && rd) x[rd] = v;
    pc = next;
  }
};

// ------------------------------------------------------------- core under test
class Core {
 public:
  Core(const std::vector<uint8_t>& image, uint32_t seed) : ram(image), rng(seed) {
    slow = Pick(3) * 12;
    dut.clk = 0;
    dut.rst_n = 0;
    dut.eval();
    for (int i = 0; i < 5; ++i) Tick();
    dut.rst_n = 1;
  }
  std::vector<uint8_t> ram;
  Log log, npu;
  long cycles = 0, walks = 0;
  bool halted = false;

  void Tick() {
    dut.clk = 0;
    Drive();
    dut.eval();
    const bool i_req = dut.ibus_req_rm && dut.ibus_rm_rdy, i_done = dut.ibus_rm_complete;
    const uint32_t i_addr = dut.ibus_rm_addr & ~31u;
    const bool d_rd = dut.dbus_rm_vld && dut.dbus_rm_rdy, d_done = dut.dbus_rm_complete;
    const bool d_wr = dut.dbus_wm_vld && dut.dbus_wm_rdy, w_done = dut.dbus_wm_complete;
    const uint32_t d_addr = dut.dbus_rm_addr & ~31u;
    uint8_t line[32];
    std::memcpy(line, &dut.dbus_wm_data, 32);
    const bool aw = dut.m_axi_lite_awvalid && dut.m_axi_lite_awready;
    const bool w = dut.m_axi_lite_wvalid && dut.m_axi_lite_wready;
    const bool b = dut.m_axi_lite_bvalid && dut.m_axi_lite_bready;
    const bool ar = dut.m_axi_lite_arvalid && dut.m_axi_lite_arready;
    const bool r = dut.m_axi_lite_rvalid && dut.m_axi_lite_rready;
    const uint32_t awaddr = dut.m_axi_lite_awaddr, wdata = dut.m_axi_lite_wdata,
                   araddr = dut.m_axi_lite_araddr;
    const bool npu_start = dut.npu_start, npu_done = dut.npu_done;
    const uint32_t rs1 = dut.npu_rs1, rs2 = dut.npu_rs2, f7 = dut.npu_funct7 & 127;
    const bool ack = dut.npu_coh_ack;
    dut.clk = 1;
    dut.eval();
    ++cycles;
    if (!dut.rst_n) return;

    if (i_done) i_pending = false;
    if (i_req) { i_pending = true; i_line = i_addr; i_wait = Latency(); }
    if (d_done) d_pending = false;
    if (d_rd) { d_pending = true; d_line = d_addr; d_wait = Latency(); }
    if (w_done) w_pending = false;
    if (d_wr) {
      w_pending = true;
      w_wait = Latency();
      for (int i = 0; i < 32; ++i) ram.at(d_addr + i - kRam) = line[i];
    }
    if (aw) { aw_seen = true; aw_at = awaddr; }
    if (w) { w_seen = true; w_value = wdata; }
    if (b) b_wait = -1;
    if (aw_seen && w_seen) {
      aw_seen = w_seen = false;
      b_wait = Pick(6);
      if (aw_at == kHalt) halted = true;
      else log.push_back({1, aw_at, w_value, 0});
    }
    if (r) r_wait = -1;
    if (ar) {
      r_value = Hash(araddr, uint32_t(log.size()), 1);
      log.push_back({0, araddr, 0, r_value});
      r_wait = Pick(6);
    }
    if (npu_done) npu_wait = -1;
    if (npu_start) {
      npu_value = Hash(rs1, rs2, uint32_t(npu.size()) * 4 + 2 + f7);
      npu.push_back({f7, rs1, rs2, npu_value});
      npu_wait = Pick(8);
    }
    // NPU coherence walks: level request until the one-cycle acknowledgement.
    if (ack) { coh = false; coh_gap = Pick(3000); ++walks; }
    else if (!coh && --coh_gap < 0) {
      coh = true;
      coh_op = Pick(4) != 0;        // mostly range flushes, sometimes clean-all
      coh_lo = kData + uint32_t(Pick(kDataSize));
      coh_hi = std::min(coh_lo + uint32_t(Pick(0x4000)), kData + kDataSize - 1);
    }
  }

 private:
  VCPU dut;
  std::mt19937 rng;
  int slow;
  bool i_pending = false, d_pending = false, w_pending = false;
  int i_wait = 0, d_wait = 0, w_wait = 0, b_wait = -1, r_wait = -1, npu_wait = -1;
  uint32_t i_line = 0, d_line = 0, aw_at = 0, w_value = 0, r_value = 0, npu_value = 0;
  bool aw_seen = false, w_seen = false, coh = false, coh_op = false;
  int coh_gap = 500;
  uint32_t coh_lo = 0, coh_hi = 0;

  int Pick(int n) { return int(rng() % uint32_t(n)); }
  int Latency() { return 1 + Pick(4) + (slow ? Pick(slow) : 0); }

  void Drive() {
    const auto line = [&](auto& port, uint32_t at) { std::memcpy(&port, &ram.at(at - kRam), 32); };
    dut.ibus_rm_rdy = !i_pending && Pick(4) != 0;
    dut.ibus_rm_complete = dut.ibus_rm_success = i_pending && --i_wait <= 0;
    if (i_pending) line(dut.ibus_rm_data, i_line);
    dut.dbus_rm_rdy = !d_pending && Pick(4) != 0;
    dut.dbus_rm_complete = dut.dbus_rm_success = d_pending && --d_wait <= 0;
    if (d_pending) line(dut.dbus_rm_data, d_line);
    dut.dbus_wm_rdy = !w_pending && Pick(4) != 0;
    dut.dbus_wm_complete = dut.dbus_wm_success = w_pending && --w_wait <= 0;
    dut.m_axi_lite_awready = Pick(2);
    dut.m_axi_lite_wready = Pick(2);
    dut.m_axi_lite_bvalid = b_wait >= 0 && (b_wait == 0 || --b_wait == 0);
    dut.m_axi_lite_bresp = 0;
    dut.m_axi_lite_arready = Pick(2);
    dut.m_axi_lite_rvalid = r_wait >= 0 && (r_wait == 0 || --r_wait == 0);
    dut.m_axi_lite_rdata = r_value;
    dut.m_axi_lite_rresp = 0;
    dut.npu_done = npu_wait >= 0 && (npu_wait == 0 || --npu_wait == 0);
    dut.npu_out = npu_value;
    dut.npu_coh_req = coh;
    dut.npu_coh_op = coh_op;
    dut.npu_coh_lo = coh_lo;
    dut.npu_coh_hi = coh_hi;
  }
};

void Compare(const Iss& iss, const Core& core, uint32_t seed) {
  const auto fail = [&](const std::string& what) {
    throw std::runtime_error("seed " + std::to_string(seed) + ": " + what);
  };
  if (iss.log != core.log) fail("uncached accesses differ");
  if (iss.npu != core.npu) fail("NPU instructions differ");
  for (int r = 1; r < 32; ++r) {
    uint32_t want = 0, got = 0;
    const uint32_t at = kData + 0x1000 + 1024 + 4 * r - kRam;
    std::memcpy(&want, &iss.ram[at], 4);
    std::memcpy(&got, &core.ram[at], 4);
    if (want != got) {
      char text[96];
      std::snprintf(text, sizeof text, "x%d = %08x, expected %08x", r, got, want);
      fail(text);
    }
  }
  if (iss.ram != core.ram) fail("memory differs");
}

}  // namespace

int main(int argc, char** argv) {
  const int first = argc > 1 ? std::atoi(argv[1]) : 1;
  const int count = argc > 2 ? std::atoi(argv[2]) : 300;
  long instructions = 0, cycles = 0, walks = 0;
  for (int seed = first; seed < first + count; ++seed) {
    const Program program = Generator(uint32_t(seed)).Make(1000 + seed % 7 * 800);
    Iss iss;
    iss.ram.resize(kRamSize);
    std::mt19937 fill(uint32_t(seed) ^ 0xabcdu);
    for (auto& byte : iss.ram) byte = uint8_t(fill());
    std::memcpy(iss.ram.data(), program.code.data(), program.code.size() * 4);
    Core core(iss.ram, uint32_t(seed) * 77);
    while (!iss.halted) iss.Step();
    while (!core.halted) {
      core.Tick();
      if (core.cycles > 400 * iss.instructions + 100000) {
        std::printf("FAIL seed %d: the core hangs\n", seed);
        return 1;
      }
    }
    try {
      Compare(iss, core, uint32_t(seed));
    } catch (const std::exception& e) {
      std::printf("FAIL %s\n", e.what());
      return 1;
    }
    instructions += iss.instructions;
    cycles += core.cycles;
    walks += core.walks;
  }
  std::printf("CPU PASS %d random programs: %ld instructions, CPI %.2f, %ld NPU cache walks\n",
              count, instructions, double(cycles) / double(instructions), walks);
}
