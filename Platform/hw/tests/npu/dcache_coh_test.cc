// B: CPU-side coherence test. Random CPU traffic (loads, partial stores,
// cbo.clean/cbo.flush, fence.i, evictions) runs through dcache_npu_arb +
// dcache_pro while an NPU model issues the v1 job sequence:
//   clean all -> NPU writes Y straight to DDR -> write back + invalidate Y.
// The CPU side behaves like MEM.v/lsu.v: loads/stores are one-cycle pulses;
// CBOs are levels held until two cycles after their response. NPU requests
// rise at random cycles, and in a directed loop exactly while a completed
// CBO is still held.
// Checks: every CPU load returns the latest architectural value (also for
// requests replayed after an NPU walk); every response belongs to an
// outstanding access; after the clean ack DDR equals the architectural
// memory everywhere; after the invalidate ack the CPU reads the NPU's Y and
// the bytes sharing Y's lines; NPU walk completions never reach the CPU.
#include "Vdcache_coh_top.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kBase = 0x60000000;
constexpr uint32_t kSize = 384 * 1024;  // 3x the 128 KiB cache: evictions.

void Require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

class Bench {
 public:
  Vdcache_coh_top dut;
  std::vector<uint8_t> ddr = std::vector<uint8_t>(kSize);
  std::vector<uint8_t> ref = std::vector<uint8_t>(kSize);  // Architectural memory.
  std::mt19937 rng{2026};
  long cycle = 0;
  int loads = 0, stores = 0, cbos = 0, replays_seen = 0, walks[2] = {0, 0};

  Bench() {
    for (uint32_t i = 0; i < kSize; ++i) ddr[i] = ref[i] = uint8_t(rng());
    dut.rst_n = 0;
    Tick();
    Tick();
    dut.rst_n = 1;
    Tick();
  }

  bool Chance(int percent) { return int(rng() % 100) < percent; }

  struct Response {
    bool valid;
    uint32_t data;
  };

  // One clock. Any D-cache response must belong to an outstanding access.
  Response Tick() {
    dut.clk = 0;
    DriveMemory();
    dut.eval();
    const Response r{bool(dut.cpu_vld), dut.cpu_rdata};
    Require(!r.valid || awaiting_response, "stray D-cache response");
    Require(!npu_walk_running || !dut.cpu_clean_done, "NPU walk completion reached the CPU");
    SampleMemory();
    dut.clk = 1;
    dut.eval();
    ++cycle;
    return r;
  }

  // ---- CPU side, timed like MEM.v/lsu.v. kind: 'r' load, 'w' store,
  // 'c' cbo.clean, 'f' cbo.flush. EX dispatches the access at cycle 0 and MEM
  // is busy from then on. The request reaches the cache `delay` cycles later:
  // 1 on the fast path, more on the slow path (CBOs, misaligned accesses).
  // Address/data/mask are held until the response. MEM stays busy through
  // the response cycle, one more cycle on the slow path. A CBO request stays
  // high two cycles after its response, as lsu.v/mmu.v hold it.
  // npu_at >= 0: the NPU's clean request rises that many cycles after the
  // dispatch, i.e. START right behind this access. raise_on_response: it
  // rises on the response cycle instead (a CBO still held).
  std::optional<uint32_t> CpuAccess(char kind, uint32_t addr, uint32_t data = 0,
                                    uint8_t mask = 0xf, bool raise_on_response = false,
                                    int npu_at = -1, int delay = -1) {
    const bool cbo = kind == 'c' || kind == 'f';
    if (delay < 0) delay = cbo ? 2 : 1;
    const bool slow = cbo || delay > 1;
    if (npu_walk_running) ++replays_seen;
    awaiting_response = true;
    dut.cpu_mem_busy = 1;
    int c = 0;
    for (; c < delay; ++c) {
      if (npu_at == c) NpuRequest(0, 0, 0, 0);
      Tick();
    }
    dut.cpu_addr = addr;
    dut.cpu_wdata = data;
    dut.cpu_mask = kind == 'r' ? 0xf : kind == 'w' ? mask : 0;
    dut.cpu_rd = kind == 'r';
    dut.cpu_wr = kind == 'w';
    dut.cpu_writeback = kind == 'c';
    dut.cpu_flush = kind == 'f';
    std::optional<uint32_t> result;
    for (long waited = 0;; ++waited, ++c) {
      Require(waited < 200000, "CPU access never completed");
      if (npu_at == c) NpuRequest(0, 0, 0, 0);
      const auto r = Tick();
      dut.cpu_rd = dut.cpu_wr = 0;  // Load/store requests are single pulses.
      if (r.valid) {
        awaiting_response = false;
        if (kind == 'r') result = r.data;
        break;
      }
    }
    if (cbo && raise_on_response) NpuRequest(0, 0, 0, 0);
    if (slow) Tick();  // lsu.v reports completion a cycle after the cache.
    dut.cpu_mem_busy = 0;
    if (cbo) {
      Tick();
      dut.cpu_writeback = dut.cpu_flush = 0;
      Tick();  // lsu.v drops the request for at least a cycle between CBOs.
      ++cbos;
    }
    return result;
  }

  void CpuFence() {
    dut.cpu_clean_all = 1;
    for (long waited = 0;; ++waited) {
      Require(waited < 200000, "fence.i walk never completed");
      dut.clk = 0;
      DriveMemory();
      dut.eval();
      const bool done = dut.cpu_clean_done;
      Require(!dut.cpu_vld, "stray D-cache response during fence.i");
      SampleMemory();
      dut.clk = 1;
      dut.eval();
      ++cycle;
      if (done) break;
    }
    dut.cpu_clean_all = 0;
    for (uint32_t i = 0; i < kSize; ++i)
      Require(ddr[i] == ref[i], "fence.i walk left dirty data in the cache");
  }

  // ---- NPU model: the request rises at a chosen cycle and stays high until
  // the ack pulse.
  bool npu_walk_running = false, npu_acked = false;
  int npu_op = 0;
  uint32_t npu_lo = 0, npu_hi = 0;
  long npu_raise_at = -1;

  void NpuRequest(int op, uint32_t lo, uint32_t hi, int delay) {
    npu_walk_running = true;
    npu_acked = false;
    npu_op = op;
    npu_lo = lo;
    npu_hi = hi;
    npu_raise_at = cycle + delay;
    dut.npu_op = op;
    dut.npu_lo = lo;
    dut.npu_hi = hi;
  }

  uint32_t Load(uint32_t addr) {
    uint32_t v = 0;
    for (int b = 0; b < 4; ++b) v |= uint32_t{ref[addr - kBase + b]} << (8 * b);
    return v;
  }

  bool InY(uint32_t addr, uint32_t lo, uint32_t hi) const {
    const uint32_t line = addr & ~31u;
    return line <= hi && line + 31 >= lo;
  }

  // Lines holding a Y byte: the CPU leaves them alone from START to DONE.
  // Gap lines inside Y's bounding range (strided Y) stay usable.
  std::vector<bool> y_line = std::vector<bool>(kSize / 32);
  uint32_t focus_lo = 0, focus_hi = 0;

  uint32_t RandomAddress(bool job_running) {
    uint32_t addr;
    do {
      // Mostly a hot 160 KiB window (hits + conflicts), sometimes anywhere,
      // and during a job often the gap lines between Y's rows.
      if (job_running && Chance(40)) {
        addr = focus_lo + (rng() % (focus_hi - focus_lo + 1));
      } else {
        const uint32_t span = Chance(80) ? 160 * 1024 : kSize;
        addr = kBase + rng() % span;
      }
      addr = std::min(addr, kBase + kSize - 4) / 4 * 4;
    } while (job_running && y_line[(addr - kBase) / 32]);
    return addr;
  }

  void RandomCpuOp(bool job_running) {
    const uint32_t addr = RandomAddress(job_running);
    const int pick = rng() % 100;
    if (pick < 45) {
      const auto got = CpuAccess('r', addr);
      Require(*got == Load(addr), "CPU load returned a stale value");
      ++loads;
    } else if (pick < 90) {
      const uint32_t data = rng();
      const uint8_t mask = Chance(50) ? 0xf : uint8_t(1 + rng() % 15);
      CpuAccess('w', addr, data, mask);
      for (int b = 0; b < 4; ++b)
        if (mask & (1 << b)) ref[addr - kBase + b] = uint8_t(data >> (8 * b));
      ++stores;
    } else {
      CpuAccess(pick < 95 ? 'c' : 'f', addr);
    }
  }

 private:
  bool awaiting_response = false;

  // D-cache memory bus: one line read and one line write at a time.
  struct Pending {
    long due;
    uint32_t addr;
  };
  std::optional<Pending> read, write;
  bool rm_complete_now = false, wm_complete_now = false;

  void DriveMemory() {
    dut.rm_rdy = !read && Chance(70);
    dut.wm_rdy = !write && Chance(70);
    rm_complete_now = read && read->due <= cycle;
    wm_complete_now = write && write->due <= cycle;
    dut.rm_complete = rm_complete_now;
    dut.rm_success = rm_complete_now;
    dut.wm_complete = wm_complete_now;
    dut.wm_success = wm_complete_now;
    for (int w = 0; w < 8; ++w) {
      uint32_t word = 0;
      if (rm_complete_now) {
        for (int b = 0; b < 4; ++b)
          word |= uint32_t{ddr.at(read->addr - kBase + 4 * w + b)} << (8 * b);
      }
      dut.rm_data[w] = word;
    }
    // NPU walk acknowledgement observed on the previous edge.
    if (dut.npu_ack && npu_walk_running) {
      Require(!dut.npu_err, "unexpected coherence error");
      // CPU requests that met the walk are replayed only after this ack, so
      // DDR must already hold every value the CPU stored before it.
      for (uint32_t i = 0; i < kSize; ++i) {
        const uint32_t a = kBase + i;
        if (npu_op == 0 || InY(a, npu_lo, npu_hi))
          Require(ddr[i] == ref[i], npu_op == 0 ? "clean walk missed a store issued before START"
                                                : "Y-range walk lost a dirty line");
      }
      npu_walk_running = false;
      npu_acked = true;
      dut.npu_req = 0;
      ++walks[npu_op];
    }
    if (npu_raise_at >= 0 && cycle >= npu_raise_at) {
      dut.npu_req = 1;
      npu_raise_at = -1;
    }
  }

  void SampleMemory() {
    if (rm_complete_now) read.reset();
    if (wm_complete_now) write.reset();
    if (dut.rm_vld && dut.rm_rdy) {
      Require(dut.mem_addr % 32 == 0 && dut.mem_addr >= kBase &&
                  dut.mem_addr < kBase + kSize, "bad line read");
      read = Pending{cycle + 2 + long(rng() % 20), dut.mem_addr};
    }
    if (dut.wm_vld && dut.wm_rdy) {
      Require(dut.mem_addr % 32 == 0 && dut.mem_addr >= kBase &&
                  dut.mem_addr < kBase + kSize, "bad line write");
      for (int w = 0; w < 8; ++w)
        for (int b = 0; b < 4; ++b)
          ddr.at(dut.mem_addr - kBase + 4 * w + b) = uint8_t(dut.wm_data[w] >> (8 * b));
      write = Pending{cycle + 2 + long(rng() % 20), dut.mem_addr};
    }
  }
};

}  // namespace

int main() {
  Bench bench;
  for (int i = 0; i < 4000; ++i) bench.RandomCpuOp(false);  // Warm, dirty cache.

  for (int job = 0; job < 24; ++job) {
    // Y: unaligned rows; odd jobs use a row stride with gap lines between
    // rows (like interleaved heads). Y lines may be dirty or hold stale data
    // before START; from START to DONE the CPU leaves them alone.
    const uint32_t row = 1 + bench.rng() % 96;
    const uint32_t stride = job % 2 ? row + 70 + bench.rng() % 200 : row;
    const uint32_t rows = 2 + bench.rng() % (job % 2 ? 30 : 60);
    const uint32_t lo = kBase + bench.rng() % (kSize - rows * stride - 64);
    const uint32_t hi = lo + (rows - 1) * stride + row - 1;
    std::fill(bench.y_line.begin(), bench.y_line.end(), false);
    for (uint32_t r = 0; r < rows; ++r)
      for (uint32_t a = lo + r * stride; a < lo + r * stride + row; ++a)
        bench.y_line[(a - kBase) / 32] = true;
    bench.focus_lo = lo;
    bench.focus_hi = hi;
    // START: clean every dirty line; the request rises at a random cycle
    // while CPU traffic runs.
    bench.NpuRequest(0, 0, 0, bench.rng() % 40);
    while (!bench.npu_acked) bench.RandomCpuOp(true);
    for (uint32_t r = 0; r < rows; ++r) {  // NPU WSTRB writes, straight to DDR.
      for (uint32_t a = lo + r * stride; a < lo + r * stride + row; ++a) {
        const uint8_t v = uint8_t(bench.rng());
        bench.ddr[a - kBase] = v;
        bench.ref[a - kBase] = v;
      }
    }
    for (int i = 0; i < 50; ++i) bench.RandomCpuOp(true);  // Dirties gap lines.
    bench.NpuRequest(1, lo, hi, bench.rng() % 40);
    while (!bench.npu_acked) bench.RandomCpuOp(true);
    // DONE: the CPU sees the NPU's Y, its neighbours and the gap lines.
    for (uint32_t a = (lo & ~3u); a <= hi; a += 4)
      Require(*bench.CpuAccess('r', a) == bench.Load(a), "CPU read stale Y after DONE");
    if (job % 6 == 5) bench.CpuFence();
  }

  // Directed: START right behind a store. Program order puts the store
  // before the clean, so DDR must hold it when the clean is acknowledged,
  // whichever path the store takes (fast: 1 cycle to the cache, slow: more).
  std::fill(bench.y_line.begin(), bench.y_line.end(), false);
  int races = 0;
  for (int delay = 1; delay <= 4; ++delay) {
    for (int npu_at = 1; npu_at <= 4; ++npu_at) {
      for (int rep = 0; rep < 3; ++rep) {
        const uint32_t addr = bench.RandomAddress(false);
        const uint32_t data = bench.rng();
        for (int b = 0; b < 4; ++b) bench.ref[addr - kBase + b] = uint8_t(data >> (8 * b));
        bench.CpuAccess('w', addr, data, 0xf, false, npu_at, delay);
        while (!bench.npu_acked) bench.Tick();
        ++races;
      }
    }
  }

  // Directed: an NPU walk starts while a completed CBO request is still
  // held. The held request must not be served again after the walk.
  std::fill(bench.y_line.begin(), bench.y_line.end(), false);
  // Half of the walks run while the CPU is idle (e.g. polling STATUS).
  for (int i = 0; i < 40; ++i) {
    bench.CpuAccess(i % 2 ? 'c' : 'f', bench.RandomAddress(false), 0, 0xf, true);
    while (!bench.npu_acked) {
      if (i % 4 < 2) bench.Tick();
      else bench.RandomCpuOp(false);
    }
    for (int j = 0; j < 50; ++j) bench.Tick();
    for (int j = 0; j < 20; ++j) bench.RandomCpuOp(false);
  }

  // Quiet clean: with no CPU traffic after the ack, DDR must equal the
  // architectural memory everywhere.
  for (int i = 0; i < 2000; ++i) bench.RandomCpuOp(false);
  bench.NpuRequest(0, 0, 0, 0);
  while (!bench.npu_acked) bench.Tick();
  for (uint32_t i = 0; i < kSize; ++i)
    Require(bench.ddr[i] == bench.ref[i], "clean walk left dirty data in the cache");

  std::cout << "B PASS D-cache coherence: " << bench.loads << " loads, " << bench.stores
            << " stores, " << bench.cbos << " CBOs, " << bench.walks[0] << " clean walks, "
            << bench.walks[1] << " Y invalidate walks, " << bench.replays_seen
            << " CPU requests issued during a walk, " << races
            << " store-then-START races, " << bench.cycle << " cycles\n";
  Require(bench.replays_seen > 0, "no CPU request met an NPU walk");
}
