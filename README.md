# Final Project: BERT-Medium Accelerator

## Additional Comment
Please specify any additional comment you want the TAs to know when grading your project.

### Custom model architecture
We use a **custom (rewritten) model**: `Platform/sw/models/bert_medium_int8_opt.tflite`,
selected in `Platform/sw/project.mk` (committed with `git add -f`).
The model data header (`model_data.h` / `model_data.c`) is generated from this `.tflite`
by the existing `sw/Makefile` at build time (confirmed with the TAs; the generated file
exceeds GitHub's 100 MB file limit, so it is not committed).

The rewritten model is produced offline from the original `bert_medium_int8.tflite` by
`Platform/sw/host_sim/rewrite_model.cc` (`cd Platform/sw/host_sim && make model`).
The rewrites depend only on the model's quantization parameters and graph structure,
never on input values, and are mathematically equivalent for any input:

1. **Constant attention layers (layers 1, 3, 4, 6, 7, 8).** By exhaustively evaluating the
   int8 MUL/ADD chain before SOFTMAX with the TFLM reference arithmetic, the softmax input
   can only take one int8 value for every possible model input (the attention mask term is
   also quantized to 0). The softmax output is therefore a constant matrix, so the
   Q/K FULLY_CONNECTED, their RESHAPE/TRANSPOSE, Q·Kᵀ BATCH_MATMUL, scale MUL, mask ADDs
   and SOFTMAX are removed; P·V uses a constant P for one row, and the out-projection
   is computed for that row and broadcast by the residual ADD.
2. **CLS-only tail.** The model output only reads row 0 (`STRIDED_SLICE` before the
   pooler), so after the last attention residual ADD only row 0 is computed
   (LayerNorm, FFN, LayerNorm).
3. **LayerNorm fusion.** Each int8 LayerNorm subgraph (MEAN, SQUARED_DIFFERENCE, MEAN,
   RSQRT, MUL, MUL, MUL, SUB, ADD) becomes one `AAML_LAYERNORM` custom op (see below).
4. **Residual ADD → LayerNorm.** When a LayerNorm input is a residual `ADD(a, b)` used only
   by that LayerNorm, the ADD is folded into the `AAML_LAYERNORM` op (it gets `a`, `b`
   and the ADD's output quantization) and computed row by row inside it. An operand may
   be written with a different but equivalent shape (e.g. `[125,512]` vs `[1,125,512]`:
   same element count and last dimension), so all 17 residual ADDs are folded.
5. **Attention-scale MUL → SOFTMAX.** The `MUL(x, constant scalar)` that feeds each
   remaining SOFTMAX is replaced by a 256-entry int8 table (computed with the reference MUL
   arithmetic) given to SOFTMAX as a second input; the softmax kernel looks values up.
6. **RESHAPE folding.** RESHAPEs next to a `TRANSPOSE` with perm (0,2,1,3) only change
   dims, not bytes, so they are removed and the transpose reads/writes the reshaped view.
7. **TRANSPOSE → BATCH_MATMUL.** A (0,2,1,3) `TRANSPOSE` that feeds a BATCH_MATMUL operand
   (Q, K, V) or reads its result (P·V) only reorders `[token][head][d]` ↔ `[head][token][d]`.
   It is removed, and the BATCH_MATMUL gets a small int32 constant input that marks which
   operands keep the `[token][head][d]` layout; the NPU reads/writes them in place with
   row stride `heads·d` and head (batch) stride `d` (descriptor strides, `DESIGN.md`).
   No TRANSPOSE or ADD op is left in the model.
8. **Embedding GATHER → LayerNorm.** The word-embedding `GATHER(table, input_ids)` only
   copies table rows and feeds just the first LayerNorm's residual ADD, with the table's
   quantization. That LayerNorm now takes the `[30522,512]` table and the int32 ids
   (input 14) and reads row `ids[r]` itself: on the NPU through per-row offsets
   (`DESIGN.md` §1), on the CPU through a row pointer. No GATHER op is left in the model.

Verification: outputs are bit-identical to the original model on the 5 public tests and
30 random inputs (`host_sim`, see `Platform/sw/host_sim/README.md`).

### NPU and software build
- `make prog` builds the bitstream with the NPU; `make run` builds the firmware with default
  settings (FC, BATCH_MATMUL, LayerNorm and SOFTMAX on the NPU, no extra flags needed).
- **`Platform/sw/runtime/linker.ld` was fixed**: the original `.bss` rule did not include the
  small-data sections (`.sbss*`, `.scommon`), so those zero-initialized variables were placed
  after `__bss_end` and never cleared by `crt0`. Because DDR keeps its contents across FPGA
  reprogramming, stale values there could break C++ static guards and counters
  (e.g. `total_pass_count`). `.sdata*`/`.sbss*` are now inside `.data`/`.bss`.
- **NPU load path widened to 4 bytes/cycle** (`npu_axi_rd.v`, `npu_dispatch.v`,
  `npu_gemm.v`): each X/W bank of the GEMM local buffer is split into 4 byte lanes so a
  32-bit AXI word is written in one cycle at any alignment. AXI interface, descriptor ABI,
  clock (65 MHz) and memory map are unchanged; Verilator tests in `Platform/hw/tests/npu`
  pass (`make -C Platform/hw/tests/npu test`).
- **NPU loads and outputs overlap the computation** (`npu_dispatch.v`, `npu_gemm.v`): W and X
  loads are two command streams sharing the read port, so the next W slab loads while the
  current one is used; each PE stores its sum when a tile's last K element has passed, so
  the next tile follows immediately while the results are requantized and written.
  Descriptor ABI, AXI interface and clock are unchanged.
- **7×32 PE array, one DSP48 per PE** (`npu_gemm.v`, `npu_dispatch.v`): multiply and
  accumulate share one DSP (224 PEs, 1.75× the original 8×16 array, same DSP budget). FC
  jobs with M ≥ 32 run X-stationary: the activations are loaded once into the W buffer and
  the weight rows stream through, so every byte of X and W is read from DDR once. Same
  arithmetic and rounding; only the schedule changes (`DESIGN.md` §5).
- **FFN2 activation zero skipping** builds a mask while loading each group of up to
  32 tokens and skips a K position when all its activations represent zero.
  At 65 MHz, the five public Golden tests passed in **83,028,815 cycles**, down
  **10.84%** from the 7×32 baseline. Full-SoC post-route WNS was +0.178 ns and
  WHS was +0.011 ns. See [design details](./DESIGN.md#ffn2-跳零) and
  [measurements](./PROGRESS.md#ffn2-跳零2026-12-19).
- **Pipelined LayerNorm engine, 75 MHz** (`npu_ln.v`, `npu_dispatch.v`): the LayerNorm
  engine works on three rows at once. While it writes row r it computes the mean and
  variance of row r+1 and reads row r+2 (double-buffered row buffers, results, outputs and
  table rows; DESIGN.md §5). A 125×512 job takes 159,960 cycles instead of 291,282, with the
  same table lookups and therefore the same bytes. The D-cache is back to its original
  32 KiB, and a few descriptor-derived values in the dispatcher are now registered. With
  these changes the clock is raised from 65 to **75 MHz** (`PLATFORM_CLOCK_HZ`).
- **Timing closed with Vivado 2024.1** (`Backend_top.v`, `npu_gemm.v`, `npu_dispatch.v`,
  `npu_ln.v`): the bitstream is built and checked with Vivado 2024.1. Four paths were shortened
  without changing any result or NPU cycle count: the RAS return check compares the target
  register directly instead of register + offset, the GEMM BRAMs read on every FEED cycle,
  and a few tile sizes and the LayerNorm table writes are registered. With 2024.1 at 75 MHz,
  full-SoC post-route WNS is **+0.098 ns** and WHS **+0.012 ns**. On the board, the five
  public Golden tests passed in **76,611,678 cycles, 1,021 ms** (83,028,815 cycles and
  1,277 ms at 65 MHz before the LayerNorm pipeline). See
  [measurements](./PROGRESS.md#vivado-20241-timing2026-12-19).
- **80 MHz, `[K][N]` weights at 4 bytes/cycle** (`npu_dispatch.v`, `npu_gemm.v`,
  `Backend_top.v`, `PipelineCtrl.v`, `dcache_npu_arb.v`): the `P·V` BATCH_MATMULs read V in
  `[K][N]` layout, which was loaded one byte per cycle. When V's base and strides are
  4-byte aligned (always true here), each 32-bit word now holds 4 columns of one K row and is
  written to 4 W banks in one cycle; unaligned jobs keep the byte path. The CPU's branch/jump
  redirect is registered (one more cycle per branch, jump or fence), and two NPU/D-cache
  select paths are shortened. The clock is raised from 75 to **80 MHz**. With Vivado 2024.1,
  full-SoC post-route WNS is **+0.052 ns** and WHS **+0.011 ns**. On the board, the five
  public Golden tests passed in **77,077,600 cycles, 963 ms**. See
  [measurements](./PROGRESS.md#80-mhz-與-kn-權重-4-bytescycle2026-12-20).
- **NPU reads in 64-beat bursts** (`npu_dispatch.v`): the NPU's AXI read DMA now issues
  64-beat (256-byte) INCR bursts with up to 4 in flight (1 KiB FIFO) instead of 16-beat
  bursts (256 bytes in flight). Same AXI master and ports, `ARSIZE` and `ARBURST`; only
  `ARLEN` goes up to 63 (AXI4 allows 1..256 beats; no burst crosses 4 KiB). On the board,
  streaming reads had reached only about 3.2 of the 4 bytes/cycle of the 32-bit port. FFN2,
  the M=1 FCs and the LayerNorm table loads are read-bound, and FFN1's waits behind its
  output writes disappear. The five public Golden tests passed in **71,142,652 cycles,
  889 ms** (−7.7%); Vivado 2024.1 post-route WNS **+0.118 ns**, WHS **+0.013 ns**. See
  [measurements](./PROGRESS.md#ddr-讀取診斷與-64-beat-burst2026-12-20).
- **LayerNorm without its 64 KB tables** (`npu_ln.v`, `npu_dispatch.v`, `npu_gemm.v`,
  `aaml_layernorm.cc`): four LayerNorm steps (the fused residual ADD, SUB, `MUL(x, t127)` and
  the final ADD) each requantize one integer to int8: the sum of the two operands' rescaled
  values, or for MUL their product. The result never decreases as that integer grows, so 255
  thresholds give it exactly. Each step now has its two 256-entry int32 tables in a block RAM
  and an 8-stage pipelined binary search over its thresholds in LUTRAM; the kernel builds
  both in Prepare with the TFLM reference arithmetic. A LayerNorm job reads one 13 KB block
  instead of about 213 KB of tables, and it no longer uses the GEMM's W buffers. The row
  loader now keeps up to four 64-byte pieces in flight instead of two: on the board a read
  takes about 80 cycles to return, and two were too few to keep up with the output.
  The LAYERNORM descriptor changed (`DESIGN.md` §1); matrix jobs did not. Results are
  bit-exact: on the host, every threshold is also checked against the original 64 KB tables.
  The five public Golden tests passed in **66,079,836 cycles, 825 ms** (−7.1%). Test 0's 15
  LayerNorm jobs take 1,142,229 cycles instead of 2,140,140. Vivado 2024.1 at 80 MHz:
  post-route WNS **+0.021 ns**, WHS **+0.013 ns**. See
  [measurements](./PROGRESS.md#layernorm-門檻量化2026-12-20).
- **One-row LayerNorms on the NPU** (`aaml_layernorm.cc`, firmware only): after the CLS-only
  rewrite, the last layer's two LayerNorms have one row each. They ran on the CPU because
  LayerNorm jobs of fewer than 3 rows did (`AAML_LN_NPU_MIN_ROWS`), a limit set when every
  job first loaded about 213 KB of tables. A job now reads one 13 KB block, so the limit is
  1 row. On the board the two jobs take 7,826 and 6,818 cycles, and test 0 drops from
  13,086,301 to 12,954,011 cycles. With the same bitstream as above, the five public Golden
  tests passed in **65,394,713 cycles, 817 ms** (−1.0%). See
  [measurements](./PROGRESS.md#1-列-layernorm-改用-npu2026-12-20).
- **Softmax rows overlapped, embedding GATHER read by the first LayerNorm** (`npu_softmax.v`,
  `npu_ln.v`, `npu_dispatch.v`, `rewrite_model.cc`, `aaml_layernorm.cc`): the softmax engine
  now has three rows in flight in four row buffers. While one row is written out, the next
  row's exponentials are summed and its reciprocal computed, and later rows are loaded. Test
  0's two 1000×125 softmax jobs take 273,139 cycles instead of 452,970. The word-embedding
  GATHER is folded into the first LayerNorm (rewrite 8 above): the CPU writes one table
  offset per row into the job's parameter block, and the NPU reads each row straight from
  the `[30522,512]` table, checking every offset (`DESIGN.md` §1). The 64 KB copy the CPU
  made for GATHER (about 312K cycles per inference) is gone. Two CPU paths then failed
  timing and were shortened (CPU item below). The five public Golden tests passed in
  **62,787,984 cycles, 784 ms** (−4.0%). Vivado 2024.1 at 80 MHz: post-route WNS
  **+0.102 ns**, WHS **+0.011 ns**. See
  [measurements](./PROGRESS.md#softmax-管線化與-gather-併入-layernorm2026-12-20).
- **LayerNorm and softmax engines in the NPU** (`npu_ln.v`, `npu_softmax.v`): started by the
  same `START` instruction and 96-byte descriptor as a matrix job (`DESIGN.md` §1), using the
  NPU's existing 32-bit AXI master. Both compute exactly what the CPU kernels compute, from
  the tables those kernels build in Prepare: LayerNorm is table lookups, sums and threshold
  comparisons (the threshold units described above); softmax does its
  multiplications in the GEMM's requantization pipeline. The CPU kernels remain as the
  fallback for other shapes and for `-DNPU_ENABLE=0`.
- **CPU micro-architecture (TA Q&A: allowed)**: the D-cache keeps its original 32 KiB
  (2 ways × 512 sets, 32-byte lines; `IDX_W` in `dcache_pro.v`; it was 128 KiB until the
  LayerNorm engine moved to the NPU), and four RTL changes for timing on the CPU's critical
  path: an equivalent form of the frontend redirect, the D-cache request select in `MEM.v`
  taken from a register, a second load/store right behind another one now enters EX when
  the first completes (a registered signal) instead of on the D-cache's combinational tag hit
  (`PipelineCtrl.v`; one more cycle for back-to-back loads/stores, same results), and the
  RAS return check uses the target register without an adder (`Backend_top.v`; a return
  with a nonzero offset is simply not trusted and takes the normal EX redirect). For
  80 MHz the EX redirect is registered (`Backend_top.v`): it reaches the frontend one cycle
  later, and while a branch, jump or fence is in EX nothing new enters EX (`PipelineCtrl.v`),
  so no wrong-path instruction executes; the branch predictor also learns one cycle later.
  Two more shorten paths that failed at 80 MHz once the NPU grew: the ALU's shifter and
  logic operations take operand B directly instead of through the subtract's negation, and
  a subtract is one adder with a carry-in (`ALU.v`; the same results for every input and
  ALU control); the D-cache's NPU range flush drops the clean lines in range one cycle after
  it compares their addresses (`dcache_pro.v`, state `CL_INV`; one more cycle per set that
  holds such a line).
  A random-program test of the core is in `Platform/hw/tests/cpu` (`make -C
  Platform/hw/tests/cpu test`).
- Optional per-op cycle profile: `make -C Platform/sw all BUILD_DIR=$PWD/Platform/build/sw APP_DEFINES=-DTFLM_OP_PROFILE`.
  Diagnostics only (not in the default build): `-DNPU_JOB_PROF` prints the NPU cycles per
  job shape, and `-DNPU_DDR_DIAG` logs each NPU matrix job's DDR banks and cycles and then
  replays two jobs with other buffer placements.

### Custom memory layout
The custom model keeps the original tensors' int8 memory layout; the only extra model
tensors are small constant tables / quantization carriers added by the rewrites above.
`TENSOR_ARENA_SIZE` in `Platform/sw/project.mk` is raised to 16,000,000 bytes because the
kernels below allocate their Prepare-time tables in the arena.

### Prepare-time preprocessing (not timed)
Following the TA Q&A, these tables are built in the kernels' **Prepare** (during
`AllocateTensors`, outside the timed `Invoke`) from the model's quantization parameters and
constant tensors only (never from input data). Each is filled by running the same reference
integer arithmetic for every possible int8 input, so the results are bit-exact:
- `AAML_LAYERNORM` (`aaml_layernorm.cc`): per-node tables for SQUARED_DIFFERENCE,
  RSQRT, the gamma MUL, the two requantizing MULs, SUB, the final ADD, the fused residual
  ADD, and integer thresholds that replace the MEAN rounding. The NPU job reads the same
  tables: Prepare copies the small ones into one block and builds the descriptor.
- `ADD` (`aaml_fast_binary.cc`): a 256×256 int8 table for int8 ADDs with ≥ 64 columns.
- `TANH` (`tanh.cc`): the reference int8 Tanh evaluated for all 256 input values.
- `SOFTMAX` (`softmax.cc`): exp() tables over the 256 possible `x - max` values, copied into
  one block together with the 256-entry scale table for the NPU job, and its descriptor.
- `FULLY_CONNECTED` / `BATCH_MATMUL`: NPU descriptors, bias′ and requantization records
  (for BATCH_MATMUL with folded transposes, the strides come from the rewrite's constant
  input).

### Custom operator
`AAML_LAYERNORM` (custom op, `tflm_patches/.../aaml_layernorm.cc`) replaces each LayerNorm
subgraph (MEAN, SQUARED_DIFFERENCE, RSQRT, MUL, SUB, ADD) of the rewritten model and
reproduces the same int8 arithmetic bit-exactly.
