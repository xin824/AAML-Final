# host_sim：在 PC 上跑 TFLM 的 bit-exact 測試環境

用 PC 的 g++ 編譯和板子上**相同的** TFLM 原始碼（`tflite-micro/` 加上 `../tflm_patches/`），
5 筆 public test 約 8 秒跑完，結果和 golden 一致。只用於開發，不影響 `make prog` / `make run`。

## 編譯
```bash
cd Platform/sw/host_sim
make -j$(nproc)          # 第一次約 1 分鐘；修改 tflm_patches 後再 make 一次即可
```

## 常用指令（在 host_sim/ 目錄下執行）
```bash
./build/host_sim                       # 5 筆 public test，對 golden
./build/host_sim -t 4                  # 只跑第 4 筆
./build/host_sim -p                    # 每種 op 的耗時（PC 時間，只看比例）
./build/host_sim -m my_model.tflite    # 跑修改過的模型
./build/host_sim -q -r 30 --cmp ref/original_r30.bin   # 5 筆 + 30 筆隨機輸入，和原始模型逐 bit 比對
```

## 修改後的驗證流程
1. 改 `.tflite` 或 `tflm_patches/` 中的 kernel
2. `make`
3. `./build/host_sim -q -r 30 --cmp ref/original_r30.bin [-m 新模型]`
4. 必須顯示 `BIT-EXACT`，hidden testcase 才有保障

軟體 NPU 模型也模擬 X 重用（`DESIGN.md` §5）：結尾的 `npu: X reuse ...` 列出 driver 要求重用的工作數、
實際重用的工作數，以及重用時 DDR 中的 X 已被 CPU 改過的次數（stale，必須為 0，否則 host_sim 回傳失敗）。

`ref/original_r30.bin` 是原始模型、原始 kernel 的輸出（5 筆 public + seed 1 的 30 筆隨機輸入）。

## 改寫模型（rewrite_model）
```bash
make tools
./build/rewrite_model ../models/bert_medium_int8.tflite out/bert_opt.tflite
./build/host_sim -m out/bert_opt.tflite -q -r 30 --cmp ref/original_r30.bin   # 必須 BIT-EXACT
```
執行時只依據量化參數與圖結構判斷，和輸入值無關：
- **常數 attention 層**（窮舉驗證 softmax 輸入只可能有 1 種 int8 值）：刪除 Q/K FC、
  RESHAPE/TRANSPOSE、Q·Kᵀ、scale MUL、mask ADD、SOFTMAX；P·V 改用常數 P 只算 1 列，
  out-proj 也只算 1 列，再由 residual ADD broadcast 到所有列。
- **CLS-only**：最後一層 attention 的 residual ADD 之後，只對第 0 列做 LayerNorm、FFN、LayerNorm。
- 移除沒人使用的 tensor 和 buffer，arena 不會因此增加。
- 可用 `--no-const-attn`、`--no-cls` 個別關閉；`REWRITE_DEBUG=1` 會印出窮舉過程。

## 注意
- `-p` 的時間是 PC 的時間，只能看相對比例；實際 cycle 數仍需在板子上量。
  `op_profiler.cc` 在 RISC-V 上會改用 `mcycle`，可拿去板子上做 per-op profiling。
- NPU 相關的程式碼在 PC 上無法執行，要用軟體版的 `npu_gemm_tile()` 替代（步驟 6）。

## NPU driver and software NPU model (member C)

FC, BATCH_MATMUL, LayerNorm and SOFTMAX go through the NPU interface of `DESIGN.md`:

| File | Role |
|---|---|
| `app/npu_driver.h/.cc` | Builds the 96-byte descriptor, issues `START` (funct3=3, funct7=0), polls `STATUS` (funct7=1), reports errors |
| `app/npu_sw_model.h/.cc` | Executes a descriptor exactly as the hardware must (strides, W layout flag, offsets, Qparams, double-rounding requant, clamp) |
| `tflm_patches/.../fully_connected.cc` | Prepare: `bias' = bias + input_offset * sum(W)`, Qparams table, descriptor. Eval: X/Y address + `npu_run` |
| `tflm_patches/.../batch_matmul.cc` | One descriptor per operator, 8 heads as `batch_count`; `adj_y=0` uses the `[K][N]` flag (no CPU transpose) |
| `tflm_patches/.../aaml_layernorm.cc` | Prepare: the kernel's tables become a LAYERNORM descriptor (`npu_ln_desc_build`). Single-row LayerNorms and unsupported shapes stay on the CPU path; `AAML_LN_NPU=0` in the file disables the NPU job |
| `tflm_patches/.../softmax.cc` | Prepare: the `exp` tables become a SOFTMAX descriptor (`npu_sm_desc_build`); `AAML_SOFTMAX_NPU=0` disables it. The host build compares every NPU or CPU result with the reference-structured version |

Where the instruction goes:

| Build | `START`/`STATUS` executed by |
|---|---|
| host_sim | software NPU model (always) |
| board, `USE_SOFTWARE_CFU=1` | software NPU model on the RISC-V CPU |
| board, default | the real NPU (`.insn r 0x0B, 3, ...`) |
| board `APP_DEFINES=-DNPU_ENABLE=0` / host `HOST_DEFINES=-DNPU_ENABLE=0` | NPU not used, original CPU kernels |

Check: `./build/host_sim -m ../models/bert_medium_int8_opt.tflite -q -r 30 --cmp ref/original_r30.bin`
must print `BIT-EXACT`; `--npu-trace` prints every descriptor.

## CPU-side kernel optimizations (member C)

After FC/BATCH_MATMUL moved to the NPU, the remaining CPU work is the int8
elementwise ops.  All changes below are bit-exact with the TFLM reference:

| Change | Where | How exactness is ensured |
|---|---|---|
| Identity ADDs removed (LayerNorm `+eps`, attention mask `+0`) and the now-dead mask chain | `rewrite_model.cc` | Exhaustive check over all int8 inputs; same shape/quantization required |
| ADD / SUB / MUL / SQUARED_DIFFERENCE fast path | `tflm_patches/.../aaml_fast_binary.*` + wrappers in `add.cc`, `sub.cc`, `mul.cc`, `squared_difference.cc` | Tables built with the reference per-element function; computed path checked on the host for all 65536 input pairs |
| MEAN over the last axis | `tflm_patches/.../reduce.cc` | Same per-row float formula as the reference, only the summation loop changes |
| int8 SOFTMAX with `exp` tables | `tflm_patches/.../softmax.cc` | Tables built with the same gemmlowp functions; reciprocal/rounding unchanged |
| LayerNorm (MEAN, SQUARED_DIFFERENCE, MEAN, RSQRT, 3x MUL, SUB, ADD) fused into custom op `AAML_LAYERNORM` | `rewrite_model.cc` (`--no-layernorm` to skip) + `tflm_patches/.../aaml_layernorm.cc`, registered in `project/tflm_ops.cc` | Same Prepare math and element formulas as each original op; the host build checks every fast requantization against `MultiplyByQuantizedMultiplier` |
| (0,2,1,3) TRANSPOSEs around BATCH_MATMUL removed; the NPU uses head-interleaved strides | `rewrite_model.cc` (`--no-bmm-fold` to skip) + `tflm_patches/.../batch_matmul.cc` (`PrepareFolded`) | Only the layout changes (same bytes, same descriptor arithmetic); the software NPU model follows the descriptor strides exactly; BIT-EXACT |
| int8 TANH by a 256-entry table | `tflm_patches/.../tanh.cc` (`AAML_TANH_LUT=0` to skip) | Table filled in Prepare by the reference int8 Tanh itself (elementwise); the host build compares every call with the reference |
| Embedding GATHER folded into the first `AAML_LAYERNORM` (the op reads row `ids[r]` of the constant table; the NPU gets a per-row offset list) | `rewrite_model.cc` (`--no-gather-ln` to skip) + `tflm_patches/.../aaml_layernorm.cc` | Only applied when the GATHER output feeds nothing else and has the same scale/zero point; GATHER copies bytes, so the LayerNorm sees the same int8 rows; every id is range-checked (CPU and NPU); BIT-EXACT |

## RV32 instruction-count emulator (`rv_sim.py`)

Runs the firmware ELF in Unicorn (`pip3 install --target ~/.pylib-uc unicorn numpy`),
types `t` into the menu, makes `mcycle` return the executed-instruction count
and executes NPU `START`/`STATUS` (matrix, LAYERNORM and SOFTMAX jobs) with a numpy
model of `DESIGN.md`, including the X reuse tag (flags bit 6): the last line
counts the jobs that took X from the W buffer and the stale ones, whose DDR X
the CPU had changed (must be 0; such a job computes with the old X, as the
hardware would).

```
make -C .. BUILD_DIR=$PWD/../../build/sw_prof APP_DEFINES=-DTFLM_OP_PROFILE
PYTHONPATH=~/.pylib-uc python3 rv_sim.py ../../build/sw_prof/main.elf -n 1 -q
```

`--blocks FILE` also writes per-basic-block instruction counts, for finding hot
loops (attribute them to functions with `nm -S` on the ELF).

`-DTFLM_OP_PROFILE` makes the firmware print a per-op table (also usable on
the board, where the numbers are real cycles).  Instruction counts ignore cache
misses and NPU time, so use them to compare software versions, not as board
cycles.
