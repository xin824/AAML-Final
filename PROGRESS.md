# BERT-Medium NPU v1 — Member A 進度清單

## 1. 先完成 A 的運算單元

這一階段不等 B 的真實 DMA 或 C 的 driver。[A 的 testbench](./Platform/hw/tests/npu/gemm_test.cc) 直接填 local buffer、啟動 microtile 並接收輸出。已在 [npu_gemm.v](./Platform/hw/srcs/npu_gemm.v) 實作並模擬驗證下列功能；實際 BRAM/DSP inference 與 timing 留待 §5。

- [x] **[A] PE 與陣列**：實作 `8×16` PE、INT32 output-stationary accumulator、operand skew 與 pipeline。FC 收有號 INT8；BMM 在入口用 offset 做有號 9-bit 中心化。處理 tile 起迄、清 accumulator、M/N/K 尾端遮罩；無效 K lanes 不參與累加。
- [x] **[A] Local buffer**：實作兩個 W slots（每個最多 `64×2048` bytes）與兩個 X slots（每個最多 `8×2048` bytes），確認 BRAM banking/port 能同時支援陣列讀取和下一 slot 寫入。W slab 跨多個 M stripes 重用；同一個 slot 在使用中不可覆寫。
- [x] **[A] 結果與量化**：實作結果暫存、INT32 加 bias、[TFLM double rounding](./tflite-micro/tensorflow/lite/kernels/internal/common.h#L253)、加 output zero-point、clamp 和 INT8 輸出。FC multiplier/shift 為同一組，bias 逐欄；BMM 共用參數且 bias 為 0。結果附 tile 內列／欄資訊，遇到 backpressure 不遺失、不重送資料。
- [x] **[A/B] 接合 local tile 介面**：對齊 loader 寫入格式、slot ownership、microtile 起點與 `valid_m/n/k`、Qparams 欄對應、結果 `valid/ready`。A 擁有 local buffer 與 datapath；B 只做外部搬運和排程，不另外複製整份 X/W tile buffer。

## 2. A 獨立驗證：先證明算對，再接系統

[fixtures.cc](./Platform/hw/tests/npu/fixtures.cc) 以手算案例及固定種子產生 13 組 operator 測資，預期 INT8 直接用模板 TFLM reference FC／BMM 產生，另用純量寬整數計算 raw／biased INT32。大矩陣的 activation 是可重現的測試輸入，不是完整推論的擷取資料；FC 權重、原始 bias 及 FC／BMM 的量化參數來自[原始模型](./Platform/sw/models/bert_medium_int8.tflite)。

| 測資 | 覆蓋 |
| --- | --- |
| `hand_fc_bias`、`hand_fc_no_bias_relu` | 同一組小矩陣用不同 offset、bias 與量化參數。`hand_fc_bias` 的 raw 為 `[-23,30]`、加 bias′ 後為 `[-10,42]`、INT8 為 `[1,15]`；無原 bias 的 ReLU 版本為 `[-3,0]` |
| `bmm_rounding_ties`、`bmm_signed_extremes*` | 正負 tie、中心化至 ±255、shift 0／-1／-31、非零 output zero-point 與飽和 |
| `fc_projection`、`ffn1`、`ffn2`、`fc_classifier` | 實際 FC 形狀、跨 slab／stripe、`K=2048` 和 `N=2` 尾端 |
| `qk`、`pv`、`pv_one_row`、`bmm_long_k_nonzero_offsets` | BMM 真實形狀、`K=125` 後的非零 padding 哨兵、雙 offset 跑滿 `K=2048` |

- [x] **[A] 建立 scoreboard**：用模板 TFLM 的數值路徑產生 expected output，逐元素比較 INT32 累加／加 bias 的結果及最後 INT8；先用手算小矩陣和固定種子的隨機向量。不使用 RTL 本身產生 expected output。
- [x] **[A] 驗證量化邊界**：涵蓋 signed 極值、FC 有／無原始 bias、折入 offset 的正負號、BMM 兩側 nonzero offset（含中心化到 ±255）、正／零／負 shift、正負 rounding tie、非零 output zero-point、clamp 和 fused ReLU。
- [x] **[A] 驗證實際形狀與尾端**：以 `(M,N,K)` 跑 FC `(125,512,512)`、FFN1 `(125,2048,512)`、FFN2 `(125,512,2048)`，以及 `M=1` 含 `N=2`；跑 `Q·Kᵀ (125,125,64)`、`P·V (125,64,125)` 和單列 `P·V (1,64,125)`。驗證 `M/N=125` 的半滿 tile、`K=125` 的無效位置，以及 `K=2048` 的完整累加。此階段的 `P·V` 由 testbench 直接提供片上排列，不聲稱已驗證 DDR 重排。
- [x] **[A] 驗證連續工作**：連跑不同 tile、交替使用 slots、切換 FC/BMM、插入輸出 backpressure，確認沒有舊 partial sum、欄位錯位、丟資料或提前完成。

**Verilator 結果：** 共 **407,872** 個輸出的 raw INT32、biased INT32、INT8 全部逐元素相等（含 FC → BMM → FC slot 切換）。檢查結果座標、數量、回壓期間穩定性與最後一次握手後的 `tile_done`，未見漏寫、重寫或越界。

## 3. 接到 CPU／DDR 前的最小 B、C 工作

這裡先跑單一 FC 和 BMM，不要求完整模型。**B/C 標籤是工作歸屬**，即使 A 先代寫測試替身也不移交正式模組的 ownership。

- [x] **[B] 測試用 loader/scheduler 與 DDR/AXI 模型**：接 A 的 tile 介面，能填 slot、接結果並插入讀寫 backpressure。在模擬先驗證 W reuse、結果回壓與位址映射，不必先上板。
- [x] **[B] 最小指令入口**：接 `START/STATUS`、96-byte descriptor 解析與整筆 GEMM 排程。驗證 `ACCEPTED` 不等 GEMM、輪詢不推進工作、忙碌拒絕、完成狀態保留與錯誤回報。
- [x] **[C] 測試用 driver**：產生 96-byte descriptor、DDR Qparams 表與 X/W/Y 測試 buffer，送一筆 `START` 並查 `STATUS`。先用真實 ABI 驗一個 FC、`Q·Kᵀ` 和 `P·V`，不必先接全模型。
- [x] **[C] Reference 測資**：提供一組可重現的實際 operator 輸入、FC 的 `bias′` 和模板的 multiplier/shift、BMM 兩側 offset、clamp 及 expected INT8。讓 A 的 RTL 和 C 的 kernel 對同一批資料比對。

[npu_dispatch.v](./Platform/hw/srcs/npu_dispatch.v) 從 [NPU.v](./Platform/hw/srcs/NPU.v) 接既有 CPU 指令訊號與 32-bit AXI；[abi_test.cc](./Platform/hw/tests/npu/abi_test.cc) 模擬 CPU 發指令及 DDR 的 AXI 回應。已驗證 classifier FC、跨 slab 的 FC projection 子矩陣、完整形狀 `Q·Kᵀ`／`P·V`、8 個交錯 head 的單列 `P·V`，以及錯誤後再啟動 FC：共 **25,266** 個 INT8 bytes 相符，且每個 byte 只寫一次，Y 外的哨兵未改動。另確認 W slab 不隨 stripe 重讀、`DONE` 等到最後一筆 AXI B 回應，及 descriptor／AXI 錯誤回報。

從 repo 根目錄重跑（需 C++17、Verilator；NPU 模擬及 lint 均以 Verilog-2005 模式執行）：

```sh
make -C Platform/hw/tests/npu test
```

§3 控制器只做單 beat AXI，未接 burst DMA、cache coherence 或實機 TFLM driver；這些已由 §4 的 B 實作取代。未修改官方 Golden 測資或評分機制。

## 4. A/B/C 整合：DMA、coherence 與端到端

- [x] **[B] 完成 v1 DMA**：保留 32-bit AXI，支援 DDR 的 W `[N][K]` 與 `[K][N]`。`P·V` 的 V 保持 `[token][head][channel]` 寫回，B 載入時直接重排到 A 的 W slot；處理 row/batch stride、非對齊讀取、burst 尾端及部分 word 的 `WSTRB`。
- [x] **[A/B] 驗證搬運不破壞結果**：跑 8 個可區分的 heads、實際 V 的 interleaved stride、輸入 batch stride 為 0 的重用情況、DDR row stride 125/128、非 word-aligned base 和 `N=125` 的 Y。用不同的前後哨兵 bytes 檢查 `WSTRB` 沒改到 Y 外；在跨 4 KiB、AXI stall、讀寫錯誤和連續 commands 下檢查結果與完成狀態。
- [x] **[B] 完成硬體 coherence req/ack**：先 clean descriptor 再讀，資料 DMA 前 clean 輸入／Qparams 與 dirty Y lines；等 AXI 寫回及 Y invalidate ack 後才回 `DONE`。不靠 CBO 或新的執行模式訊號。
- [ ] **[A/B/C] 驗證 coherence 和同步**：B 注入延遲的 ack／AXI write response，C 準備「descriptor/輸入仍 dirty、CPU 有舊 Y、Y 與其他 bytes 共用 dirty line」測例，A 協助比對。分別跑緊密未對齊 Y 的輪詢，以及 32-byte 對齊、獨占 cache lines 的 Y 加 CPU 獨立工作。確認 `DONE` 不提前、CPU 讀到新 Y、鄰接資料不變、沒呼叫軟體 CBO。mock 只驗握手；正式 coherence 還要在整機驗證。
- [x] **[C] 接回 TFLM**：依規格把 FC/BMM 修改放入 [tflm_patches](./Platform/sw/tflm_patches)。每個 operator 只送一次 `START`，`M=1` 的 FC 也送 NPU；不為 Vᵀ 或 stride 128 另外配置 C 的 scratch。
- [x] **[B/C/A] 上板對 Golden**：B 整合並建置 bitstream，C 用提交所選的模型跑未修改的五筆 [公開 Golden 測資](./Platform/sw/models/public_testbench.h) 並紀錄 inference cycles。A 核對 FC/BMM 確實走 NPU；若結果不合，先比對第一個不同的 operator 之 INT8，再追到數值或 DMA/coherence。

**B 實作（模擬已驗證，尚未上板）：**

- **DMA**：[npu_axi_rd.v](./Platform/hw/srcs/npu_axi_rd.v) 讀取時，每列 DDR row 一個 span，用最多 16 beats 的 INCR burst 讀，不跨 4 KiB，最多同時 4 個 burst 在途，再拆成 bytes 依序交出。[npu_axi_wr.v](./Platform/hw/srcs/npu_axi_wr.v) 寫回時，每個 tile row 是一段 ≤16 bytes 的 Y，以 burst 寫出，部分 word 用 `WSTRB`。
- **排程**：[npu_dispatch.v](./Platform/hw/srcs/npu_dispatch.v) 讓「發 span」「寫入 A 的 slot」「跑 microtile 並寫回 Y」三件事同時進行。ping-pong slot 讓下一個 X stripe／W slab 在目前這塊計算時就開始載入。`[K][N]` 的 V 在載入時直接重排成 slab。descriptor 的 DDR 範圍檢查改用逐位元乘法器，避免單一 cycle 的 32×32 乘法。
- **Coherence**：NPU 端是 req/ack 埠，CPU 端是 [dcache_npu_arb.v](./Platform/hw/srcs/sources_1/imports/dcache_npu_arb.v) 加上 `dcache_pro` 的範圍 walk。流程與介面見 [DESIGN.md §6](./DESIGN.md)。[MMIO.bd](./Platform/hw/srcs/sources_1/bd/MMIO/MMIO.bd) 已連好 6 條訊號，並通過 Vivado `validate_bd_design`。

**Verilator 結果：**

- [abi_test.cc](./Platform/hw/tests/npu/abi_test.cc) 在隨機 AXI stall、多筆在途的 burst 下，跑了：
  - 多 slab 的 FC（row stride 515、Y 跨 4 KiB）；
  - FFN2 的 `K=2048` 子矩陣，以及 FFN1 型 `N=2048`（32 個 slab）；
  - 8 個交錯 heads 的 `Q·Kᵀ`（Y row stride 128）；
  - 8 heads 的 `P·V`，V／Y 為 interleaved，P 的 row stride 125 和 128 各一次；
  - X batch stride 0 的單列 `P·V`；
  - coherence 測例；
  - 各種錯誤後再啟動。

  共 **365,315** 個 INT8 bytes 相符，每個 byte 只寫一次，前後的哨兵 bytes 都沒變。
- 同一測試也確認：
  - clean ack 之前不讀 DDR；
  - 最後一筆 B 回應之後才 invalidate Y，ack 之後才回 `DONE`；
  - descriptor／輸入在 cache 裡仍是 dirty 時，結果仍正確；
  - CPU 原本有舊的 Y lines 時，`DONE` 後讀到新 Y；
  - 和 Y 共用 line 的 dirty bytes 沒被蓋掉；
  - 對齊的 Y 加上 CPU 同時工作時，結果正確；
  - 讀、寫、coherence 錯誤都會回報。
- [dcache_coh_test.cc](./Platform/hw/tests/npu/dcache_coh_test.cc) 用真實的 arbiter + `dcache_pro`，CPU 隨機做 load／store／CBO／fence.i，NPU 在隨機的 cycle 發 clean 與 Y 範圍 walk（含有間隙 lines 的 strided Y）。CBO 和實際的 `lsu.v` 一樣是 level，會保持到回應之後 2 個 cycle；另有定向測試，專門在 CBO 剛完成、level 還沒放掉時啟動 walk。檢查項目：
  - 每個回應都屬於一筆在途的存取，不會多出 valid；
  - CPU 永遠讀到最新值，包括被 walk 擋住、之後才重送的請求；
  - clean ack 時，DDR 等於架構上的記憶體內容；
  - `DONE` 後 CPU 讀到 NPU 寫的 Y。
- 另外故意改壞 RTL 確認測試抓得到：拿掉 Y invalidate、拿掉範圍內 clean lines 的 invalidate、範圍 walk 丟掉 dirty line 不寫回、arbiter 把仍保持著的 CBO level 當成新請求重送，都會讓測試失敗。

**Vivado（65 MHz，scratch 複本完整 build）**：setup WNS +0.065 ns、hold WHS +0.010 ns，0 條違規；全晶片 LUT 56.6%、FF 29.9%、BRAM 68.1%、DSP 100%。

- 最差的 setup 路徑在 CPU 原本的分支 redirect（EX forwarding → 分支比較 → 指令 buffer），不經過 NPU 或 D-cache arbiter。餘量很小，之後改動 CPU 或 NPU 都要重跑 build 確認。
- 改動前（`dc580bc`）在 setup 有 7525 個端點失敗（WNS −11.702 ns），來源是舊 dispatch 在單一 cycle 內做 32×32 乘法；另外有 18 條 hold 違規（−0.007 ns）。
- hold 違規的成因：模板 xdc 和 clk_wiz 對 `CLK100MHZ` 各定義一次 clock，產生兩份重複定義的 `clk_out2`，Vivado 在兩者之間檢查 DSP 的 `BCOUT→BCIN` cascade 時算出負值。依 TA QA，xdc 不能改，所以改在 [npu_gemm.v](./Platform/hw/srcs/npu_gemm.v) 的 `x_forward`／`w_forward` 加 `(* keep = "true" *)`，讓轉送改走 fabric FF。電路邏輯不變，多用約 1.4k FF。

**上板（2026-12-15）**：
- 以 TFLM 公式作 C 端參考的裸機 FC 測試（4×64×64），48 個 job 全部正確。
- 上板時發現並修正一個 race：這顆 CPU 發出 load/store 後會繼續執行，`START` 前一筆走 slow path（非對齊、CBO）的 store 可能晚於 NPU 的 clean walk 才進 cache，NPU 因而讀到舊資料。實機上「非對齊 store 緊接 `START`」8 次中 8 次結果錯誤。
- 修法：arbiter 等 CPU 的 MEM 階段清空（`mem_busy | mem_req`）才開始 walk；`dcache_coh_test.cc` 加入依 MEM 時序的「store 後緊接 `START`」測試。修正後實機 race 測試 48/48 正確；5 筆公開 Golden 全部 PASS（推論尚未接 NPU，共 263,122,847,242 cycles，和模板 baseline 相同）；timing WNS +0.050 ns、WHS +0.015 ns。

**C 軟體整合與上板（2026-12-15，bitstream `7ab870a`）**：

- 軟體都在 [Platform/sw](./Platform/sw)：
  - driver：[npu_driver.cc](./Platform/sw/app/npu_driver.cc)；
  - FC/BMM kernel：[fully_connected.cc](./Platform/sw/tflm_patches/tensorflow/lite/micro/kernels/fully_connected.cc)、[batch_matmul.cc](./Platform/sw/tflm_patches/tensorflow/lite/micro/kernels/batch_matmul.cc)，在 Prepare 建好 descriptor、bias′ 與 Qparams，Eval 只送一次 `START`；
  - CPU op 加速：fused LayerNorm [aaml_layernorm.cc](./Platform/sw/tflm_patches/tensorflow/lite/micro/kernels/aaml_layernorm.cc)、bit-exact 的 ADD/SUB/MUL/SQDIFF/MEAN/SOFTMAX；
  - 改寫後的模型 `bert_medium_int8_opt.tflite`（由 [project.mk](./Platform/sw/project.mk) 選用）。
- PC 驗證：[host_sim](./Platform/sw/host_sim/README.md) 加上軟體 NPU 模型，對原始模型 5 筆 public + 30 筆隨機輸入 **BIT-EXACT**（70/70 個輸出值相同）。
- 上板（`make sw_build` 的 build，未加任何旗標）：5 筆公開 Golden 全部 PASS，共 **1,677,175,596 cycles**（每筆約 335M，5.2 s）。精簡模型的純軟體版每筆 34.94G cycles，約快 **104×**。
- 每種 op 的 cycles（test 0，`APP_DEFINES=-DTFLM_OP_PROFILE`）：

  | op | cycles | 佔比 | 執行於 |
  | --- | --- | --- | --- |
  | LAYERNORM ×17 | 164M | 49% | CPU |
  | ADD ×17 | 62M | 18.5% | CPU |
  | FULLY_CONNECTED ×38 | 59M | 17.5% | NPU |
  | SOFTMAX ×2 | 23.5M | 7% | CPU |
  | TRANSPOSE ×20 + RESHAPE ×20 | 19M | 5.6% | CPU |

- 修正模板 [linker.ld](./Platform/sw/runtime/linker.ld) 的 bug：原本 `.bss` 只收 `.bss*`，`-msmall-data` 的 `.sbss*` 變數放在 `__bss_end` 之後，crt0 不會清零。FPGA 重新燒錄後 DDR 內容還在，殘留值會讓 C++ static 的 guard 變數非零，結果 LayerNorm 的 registration 沒有初始化，`invoke` 是 NULL，`abort()` 卡住，而且只在某些 build 的位址配置下才出現。另外 linker.ld 沒有 `KEEP(.init_array)`，動態初始化會被 `--gc-sections` 丟掉，所以 C 的程式碼不依賴 static constructor。
  - 驗證方式：先跑一個把 DDR `0x62000000–0x63000000` 填成 `0xFF` 的小程式。修正前的 build 每次都卡住；修正後 5/5 PASS，`Total PASS` 計數也正確。
- 先前懷疑的「START 緊接 descriptor store 會卡住」是上面這個軟體 bug 造成的誤判，不是 B 的硬體問題。B 在 `7ab870a` 修的是另一個真實的 race（非對齊 store 緊接 `START`）。

**（已解決）** 原本 A 的 local buffer 每 cycle 只能寫入 1 byte，operator 主要受載入速度限制；Step 9 已改為每 cycle 4 bytes（見下）。


**Step 9 優化（2026-12-16，branch `c/step9`）**：每一項單獨上板量測（profiling build，test 0 每種 op 的 cycles），只保留有效的。全部在 host_sim 對原始模型 5 筆 public + 30 筆隨機輸入 BIT-EXACT。

| 項目 | 改動 | 每筆 cycles | 結果 |
| --- | --- | --- | --- |
| 起點（step 8） | | ≈334M | |
| LayerNorm 查表 L1→L3 | Prepare 建表、MEAN 改整數門檻 | 238.5M | 保留 L3（LN 164M→68.5M） |
| LayerNorm L4（每 row 快取 t130） | | 197.1M→199.5M（變慢） | 不保留 |
| ADD 256×256 表 | `aaml_fast_binary.cc` | 205.2M | 保留（ADD 61.8M→28.6M） |
| MUL 256×256 表 | | 無變化 | 不保留（`AAML_MUL_LUT=0`） |
| SOFTMAX v2 | 無分支 rounding | 197.1M | 保留（23.5M→15.4M） |
| TRANSPOSE (0,2,1,3) 快速路徑 | 64-byte 區塊 word copy | 189.7M | 保留（13.9M→6.4M） |
| RESHAPE 摺疊進 TRANSPOSE | rewrite_model | 185.0M | 保留（RESHAPE 5.0M→0） |
| 殘差 ADD 併入 LayerNorm | rewrite_model + LN kernel | 182.3M | 保留 |
| attention scale MUL 併入 SOFTMAX | 256 項表 | 180.7M | 保留（MUL 4.7M→0，SOFTMAX +2.5M） |
| **NPU 每 cycle 寫入 4 bytes** | X/W bank 拆成 4 個 byte lane；AXI reader 一次給整個 word | **149.1M** | 保留（FC 58.7M→27.2M） |

- 硬體：Verilator `make -C Platform/hw/tests/npu test` 全部 PASS；Vivado post-route WNS +0.265 ns、WHS +0.011 ns；BRAM 68.5%→74.4%，LUT 57.2%。AXI 介面、descriptor、時脈 65 MHz 都沒變。
- 最終驗證：`make sw_build` 預設 build（`TENSOR_ARENA_SIZE` 改為 16,000,000），先把 DDR 填 `0xFF` 再跑：**5/5 PASS，共 748,630,211 cycles**（每筆約 149.7M）。相比 step 8 的 1,677,175,596 約快 2.24×，相比模板 263.12G 約快 351×。
- 目前每筆的分布：LAYERNORM 91.6M（61%，CPU，受 32 KB D-cache 限制）、FC 27.2M、SOFTMAX 17.9M、TRANSPOSE 6.4M、ADD 3.9M。

**B：D-cache 加大到 128 KiB（2026-12-17）**：

- 原因：LayerNorm 每個元素要隨機查 3 張 64 KB 的表。板上量測一次 D-cache miss 約 50 cycles；隨機查表在 32 KiB cache 下，64 KB 的表要 39 cycles、128 KB 要 52 cycles，命中時只要 13 cycles。
- 改動（TA 12/3 允許修改 cache 大小）：
  - `dcache_pro` 與底下的 way／tag／data／LRU 模組改成以 `IDX_W` 參數化；D-cache 從 2 ways × 512 sets 改為 **2 ways × 2048 sets**（32-byte line 不變，AXI 不變）。
  - NPU 的 coherence walk 改為逐一掃 2048 個 set，每次約 2k cycles。
- timing（65 MHz）：
  - cache 加大後，BRAM 74%→92%，布局變擠，原本就最緊的兩條 CPU 路徑失敗。兩處都用 RTL 修，沒有改 xdc 或 build script：
    - `redirect_valid_o` 改寫成邏輯等價、但不經過 RAS clear 的形式；
    - D-cache 的 set index 加 `max_fanout`，縮短到 2048 深 tag LUTRAM 的繞線。
  - 結果：WNS +0.134 ns、WHS +0.003 ns，0 條違規；BRAM 92.2%、LUT 58.9%。
- 驗證：
  - `make -C Platform/hw/tests/npu test` 全部 PASS；`dcache_coh_test.cc` 的記憶體範圍放大到 384 KB，熱區比 cache 大；故意讓 walk 只掃前 512 個 set，測試會失敗。
  - 上板（同一塊板子、同一份 HEAD 軟體）：baseline **748,181,000** → 128 KiB **681,182,614** cycles（5/5 PASS，兩輪結果相同），**快 8.95%**。
  - NPU 壓力測試與「非對齊 store 緊接 `START`」race 測試各 48/48 正確；平台測試結果和之前相同（只有已知的 NPU stub check）。
- 每種 op（test 0，profiling build）：LAYERNORM 91.6M→**78.6M**、TRANSPOSE 6.4M→5.8M，其餘持平。LayerNorm 每個元素的隨機表工作集約 192 KB，仍大於 128 KiB；若 C 改用較小的表組合，讓工作集放得進 128 KiB，還能再省。
- hold 餘量只剩 +0.003 ns：之後任何 RTL 修改都要重跑 build，確認 WNS／WHS ≥ 0。

**C：配合 128 KiB D-cache 的 LayerNorm／SOFTMAX 調整（2026-12-17）**：硬體用 B 的 `d35bf7a`（本機重新 build：WNS +0.134 ns、WHS +0.003 ns，上板 5/5 PASS、681,149,584 cycles，和 B 的結果一致）。每一項單獨上板量測（profiling build，test 0），全部在 host_sim 對原始模型 5 筆 public + 30 筆隨機輸入 BIT-EXACT。

| 項目 | LAYERNORM | 每筆總 cycles | 結果 |
| --- | --- | --- | --- |
| 起點（128 KiB D-cache） | 78.7M | 136.2M | |
| 殘差 ADD 改用整數運算（不查 64 KB 表） | 102.0M | 159.6M | 不保留（變慢） |
| 最後的 ADD 改用整數運算 | 103.2M | 160.7M | 不保留（變慢） |
| 兩者都改 | 126.5M | 184.1M | 不保留（變慢） |
| LayerNorm 迴圈展開 4 次，row 總和併入殘差 ADD 那一趟 | 62.5M | 120.0M | 改用 8 次 |
| **LayerNorm 迴圈展開 8 次** | **61.2M** | **118.8M** | 保留（`AAML_LN_UNROLL=8`） |
| **SOFTMAX 迴圈展開 8 次**（SOFTMAX 17.8M→16.4M） | 61.2M | **117.3M** | 保留（`AAML_SOFTMAX_UNROLL=1`） |

- 分析：模擬器量到 LayerNorm 每筆 43.9M 個指令、板上 78.7M cycles（CPI 1.79），每個元素約 46 個指令。把查表換成整數運算反而更慢，表示加大 cache 後瓶頸已經不在 miss，而在指令數；迴圈展開主要省下指標遞增和分支。
- 最終驗證：`make sw_build` 預設 build，先把 DDR 填 `0xFF` 再跑：**5/5 PASS，共 586,615,438 cycles**（每筆約 117.3M）。比 128 KiB 起點的 681.1M 快 13.9%，比模板 263.12G 約快 449×。

**C：純軟體的第二輪調整（2026-12-17）**：硬體仍用 B 的 `d35bf7a`。每一項單獨上板量測（profiling build，test 0），且全部在 host_sim 對原始模型 BIT-EXACT。

| 項目 | 改動 | 每筆總 cycles | 結果 |
| --- | --- | --- | --- |
| 起點（`a75456d`） | | 117.3M | |
| LayerNorm 查表 base 指標固定在單一暫存器（`AAML_LN_PTR=1`） | 每個元素少 3 個指令；LN 61.2M→58.6M | 114.6M | 保留 |
| SOFTMAX exp 表反向存放、指標走訪、拿掉下界 clamp（`AAML_SOFTMAX_REV=1`） | SOFTMAX 16.4M→15.9M | 114.3M | 保留 |
| 剩下 2 個殘差 ADD 也併進 LayerNorm（`rewrite_model` 的 shape 判斷改成「元素數和最後一維相同」） | ADD op 消失（−3.8M），LN +1.6M；94→92 個 op | 112.1M | 保留 |
| LayerNorm 一次讀 4 byte（原本列為候選） | 拆開 signed byte 要 2 個指令，比 `lb` 多 | — | 沒做 |

- 最終驗證：`make sw_build` 預設 build，先把 DDR 填 `0xFF` 再跑：**5/5 PASS，共 560,820,873 cycles**（每筆約 112.2M），比 `a75456d` 的 586.6M 快 4.4%。
- FC（NPU）量測：`APP_DEFINES="-DTFLM_OP_PROFILE -DNPU_JOB_PROF"` 會在每筆 test 後印出每種矩陣大小的 NPU 工作 cycles（預設 build 不含這段）。目前每筆 NPU 合計 29.4M，主要損失是換 W slab 時的等待（約 4.2M）和 tile 輸出時陣列閒置（約 4.5M）。

**B：TRANSPOSE 併入 BATCH_MATMUL、NPU 載入／輸出重疊（2026-12-17）**：起點是 C 的 `2b01c88`。以下全部在同一塊板子、預設 `make run` 韌體、65 MHz 量測，5/5 PASS。

| 項目 | 5 筆 cycles | 相對 `2b01c88` |
| --- | --- | --- |
| C `2b01c88`（HEAD bitstream；C 自測 560.8M，差約 0.8%） | 565,073,499 | |
| + TRANSPOSE 併入 BATCH_MATMUL（純軟體） | 533,238,229 | −5.6% |
| + NPU 載入／輸出與計算重疊、`MEM.v` timing 修正（新 bitstream） | **499,935,341** | **−11.5%** |

整合後的 main 重新 build 再跑一次為 500,256,767（差 0.06%）。相對今天的 HEAD `d35bf7a`（681,182,614）快 26.6%，每筆約 100M cycles。

- 軟體（host_sim 對原始模型 5 筆 public + 30 筆隨機輸入 BIT-EXACT）：
  - `rewrite_model` 新增 TRANSPOSE (0,2,1,3) 併入 BATCH_MATMUL：Q、K、V 輸入與 P·V 輸出不再轉置，NPU 以 row stride `heads·d`、head（batch）stride `d` 直接讀寫 `[token][head][d]`；BATCH_MATMUL 多一個 int32 常數輸入標記哪些運算元保留原排列（`batch_matmul.cc` `PrepareFolded`）。模型剩 72 個 op，沒有 TRANSPOSE 和 ADD。
  - `rewrite_model` 的 `LiveProducer` 對 rewrite 新增的常數 tensor 回傳 -1（原本會讀超出 `producer` 範圍）。
- NPU（Verilator `make -C Platform/hw/tests/npu test` 全部 PASS）：
  - B `npu_dispatch.v`：W 與 X 載入分成兩條命令流（X 優先，X slot 滿時由 W 填空檔），下一個 W slab 在目前 slab 計算時就載入；送 tile 與收結果分開，每個 tile 有一筆 context（Y 位址、寬度、是否為 slab 最後一個 tile）。
  - A `npu_gemm.v`：FLUSH 後把 partial sum 複製到輸出暫存，PE 立即接下一個 microtile，requant 與結果輸出和下一個 microtile 重疊；Q slot 鎖到最後一個結果進入 requant pipeline。`gemm_test.cc` 依新約定調整（`tile_ready` 可早於 `tile_done`）。
  - 這兩項對應 C 用 `NPU_JOB_PROF` 量到的損失（換 W slab 等待約 4.2M、tile 輸出時陣列閒置約 4.5M）。模擬：125×512×512 FC 413,832 → **288,702** cycles；QK（8 heads）229,362 → 128,742；P·V（8 heads）198,918 → 106,038。
- CPU timing：`MEM.v` 的 D-cache 位址／資料／mask 改由暫存器 `slow_active` 選擇（不再等 fast-path 解碼），只在 D-cache 不使用位址的 cycle 與原本不同。只改 NPU 時，CPU 的 D-cache hit 路徑因布局改變而失敗（WNS -0.370 ns）；加上此修正後 **WNS +0.031 ns、WHS +0.009 ns**，0 條違規。餘量很小，之後任何 RTL 修改都要重跑 build 確認。
- 上板驗證（新 bitstream）：Golden 5/5 PASS；平台測試和之前相同（只有已知的 NPU stub check）；NPU 壓力測試與「非對齊 store 緊接 `START`」race 測試各 48/48 正確。
- 每種 op（test 0，profiling build）：LAYERNORM 60.0M、FC **21.4M**、SOFTMAX 16.9M、BATCH_MATMUL 0.9M，TRANSPOSE 與 ADD 已不存在；合計 **99.9M**（C 在 `2b01c88` 量到 112.1M）。
- 試過但不保留：
  - 另一版 LayerNorm（一次讀 4 byte、`MUL(x, t127)` 用 `mulhsu` 計算、`SUB` 列快取）與 SOFTMAX 輸出改用 `mulhu`：LayerNorm 每筆 67.2M，比 C 的 60.2M 慢，改用 C 的版本。
  - 70 MHz：瓶頸是 D-cache tag（2048 深 LUTRAM）→ hit → 前端 admission 的單一 cycle 路徑，要 4-way 化 cache 或延後 admission 才能解，代價大於 7.7% 的時脈收益。

**B：LayerNorm 與 SOFTMAX 改由 NPU 執行（2026-12-18）**：起點是 `6a9142e`。同一塊板子、預設 `make run` 韌體、65 MHz，5/5 PASS。

| 項目 | 5 筆 cycles | 相對起點 |
| --- | --- | --- |
| `6a9142e` | 500,256,767 | |
| + LayerNorm 引擎、SOFTMAX 引擎（新 bitstream） | **135,181,234** | **−73.0%（快 3.70×）** |

每種 op（test 0，profiling build）：

| op | 之前 | 現在 |
| --- | ---: | ---: |
| FULLY_CONNECTED | 21.4M | 20.9M |
| AAML_LAYERNORM | 60.0M | **4.1M** |
| BATCH_MATMUL | 0.9M | 0.9M |
| SOFTMAX | 16.9M | **0.46M** |
| TANH、GATHER 等 | 0.7M | 0.7M |
| 合計 | 99.9M | **27.1M** |

- 介面：沿用同一個 `START` 指令和 96-byte descriptor，flags 新增 LAYERNORM 與 SOFTMAX 兩種工作（`DESIGN.md` §1）。AXI、memory map、時脈都不變。
- `npu_ln.v`：只做查表、加總和門檻比較，表就是 C 的 kernel 在 Prepare 建好的那些；4 張 64 KB 表放在 GEMM 閒置時的 W 緩衝，不增加 BRAM 和 DSP。125×512 一個工作約 29 萬 cycles（CPU 約 350 萬）。
- `npu_softmax.v`：和 TFLM 參考 softmax 相同的整數運算，乘法共用 GEMM 的 requant 管線。1000×125 一個工作約 23 萬 cycles（CPU 約 800 萬）。
- 軟體（C 的檔案）：`aaml_layernorm.cc`、`softmax.cc` 在 Prepare 建 descriptor，Eval 改送 NPU；形狀不支援、單列的 LayerNorm、或 `NPU_ENABLE=0` 時走原本的 CPU 路徑。`npu_driver`、`npu_sw_model`、`rv_sim.py` 都支援兩種新工作。
- CPU timing：只加 LayerNorm 引擎時，「D-cache tag 比對 → 放行下一個 load/store → 前端」這條路徑在 65 MHz 違規（WNS −0.650 ns）。改成前一個 load/store 完成的那個 cycle 才放行下一個（`PipelineCtrl.v`），連續的記憶體指令多 1 cycle。dispatcher 的 descriptor 檢查也拆成每拍一步。結果 **WNS +0.137 ns、WHS +0.013 ns**，0 條違規；LUT 67.6%、slice 95.9%、BRAM 92.2%、DSP 100%。
- 驗證：
  - `make -C Platform/hw/tests/npu test` 全部 PASS：LayerNorm 用隨機表比對，SOFTMAX 直接比對 TFLM 參考實作，另有未對齊、寫入端反壓、髒 cache、錯誤 descriptor 和 AXI 錯誤的案例。
  - 新增 `make -C Platform/hw/tests/cpu test`：隨機 RV32IM 程式在 CPU RTL 和指令集模擬器上比對暫存器、記憶體和 MMIO 順序，執行中穿插 NPU 的 cache walk。1500 個程式通過；故意改壞放行條件都會失敗。
  - host_sim 對原始模型 5 筆 public + 30 筆隨機輸入 BIT-EXACT。
  - 上板：75 個 LayerNorm 工作（4,800,000 bytes）和 10 個 SOFTMAX 工作（1,250,000 bytes）逐 byte 和 CPU 路徑比對，0 個不同；NPU 壓力測試與「store 緊接 `START`」race 測試各 48/48；平台測試和之前相同（只有已知的 NPU stub check）。
- 下一步：FC 占 77%。PE 現在每個用 2 顆 DSP（乘法、累加各一），合成 1 顆就能把陣列加大到約兩倍；同時要加大 K=512 時的 W slab，減少 X 重複載入。

**A/B：PE 陣列 7×32、FC 改成 X 常駐（2026-12-18）**：起點是 `78dc288`。同一塊板子、預設 `make run` 韌體、65 MHz，5/5 PASS。

| 項目 | 5 筆 cycles | 相對起點 |
| --- | --- | --- |
| `78dc288` | 135,181,234 | |
| + 7×32 PE、X 常駐 FC、TANH 查表（新 bitstream） | **93,119,831** | **−31.1%（快 1.45×）** |

每種 op（test 0，profiling build）：FULLY_CONNECTED 20.9M → **12.8M**、TANH 0.43M → **0.01M**、BATCH_MATMUL 0.92M → 0.97M，其餘不變；合計 27.1M → **18.6M**。

- 為什麼能加大陣列：原本每個 PE 用兩顆 DSP（乘法一顆、累加一顆），合成報告顯示 240 顆 DSP 全用完。改寫後乘法與累加在同一顆 DSP（tile 的第一個 K 元素讓累加器從頭開始），224 個 PE 只用 224 顆，加上 requant 4 顆、CPU 4 顆共 232/240。LUT、BRAM 都沒有增加。
- `npu_gemm.v`（A 的模組）：陣列 8×16 → 7×32；每個 PE 在 tile 的最後一個 K 元素經過後自己存下結果，下一個 tile 不必等陣列排空。W 緩衝的 lane 排列讓 32 欄每 cycle 各讀一個 lane；slab 寬度隨 K 改變（K≤512 時 256 欄）。LayerNorm 查表沿用原本的位址排列。A 的 `gemm_test.cc` 依新尺寸調整後全部 PASS（含 INT32 中間值）。
- `npu_dispatch.v`：stripe 7 列、tile 32 欄（一列結果分成兩段寫回）。FC 在 M≥32 時改成 X 常駐：整個 X 只載入一次放進 W 緩衝，W 的列每 7 個連同 Qparams 流經 X slots，結果逐欄讀出。原本 K=2048 的 FFN2 每次要讀 3.1 MB（X 每個 W slab 重讀一次），現在 1.25 MB。運算、捨入完全相同。
- 模擬（`make -C Platform/hw/tests/npu test` 全部 PASS，新增真實大小的 FC 與 X 常駐邊界案例：M=32、33、100，N=125，未對齊與奇數 stride）：125×512×512 289K → 175K、FFN1 1,117K → 624K、FFN2 1,112K → 697K cycles。舊版這三種 FC 在板上量到的 cycles 和模擬相差 1% 以內。QK（K=64）155K，比原本 129K 慢：K 很短時受結果輸出速度限制，每筆推論多約 5 萬 cycles。
- `tanh.cc`（新 patch）：Prepare 用參考 int8 Tanh 算出 256 種輸入的輸出，Eval 查表；host build 每次執行都和參考實作比對。
- timing：WNS +0.212 ns、WHS +0.008 ns，0 條違規；LUT 67.6%、slice 97.2%、BRAM 90.7%、DSP 96.7%。
- 驗證：
  - 上板：一筆推論的 38 個 FC 工作（3,142,146 bytes，含 X 常駐與一般模式）逐 byte 和 CPU 參考實作比對，0 個不同；NPU 壓力測試與「store 緊接 `START`」race 測試各 48/48；平台測試和之前相同。
  - host_sim 對原始模型 5 筆 public + 30 筆隨機輸入 BIT-EXACT。

### FFN2 跳零（2026-12-19）

以 `d40016e` 為基準。Arty A7 使用 65 MHz 和預設韌體，5 筆公開 Golden 全部通過。

| 版本 | 5 筆推論總 cycles | Golden |
| --- | ---: | ---: |
| `d40016e`（7×32 PE） | 93,119,831 | 5/5 |
| FFN2 跳零 | **83,028,815（−10.84%）** | **5/5** |

- 整機 post-route WNS **+0.178 ns**、WHS **+0.011 ns**，0 條 timing 違規。全晶片 LUT 64.8%、slice 96.1%、BRAM 90.7%、DSP 96.7%。板上 UART 顯示五筆合計 1,277 ms。
- NPU 載入 activation 時建立 32-token tile 的遮罩，跳過整組為零的 K 位置。韌體用 `x_offset=128` 把 FFN2 的 activation 中心化，Qparams 存原始 bias。條件與排程見 [DESIGN.md §5](./DESIGN.md#ffn2-跳零)。
- 從 5 筆公開和 30 筆隨機輸入擷取 245 個完整尺寸的 FFN2 工作。約 72.0% 的 K 位置在其 32-token tile 中全為零。Verilator 平均每個工作從 697,116 降至 461,534 cycles（−33.79%），所有 INT8 輸出與 TFLM 參考逐 byte 相符。
- `make -C Platform/hw/tests/npu test` 全部通過。新增全零 tile、非零尾端，以及下一筆工作遇到寫回反壓的測試。整合後的 host_sim 在 5 筆公開和 30 筆隨機輸入上也與原始模型逐位元一致。

### LayerNorm pipeline 與 75 MHz（2026-12-19）

以 FFN2 跳零的 `37bfa07` 為基準，同一塊 Arty A7、預設韌體，5 筆公開 Golden 全部通過。每一步各 build 一份 bitstream 上板。

| 版本 | 時脈 | 5 筆推論總 cycles | UART 時間 | Golden |
| --- | ---: | ---: | ---: | ---: |
| `37bfa07`（D-cache 128 KiB） | 65 MHz | 83,028,815 | 1,277 ms | 5/5 |
| D-cache 改回 32 KiB | 70 MHz | 82,803,821 | 1,182 ms | 5/5 |
| + LayerNorm 三段管線 | 70 MHz | 74,335,258（−10.2%） | 1,061 ms | 5/5 |
| + dispatcher 暫存器 | **75 MHz** | **74,988,180** | **999 ms（−21.8%）** | **5/5** |

- D-cache：LayerNorm 和 SOFTMAX 改由 NPU 執行後，CPU 不再隨機查 64 KB 的表，128 KiB 已沒有效益（cycles 幾乎不變），只占 BRAM 和 timing。改回 32 KiB 後 BRAM 90.7%→73.0%，coherence walk 從約 2048 降到約 512 cycles。
- 時脈：HEAD 在 70 MHz 只差一條路徑（WNS −0.089 ns，D-cache FSM → tag LUTRAM → 寫回）；32 KiB 版 70 MHz 通過（WNS +0.138 ns）。75 MHz 時剩下 4 條違規都在 descriptor 暫存器 → `kw_log`／slab 寬度 → reader 長度，把 `kw_log`、`slab_log`、`slab_cols`、`xs`、`sparse_x` 改為暫存器（它們在 T_CHECK 之後才用到，Verilator 每個工作的 cycles 完全相同）。80 MHz 沒通過（WNS −0.587 ns，56 條）。
- 75 MHz 的 cycles 比 70 MHz 多 0.65M：MIG 的 DDR 時脈不變，同一次 DDR 存取換算成 CPU cycles 變多。
- LayerNorm 管線：見 [DESIGN.md §5](./DESIGN.md)。Verilator 125×512 工作 291,282 → 159,960 cycles；其他形狀也都縮短。
- 75 MHz 最終版 timing：WNS **+0.128 ns**、WHS **+0.006 ns**，0 條違規；LUT 64.9%、slice 94.9%、BRAM 73.0%、DSP 96.7%。
- 驗證：`make -C Platform/hw/tests/npu test` 93 項全部 PASS（D-cache 32 KiB 的 coherence 測試也通過）；三份 bitstream 上板各 5/5 PASS。

### Vivado 2024.1 timing（2026-12-19）

助教以 `make prog` 從原始碼重新 build，據同學轉述使用 Vivado 2024.1。上一節的 bitstream 都是用本機的 Vivado 2025.2 build 的。改用 2024.1 後，`e097879` 在 75 MHz 有 8 條違規，WNS **−0.126 ns**。這台伺服器裝了 2024.1 後，重現出同樣 8 條、同樣的 slack，與同學的結果逐條相同：

| 路徑 | slack（2024.1） | 修正 |
| --- | ---: | --- |
| 暫存器檔（負緣寫入，只有半個週期）→ RAS 驗證用的 jalr 目標暫存器 | −0.126 ns | `Backend_top.v`：拿掉加法器，直接存 rs1；RAS 只預測 `ret` 類 jalr，偏移為 0 時目標就是 rs1，偏移不為 0 時標為不可信，走原本的 EX 重導向 |
| `issue_k` → 稀疏遮罩 → `issue` → 92 個 X/W BRAM 的讀取致能 | −0.116 ns | `npu_gemm.v`：FEED 期間每拍都讀，資料只在 `bram_valid` 時使用；FEED 期間 active slot 不會被寫入 |
| WB 轉送 → 分支比較 → 前端指令佇列 | −0.072 ns | 前兩項修正後佈局改變，這條變成 +0.22 ns |

另外兩項是 80 MHz 實驗時找到的近臨界路徑，一併保留：
- `npu_dispatch.v`：下一個 tile 的大小與 last 旗標改為暫存器。tile_fire 不會連續兩拍發生，所以使用時一定是最新值。
- `npu_ln.v`：寫表訊號延後一拍送出。LN 執行時 GEMM 閒置，寫入不會被擋下，`loads_pending` 也涵蓋這一拍。

結果（Vivado 2024.1，75 MHz，同一份 75 MHz 韌體）：

| bitstream | WNS | WHS | 上板 | 5 筆推論總 cycles |
| --- | ---: | ---: | ---: | ---: |
| `e097879`（2025.2 build，上一節） | +0.128 ns | +0.006 ns | 5/5 | 74,988,180 |
| `e097879`（2024.1 build） | −0.126 ns | +0.006 ns | 5/5 | 76,611,099 |
| **本版（2024.1 build）** | **+0.098 ns** | **+0.012 ns** | **5/5** | **76,611,678（1,021 ms）** |

- 同一份 RTL，用 2024.1 build 比用 2025.2 build 多 2.2% cycles。本版和 `e097879` 在 2024.1 下只差 579 cycles，所以差異來自 Vivado 版本，而不是這次的修改。兩版 Vivado 產生的 IP 設定檔只有中繼資料不同。多出的 cycles 可能來自 CPU 時脈與 MIG 時脈之間跨時脈同步的延遲。
- 資源：LUT 68.1%、slice 95.6%、BRAM 73.0%、DSP 96.7%。
- 驗證：`make -C Platform/hw/tests/npu test` 93 項 PASS，每個工作的 cycles 和修改前完全相同。`make -C Platform/hw/tests/cpu test` 新增偏移 4 的 return（`jalr x0, 4(ra)`，呼叫後放一條應被跳過的指令），2000 個隨機程式 PASS。把新的偏移檢查拿掉後，測試在第 1 個程式就失敗。
- 80 MHz（2025.2）：以上修正後，最差路徑變成 WB 轉送 → 分支比較 → 前端指令佇列，WNS −0.596 ns，823 條違規。要過 80 MHz，必須把分支重導向拆成兩拍。已實作並通過 CPU 隨機測試（2000 個程式），2024.1、75 MHz 下 WNS +0.119 ns，上板 5/5、76,504,328 cycles；但目前沒有收進 main。

### 80 MHz 與 `[K][N]` 權重 4 bytes/cycle（2026-12-20）

以 `c6a69fe` 為基準，全部用 Vivado 2024.1 build。

**逐 job profile（`-DNPU_JOB_PROF`，75 MHz，test 0）**：FC 共 11.0M cycles，已接近 224 MAC/cycle 的計算下限。偏慢的是 `P·V`：6 個常數 attention 層的 `P·V`（M=1、N=64、K=125、8 heads）每個 66.2K cycles，2 個真 attention 層的 `P·V`（125×64×125、8 heads）每個 110K cycles。原因是 `P·V` 的 V 是 `[K][N]` layout，載入時走 byte 模式，每 cycle 只寫 1 byte。

**修改：**
- `[K][N]` W 每 cycle 4 bytes（`npu_dispatch.v`、`npu_gemm.v`）：W 起點、row stride、batch stride（多 batch 時）都是 4-byte 對齊時，AXI 讀取改用多 byte 模式。一個 32-bit word 是同一個 K 的 4 個相鄰欄，GEMM 新增 `w_spread` 輸入，把 4 個 bytes 各寫進 4 個 W bank 的同一個位址。片上排列不變，計算不變。未對齊的工作仍走 byte 模式。模型裡的 `P·V` 全部符合對齊條件，軟體不用改。
- CPU 分支重導向改為暫存器（`Backend_top.v`、`PipelineCtrl.v`）：EX 算出的重導向晚一拍送到前端。分支、跳躍或 fence 在 EX 時，ID 不送新指令進 EX，所以錯誤路徑的指令不會執行。每個分支／跳躍／fence 多 1 cycle。BTB 的訓練也晚一拍，只影響預測，不影響正確性。
- 80 MHz 的兩條違規路徑：dispatcher 的 W slab 寬度原本由 `n − w_slab` 減法算出（19 級邏輯），改成倒數計數器 `w_left`；D-cache 仲裁器 `replay_valid`（扇出 71）→ tag 查找 → FSM，改由一份專用的複本 `replay_addr` 選位址。
- `PLATFORM_CLOCK_HZ` 75 → **80 MHz**。

**Verilator**（`abi_test.cc` 新增 6 項：對齊的 `P·V`、`pv_one_row`，以及 N=125／512、K=64／125／2048、多 head、起點非 16-byte 對齊、row stride 不是 4 的倍數（走 byte 模式）的邊界工作）：

| 工作 | 修改前 | 修改後 |
| --- | ---: | ---: |
| `P·V` 125×64×125、8 heads | 105,264 | 80,754 |
| `P·V` 1×64×125、8 heads | 65,016 | 22,446 |
| 9×125×64 | 10,062 | 4,644 |
| 10×512×125、2 heads | 133,128 | 47,988 |
| 8×125×2048 | 274,770 | 106,296 |

未對齊的工作 cycles 不變。

**Timing（Vivado 2024.1，80 MHz）**：

| 版本 | WNS | TNS | WHS |
| --- | ---: | ---: | ---: |
| `c6a69fe` + 分支重導向 | −0.171 ns | −3.720 ns（32 條） | +0.014 ns |
| **本版** | **+0.052 ns** | **0** | **+0.011 ns** |

最差路徑是 CPU 的 EX → EX/MEM 結果暫存器（+0.052 ns）。資源：LUT 67.8%、slice 95.5%、BRAM 73.0%、DSP 96.7%。

**上板（Arty A7，預設 `make run` 韌體）**：

| bitstream | 時脈 | 5 筆推論總 cycles | UART 時間 | Golden |
| --- | ---: | ---: | ---: | ---: |
| `c6a69fe` | 75 MHz | 76,611,678 | 1,021 ms | 5/5 |
| **本版** | **80 MHz** | **77,077,600** | **963 ms（−5.7%）** | **5/5** |

- cycles 比 75 MHz 多 0.6%：`P·V` 省下的 cycles 被抵掉一部分。可能的原因是 MIG 的 DDR 時脈不變，每次 DDR 存取換算成 CPU cycles 變多（70→75 MHz 時也多了 0.9%），以及每個分支多 1 cycle。
- 驗證：`make -C Platform/hw/tests/npu test` 99 項 PASS；`make -C Platform/hw/tests/cpu test SEEDS="1 1000"` 1000 個隨機程式 PASS。
- 80 MHz 的 setup 餘量只有 +0.052 ns，之後任何 RTL 修改都要用 2024.1 重跑 build 確認。

### DDR 讀取診斷與 64-beat burst（2026-12-20）

以 `3120e96`（80 MHz，963 ms）為基準，全部用 Vivado 2024.1 build、同一塊板子。

**FFN1 為什麼變慢。** 80 MHz 的逐 job profile 中，FFN1（125×2048×512）每個 669K cycles，Verilator 只要 624K。75→80 MHz 時 FFN1 的 cycles 多了 5.8%，實際時間（約 8.4 ms）卻幾乎不變，表示它在等 DDR。

MIG（`mig_b.prj`）的位址對應是 BANK_ROW_COLUMN：DDR 位址每 32 MiB 是同一個 bank，一個 DDR row 是 2 KiB。模型權重大多在 bank 0，tensor arena 在 bank 1。診斷韌體（`-DNPU_DDR_DIAG`）跑完 5 筆測試後，重播同一個工作，只改 W、Y 的位置或 Y 的 row stride（每種 3 次，兩輪結果一致）：

| 重播 | cycles |
| --- | ---: |
| FFN1 原樣（W 在 bank 0，Y 在 bank 1） | ~667K |
| FFN1，W／Y 移到其他不同 bank | ~665–666K |
| FFN1，W 和 Y 在同一個 bank | ~671–672K |
| FC 125×512×512，Y stride 512／1024 | 173.4K／173.4K |
| FC 125×512×512，Y stride 2048 | **184.3K** |

- bank 位置只差 1% 以內。差別在 Y stride：2048 時每個 token 的輸出都在不同 DDR row，FC 的 74 個 7-row group 共多 10.9K；按 group 數換算到 FFN1（293 個）正好是 43K，也就是板上和 Verilator 的差距。

**讀取 DMA。** M=1 的 FC 幾乎只有讀取，卻只跑到 3.1–3.3 B/cycle（32-bit 埠上限 4）。讀取 DMA 原本最多 4 個 16-beat burst 在途（256 bytes），DDR 延遲下不夠填滿。兩個變體（只改 `npu_axi_rd` 的參數，AXI master、埠、`ARSIZE`、`ARBURST` 都不變）：

| 版本 | 在途 | WNS | WHS | 5 筆推論總 cycles | UART 時間 |
| --- | --- | ---: | ---: | ---: | ---: |
| `3120e96` | 4 × 16 beats（256 B） | +0.052 ns | +0.011 ns | 77,077,600 | 963 ms |
| V1 | 8 × 16 beats（512 B） | +0.078 ns | +0.005 ns | 71,725,863 | 896 ms |
| **V3（本版）** | **4 × 64 beats（1 KiB）** | **+0.118 ns** | **+0.013 ns** | **71,142,652** | **889 ms（−7.7%）** |

test 0 逐 job（`-DNPU_JOB_PROF`，同一種工作的 cycles 加總）：

| 工作 | `3120e96` | V1 | V3 |
| --- | ---: | ---: | ---: |
| FFN2 125×512×2048 ×7 | 3,081,866 | 2,638,459 | **2,518,010**（−18.3%） |
| FFN1 125×2048×512 ×7 | 4,686,336 | 4,340,747 | 4,340,799（−7.4%） |
| M=1 FC（512×512 ×7、2048×512、512×2048） | 1,216,847 | 1,064,139 | 1,064,139（−12.5%） |
| LayerNorm ×15 | 2,293,721 | 2,139,387 | 2,140,140（−6.7%） |
| FC 125×512×512 ×14 | 2,425,359 | 2,388,733 | 2,388,737（−1.5%） |

- FFN1 降到每個 620K，低於 Verilator 的 624K：讀取在途夠多後，被輸出寫回擋住的等待也被蓋過，所以不需要另外合併寫回。
- V1 和 V3 只在 FFN2 不同（V3 少約 120K）。FFN2 現在約達讀取上限的 91%，M=1 FC 約 90%。
- Verilator 的 DDR 模型延遲只有 3–14 cycles，所以模擬中三版 cycles 只在雜訊範圍內變動，必須上板量。
- 驗證：`make -C Platform/hw/tests/npu test` 99 項 PASS；上板 5/5 PASS。`abi_test.cc` 的讀取 burst 檢查原本是自訂的 ≤16 beats，改為 AXI4 的上限（≤256 beats、不跨 4 KiB），並把模型中 malformed 標記移到較高位元，讓 256 beats 也能正確模擬。
- 資源：LUT 68.2%、slice 95.9%、BRAM 73.0%、DSP 96.7%。

### LayerNorm 門檻量化（2026-12-20）

以 `7888418`（V3，80 MHz，889 ms）為基準，全部用 Vivado 2024.1 build、同一塊板子。

**為什麼慢。** V3 的 test 0 中，15 個 LayerNorm 工作（125×512）共 2,140,140 cycles，每個 121K–177K。每個工作開始時要把殘差 ADD、SUB、`MUL(x, t127)`、最終 ADD 的查找表（各 64 KB，SUB 只讀用到的列）讀進 GEMM 的 W 緩衝，約 213 KB，板上約 5.3 萬 cycles。

**作法。** 這 4 步都是把一個整數 requantize 成 int8：ADD／SUB 是兩個運算元各自換算後的和，MUL 是 `(x−zx)(t7−z7)`。requantize 對該整數單調不減，所以結果就是「滿足 `thr[i] ≤ v` 的最大 `i`」減 128，255 個門檻即可精確表示。

- 每一步改用兩個 256 項的 int32 表（一塊 BRAM），再接 8 級管線化的門檻二分搜尋（第 j 級的 2^j 個門檻放在 LUTRAM）。MUL 用一個 DSP。
- kernel 在 Prepare 用 TFLM 參考運算算出表和門檻。
- 每個工作只讀一塊 13,312 bytes 的參數區。LayerNorm 不再借用 GEMM 的 W 緩衝，`npu_gemm.v` 的查表埠和 dispatcher 的對應 mux 都拿掉。
- LAYERNORM descriptor 格式改變（`DESIGN.md` §1），矩陣工作不變。

**載入在途數。** 只做門檻量化（A 版）後，同樣是 125×512 的工作，板上仍在 73K–126K 之間，而 Verilator 只要 73,272。V3 的資料裡，兩個查表 miss 次數相同的工作也差了 55K，所以原因不是 miss。

- 載入端原本最多只讓 2 個 64-byte 片段在途。板上讀取來回約 80 cycles，含殘差 ADD 的一列（1 KB）要約 640 cycles 才讀完，比輸出段的每列 535 cycles（n+23）慢。
- Verilator 的 DDR 延遲只有 3–14 cycles，所以模擬中看不出來。
- B 版只把上限改成 4 個（256 bytes），其餘和 A 版相同。

| 版本 | WNS | WHS | 5 筆推論總 cycles | UART 時間 | test 0 LayerNorm ×15 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V3 `7888418` | +0.118 ns | +0.013 ns | 71,142,652 | 889 ms | 2,140,140 |
| A：門檻量化，載入 2 片在途 | +0.021 ns | +0.010 ns | 67,365,070 | 842 ms | 1,388,825（−35.1%） |
| **B（本版）：載入 4 片在途** | **+0.021 ns** | **+0.013 ns** | **66,079,836** | **825 ms（−7.1%）** | **1,142,229（−46.6%）** |

- B 版 15 個工作中有 14 個在 73.2K–78.0K，接近 Verilator 的 73,272，也就是輸出段每 cycle 1 個元素的上限。A 版有 10 個在 90K–126K。
- 剩下 LN0（embedding 之後的第一個）約 99.9K，原因還沒查。
- 其他工作的 cycles 幾乎不變（FFN2 約少 1%）。
- 驗證：
  - host_sim 用原始模型跑 5 筆 public 和 30 筆隨機輸入，BIT-EXACT（70 個值 0 個不同），LayerNorm 仍全部走 NPU（每次推論 65 個工作）。
  - host 版的 Prepare 對每個 LayerNorm op，把門檻算出的結果和原本 4 張 64 KB 表逐項比對（各 65,536 項）。故意改壞一個門檻時 Prepare 會失敗。
  - `make -C Platform/hw/tests/npu test` 99 項 PASS。`abi_test.cc` 改用新格式，含結構化的門檻、錯誤 descriptor 和讀取錯誤注入。
  - 上板 A、B 兩版都是 5/5 PASS。
- 資源（B，和 V3 比）：LUT 69.9%（+1,092，其中 LUTRAM +804）、slice 94.4%、BRAM 75.2%（+3 RAMB36）、DSP 233（+1）。
- WNS 從 +0.118 降到 +0.021 ns，仍非負，但餘量變小。

### 1 列 LayerNorm 改用 NPU（2026-12-20）

以 `370058d`（B 版，825 ms）為基準。只改韌體，bitstream 沿用 B 版。

**原因。** CLS-only 改寫後，最後一層的 2 個 LayerNorm 只有 1 列。`AAML_LN_NPU_MIN_ROWS = 3` 讓少於 3 列的工作留在 CPU，這是以前每個工作都要先載入約 213 KB 查表時定的。門檻量化後每個工作只讀一塊 13 KB 的參數區，所以門檻改成 1 列。

| 版本 | 5 筆推論總 cycles | UART 時間 | test 0 cycles | 這 2 個 LayerNorm |
| --- | ---: | ---: | ---: | --- |
| B `370058d` | 66,079,836 | 825 ms | 13,086,301 | 在 CPU 上執行 |
| **本版** | **65,394,713** | **817 ms（−1.0%）** | **12,954,011（−132,290）** | NPU 工作 7,826 + 6,818 cycles |

- 驗證：
  - host_sim 用原始模型跑 5 筆 public 和 30 筆隨機輸入，BIT-EXACT（70 個值 0 個不同），每次推論的 NPU 工作從 65 個增為 67 個。
  - `make -C Platform/hw/tests/npu test` 103 項 PASS，新增 4 項 1 列、2 列的 LayerNorm 測試（含 other 只有一列、不含殘差 ADD）。
  - 上板 5/5 PASS。

### softmax 管線化與 GATHER 併入 LayerNorm（2026-12-20）

以 `5738df6`（1 列 LayerNorm，817 ms）為基準，用 Vivado 2024.1 build、同一塊板子。

**softmax。** 原本一次只處理一列：讀入並求最大值、加總 exp、算倒數（Newton）、輸出依序進行。現在三列同時在途、共四個列緩衝：輸出單元寫第 r 列時，求和單元處理第 r+1 列，載入端讀後面的列。Newton 的乘法和輸出共用 GEMM 的 requant 管線，每個請求附 tag 區分結果。Verilator 中 1000×125 的工作從 228,588 降到 135,192 cycles。

**GATHER。** test 0 的 op profile 中，word-embedding GATHER 在 CPU 上花 311,720 cycles：它把 125 列、共 64 KB 的 embedding 複製到 arena，每條 cache line 都會 miss。

- model rewrite 把它併入第一個 LayerNorm，這個 LayerNorm 改吃 `[30522,512]` 的表和 int32 ids。模型中不再有 GATHER op。
- CPU 在 Eval 檢查每個 id，並把 `ids[r]×512` 寫進參數區最後 1 KB（gather 時參數區為 14,336 bytes）。NPU 依 offset 從表讀每一列，並檢查每個 offset 不超過 descriptor 的 `gather_max`，超出時回報 `0x0603`。
- CPU fallback 也是依 id 直接讀表的列。
- 只有 LayerNorm descriptor 有變動（`DESIGN.md` §1）。

**時序。** 第一次 build WNS −0.173 ns，5 個失敗端點都在 CPU。NPU 只多約 650 個 LUT，但 slice 從 94.4% 升到 95.9%，兩條原本就很緊的 CPU 路徑因此超過時限：

- D-cache 的 NPU range flush 掃描，在同一個 cycle 內讀 tag、做兩個 27 位元範圍比較，再寫 valid LUTRAM 的寫入致能。現在先把結果存進暫存器，下一個 cycle（`CL_INV`）才清除，只有含範圍內乾淨 line 的 set 會多 1 個 cycle。
- EX 段 forwarding → ALU → 結果：移位量和 AND/OR/XOR 原本也經過減法用的 32 位元取負數進位鏈，現在直接用運算元 B。減法改成單一條進位鏈的 `A + ~B + 1`。

修正後 WNS +0.102 ns。

| 版本 | WNS | WHS | 5 筆推論總 cycles | UART 時間 | test 0 cycles | softmax ×2 | LN0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `5738df6` | +0.021 ns | +0.013 ns | 65,394,713 | 817 ms | 12,954,011 | 452,970 | 99,394 |
| **本版** | **+0.102 ns** | **+0.011 ns** | **62,787,984** | **784 ms（−4.0%）** | **12,477,983（−476,028）** | **273,139（−39.7%）** | **89,179** |

- test 0 的 CPU 端時間（總 cycles 減去 NPU 工作）從 452,577 降到 141,051，少了 311,526，就是 GATHER。
- NPU 工作共少 164,502：
  - softmax −179,831
  - LN0 −10,215
  - FFN2 +25,175，從 2,496,096 變為 2,521,271。V3 時也是 2,518,010，應是模型變動後 DDR 配置改變所致。
- LN0 變快應是因為 GATHER 不再把 64 KB 寫進 cache。以前 LN0 開始時的 clean walk 要寫回約 1,024 條 dirty line（32 KB），現在沒有。LN0 仍比其他 LN（約 73K）慢約 16K，原因還沒查。
- 驗證：
  - host_sim 用原始模型跑 5 筆 public 和 30 筆隨機輸入，BIT-EXACT（70 個值 0 個不同），每次推論 67 個 NPU 工作。強制 LayerNorm 走 CPU（`-DAAML_LN_NPU=0`）也 BIT-EXACT。`make model` 產生新模型時也會自動做同樣的比對。
  - `make -C Platform/hw/tests/npu test` 107 項 PASS。新增的 gather 測試涵蓋：
    - 從 100 列的表取 125 列
    - 表沒有對齊、stride 為奇數
    - 只有 1 列
    - offset 超出範圍時回報 `0x0603`，之後的工作仍能正常執行
    - 錯誤的 gather descriptor
  - CPU 修正：
    - 新舊 `ALU_top` 對所有 ALU 控制碼比對 3,200 萬組輸入，0 個不同。
    - `make -C Platform/hw/tests/cpu test` 300 個隨機程式 PASS。
    - D-cache 一致性測試 PASS。故意讓 `CL_INV` 不清除時，一致性測試會失敗。
  - 上板 5/5 PASS。
- 資源（和 `5738df6` 比）：LUT 70.8%（+594）、slice 96.1%、BRAM 75.2%、DSP 233。

### X 常駐重用（2026-12-20）

以 `628105f`（softmax 管線化與 GATHER 併入 LayerNorm，784 ms）為基準，用 Vivado 2024.1 build、同一塊板子。

**原因。** X 常駐 FC 每個工作都先從 DDR 載入整個 X，125×512 時是 64 KB。但這個 X 常常就是上一個 NPU 工作剛寫出的 Y（LayerNorm 之後的第一個 FC），或上一個 FC 剛讀過的同一個 X。

**做法**（`DESIGN.md` §5「X 重用」）：

- 硬體：
  - X 常駐 FC（K≤512）結束後，W slot 0 仍是它的 X。
  - LayerNorm 輸出時，每個 Y byte 也寫進 W slot 0，位置和 FC 以 K=n 載入時相同。
  - Dispatcher 在 `DONE` 時記下一個 tag：DDR 起點、row stride、列數、每列 bytes。任何工作受理時都先清掉 tag。
  - 下一個 X 常駐 FC 若 flags bit 6 為 1，且 X 與 tag 相同，就不載入 X。
- 韌體：
  - Driver 只在「上一個成功的 NPU 工作屬於緊接在前的 operator，且這是本 operator 的第一個工作」時設 bit 6。
  - Operator 邊界由 TFLM 的 profiler hook（`NpuOpBoundary`）回報；每次 `Invoke` 前寫入模型輸入後另設 barrier。
- 每次推論有 17 個工作不載入 X：15 個是 LayerNorm 之後的第一個 FC，2 個是使用同一 X 的第二個 FC。

**時序。**

- 第一次 build：WNS −0.247 ns，10 個失敗端點。
  - 最差的在 NPU：reader FIFO → Qparams 範圍檢查 → `rd_out_ready` → 新加的 LayerNorm 寫入 OR → W buffer BRAM 致能。W/X 的寫入不需要 Qparams 檢查，現在直接由 sink、tag 類型和 ready 組成；LayerNorm 的資料 mux 只接最低 byte。
  - CPU 的 D-cache load hit（tag 比對 → way 選擇 → load 格式化 → 寫回）也超時。現在兩個 way 的字先各自做 byte/halfword 選擇與符號延伸，tag 比對最後才選（`MEM.v`、`dcache_pro.v`）。
- 第二次 build：WNS −0.170 ns，6 個端點都在 D-cache 的 store hit，tag 比對之後還有 3 級邏輯才到 data BRAM 的寫入致能。
  - 寫入致能拆成提早算好的部分和 tag 比對，比對結果是最後一個輸入（`data_block32B.v`）。
  - 寫入資料不再依賴寫入致能：沒有致能的 byte 不會被使用。
  - set index mux 的選擇改由 `idle_q` 驅動。它是一個暫存器，每個 cycle 都等於 `cs == IDLE`（`dcache_pro.v`）。
- 第三次 build：WNS +0.152 ns。三項 CPU 修改都不改變任何 cycle。

| 版本 | WNS | WHS | 5 筆推論總 cycles | UART 時間 | test 0 cycles | 125×512×512 ×14 | FFN1 ×7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `628105f` | +0.102 ns | +0.011 ns | 62,787,984 | 784 ms | 12,477,983 | 2,388,935 | 4,340,806 |
| **本版** | **+0.152 ns** | **+0.010 ns** | **61,453,836** | **768 ms（−2.1%）** | **12,216,663（−261,320）** | **2,230,150** | **4,229,462** |

- NPU 工作共少 272,332 cycles：
  - 125×512×512 少 158,785：10 個重用，每個約 15.9K。
  - FFN1 少 111,344：7 個重用，每個約 15.9K。
  - 其他工作的差異都在幾千 cycles 內。
- test 0 的 CPU 端時間（總 cycles 減去 NPU 工作）從 141,051 增為 152,063（+11,012）。原因還沒查，可能是每個 operator 多一次 profiler hook 呼叫。
- 驗證：
  - host_sim 用原始模型跑 5 筆 public 和 30 筆隨機輸入，BIT-EXACT（70 個值 0 個不同）。每次推論 67 個 NPU 工作，46 個請求 bit 6，17 個實際重用。軟體模型會把重用的列與 DDR 內容比對，0 個不一致；故意破壞保存的列時，70 個值有 62 個不同。
  - `rv_sim.py`（RV32 ISS）跑板上韌體 5/5 PASS：335 個 NPU 工作、85 次重用、0 次不一致。它的 LayerNorm 模型原本已過時，改為現行 descriptor。
  - `make -C Platform/hw/tests/npu test` 137 項 PASS，新增 30 項 X 重用測試，涵蓋：
    - 保留的列搭配其他 W，以及連續第三個工作
    - bit 6 未設；X 位址、row stride、M、K 不同
    - 中間有 W 常駐 FC 或 softmax
    - Y 覆蓋 X、寫入錯誤、LayerNorm 失敗
    - LayerNorm 125×512（含 gather）、40×125、33×64 之後的 FC
  - 故意改壞 5 處 RTL（tag 不清除、不檢查 stride、Y/X 重疊判斷、LayerNorm 寫入欄或列錯位），abi 測試都會失敗。
  - CPU 修正：
    - `make -C Platform/hw/tests/cpu test` 300 個隨機程式 PASS。
    - D-cache 一致性測試和修改前的結果完全相同，連 cycle 數也一樣（334,867）。
    - 故意改壞 5 處，CPU 測試都會失敗：load 的 way 選擇對調、符號位元錯誤、store 寫錯 way、寫入不看 word offset、填 line 時寫入 CPU 資料。後三者一致性測試也會失敗。
  - 上板 5/5 PASS。
- 資源（和 `628105f` 比）：LUT 72.2%（+840）、slice 96.1%、BRAM 75.2%、DSP 233。
