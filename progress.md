# BERT-Medium NPU v1 — Member A 進度清單

以 [DESIGN.md](./DESIGN.md) 第 1–6 節為準。**[A]** 是我的交付項目，**[B]／[C]** 是驗證或整合需要的對方工作；標成「測試用」的項目可以先用最小版本，不必等完整功能。片上融合、跳零和其他第 7 節優化不列入 v1。


## 1. 先完成 A 的運算單元

這一階段不等 B 的真實 DMA 或 C 的 driver。A 的 testbench 可直接填 local buffer、啟動 microtile 並接收輸出。

- [ ] **[A] PE 與陣列**：實作 `8×16` PE、INT32 output-stationary accumulator、operand skew 與 pipeline。FC 收有號 INT8；BMM 在入口用 offset 做有號 9-bit 中心化。處理 tile 起迄、清 accumulator、M/N/K 尾端遮罩；無效 K lanes 不參與累加。
- [ ] **[A] Local buffer**：實作兩個 W slots（每個最多 `64×2048` bytes）與兩個 X slots（每個最多 `8×2048` bytes），確認 BRAM banking/port 能同時支援陣列讀取和下一 slot 寫入。W slab 跨多個 M stripes 重用；同一個 slot 在使用中不可覆寫。
- [ ] **[A] 結果與量化**：實作結果暫存、INT32 加 bias、[TFLM double rounding](./tflite-micro/tensorflow/lite/kernels/internal/common.h#L253)、加 output zero-point、clamp 和 INT8 輸出。FC multiplier/shift 為同一組，bias 逐欄；BMM 共用參數且 bias 為 0。結果附 tile 內列／欄資訊，遇到 backpressure 不遺失、不重送資料。
- [ ] **[A/B] 接合 local tile 介面**：對齊 loader 寫入格式、slot ownership、microtile 起點與 `valid_m/n/k`、Qparams 欄對應、結果 `valid/ready`。A 擁有 local buffer 與 datapath；B 只做外部搬運和排程，不另外複製整份 X/W tile buffer。

## 2. A 獨立驗證：先證明算對，再接系統

- [ ] **[A] 建立 scoreboard**：用模板 TFLM 的數值路徑產生 expected output，逐元素比較 INT32 累加／加 bias 的結果及最後 INT8；先用手算小矩陣和固定種子的隨機向量。不使用 RTL 本身產生 expected output。
- [ ] **[A] 驗證量化邊界**：涵蓋 signed 極值、FC 有／無原始 bias、折入 offset 的正負號、BMM 兩側 nonzero offset（含中心化到 ±255）、正／零／負 shift、正負 rounding tie、非零 output zero-point、clamp 和 fused ReLU。
- [ ] **[A] 驗證實際形狀與尾端**：以 `(M,N,K)` 跑 FC `(125,512,512)`、FFN1 `(125,2048,512)`、FFN2 `(125,512,2048)`，以及 `M=1` 含 `N=2`；跑 `Q·Kᵀ (125,125,64)`、`P·V (125,64,125)` 和單列 `P·V (1,64,125)`。驗證 `M/N=125` 的半滿 tile、`K=125` 的無效位置，以及 `K=2048` 的完整累加。此階段的 `P·V` 由 testbench 直接提供片上排列，不聲稱已驗證 DDR 重排。
- [ ] **[A] 驗證連續工作**：連跑不同 tile、交替使用 slots、切換 FC/BMM、插入輸出 backpressure，確認沒有舊 partial sum、欄位錯位、丟資料或提前完成。

**過關條件：** 上述 RTL 結果對 reference 逐元素相等，且檢查沒有漏寫、重寫或寫出有效 tile 範圍。

## 3. 接到 CPU／DDR 前的最小 B、C 工作

這裡先跑單一 FC 和 BMM，不要求完整模型。**B/C 標籤是工作歸屬**，即使 A 先代寫測試替身也不移交正式模組的 ownership。

- [ ] **[B] 測試用 loader/scheduler 與 DDR/AXI 模型**：接 A 的 tile 介面，能填 slot、接結果並插入讀寫 backpressure。在模擬先驗證 W reuse、結果回壓與位址映射，不必先上板。
- [ ] **[B] 最小指令入口**：接 `START/STATUS`、96-byte descriptor 解析與整筆 GEMM 排程。驗證 `ACCEPTED` 不等 GEMM、輪詢不推進工作、忙碌拒絕、完成狀態保留與錯誤回報。
- [ ] **[C] 測試用 driver**：產生 96-byte descriptor、DDR Qparams 表與 X/W/Y 測試 buffer，送一筆 `START` 並查 `STATUS`。先用真實 ABI 驗一個 FC、`Q·Kᵀ` 和 `P·V`，不必先接全模型。
- [ ] **[C] Reference 測資**：提供一組可重現的實際 operator 輸入、FC 的 `bias′` 和模板的 multiplier/shift、BMM 兩側 offset、clamp 及 expected INT8。讓 A 的 RTL 和 C 的 kernel 對同一批資料比對。

## 4. A/B/C 整合：DMA、coherence 與端到端

- [ ] **[B] 完成 v1 DMA**：保留 32-bit AXI，支援 DDR 的 W `[N][K]` 與 `[K][N]`。`P·V` 的 V 保持 `[token][head][channel]` 寫回，B 載入時直接重排到 A 的 W slot；處理 row/batch stride、非對齊讀取、burst 尾端及部分 word 的 `WSTRB`。
- [ ] **[A/B] 驗證搬運不破壞結果**：跑 8 個可區分的 heads、實際 V 的 interleaved stride、輸入 batch stride 為 0 的重用情況、DDR row stride 125/128、非 word-aligned base 和 `N=125` 的 Y。用不同的前後哨兵 bytes 檢查 `WSTRB` 沒改到 Y 外；在跨 4 KiB、AXI stall、讀寫錯誤和連續 commands 下檢查結果與完成狀態。
- [ ] **[B] 完成硬體 coherence req/ack**：先 clean descriptor 再讀，資料 DMA 前 clean 輸入／Qparams 與 dirty Y lines；等 AXI 寫回及 Y invalidate ack 後才回 `DONE`。不靠 CBO 或新的執行模式訊號。
- [ ] **[A/B/C] 驗證 coherence 和同步**：B 注入延遲的 ack／AXI write response，C 準備「descriptor/輸入仍 dirty、CPU 有舊 Y、Y 與其他 bytes 共用 dirty line」測例，A 協助比對。分別跑緊密未對齊 Y 的輪詢，以及 32-byte 對齊、獨占 cache lines 的 Y 加 CPU 獨立工作。確認 `DONE` 不提前、CPU 讀到新 Y、鄰接資料不變、沒呼叫軟體 CBO。mock 只驗握手；正式 coherence 還要在整機驗證。
- [ ] **[C] 接回 TFLM**：依規格把 FC/BMM 修改放入 [tflm_patches](./Platform/sw/tflm_patches)。每個 operator 只送一次 `START`，`M=1` 的 FC 也送 NPU；不為 Vᵀ 或 stride 128 另外配置 C 的 scratch。
- [ ] **[B/C/A] 上板對 Golden**：B 整合並建置 bitstream，C 用提交所選的模型跑未修改的五筆 [公開 Golden 測資](./Platform/sw/models/public_testbench.h) 並紀錄 inference cycles。A 核對 FC/BMM 確實走 NPU；若結果不合，先比對第一個不同的 operator 之 INT8，再追到數值或 DMA/coherence。

## 5. A 的 v1 驗收

- [ ] **[A，依賴 B 的整機結果]** 檢查 [Vivado post-route 報表流程](./Platform/hw/build_SoC.tcl#L100) 的資源使用與 setup／hold slack。確認全機 DSP/BRAM/LUT/FF 放得下、slack 非負；先驗模板 65 MHz，調整時只用[官方規格](https://nycu-caslab.github.io/AAML2026/project/final_project.html)的 5 MHz 步進，不先改一般 CPU RTL。
- [ ] **[A/C，依賴 C 的上板量測]** 確認 FC/BMM 的 RTL 與 operator 比對都過、公開 Golden 5/5、且整體效能不低於課程的 SIMD MAC + AXI burst baseline。紀錄模型、頻率、cycles、latency（cycles ÷ Hz）和報表，區分模擬結果、主機 Golden 與板測。
