# Final Project: BERT-Medium Accelerator

## Additional Comment
Please specify any additional comment you want the TAs to know when grading your project.

### 最終結果摘要
- 評分照原本的 `make prog && make run`，選單按 `t`，不需要額外參數。時脈 **80 MHz**
  （`Platform/sw/app/platform_config.h` 的 `PLATFORM_CLOCK_HZ`）。
- 上板（Arty A7-100T，2026-12-22）：5 筆 public Golden test **5/5 PASS**，總計
  **61,479,503 cycles、768 ms**。模板純軟體為 263,170,316,212 cycles（65 MHz 下 4,048,774 ms），
  快約 5,270 倍。
- 時序（Vivado 2024.1，從乾淨 clone 以 `make prog` 建置，post-route）：WNS **+0.152 ns**、
  WHS **+0.010 ns**，0 條違規。
- 資源：LUT 72.2%、slice 96.1%、BRAM 75.2%、DSP 97.1%。
- FC、BATCH_MATMUL、LayerNorm 和 SOFTMAX 都在 NPU 上執行；輸出與原始模型逐 bit 相同
  （驗證方式見下方）。

### 自訂模型架構
我們使用**自訂（改寫過的）模型**：`Platform/sw/models/bert_medium_int8_opt.tflite`，
在 `Platform/sw/project.mk` 中選用（以 `git add -f` commit）。
模型資料標頭（`model_data.h` / `model_data.c`）由既有的 `sw/Makefile` 在 build 時從這個 `.tflite`
產生（已向助教確認；產生的檔案超過 GitHub 單檔 100 MB 的上限，所以沒有 commit）。

改寫後的模型由 `Platform/sw/host_sim/rewrite_model.cc` 從原始的 `bert_medium_int8.tflite`
離線產生（`cd Platform/sw/host_sim && make model`）。
這些改寫只依據模型的量化參數和圖結構，從不依據輸入值，且對任何輸入都在數學上等價：

1. **常數 attention 層（第 1、3、4、6、7、8 層）。** 用 TFLM reference 算術窮舉 SOFTMAX 之前的
   int8 MUL/ADD 鏈，發現對任何可能的模型輸入，softmax 的輸入都只會是同一個 int8 值（attention mask
   項量化後也是 0）。因此 softmax 的輸出是常數矩陣，Q/K 的 FULLY_CONNECTED、它們的
   RESHAPE/TRANSPOSE、Q·Kᵀ BATCH_MATMUL、scale MUL、mask ADD 和 SOFTMAX 都被移除；P·V 只用一列
   常數 P 計算，out-projection 也只算這一列，再由 residual ADD 廣播。
2. **只算 CLS 的尾段。** 模型輸出只讀第 0 列（pooler 之前的 `STRIDED_SLICE`），所以最後一個
   attention residual ADD 之後只計算第 0 列（LayerNorm、FFN、LayerNorm）。
3. **LayerNorm 融合。** 每個 int8 LayerNorm 子圖（MEAN、SQUARED_DIFFERENCE、MEAN、RSQRT、MUL、
   MUL、MUL、SUB、ADD）變成一個 `AAML_LAYERNORM` custom op（見下方）。
4. **Residual ADD → LayerNorm。** 若 LayerNorm 的輸入是只被這個 LayerNorm 使用的 residual
   `ADD(a, b)`，就把這個 ADD 併入 `AAML_LAYERNORM` op（它取得 `a`、`b` 和 ADD 輸出的量化參數），
   在其中逐列計算。運算元的 shape 寫法可能不同但等價（例如 `[125,512]` 與 `[1,125,512]`：元素數
   與最後一維相同），所以 17 個 residual ADD 全部被併入。
5. **Attention-scale MUL → SOFTMAX。** 每個剩下的 SOFTMAX 前面的 `MUL(x, 常數純量)` 換成一張
   256 項的 int8 表（以 reference MUL 算術計算），作為 SOFTMAX 的第二個輸入；softmax kernel 直接查表。
6. **RESHAPE 摺疊。** 緊鄰 perm 為 (0,2,1,3) 的 `TRANSPOSE` 的 RESHAPE 只改 dims、不改 bytes，
   所以移除，由 transpose 直接讀寫 reshape 後的視圖。
7. **TRANSPOSE → BATCH_MATMUL。** 餵給 BATCH_MATMUL 運算元（Q、K、V）或讀取其結果（P·V）的
   (0,2,1,3) `TRANSPOSE` 只是在 `[token][head][d]` ↔ `[head][token][d]` 之間重排。它被移除，
   BATCH_MATMUL 多一個小的 int32 常數輸入，標記哪些運算元保持 `[token][head][d]` 排列；NPU 以
   row stride `heads·d`、head（batch）stride `d` 直接讀寫它們（descriptor 的 stride，見 `DESIGN.md`）。
   模型中不再有 TRANSPOSE 或 ADD op。
8. **Embedding GATHER → LayerNorm。** word-embedding 的 `GATHER(table, input_ids)` 只是複製表中的
   列，而且只餵給第一個 LayerNorm 的 residual ADD，量化參數和表相同。這個 LayerNorm 現在直接取
   `[30522,512]` 的表和 int32 ids（第 14 個輸入），自己讀第 `ids[r]` 列：在 NPU 上透過每列一個
   offset（`DESIGN.md` §1），在 CPU 上透過列指標。模型中不再有 GATHER op。

驗證：在 5 筆 public test 和 30 筆隨機輸入上，輸出與原始模型逐 bit 相同（`host_sim`，見
`Platform/sw/host_sim/README.md`）。

### NPU 與軟體建置
- `make prog` 產生含 NPU 的 bitstream；`make run` 以預設設定編譯韌體（FC、BATCH_MATMUL、
  LayerNorm 和 SOFTMAX 都在 NPU 上執行，不需要額外的參數）。
- **修正了 `Platform/sw/runtime/linker.ld`**：原本的 `.bss` 規則沒有包含 small-data 區段
  （`.sbss*`、`.scommon`），所以這些應初始化為 0 的變數被放在 `__bss_end` 之後，`crt0` 不會清除。
  由於重新燒錄 FPGA 時 DDR 內容會保留，那裡殘留的值可能破壞 C++ 的 static guard 和計數器
  （例如 `total_pass_count`）。現在 `.sdata*`/`.sbss*` 都放在 `.data`/`.bss` 之內。
- **NPU 載入路徑加寬為 4 bytes/cycle**（`npu_axi_rd.v`、`npu_dispatch.v`、`npu_gemm.v`）：
  GEMM local buffer 的每個 X/W bank 分成 4 個 byte lane，所以任何對齊方式的 32 位元 AXI word
  都能在一個 cycle 寫入。AXI 介面、descriptor ABI、時脈（65 MHz）和 memory map 都沒有改變；
  `Platform/hw/tests/npu` 的 Verilator 測試通過（`make -C Platform/hw/tests/npu test`）。
- **NPU 的載入與輸出和計算重疊**（`npu_dispatch.v`、`npu_gemm.v`）：W 和 X 的載入是共用讀取埠的
  兩條命令流，所以目前的 W slab 在使用時，下一個 W slab 已在載入；每個 PE 在一個 tile 的最後一個
  K 元素通過後就存下它的和，所以下一個 tile 能立刻接上，同時前一個 tile 的結果在做 requantize
  並寫出。Descriptor ABI、AXI 介面和時脈都沒有改變。
- **7×32 PE 陣列，每個 PE 一個 DSP48**（`npu_gemm.v`、`npu_dispatch.v`）：乘法和累加共用一個 DSP
  （224 個 PE，是原本 8×16 陣列的 1.75 倍，DSP 用量相同）。M ≥ 32 的 FC 工作採 X 常駐：activation
  只載入 W buffer 一次，weight 的列逐列流過，所以 X 和 W 的每個 byte 都只從 DDR 讀一次。算術和
  捨入相同，只有排程不同（`DESIGN.md` §5）。
- **FFN2 activation 跳零**：載入每組最多 32 個 token 時建立遮罩，若某個 K 位置的所有 activation
  都代表 0，就跳過這個 K 位置。在 65 MHz 下，5 筆 public Golden test 以 **83,028,815 cycles**
  通過，比 7×32 的基準少 **10.84%**。全 SoC post-route WNS 為 +0.178 ns，WHS 為 +0.011 ns。
  見[設計細節](./DESIGN.md#ffn2-跳零)與[量測](./PROGRESS.md#ffn2-跳零2026-12-19)。
- **管線化的 LayerNorm 引擎，75 MHz**（`npu_ln.v`、`npu_dispatch.v`）：LayerNorm 引擎同時處理
  三列。寫出第 r 列時，計算第 r+1 列的平均與變異數，並讀取第 r+2 列（列緩衝、結果、輸出和查表的
  列都是雙緩衝；DESIGN.md §5）。一個 125×512 的工作從 291,282 cycles 降到 159,960 cycles，查表
  次數相同，所以讀取的 bytes 也相同。D-cache 回到原本的 32 KiB，dispatcher 中幾個由 descriptor
  導出的值改為暫存器。有了這些修改，時脈從 65 MHz 提高到 **75 MHz**（`PLATFORM_CLOCK_HZ`）。
- **用 Vivado 2024.1 收斂時序**（`Backend_top.v`、`npu_gemm.v`、`npu_dispatch.v`、`npu_ln.v`）：
  bitstream 以 Vivado 2024.1 建置與檢查。縮短了四條路徑，不改變任何結果或 NPU cycle 數：RAS 的
  return 檢查直接比對目標暫存器，而不是暫存器 + offset；GEMM 的 BRAM 在每個 FEED cycle 都讀取；
  幾個 tile 大小和 LayerNorm 查表的寫入改為暫存器。以 2024.1 在 75 MHz 下，全 SoC post-route
  WNS 為 **+0.098 ns**，WHS 為 **+0.012 ns**。上板時 5 筆 public Golden test 以
  **76,611,678 cycles、1,021 ms** 通過（LayerNorm 管線化之前在 65 MHz 為 83,028,815 cycles、
  1,277 ms）。見[量測](./PROGRESS.md#vivado-20241-timing2026-12-19)。
- **80 MHz，`[K][N]` 權重 4 bytes/cycle**（`npu_dispatch.v`、`npu_gemm.v`、`Backend_top.v`、
  `PipelineCtrl.v`、`dcache_npu_arb.v`）：`P·V` 的 BATCH_MATMUL 以 `[K][N]` 排列讀取 V，原本每個
  cycle 只載入一個 byte。當 V 的起點和 stride 都是 4-byte 對齊（在這裡總是成立），每個 32 位元
  word 包含同一個 K 列的 4 欄，現在在一個 cycle 內寫進 4 個 W bank；沒有對齊的工作仍走 byte 路徑。
  CPU 的 branch/jump redirect 改為暫存器輸出（每個 branch、jump 或 fence 多一個 cycle），並縮短了
  兩條 NPU/D-cache 的選擇路徑。時脈從 75 MHz 提高到 **80 MHz**。以 Vivado 2024.1，全 SoC
  post-route WNS 為 **+0.052 ns**，WHS 為 **+0.011 ns**。上板時 5 筆 public Golden test 以
  **77,077,600 cycles、963 ms** 通過。見
  [量測](./PROGRESS.md#80-mhz-與-kn-權重-4-bytescycle2026-12-20)。
- **NPU 以 64-beat burst 讀取**（`npu_dispatch.v`）：NPU 的 AXI 讀取 DMA 現在發出 64-beat
  （256 bytes）的 INCR burst，最多 4 個同時在途（1 KiB FIFO），原本是 16-beat burst（在途 256
  bytes）。AXI master 和埠、`ARSIZE`、`ARBURST` 都相同，只有 `ARLEN` 最大到 63（AXI4 允許
  1..256 beats；沒有 burst 跨越 4 KiB 邊界）。上板時連續讀取原本只達到 32 位元埠 4 bytes/cycle
  中的約 3.2。FFN2、M=1 的 FC 和 LayerNorm 的查表載入都受讀取頻寬限制，FFN1 等待輸出寫入的時間
  也消失了。5 筆 public Golden test 以 **71,142,652 cycles、889 ms** 通過（−7.7%）；Vivado 2024.1
  post-route WNS **+0.118 ns**，WHS **+0.013 ns**。見
  [量測](./PROGRESS.md#ddr-讀取診斷與-64-beat-burst2026-12-20)。
- **LayerNorm 不再使用 64 KB 的查表**（`npu_ln.v`、`npu_dispatch.v`、`npu_gemm.v`、
  `aaml_layernorm.cc`）：LayerNorm 中有四個步驟（併入的 residual ADD、SUB、`MUL(x, t127)` 和最後
  的 ADD）各自把一個整數 requantize 成 int8：這個整數是兩個運算元 rescale 後的和，MUL 則是兩者
  的乘積。結果隨這個整數遞增而不會變小，所以 255 個門檻就能精確得到結果。現在每個步驟把它的兩張
  256 項 int32 表放在一個 block RAM 中，並在 LUTRAM 中對它的門檻做 8 級管線化的二分搜尋；kernel
  在 Prepare 中以 TFLM reference 算術建立這兩者。一個 LayerNorm 工作只讀一塊 13 KB 的資料，原本
  要讀約 213 KB 的查表，而且不再使用 GEMM 的 W buffer。列載入端現在最多有 4 個 64-byte 片段在途，
  原本是 2 個：上板時一次讀取約 80 cycles 才回來，2 個不足以跟上輸出。LAYERNORM 的 descriptor
  有改變（`DESIGN.md` §1），矩陣工作的沒有。結果 bit-exact：在 host 上，每個門檻也都和原本的
  64 KB 查表比對過。5 筆 public Golden test 以 **66,079,836 cycles、825 ms** 通過（−7.1%）。
  test 0 的 15 個 LayerNorm 工作從 2,140,140 cycles 降到 1,142,229 cycles。Vivado 2024.1 在
  80 MHz 下 post-route WNS **+0.021 ns**，WHS **+0.013 ns**。見
  [量測](./PROGRESS.md#layernorm-門檻量化2026-12-20)。
- **1 列的 LayerNorm 改在 NPU 上執行**（`aaml_layernorm.cc`，只改韌體）：只算 CLS 的改寫之後，
  最後一層的兩個 LayerNorm 各只有 1 列。它們原本在 CPU 上執行，因為少於 3 列的 LayerNorm 工作都
  在 CPU 上（`AAML_LN_NPU_MIN_ROWS`），這個限制是在每個工作都要先載入約 213 KB 查表時定的。現在
  一個工作只讀一塊 13 KB 的資料，所以限制改為 1 列。上板時這兩個工作分別花 7,826 和 6,818
  cycles，test 0 從 13,086,301 降到 12,954,011 cycles。用和上一項相同的 bitstream，5 筆 public
  Golden test 以 **65,394,713 cycles、817 ms** 通過（−1.0%）。見
  [量測](./PROGRESS.md#1-列-layernorm-改用-npu2026-12-20)。
- **softmax 各列重疊執行，embedding GATHER 由第一個 LayerNorm 讀取**（`npu_softmax.v`、
  `npu_ln.v`、`npu_dispatch.v`、`rewrite_model.cc`、`aaml_layernorm.cc`）：softmax 引擎現在有
  三列同時在途，共四個列緩衝。一列寫出時，下一列在加總 exponential 並計算倒數，後面的列在載入。
  test 0 的兩個 1000×125 softmax 工作從 452,970 cycles 降到 273,139 cycles。word-embedding
  GATHER 併入第一個 LayerNorm（上方改寫第 8 項）：CPU 把每列一個表 offset 寫進工作的參數區，NPU
  依 offset 直接從 `[30522,512]` 的表讀取每一列，並檢查每個 offset（`DESIGN.md` §1）。CPU 原本為
  GATHER 做的 64 KB 複製（每次推論約 312K cycles）不再需要。之後有兩條 CPU 路徑時序不過而被縮短
  （見下方 CPU 項目）。5 筆 public Golden test 以 **62,787,984 cycles、784 ms** 通過（−4.0%）。
  Vivado 2024.1 在 80 MHz 下 post-route WNS **+0.102 ns**，WHS **+0.011 ns**。見
  [量測](./PROGRESS.md#softmax-管線化與-gather-併入-layernorm2026-12-20)。
- **X 留在 NPU 中給下一個 FC 使用**（`npu_dispatch.v`、`npu_ln.v`、`npu_driver.cc`、
  `op_profiler.h`、`tflm_runner.cc`）：X 常駐的 FC（K ≤ 512）結束後，它的 X 仍留在 W slot 0；
  LayerNorm 工作現在也把每個輸出 byte 寫到那裡，排列方式和 FC 載入時相同。Dispatcher 記下這些
  列在 DDR 中的位置（起點、row stride、列數、每列 bytes），任何其他工作開始時就清掉這筆記錄。下一個
  X 常駐 FC 若 X 和記錄相同，且 descriptor 設了 flags bit 6，就不載入 X（`DESIGN.md` §5）。
  Driver 只在「本 operator 緊接在上一個成功工作所屬的 operator 之後，且這是本 operator 的第一個
  NPU 工作」時設 bit 6。TFLM 在兩個 operator 之間不寫任何 tensor，operator 邊界由 profiler hook
  回報。每次推論有 17 個工作不載入 X（125×512 時為 64 KB）。test 0 中 10 個重用 X 的
  125×512×512 FC 和 7 個 FFN1 各少約 15.9K cycles。為了重新達到 80 MHz，NPU 的 X/W 寫入致能不再
  等待 Qparams 範圍檢查，並縮短了兩條 D-cache hit 路徑（見下方 CPU 項目）。5 筆 public Golden
  test 以 **61,453,836 cycles、768 ms** 通過（−2.1%）。Vivado 2024.1 在 80 MHz 下 post-route
  WNS **+0.152 ns**，WHS **+0.010 ns**。見[量測](./PROGRESS.md#x-常駐重用2026-12-20)。
- **NPU 中的 LayerNorm 與 softmax 引擎**（`npu_ln.v`、`npu_softmax.v`）：和矩陣工作一樣，以
  `START` 指令和 96-byte descriptor 啟動（`DESIGN.md` §1），使用 NPU 原有的 32 位元 AXI master。
  兩者的計算結果都和 CPU kernel 完全相同，使用的是這些 kernel 在 Prepare 中建立的表：LayerNorm
  是查表、加總和門檻比較（即上述的門檻單元）；softmax 的乘法在 GEMM 的 requantize 管線中進行。
  CPU kernel 仍保留，作為其他 shape 和 `-DNPU_ENABLE=0` 時的 fallback。
- **CPU 微架構（助教 Q&A：允許修改）**：D-cache 維持原本的 32 KiB（2 way × 512 set，32-byte
  line；`dcache_pro.v` 中的 `IDX_W`；在 LayerNorm 引擎移到 NPU 之前曾是 128 KiB），另外為了 CPU
  關鍵路徑的時序做了四項 RTL 修改：前端 redirect 改為等價的寫法；`MEM.v` 中 D-cache 請求的選擇
  改由暫存器提供；緊跟在另一個 load/store 後面的 load/store，改在前一個完成時（暫存器訊號）才進入
  EX，而不是依 D-cache 的組合邏輯 tag hit 進入（`PipelineCtrl.v`；連續的 load/store 多一個 cycle，
  結果相同）；RAS 的 return 檢查直接使用目標暫存器、不經過加法器（`Backend_top.v`；offset 不為 0
  的 return 不採用預測，走一般的 EX redirect）。為了 80 MHz，EX 的 redirect 改為暫存器輸出
  （`Backend_top.v`）：它晚一個 cycle 到達前端，而 branch、jump 或 fence 在 EX 時不讓新指令進入
  EX（`PipelineCtrl.v`），所以不會執行錯誤路徑上的指令；branch predictor 也晚一個 cycle 更新。
  NPU 變大後有兩條路徑在 80 MHz 不過，也被縮短：ALU 的 shifter 和邏輯運算直接使用運算元 B，
  不再經過減法用的取負數，減法改成一個帶 carry-in 的加法器（`ALU.v`；對所有輸入和 ALU 控制碼結果
  相同）；D-cache 的 NPU range flush 在比對位址的下一個 cycle 才清除範圍內的乾淨 line
  （`dcache_pro.v`，狀態 `CL_INV`；含有這種 line 的 set 多一個 cycle）。
  加入 X 重用後，有兩條 D-cache hit 路徑在 80 MHz 不過，也被縮短，不改變任何 cycle 數。load 時，
  byte/halfword 選擇和符號延伸對兩個 way 的 word 各做一次，最後才由 tag 比對選擇（`MEM.v`、
  `dcache_pro.v`）。store hit 時，tag 比對是 data BRAM 寫入致能的最後一個輸入（`data_block32B.v`）。
  set index mux 由 `idle_q` 選擇，它是一個永遠等於 `cs == IDLE` 的暫存器（`dcache_pro.v`）。
  CPU 核心的隨機程式測試在 `Platform/hw/tests/cpu`（`make -C Platform/hw/tests/cpu test`）。
- 可選的每個 op cycle profile：`make -C Platform/sw all BUILD_DIR=$PWD/Platform/build/sw APP_DEFINES=-DTFLM_OP_PROFILE`。
  以下只供診斷（不在預設 build 中）：`-DNPU_JOB_PROF` 印出每種工作 shape 的 NPU cycles，
  `-DNPU_DDR_DIAG` 記錄每個 NPU 矩陣工作的 DDR bank 和 cycles，並以其他 buffer 位置重跑兩個工作。

### 自訂記憶體配置
自訂模型保留原始 tensor 的 int8 記憶體排列；模型中唯一多出的 tensor 是上述改寫加入的小型常數表
和量化參數的載體。`Platform/sw/project.mk` 中的 `TENSOR_ARENA_SIZE` 提高到 16,000,000 bytes，
因為下列 kernel 在 arena 中配置它們於 Prepare 時建立的表。

### Prepare 時的前處理（不計時）
依照助教 Q&A，這些表在 kernel 的 **Prepare** 中建立（在 `AllocateTensors` 期間，不在計時的
`Invoke` 之內），只使用模型的量化參數和常數 tensor（從不使用輸入資料）。每張表都是對所有可能的
int8 輸入執行相同的 reference 整數算術所填成，所以結果 bit-exact：
- `AAML_LAYERNORM`（`aaml_layernorm.cc`）：每個節點的表，包括 SQUARED_DIFFERENCE、RSQRT、gamma
  MUL、兩個 requantize 用的 MUL、SUB、最後的 ADD、併入的 residual ADD，以及取代 MEAN 捨入的整數
  門檻。NPU 工作讀取相同的表：Prepare 把小的表複製到同一塊，並建立 descriptor。
- `ADD`（`aaml_fast_binary.cc`）：給 ≥ 64 欄的 int8 ADD 使用的 256×256 int8 表。
- `TANH`（`tanh.cc`）：對全部 256 個輸入值計算的 reference int8 Tanh。
- `SOFTMAX`（`softmax.cc`）：對 256 個可能的 `x - max` 值建立的 exp() 表，與 256 項的 scale 表
  一起複製到同一塊給 NPU 工作使用，並建立其 descriptor。
- `FULLY_CONNECTED` / `BATCH_MATMUL`：NPU descriptor、bias′ 和 requantize 記錄（對於摺疊了
  transpose 的 BATCH_MATMUL，stride 來自改寫加入的常數輸入）。

### 自訂運算子
`AAML_LAYERNORM`（custom op，`tflm_patches/.../aaml_layernorm.cc`）取代改寫後模型中的每個
LayerNorm 子圖（MEAN、SQUARED_DIFFERENCE、RSQRT、MUL、SUB、ADD），並以相同的 int8 算術
bit-exact 地重現結果。
