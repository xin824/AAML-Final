# BERT-Medium NPU 設計（v1）

本文件依 [Member C 的介面清單](https://claude.ai/artifact/XrXfSkWs3vwubQs82AEH8k) 順序定義 v1。**第 1–6 節是 v1 設計，第 7 節的優化不屬於 v1。** 依[官方規格](https://nycu-caslab.github.io/AAML2026/project/final_project.html)，維持既有 32-bit AXI 介面；cache coherence 使用另外的 req/ack，不改 AXI 介面。

## 1. NPU 的呼叫方式

### 指令編號

沿用 RISC-V `CUSTOM-0`（`0x0B`）。v1 不提供逐欄設定參數的指令，也不使用範例的 `funct3=0/1/2`。

| 指令 | `funct3` | `funct7` | `rs1` | `rs2` | 回傳值 |
| --- | ---: | ---: | --- | --- | --- |
| `START` | 3 | 0 | DDR descriptor 位址 | 96（descriptor 的 byte 數） | 受理結果 |
| `STATUS` | 3 | 1 | 0 | 0 | 目前工作的狀態 |

`START` 回傳 `0=ACCEPTED`、`1=REJECT_BUSY`、`2=BAD_ARG`（descriptor 位址或長度不符）。一次只允許一筆工作；拒絕時不影響原本的工作。收到 DDR descriptor 後才發現的格式錯誤，由 `STATUS` 回報。

`STATUS` 的 bits [7:0] 為 `0=IDLE`、`1=BUSY`、`2=DONE`、`3=ERROR`。在 `ERROR` 時，bits [15:8] 為 `1=descriptor 無效`、`2=AXI 讀取失敗`、`3=AXI 寫入失敗`、`4=cache coherence 失敗`、`5=LAYERNORM 某列的 RSQRT 無定義`；非 `ERROR` 時這欄為 0，bits [31:16] 固定為 0。發生錯誤時不使用 Y；NPU 收尾本次尚未完成的存取後才回報終止。終止狀態保留到下一筆 `START` 被受理。

### START 不等待 GEMM

使用[既有 CPU–NPU 訊號](./Platform/hw/srcs/NPU.v#L7)：CPU 用 `NPU_start` 送出自訂指令，NPU 用 `NPU_out` 傳回結果，並用 `NPU_done` 通知 CPU 這條指令已完成。**`NPU_done` 是指令回覆，不是 GEMM 完成。**

`START` 受理時即把工作狀態設為 `BUSY`，回覆 `ACCEPTED`，不等 DMA 或 GEMM；`STATUS` 只讀狀態，不推進工作。C 可以立即輪詢，也可以先做不依賴 Y、且不碰該筆工作所持有的記憶體的 CPU 工作，再查 `STATUS`。需要該筆 Y 的 LayerNorm 不得提前執行。

### DDR descriptor

C 填寫 descriptor，NPU 自行讀取。格式是 24 個 little-endian 32-bit words，起始位址需 4-byte 對齊。位址為 DDR byte address，stride 單位是 byte。

| Word | 內容 |
| --- | --- |
| 0 | 版本，固定為 1 |
| 1 | Flags：bit 0 為 W 的 DDR layout（0 = `[N][K]`，1 = `[K][N]`）；bit 1 為 Qparams 記錄數（0 = 共用一筆，1 = 每個輸出欄一筆）；bit 2 為 1 時是 LAYERNORM 工作、bit 4 為 1 時是 SOFTMAX 工作（見下表）；bit 6 為 X 重用許可（只用於 FC/BMM，見第 5 節「X 重用」）；其餘為 0 |
| 2–5 | 依序為 X、W、Y、Qparams 的位址 |
| 6–9 | 依序為 `M, N, K, batch_count` |
| 10–12 | 依序為 X、W、Y 的 row stride；W 依實體 layout 解讀 |
| 13–15 | 依序為 X、W、Y 的 batch stride；X/W 的 batch stride 為 0 表示在各 batch 重用同一份資料 |
| 16–20 | 依序為 `x_offset, w_offset, y_zero_point, clamp_min, clamp_max`，均為有號整數 |
| 21–23 | 保留，固定為 0 |

**LAYERNORM 工作**（flags bit 2 = 1；bit 3 = 1 表示輸入是殘差 `ADD(X, other)`；bit 5 = 1 表示 gather，只能和 bit 3 一起使用）沿用同一個 96-byte descriptor，以下欄位改變意義，其餘必須為 0：

| Word | 內容 |
| --- | --- |
| 2、3、4 | X、other（bit 3 = 0 時填 X）、Y 的位址；gather 時 X 是整張 embedding 表的起點 |
| 5 | 小表區塊（4-byte 對齊，13,312 bytes，每 1 KB 一區）：`int32 thr1[256]`、`int32 thr2[256]`；`int8 rsqtab[256]`、`uint8 rsqok[256]`、`uint8 idx[n]`（欄 c 用 `s1` 的第幾項）；之後依序為 `s1`、`s2`、`thrS`、`thrM`、`a1`、`a2`、`thrA`、`x1`、`x2`、`thrX`，都是 `int32[256]`（門檻表第 0 項不用；`x*` 三區只有 bit 3 = 1 時讀取）；gather 時區塊為 14,336 bytes，最後 1 KB 是 `uint32 off[列數]` |
| 6、7 | 列數（1–125）、每列元素數 n（1–512） |
| 10、11、12 | X、other、Y 的 row stride；other 的 stride 為 0 表示所有列共用同一列 |
| 13 | `MUL(x, t127)` 的 zero point：bits [7:0] 為 x 的 `zx`、bits [15:8] 為 t127 的 `z7`（int8），bits [31:16] 為 0 |
| 14 | gather 時為最大合法列偏移 `gather_max`（< 2^28；DDR 範圍檢查把 X 視為 `gather_max + n` bytes），否則為 0 |
| 17–19 | 依序為 SQDIFF、`MUL(r, gamma)`、`MUL(mean, ·)` 的 `[列][欄]` int8 查找表位址（4-byte 對齊） |

每列：`x = bit 3 ? QX(x1[X+128] + x2[other+128]) : X`；mean、variance 由 `thr1`、`thr2` 二分搜尋，r 查 `rsqtab`；`t7`、`t9` 查 17–19 的表；`t130 = QS(s1[idx[c]] + s2[t9+128])`、`t128 = QM((x−zx)(t7−z7))`、`y = QA(a1[t128+128] + a2[t130+128])`。`QT(v)` 為滿足 `thrT[i] ≤ v` 的最大 `i`（1–255，沒有則為 0）減 128，以 30-bit（QM 為 18-bit）二補數比較。殘差 ADD、SUB、`MUL(x, t127)`、最終 ADD 都是把一個整數（兩個運算元各自換算後的和，或乘積）requantize，而 requantize 對該整數單調不減，所以 255 個門檻就能精確表示；kernel 在 Prepare 用 TFLM 參考運算算出這些表和門檻（host 版另外逐項比對原本的 64 KB 表），因此和 CPU kernel 逐 bit 相同。某列的 variance 沒有對應的 RSQRT（`rsqok = 0`）時以 `0x0503` 結束。gather 時第 r 列的 X 在 `X + off[r]`（併入的 embedding GATHER：kernel 每次執行前寫入 `off[r] = id[r] × n`），某列 `off[r] > gather_max` 時以 `0x0603` 結束。

**SOFTMAX 工作**（flags = 16）對 X 的每一列做 int8 softmax，使用以下欄位，其餘必須為 0：

| Word | 內容 |
| --- | --- |
| 2、4 | X、Y 的位址 |
| 5 | 表區塊（4-byte 對齊，2304 bytes）：`int32 exp0[256]`、`int32 exp_acc[256]`、`int8 lut[256]` |
| 6、7 | 列數（1–65535）、每列元素數 n（1–256） |
| 10、12 | X、Y 的 row stride |

每列的運算和 TFLM 參考 softmax 相同：`y = lut[x + 128]`（沒有併入 MUL 時 `lut` 是恆等表）、`k = max(y) − y`、`s = Σ exp_acc[k]`，倒數 `r` 以 gemmlowp 的三次 Newton 疊代計算，輸出為 `min(127, RoundingDivideByPOT(SRDHM(exp0[k], r), 35 − clz(s)) − 128)`。`exp0` 與 `exp_acc` 是 kernel 在 Prepare 用參考運算對 256 種 `k` 算好的值，參考實作會略過的元素填 0。

FC 的 `batch_count=1`，不使用 batch stride。本模型 BMM 的 8 個 heads 以 `batch_count=8` 表達，不把 heads 合併成 M。Y 不得與本次讀取的資料重疊；不同 batch 的 Y 也不得寫到相同 bytes。

## 2. NPU 的運算範圍

- **只有一個共用 GEMM engine。** Engine 以 X 的 `[M][K]` 和片上 W 的 `[N][K]` 做 `Y = X · Wᵀ`。FC 和 `Q·Kᵀ` 的 DDR W 已是 `[N][K]`，直接載入。v1 不支援 X transpose。
- **`P·V` 採 DDR 通用版。** V projection FC 照常產生 INT8 `V[token][head][channel]` 並寫回 DDR。B 在載入 `P·V` 時，把每個 head 的 `[K][N]` 重排為片上的 `[N][K]`；**C 不做 V transpose，也不配置 Vᵀ 暫存**。例如 8 heads × 64 channels 的緊密 V，令 `K=125, N=64, W row_stride=512, W batch_stride=64`，每個 token 的同一 head 有連續 64 bytes 可讀。
- **尺寸按邏輯元素數傳入。** v1 處理 `M=1…125`、`K∈{64,125,512,2048}`、`N∈{2,64,125,512,2048}`。B 對齊 AXI word 後讀取有效 bytes，A 遮罩不完整 tile；**`K=125` 就傳 125**。DDR row stride 可以是 125；上游本來就用 stride 128 時也直接接受，但不要求 C 複製補齊。
- **單列 FC 在 v1 一律送 NPU。** C 精簡版清單有 10 個 `M=1` 的 FC；v1 不加 CPU 尺寸分流。

## 3. 量化參數由誰處理

### 輸入 zero-point

- **一般 FC 由 C 在 Prepare 折入 bias。** FC 權重的 zero-point 是 0。定義 `input_offset = −input_zero_point`，則 `bias′[n] = bias[n] + input_offset × Σₖ W[n,k]`；沒有原始 bias 的話以 0 起算。C 用寬整數計算折入值，寫入 INT32 表。descriptor 的 `x_offset=w_offset=0`，A 跑有號 INT8 × INT8、INT32 累加，最後加一次 `bias′`，不重複扣 zero-point。
- **支援跳零的 FFN2 在陣列入口中心化。** Prepare 對 `M ≥ 32、N = 512、K = 2048` 且輸入 zero-point 為 `−128` 的 FC 設定 `x_offset=128`，Qparams 填原始 bias。陣列使用 `(X + 128) × W` 累加，再加原始 bias。
- **BMM 由 A 處理兩側 offset。** C 填 `x_offset=−x_zero_point`、`w_offset=−w_zero_point`，A 在陣列入口做有號 9-bit 中心化，再做 9-bit × 9-bit、INT32 累加。無效 K lanes 不參與累加；不能把中心化前的 byte 0 當作量化的零。

### Requant、output zero-point 與 clamp

**C 準備參數，A 做 requant。** FC 的 bias 逐輸出欄，但同一個 FC 共用一組 multiplier/shift；BMM 全 operator 共用一組且 bias 為 0。原始模型雖有 FC per-channel weight scale，但[模板的 FC Prepare](./tflite-micro/tensorflow/lite/micro/kernels/fully_connected_common.cc#L55) 用單組 requant 參數。以原始模型與不變更的公開 Golden checker 在主機驗證：模板路徑 **5/5**、折入 bias 後的單組 requant **5/5**、改用 per-channel requant **0/5**。因此 v1 不從 weight metadata 自行改算逐欄 multiplier/shift。

A 依[模板的 MultiplyByQuantizedMultiplier](./tflite-micro/tensorflow/lite/kernels/internal/common.h#L253) 做 bit-exact double rounding：正 shift 先左移，再做 `SaturatingRoundingDoublingHighMul`，負 shift 在乘法後用 `RoundingDivideByPOT`。不能以一次 rounding 取代。順序固定為：

`INT32 累加 → 加 Qparams 的 bias（BMM 為 0）→ requant → 加 y_zero_point → clamp → INT8`

一般 clamp 範圍是 `[-128,127]`；fused ReLU 令 `clamp_min=y_zero_point`、`clamp_max=127`。

## 4. 記憶體排列

- **FC weight 直接用模型裡的 `[N][K]` row-major。** 原始模型的固定權重隨 model blob 放在 [DDR 唯讀區](./Platform/sw/runtime/linker.ld#L25)，不是在 inference 時重排。雖然 blob 起點是 16-byte 對齊，原始 FC weight payload 的起點有些只有 4-byte 對齊（相對 blob 的 offset mod 16 為 4 或 12）。v1 不要求 16-byte 對齊、不重搬 weights。
- **X 與 Y 是 INT8 row-major。** X 邏輯為 `[M][K]`，Y 為 `[M][N]`；FC 的 W 為 `[N][K]`，BMM 右矩陣依 layout flag。descriptor 的 row/batch stride 決定實際位址，不從矩陣尺寸推斷有 padding。INT8 tensor 的 base/stride 不要求 4-byte、16-byte 或 32-byte 對齊；B 使用對齊的 AXI word 取出有效 bytes，並用 `WSTRB` 寫部分 word，保留 Y 以外的 bytes。
- **Qparams 每筆固定是三個 little-endian INT32：`{bias, mult, shift}`**，共 12 bytes，表起點需 4-byte 對齊。FC 每個輸出欄一筆，bias 依 §3 選用 `bias′` 或原始 bias，mult/shift 重複同一組。BMM 共用一筆 `{0, mult, shift}`。C 在 Prepare 寫到 DDR，descriptor 只帶表位址；參數不變時不需每次 inference 重建。NPU 載入後在片上跨 M 列重用，不為每個輸出讀一次 DDR。
- **C 不配置額外 layout scratch。** FC 不需要；BMM 的 V 重排和 odd-stride 處理由 B 在載入時完成。片上為了 bank 排列而留的 padding 是 A/B 的本地儲存，不是 C 的 DDR scratch。

## 5. Tiling 由誰負責

**C 每個 FC 或 BMM 只送一次 `START`，NPU 跑完整個 operator，包含所有 heads。** B 負責 AXI burst、DDR 位址生成、排 batch／weight slab／activation stripe、ping-pong slot 和結果寫回。A 負責 local BRAM banking、PE microtile、partial sum、requant 和 tile 內的結果輸出。B 直接填 A 的 local tile slots，不在 DMA 外再複製一套 A/W tile buffer。

目前使用 **7×32 PE**（最初的 v1 是 8×16），每個 PE 是一顆 DSP48：乘法與累加在同一顆 DSP 內，tile 的第一個 K 元素讓累加器從頭開始。一個 microtile 是 7 列 × 32 欄。一個 W slot 每個 byte lane 有 2048 個 word，所以 slab 寬度隨 K 而定：K=2048 時 64 欄，K≤512 時 256 欄；activation stripe 是 7 列。兩者都容納完整 K：

| 片上儲存 | Ping-pong 兩份的 INT8 payload |
| --- | ---: |
| W：每 slot `64 × 2048`（K≤512 時 `256 × 512`） | 256 KiB |
| X：每 slot `8 × 2048`（用 7 列） | 32 KiB |
| 合計（不含 Qparams、結果和控制） | 288 KiB |

**PE 內是 output-stationary。** 同一個輸出在 K 方向的 INT32 partial sum 留在 PE；X 和 W 隨 K 送入。**片上有 weight reuse**：B 將一個 W slab 從 DDR 載入一次，重用於該 batch 的所有 M stripes，再換下一個 slab。Ping-pong slot 讓下一塊資料可在當前 tile 計算時載入。

**FC 在 M≥32 時改成 X 常駐。** 整個 X（M≤125 列，每列 K bytes）只載入一次，放進 W 緩衝當成它的欄；W 的列每 7 個一組（7 個輸出特徵）連同這 7 筆 Qparams 依序流經 X slots。這時 microtile 的列是輸出特徵、欄是 token，結果逐欄讀出，同一個 token 的 7 個特徵是 Y 中連續的 bytes。X 和 W 都只從 DDR 讀一次；W 常駐時 X 要每個 W slab 重讀一次，K=2048 的 FFN2 因此受頻寬限制。運算和捨入完全相同，只是排程方向不同。

**X 重用（flags bit 6）。** 一個成功完成的 X 常駐 FC（K≤512，整個 X 都在 W slot 0）結束後，W slot 0 仍是它的 X；LayerNorm 工作的輸出段每送出一個 Y byte，也把它寫進 W slot 0（第 r 列是第 r 欄，欄長依 n 決定，和 FC 以 K=n 載入時的位置相同）。Dispatcher 在 `DONE` 時記下一個 tag：這些列在 DDR 的起點、row stride、列數和每列 bytes（LayerNorm 記 Y；FC 記 X，且只在 Y 與 X 的範圍不重疊時記）。tag 只從一個工作的 `DONE` 保留到下一個 `START`：任何工作受理時先把 tag 清掉，所以中間有其他工作、工作失敗或 descriptor 錯誤都會讓它失效。下一個工作若是 X 常駐 FC、flags bit 6 為 1，且 X 的起點、row stride、M、K 都和 tag 相同，就不載入 X，直接用 W slot 0 中的列（只讀 W 與 Qparams）。bit 6 是 C 的保證：自上一個工作 `DONE` 以來，CPU 沒有寫過這些 bytes。Driver 只在「上一個成功的 NPU 工作屬於緊接在前的 operator，且這是本 operator 的第一個工作」時設 bit 6（TFLM 的 profiler hook 回報 operator 邊界；兩個 operator 之間 TFLM 不寫 tensor，四個 kernel 在 `npu_run` 前後也不寫；每次 `Invoke` 前寫入模型輸入時另設 barrier）；沒有 operator 邊界資訊時永遠不設，退回原本的載入。BERT 每次推論有 17 個工作省下 X 的載入（125×512 時 64 KB）：15 個是 LayerNorm 之後的第一個 FC，2 個是緊接在前一個 FC 之後、使用同一 X 的 FC。Verilator 中 40×64×512 的 FC 從 20,382 降到 13,416 cycles。

**LayerNorm 引擎（B，`npu_ln.v`）。** LAYERNORM 工作不用 PE。殘差 ADD、SUB、`MUL(x, t127)`、最終 ADD 四步各由一個量化單元算出：兩個 256 項的 int32 運算元表放在一塊 block RAM（`npu_ln_pair`，下一個 cycle 給出兩項），相加（`MUL` 用一個 9×9 乘法）後進入 8 級管線化的門檻二分搜尋（`npu_ln_q`，第 j 級用自己 LUTRAM 中的 2^j 個門檻），每 cycle 可接受一個輸入。工作開始時只用一個 DMA 命令讀入 13 KB 的小表區塊（原本要讀 4 張 64 KB 表，約 5 萬 cycles）。每列依序：讀 X／other 經 QX 得 x 並加總 → 門檻二分搜尋得 mean → 讀該 mean 的 SQDIFF 列、每 cycle 4 個元素加總 → 二分搜尋得 variance 與 r → 讀該 r 的 `MUL(r, gamma)` 列 → 每 cycle 1 個元素經 QS、QM、QA 輸出 Y。mean 與 r 和上一列相同時不重讀該列的表。gather 工作的列偏移隨小表區塊載入，存在 LUTRAM；載入端開始一列時用 `X + off[r]` 取代 `X + r × stride`，並檢查 `off[r] ≤ gather_max`。GEMM 與 LayerNorm 共用讀寫 DMA，兩種工作不會同時執行。

LayerNorm 引擎以列為單位分成三段管線，同時處理三列：載入端以 64-byte 為單位讀第 r+2 列的 X／other（最多 4 筆、256 bytes 在途：板上讀取來回約 80 cycles，只有 2 筆時，含殘差 ADD 的一列（X 與 other 共 1 KB）要約 640 cycles 才讀完，比輸出段每列的 n+23 cycles 慢），第一段在資料到達時就經 QX（11 級）、加總並寫入 x；第二段對第 r+1 列做 mean 搜尋、讀 SQDIFF 列並加總、variance／r 搜尋、讀 `MUL(r, gamma)` 列；輸出段對第 r 列每 cycle 處理一個元素（22 級：QS 與 QM 並行，再接 QA），寫出 Y。a/b 列緩衝、t7／t9 列和 SQDIFF 標記各有兩組，x 有三組，各段只在交接時切換；輸出段因寫入反壓暫停時整條管線一起暫停，第一段的 QX 不受影響。第二段的表列讀取優先於載入端使用讀 DMA。Verilator 中 125×512 的工作從 159,702 降到 73,272 cycles；板上 test 0 的 15 個 LN 工作有 14 個在 73.2K–78.0K cycles。

**SOFTMAX 引擎（B，`npu_softmax.v`）。** 每列四步：讀入時查 `lut` 並求最大值；每 cycle 4 個元素查 `exp_acc` 並加總；算倒數；每 cycle 輸出 1 個元素。倒數的 7 次乘法和每個輸出的乘法都送進 GEMM 的 requant 管線（SRDHM、RoundingDivideByPOT、加 zero-point、clamp 正好相同），不另外使用 DSP。同時有三列在處理：輸出單元每 cycle 送出第 r 列的一個元素時，求和單元對第 r+1 列加總、正規化並做 Newton 疊代，載入端把後面的列讀進空的緩衝（共四個列緩衝）。Newton 的乘法優先送入管線，每次只讓輸出晚一個 cycle；管線依序傳回結果，每個請求附一個 tag 區分 Newton 結果和輸出 byte。沒有請求在管線中時收到的結果，是前一個被中止的工作留下的，直接丟棄。Verilator 中 1000×125 的工作從 228,588 降到 135,192 cycles（每列約 135 cycles）；板上 test 0 的兩個工作共 273,139 cycles（原 452,970）。

**載入和輸出都與計算重疊。** B 的 W 與 X 載入是兩條獨立的命令流（共用讀取埠）：X 優先，X 兩個 slot 都滿時由 W 填空檔，所以下一個 W slab 在目前 slab 計算時就載入。每個 PE 在收到一個 tile 的最後一個 K 元素後，自己把累加結果存進結果暫存器，所以下一個 tile 緊接著送入陣列，不必等陣列排空；requant 與結果輸出和下一個 tile 的計算同時進行。只有在上一個 tile 的結果還沒全部送進 requant 管線時，下一個 tile 的最後一個 K 元素才會等待。B 依每個 tile 的 context 收結果，W slot（含 Qparams）在該 slab 最後一個 tile 的結果輸出完才釋放。

**讀取 DMA 用 64-beat burst。** B 的讀取 DMA 以 32-bit INCR burst 讀 DDR，每個 burst 最多 64 beats（256 bytes）且不跨 4 KiB，最多 4 個 burst 在途；只在 1 KiB 的資料 FIFO 有空間收下整個 burst 時才送出 AR，所以 `RREADY` 一直為 1。原本最多 4 個 16-beat burst（256 bytes）在途，板上連續讀取只到約 3.2 B/cycle；加長後 FFN2、M=1 FC 和 LayerNorm 載表都變快（見 PROGRESS）。

**`[K][N]` 的 W 每 cycle 寫 4 bytes。** `[K][N]` layout（`P·V` 的 V）在 DDR 中同一個 K 的相鄰欄是連續的 bytes。W 起點、row stride 和 batch stride（多 batch 時）都是 4-byte 對齊時，B 以 32-bit word 讀取，一個 word 是同一個 K、欄 `c..c+3`（`c` 為 4 的倍數）；A 把這 4 個 bytes 同時寫進 4 個 W bank（欄 `c` 對應 bank `c mod 16`），位址和 byte lane 與逐 byte 寫入相同。不對齊時仍逐 byte 載入。

C 不傳 PE 數量、slab 寬度或 BRAM 容量，也不按 tile 拆指令。上述數字是 A/B 的 v1 配置，不是 HW/SW ABI。

### FFN2 跳零

Dispatcher 對符合 `K=2048`、`x_offset=128`、`w_offset=0` 的 X 常駐工作檢查 X 起始位址與 row stride。兩者都是 4-byte 對齊時，NPU 啟用跳零。未對齊的工作使用一般排程，陣列仍依 descriptor 做中心化。

[GEMM](./Platform/hw/srcs/npu_gemm.v) 載入 activation 時，對每組最多 32 個 token 的同一個 K 位置記錄是否出現任何非零值。第一個 token 初始化每個四值遮罩，後續 token 將遮罩 OR 進去。計算時跳過整組都是 `−128` 的 K 位置，保留首尾 K 來清累加器與送出結果。Requant 沿用現有管線。

## 6. Cache coherence：由 B 用硬體處理

### START 自動觸發，不加 CBO 或模式指令

B 用 CPU D-cache ↔ NPU 的 req/ack 完成以下流程：

1. `START` 受理後，先 clean descriptor 涵蓋的 dirty cache lines 並等 ack，再用 AXI 讀 descriptor。接著 clean X、W、Qparams 涵蓋的 dirty lines。**對 Y 涵蓋的 dirty lines 也先 clean**，避免稍後舊 cache line 寫回蓋掉新結果，並保留 Y 以外但共用該 line 的 bytes。
2. NPU 執行 DMA 和 GEMM，用 byte strobe 寫回有效 Y bytes。
3. 等 Y 的 AXI 寫入完成，再 invalidate Y 覆蓋的 cache lines；等 invalidate ack 才讓 `STATUS` 回 `DONE`。不直接丟棄整顆 D-cache 的 dirty 資料。

C 不呼叫 `cbo_clean()` 或 `cbo_invalidate()`，也不另發 coherence 指令。**直接輪詢和 CPU/NPU 重疊執行用同一套硬體流程。**

v1 實作（B）：NPU 的 `coh_req/op/lo/hi` 與 CPU 的 `coh_ack/err` 是 [NPU.v](./Platform/hw/srcs/NPU.v) 和 [CPU.v](./Platform/hw/srcs/sources_1/imports/CPU.v) 之間的獨立訊號，不經過 AXI。[dcache_npu_arb.v](./Platform/hw/srcs/sources_1/imports/dcache_npu_arb.v) 只在 D-cache 閒置、且 CPU 的 MEM 階段沒有任何記憶體指令在途時，把 cache 交給 NPU。這顆 CPU 發出 load/store 後會繼續執行後面的指令，`START` 可能在前一筆 store 還沒進 cache 時就已執行（slow path 的存取要約 3 個 cycle 才到 cache），所以必須等 MEM 清空，才能保證 `START` 之前的所有 store 都會被 clean 寫回。NPU 使用期間到達的 CPU 請求會暫存，等 NPU 完成後重送，所以 CPU 只會覺得那次存取比較慢。兩種操作都沿用 [dcache_pro.v](./Platform/hw/srcs/sources_1/imports/dcache_pro.v) 原有的逐 set walk。D-cache 為 32 KiB（2 ways × 512 sets × 32-byte lines），每次 walk 約 512 個 cycle 加上 dirty line 的寫回：

- `op=0`：寫回所有 dirty lines，也就是 fence.i 的那一趟。第 1 步只做這一次，就同時涵蓋 descriptor、X、W、Qparams，以及 Y 和共用 line 的其他 bytes。
- `op=1`：把 `[lo, hi]` 內的 lines 先寫回 dirty 的、再全部 invalidate。第 3 步以 Y 的外框範圍呼叫一次。範圍內不含 Y byte 的間隙 lines（例如交錯的 heads）若被 CPU 合法寫髒，會先寫回再 invalidate，不會遺失。掃描到某個 set 時只先記下範圍內的乾淨 ways，下一個 cycle（`CL_INV`）才清除它們的 valid 位元；含這種 line 的 set 因此多 1 個 cycle。若在同一個 cycle 內清除，tag 讀取和兩個 27 位元的範圍比較會直接接到 valid LUTRAM 的寫入致能，80 MHz 下過不了時序。

walk 寫回失敗時，`STATUS` 回報 `ERROR`，原因碼 4。

### Cache-line 對齊和 CPU 的記憶體使用規則

現有 D-cache cache line 是 32 bytes（D-cache 共 32 KiB，見 [dcache_pro.v](./Platform/hw/srcs/sources_1/imports/dcache_pro.v) 的 `IDX_W`）。

- **直接輪詢**：C 在 `START` 後只查 `STATUS`，`DONE` 前不讀寫 Y 覆蓋的 cache lines，也不修改 X、W、descriptor 或 Qparams。Y 不必 32-byte 對齊，可直接用 tensor arena 中的緊密輸出，不另做對齊複製。
- **重疊執行**：C 必須讓 Y 的起始位址對齊 32 bytes，把整塊 Y 的**配置大小**向上補到 32 bytes 的倍數，並保留末端的補齊空間，不與其他資料共用 cache line。這不是補每一列，也不改 M/N 或 row stride。從 `START` 受理到 `DONE`，CPU 只做不依賴 Y、且不碰 Y 所在 cache lines 的工作；也不覆寫 NPU 正在用的輸入、descriptor 或 Qparams。
- 32-byte 對齊是 C 選擇重疊執行時的配置規則，不加硬體 mode bit。唯讀模型權重不用為了 cache line 重搬。
- **X 重用（bit 6）**：C 設 bit 6 時，保證從上一個工作 `DONE` 到這次 `START` 之間沒有寫過 X 的任何 byte（見第 5 節）；否則必須清掉 bit 6。硬體無法察覺這段期間 CPU 的寫入。

## 7. 可嘗試的其他方向（不屬於 v1）

1. **V projection 與 `P·V` 片上融合。** 先做 C 精簡版的六個 P 已知、`M=1` 的運算：FC 算完一個 head 的 V 並做完自己的 requant，將其留在約 8 KiB 的片上 buffer，直接切換同一顆陣列算該 head 的 `P·V`，再處理下一個 head。V 不往返 DDR。
2. **DDR 版的 V 重排移到 FC 寫回端。** B 先在片上收集同一 channel 的多個 token，再以 burst 寫成 `Vᵀ[head][channel][token]`。比較這條路徑和 v1 的載入端重排，不採逐 byte 跳位址寫 DDR。
3. **FFN 融合。** 將 FFN1 的 INT8 requant 和 fused ReLU 結果留在片上再交給 FFN2。省 DDR 中間寫讀，但不省略中間量化或 clamp。
4. **常數 `P·V` 化成 reduction。** 只有同一個 `(head, query)` 的 P 在所有 tokens 上相同時，才能沿 K 累加中心化後的 V，再乘上中心化後的 P 常數；保留原本的 requant、rounding 和 clamp，不直接換成平均。
