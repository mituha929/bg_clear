# M9 最終交付、穩定性壓測與驗收總結報告（Final Delivery Report）

- 規格依據：`SMART_BACKGROUND_REMOVAL_SPEC_v1.1.md`（v1.1）
- 報告日期：2026-12-03
- 交付分支：`main`（M8 回滾基準 commit：`21b952a`）
- 交付形式：**可重現 Windows 64-bit 虛擬環境版本**（規格第 15 節必要交付）；EXE 打包依規格屬選用項，本階段標記為 **`N/A`（不採用單一 EXE，以免模型權重與執行相依打包失真）**。

---

## 1. 總覽與核心成果（M0–M9）

本專案已完成規格 `v1.1` 全部 **P0 / P1 核心功能（M0–M7）** 與經使用者同意啟用之 **P2 選用功能（M8）**，以及可重現 Windows 虛擬環境交付、中文文件、授權清單、3 輪跨模式切換＋22 張實圖循序批次壓測（`M9`）：

1. **原圖與像素保護（最高優先級）**：EXIF 方向一次性無插值正規化、唯讀 `ImageDocument.rgba`/`original_alpha`、未裁切與整數半開裁切 `[X, X+W) × [Y, Y+H)`（修正 `test.HTML` 之 `W/H` off-by-one 與 `parseInt` 截斷缺陷）、預設 `EdgeDecontaminationMode.OFF` 逐像素保留全部原圖 RGB（包含 `Alpha=0`）、8-bit 無壓縮 PNG（`compress_level=0`, `optimize=False`）、保留可用 ICC、去除敏感 EXIF、同目錄暫存寫入＋重讀比對原子提交、絕不覆蓋原檔與既有輸出。
2. **智慧混合去背與局部 Matting（M2–M4）**：CIE Lab `ΔE76` 邊界分析＋連通區固色去背（Gate A IoU `0.9921–0.9950`；16 張高解析使用者原圖胸上立繪底邊保留率 `0.9996–0.9999`）、`rembg` 離線 ONNX 適配器、`ZhengPeng7/BiRefNet-matting` 離線 SHA-256 審查快照 + 獨立子行程記憶體回收、雙模型不一致複核（IoU `< 0.85` / 差異 `> 15%`）、半透明邊緣去色選項。
3. **SAM 2.1 多物件與模式 A/B/C/D（M5）**：`sam2.1_hiera_tiny` 獨立子行程推論（`min_mask_region_area=0` + CPU OpenCV 斑點過濾消除 Windows `_C` 警告）、點／框提示分離相接與遮擋物件、模式 A/B 最大值合併、模式 C（原始畫布或緊密裁切 + padding）與 `manifest.json` 零位移還原、模式 D 重疊保護＋保留原圖背景選項（無 AI 補畫）。
4. **手動 Alpha 筆刷與非破壞式編輯歷史（M6）**：純 CPU 局部 ROI 恢復／擦除筆刷（高解析 `1856×2304` 單筆 `11.32 ms`）、受 `original_alpha` 上限限制、明確編輯目標提示（綜合遮罩／指定物件）、局部 patch Undo/Redo、重跑模型前保留／清除／取消提醒。
5. **循序批次與錯誤隔離（M7）**：嚴格逐張處理與記憶體回收、無人值守強制拒絕 16-bit/CMYK/GIF（不阻塞彈窗）、固定矩形差分對齊（`YC-F01..F05`）、損壞／空間不足／超界隔離與重試、`NEEDS_REVIEW` 複核載入、非阻塞 `QThread` 與合作式取消。
6. **選用 P2 與防護欄（M8）**：離線 `Grounding DINO → SAM 2.1` 文字提示分割（子行程單一活躍模型交替載入）；`Gemini API` 預設嚴格關閉（`T28`）、缺少當次上傳與費用明確同意即阻擋、API Key 僅限執行期記憶體且遮罩不入日誌／Git。
7. **M9 ONNX 記憶體重大突破**：實測發現 `onnxruntime==1.32.0` 預設 CPU memory arena 搭配 28 邏輯核心在連續批次切換中會讓 `birefnet-general-lite`（224 MB）累積至 `11.809 GB` RSS；於 [rembg_adapter.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/models/rembg_adapter.py) 關閉 `enable_cpu_mem_arena`／`enable_mem_pattern` 並限制 `intra_op_num_threads = min(8, ...)`、`inter_op_num_threads = 1` 後，**22 張實圖批次峰值 RSS 劇降至 `0.599 GB`（`613.64 MB`）**，三輪跨模式壓測組合峰值亦從 `8.283 GB` 降至 **`4.488 GB`**！

---

## 2. 實測硬體與軟體鎖定環境

- **作業系統**：`Windows-10-10.0.26200-SP0`（64-bit）
- **處理器 / 記憶體**：`Intel64 Family 6 Model 183 Stepping 1, GenuineIntel`（28 邏輯執行緒）/ `31.71 GB` 總 RAM
- **Python 執行環境**：`Python 3.11.7`（**64-bit**，避開系統 PATH 預設之 32-bit Python 3.11.6）
- **鎖定關鍵套件版本**：
  - `PySide6==6.12.1`、`Pillow==13.0.0`、`opencv-python-headless==5.1.0.95`、`numpy==2.2.6`、`scipy==1.17.1`、`psutil==7.2.2`
  - `onnxruntime==1.32.0`、`rembg==2.0.69`、`torch==2.6.0+cu124`、`torchvision==0.21.0+cu124`
  - `SAM-2==1.0`（commit `2b90b9f5ceec907a1c18123530e92e794ad901a4`, `SAM2_BUILD_CUDA=0`）、`transformers==5.25.0`、`safetensors==0.8.0`、`google-genai==3.6.1`、`pytest==9.2.0`
- **依賴完整性檢查（`python -m pip check`）**：**EXIT 0（零版本衝突）**
- **乾淨啟動檢查（[verify_clean_startup.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/scripts/verify_clean_startup.py)）**：**EXIT 0**（`is_64bit=True`、`heavy_ai_imported_at_init=False`、`env_isolated=True`）

---

## 3. 全系統回歸測試與穩定性壓測證據（第 14.4 節）

### 3.1 全系統回歸測試（無網路沙盒環境）
- **測試指令**：
  ```powershell
  $env:QT_QPA_PLATFORM="offscreen"; .\.venv\Scripts\pytest.exe --basetemp=.pytest_tmp tests/ -v
  ```
- **結果**：**231 passed, 0 failed, 0 skipped**（耗時 `375.99s / 0:06:15`），覆蓋 `T01–T32` 全部自動化案例（詳見 [TEST_PLAN.md](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/docs/TEST_PLAN.md) 第 4 節追蹤總表）。

### 3.2 Benchmark 1 — 三輪連續模型切換壓測（[run_m9_stability_benchmark.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/scripts/run_m9_stability_benchmark.py)）

依序連續切換四種模式（全部強制 CPU 推論）：`SMART_AUTO` (`YC-B01.jpg` `1856×2304`) → `ANIME` (`YC-F01.jpg` `1696×2528`) → `HIGH_QUALITY` (`open_person_complex.jpg` `1280×853`, `BiRefNet-Matting` 子行程) → `SPECIFIED_OBJECTS` (`open_multi_separated_jars.jpg` `1280×503`, `SAM 2.1` 子行程) → `unload_all()`：

| 輪次 | `SMART_AUTO` 組合 RSS / Private | `ANIME` 組合 RSS / Private | `HIGH_QUALITY` 組合 RSS（主+Worker） | `SPECIFIED_OBJECTS` 組合 RSS（主+Worker） | 輪末卸載後主程序 RSS / Private | 當輪系統可用 RAM 最低值 |
|---|---|---|---|---|---|---|
| **Round 1** | `0.537 GB` (`549.5 MB`) / `1,982.9 MB` | `1.284 GB` (`1,315.0 MB`) / `2,750.0 MB` | `4.470 GB` (`211.9 + 4,365.5 MB`) | `1.907 GB` (`213.8 + 1,739.0 MB`) | `204.65 MB` / `1,634.84 MB` | `14.651 GB` |
| **Round 2** | `0.550 GB` (`563.7 MB`) / `1,996.0 MB` | `1.308 GB` (`1,339.6 MB`) / `2,775.0 MB` | `4.477 GB` (`220.1 + 4,364.8 MB`) | `1.912 GB` (`218.7 + 1,739.2 MB`) | `206.48 MB` / `1,636.13 MB` | `14.909 GB` |
| **Round 3** | `0.562 GB` (`575.7 MB`) / `2,010.9 MB` | `1.322 GB` (`1,354.0 MB`) / `2,788.4 MB` | **`4.488 GB`** (`229.3 + 4,366.4 MB`) | `1.941 GB` (`249.2 + 1,737.9 MB`) | `246.77 MB` / `1,681.38 MB` | `14.859 GB` |

- **判定**：三輪最高組合峰值 RSS 為 **`4.488 GB`**（遠低於 `10 GB` 工程目標），各輪結束後記憶體穩定回歸 ~`205–247 MB`，無持續累積膨脹，16 GB RAM 實機目標亦可安全運作。

### 3.3 Benchmark 2 — 22 張真實測試圖連續循序批次實測

- **資料集**：全部 16 張高解析使用者原圖（`POL` / `XY` / `YC` / `YT` / `ZW`）＋ 6 張 CC0 `open_diverse` 真實圖，共 **22 張**，不降低解析度，採 `RemovalMode.FAST` + `EdgeDecontaminationMode.OFF` + 無壓縮 PNG 輸出。
- **優化前後對照**：
  - **優化前**（預設 ONNX Arena）：`22/22` 成功，但峰值 RSS 達 `11.809 GB`（`12,092.21 MB`，超出 10 GB 工程目標）。
  - **優化後**（關閉 `enable_cpu_mem_arena`／`enable_mem_pattern` + 8 執行緒上限）：**`22/22` 全數成功（`0` 失敗、`0` 取消），總耗時 `31.158s`，峰值 **`peak_rss_mb = 613.64 MB`（`0.599 GB < 10 GB`）**，`peak_private_mb = 2,047.34 MB`，批次結束 `unload_all()` 後主程序回落至 `235.64 MB`（系統可用 RAM `15.820 GB`）。

---

## 4. 三軌品質驗收與完成定義（DoD）誠實審查

### 4.1 三軌驗收 Gate
- **Gate A（合成量化）**：**PASS**（純色獨立生成驗收集 IoU `0.9921–0.9950` ≥ `0.99`；核心前景保留率 `1.0000`；`T01–T32` 全單元／故障注入全數通過）。
- **Gate B（真實視覺複核）**：**PASS**（M2/M3/M4/M5/M6 視覺比對圖表與 `debug_outputs/` 檢視確認：白衣／眼白保留、胸上立繪底邊不中斷、臂間封閉空隙移除、髮絲與毛邊漸層、多物件分離與點／框分離、手動筆刷平滑與原圖 RGB 不變均已實際檢視）。
- **Gate C（真實量化 IoU）**：**`BLOCKED`（量化驗收待補）** — 目前 22 張真實圖片測試集尚無人工逐像素標註真值（GT），依規格第 14.3 節與第 16 節絕不將任何 AI 模型輸出直接充當 GT 亦不偽造真實 IoU；若須達成完整真實量化目標（立繪 IoU ≥ `0.95`、一般背景 ≥ `0.90`），須先補齊人工確認 GT 後重跑量化計算。

### 4.2 規格第 15 節 DoD 檢查清單
- [x] P0、P1 全部實作並通過對應自動化驗收（231/231 通過，0 失敗、0 跳過；Gate C 人工 GT 標記為待補）
- [x] 本地預訓練模型（`rembg`、`BiRefNet-matting`、`SAM 2.1`、`Grounding DINO`）具備鎖定版本、官方來源、SHA-256 驗證與非 Mock 離線 CPU 推論證據
- [x] 四種多物件模式（A/B/C/D）、手動 Alpha 筆刷、非破壞式 Undo/Redo 與整數半開裁切皆已於 GUI 實作並通過 `pytest-qt` 測試
- [x] 原始尺寸、全畫布 RGB（含 `Alpha=0`）保護、無壓縮 8-bit PNG、原檔及同名檔不覆蓋測試全數通過
- [x] 16 張高解析使用者原圖與 6 張 CC0 多樣實圖均有實測與視覺複核報告
- [x] 循序批次、合作式取消、低信心複核、混合異常隔離與資源回收實測通過（峰值 `4.488 GB` / `0.599 GB < 10 GB`）
- [x] 提供完整 Python 專案原始碼、[requirements-lock.txt](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/requirements-lock.txt)、[setup_venv_windows.ps1](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/scripts/setup_venv_windows.ps1)、[run_bgtool.bat](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/scripts/run_bgtool.bat)、[INSTALL_AND_MODELS_ZH.md](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/docs/INSTALL_AND_MODELS_ZH.md)、[USER_GUIDE_ZH.md](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/docs/USER_GUIDE_ZH.md)、[THIRD_PARTY_LICENSES.md](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/docs/THIRD_PARTY_LICENSES.md) 與乾淨啟動驗證
- [x] P2 選用功能（`Grounding DINO` + `Gemini API` 防護欄）已實作並確保預設關閉、不依賴任何 API Key 即可完整離線運作

---

## 5. 已知限制與交付檔案索引

- **已知限制**：
  1. **Gate C 人工 GT 未建置**：22 張實圖目前僅有 Gate B 視覺複核，尚未進行人工逐像素 GT 量化評分。
  2. **16 GB CPU 實機驗證**：本機實測於 Windows 64-bit / 31.71 GB RAM 上強制 CPU FP32 模式完成（實測最高 `4.488 GB` RSS），未在獨立 16 GB 實體機上另行開機測試，但資源占用餘裕超過 `11 GB`。
  3. **EXE 打包**：依規格列為選用（`N/A`），正式交付可重現 Windows 64-bit 虛擬環境版本。
- **關鍵交付入口**：
  - [README.md](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/README.md)
  - [run_bgtool.bat](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/scripts/run_bgtool.bat) / [setup_venv_windows.ps1](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/scripts/setup_venv_windows.ps1) / [verify_clean_startup.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/scripts/verify_clean_startup.py)
  - [INSTALL_AND_MODELS_ZH.md](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/docs/INSTALL_AND_MODELS_ZH.md) / [USER_GUIDE_ZH.md](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/docs/USER_GUIDE_ZH.md) / [THIRD_PARTY_LICENSES.md](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/docs/THIRD_PARTY_LICENSES.md)
  - [TEST_PLAN.md](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/docs/TEST_PLAN.md)
