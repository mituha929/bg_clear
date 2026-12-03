# M1 Gate 交付報告與 M2 任務計畫

- 規格依據：`SMART_BACKGROUND_REMOVAL_SPEC_v1.1.md`（v1.1）
- 報告日期：2026-12-03
- 負責角色：Orchestrator（整合審查與測試）、Hydrogon（I/O 與檔案安全）、Neon（GUI 與座標裁切）

---

## 1. 本階段完成任務與實際變更檔案

| 任務 ID | 負責 Agent | 變更檔案 | 摘要 |
|---|---|---|---|
| `M1-00` | Orchestrator | `scripts/verify_m0_fixtures.py`、`tests/integration/test_user_fixtures_m1.py` | 驗證 `test.HTML` 與 16 張高解析使用者原圖，整合 M1 端到端測試 |
| `M1-01` | Hydrogon | `src/bgtool/io/image_loader.py` | 安全讀檔、`source_sha256`、EXIF 方向正規化、16-bit/CMYK 單張確認 vs 批次拒絕、動態/多頁/SVG/RAW 拒絕、ICC 保留 |
| `M1-02` | Hydrogon | `src/bgtool/io/exporter.py`、`src/bgtool/io/naming.py`、`src/bgtool/io/__init__.py` | 整數半開裁切、預設全畫布 RGB 保護（含 Alpha=0）、8-bit RGBA PNG (`compress_level=0`, `optimize=False`, 無敏感 EXIF)、同目錄暫存檔重讀驗證與不覆蓋原子提交 |
| `M1-03` | Hydrogon | `tests/unit/test_io_loader.py`、`tests/unit/test_io_exporter.py` | I/O 單元測試（33 項全過） |
| `M1-04` | Neon | `src/bgtool/gui/image_canvas.py`、`crop_panel.py`、`main_window.py`、`app.py`、`__init__.py` | 非阻塞 `QThread` 載入與請求版本防呆、棋盤格/黑/白/自訂預覽背景、HiDPI/縮放/平移 `CoordinateMapper`、反向拖曳裁切、嚴格整數 `CropPanel` 雙向同步、不以顯示緩衝區匯出 |
| `M1-05` | Neon | `tests/gui/test_crop_canvas.py`、`tests/gui/test_main_window.py` | GUI 座標與主視窗測試（14 項全過） |

---

## 2. 測試執行環境與結果總覽

- **Python 環境**：`.venv\Scripts\python.exe`（Python 3.11.7 64-bit, `PySide6==6.12.1`, `Pillow==13.0.0`, `numpy==2.2.6`, `pytest==9.2.0`, `pytest-qt==4.5.0`）
- **完整測試指令**：
  ```powershell
  $env:QT_QPA_PLATFORM="offscreen"; .\.venv\Scripts\pytest.exe --basetemp=.pytest_tmp tests/ -v
  ```
- **結果**：**79 passed, 0 failed, 0 skipped**（耗時 `23.05s`）
  - 契約單元測試（`test_contracts.py`）：13 passed
  - I/O 單元測試（`test_io_loader.py`, `test_io_exporter.py`）：33 passed
  - GUI 測試（`test_crop_canvas.py`, `test_main_window.py`）：14 passed
  - 使用者實圖整合測試（`test_user_fixtures_m1.py`）：19 passed

---

## 3. `test.HTML` 對照驗證與 Bug 修正確認（`PASS`）

已通過 `tests/fixtures/user/test.HTML` 檔案驗證（`10454` bytes，SHA-256 `373f158f14026c4533d7b87c132efb36b19f65b31ecd99bbd56d2260a5b59708`），並針對原 HTML 實作的已知缺陷於 Python GUI 完成修正與測試驗證：

| 項目 | `test.HTML` 原始問題（已檢視第 203–237 行） | `bgtool` M1 修正與實測 |
|---|---|---|
| 滑鼠像素座標上限 | `Math.round(...)` 且 `Math.min(x, naturalWidth)`，可顯示到 `W` / `H`（超界 1 px） | `CoordinateMapper.widget_to_pixel_clamped` 改用 `math.floor` 並限制於 `[0, W-1] × [0, H-1]` |
| 負數 `X`/`Y` 檢查 | 未檢查 `startX < 0` 或 `startY < 0` | `CropPanel` 與 `CropRect` 明確拒絕負數並阻擋匯出 |
| 浮點數 / 非整數 | `parseInt("10.5", 10)` 會靜默截斷為 `10` | `CropPanel` 嚴格驗證整數字串，不靜默修正或截斷 |
| 裁切互動功能 | 僅有數值輸入，無滑鼠框選與裁切區域預覽 | 支援滑鼠正/反向拖曳（左上 `floor`、右下 `ceil`）、遮罩暗化預覽與雙向同步 |

---

## 4. 使用者 16 張原始角色圖片實測結果（`tests/fixtures/user/`）

全數 16 張高解析度原始圖皆完成讀檔、無裁切無損匯出、`1×1` 右下角極限裁切匯出、重複匯出防覆蓋測試與來源檔 SHA-256 不變性驗證（19 項整合測試全過）；並於 `YC/YC-F01.jpg`..`YC-F05.jpg` 通過角色差分共享固定矩形 `[200, 100, 1200, 2000]` 對齊匯出測試（`T17`）及 `MainWindow` 端到端裁切匯出測試：

| 資料夾 / 檔名 | 格式與尺寸 | 位元組數 | 來源 SHA-256（前 16 碼） | M1 實測結果 |
|---|---|---:|---|---|
| `POL/PO-B01.jpg` | JPEG RGB `1856×2304` | `1752716` | `1ea0733adba122e8...` | **PASS**（原檔 SHA-256 不變，RGBA 逐像素吻合） |
| `POL/PO-F01.jpg` | JPEG RGB `1696×2528` | `1494248` | `63d0b809207eac28...` | **PASS** |
| `XY/XY-B01.jpg` | JPEG RGB `1856×2304` | `1714712` | `1ff49e4131b3849b...` | **PASS** |
| `XY/XY-B01.png` | PNG RGBA `1856×2304` | `3557175` | `e9bc07919fcefc75...` | **PASS**（實測目前 Alpha 全為 255，未去背） |
| `XY/XY-F01.jpg` | JPEG RGB `1696×2528` | `1423352` | `ff5e28247b3d89fa...` | **PASS** |
| `XY/XY-F01.png` | PNG RGBA `1696×2528` | `3221181` | `c56eaed98932f86b...` | **PASS**（實測目前 Alpha 全為 255，未去背） |
| `YC/YC-B01.jpg` | JPEG RGB `1856×2304` | `1453321` | `bc99bcc777e9ce1d...` | **PASS**（含 `MainWindow` 端到端載入裁切測試） |
| `YC/YC-F01.jpg` | JPEG RGB `1696×2528` | `1663837` | `ca9d3f55a1d82b8f...` | **PASS**（含差分對齊裁切） |
| `YC/YC-F02.jpg` | JPEG RGB `1696×2528` | `1832146` | `1189441256f23054...` | **PASS**（含差分對齊裁切） |
| `YC/YC-F03.jpg` | JPEG RGB `1696×2528` | `1770040` | `797f01f35c4f7d32...` | **PASS**（含差分對齊裁切） |
| `YC/YC-F04.jpg` | JPEG RGB `1696×2528` | `1353742` | `12262c9ca567da98...` | **PASS**（含差分對齊裁切） |
| `YC/YC-F05.jpg` | JPEG RGB `1696×2528` | `1767150` | `19e293b10e287106...` | **PASS**（含差分對齊裁切） |
| `YT/YT-B01.jpg` | JPEG RGB `1856×2304` | `1685748` | `af376d36636f5f89...` | **PASS** |
| `YT/YT-F01.jpg` | JPEG RGB `1696×2528` | `1344117` | `9ff10ca4cdc21fe3...` | **PASS** |
| `ZW/ZW-B01.jpg` | JPEG RGB `1856×2304` | `1710057` | `ebe3c028baf2bd3f...` | **PASS** |
| `ZW/ZW-F01.jpg` | JPEG RGB `1696×2528` | `1435401` | `7ff6cd29e4fdd55a...` | **PASS** |

### 需向使用者確認與紀錄之差異項
1. **原始 `.webp` 與高解析 `.jpg` 差異**：規格 v1.1 第 3 節列出的 `YC-B01.webp`（`1649×2048`）與 `YC-F01.webp`（`1373×2048`）目前未在 `tests/fixtures/user/` 內；取而代之的是更高解析度的原始檔 `YC/YC-B01.jpg`（`1856×2304`）與 `YC/YC-F01.jpg`（`1696×2528`）。請確認是否以這批 16 張原圖正式取代先前的 `.webp` 規格條目，或之後仍會補附 `.webp` 原檔。
2. **場景多樣性與 Gate C GT 仍待補齊**：目前 16 張皆為純白底人物立繪（8 張胸上立繪底部皆有角色接觸邊緣：`bot_nonwhite = 0.69~0.85`；8 張全身立繪底部無非白前景，但有白衣／鞋底陰影與臂腿空隙）。規格第 14.2 節要求的多樣真實場景（一般人物照片、毛髮、商品、≥3 分離物件、相接/遮擋物件、複雜背景、既有真實透明圖片）及 **Gate C 人工標註 GT** 仍標記為 **BLOCKED**（不影響 M2 傳統去背開發與 Gate A 合成測試）。

---

## 5. M1 Gate 狀態與回滾點

- **M1 Gate 狀態**：**PASS**（核心 `T01, T13, T14, T15, T16, T17, T18, T19, T20, T29, T31` 與 `test.HTML` 對照全數通過；原 `.webp` hash 比對標示 `BLOCKED / 待確認是否由高解析 JPG 取代`）。
- **回滾點**：`main` 分支 M1 完成 commit（M0 基線 commit `b137585`）。

---

## 6. M2 任務計畫 — 傳統背景分析與純色/近純色去背（待確認後執行）

- **里程碑目標**：實作不依賴 AI 的背景色彩/邊緣連通性分析與純色去背引擎（`T02, T03, T04, T05, T06, T26`），並以 **Gate A 合成真值集**量化驗證（IoU ≥ 0.99），同時對使用者 16 張白底立繪產生傳統去背視覺複核圖（檢查胸上靠底保護、白衣/眼白保護、臂腿封閉空隙與鞋底陰影）。

| 任務 ID | 負責 Agent | 允許修改檔案（獨佔） | 禁止修改範圍 | 驗收條件與驗證方式 |
|---|---|---|---|---|
| `M2-01` | **Carbon** | `src/bgtool/core/analysis.py` | `contracts.py`、`gui/`、`io/`、`models/` | 實作 `LabBackgroundAnalyzer`（`BackgroundAnalyzer`）：四邊帶狀取樣（初始帶寬短邊 2%）、排除透明與異常邊界樣本、穩健色彩聚類/中位數與多候選保留、正確 OpenCV Lab ↔ CIE Lab ΔE76 換算（避免 8-bit 編碼混用門檻）、高信心邊界種子向內洪水填充 (`border_connected_bg_mask`)、背景類型分類（純色/近純色/漸層/複雜/既有透明/不確定）、所有合理前景 bbox（不強制最大連通區或置中） |
| `M2-02` | **Carbon** | `src/bgtool/core/segmentation.py`、`src/bgtool/core/__init__.py` | `contracts.py`、`gui/`、`io/`、`models/` | 實作 `TraditionalSolidSegmenter`（`Segmenter`）：低/高 ΔE76 雙門檻柔邊過渡（預設參考 5 / 12，可自訂背景色與容許值）、保護內部白色眼白/衣物（非與邊界連通區域預設不移除）、封閉背景孔洞審慎標記不確定區、尊重 `ShadowPolicy` 與 `original_alpha` 上限、處理全透明/全前景/全背景/1×1 極端圖不崩潰（`T02–T06, T26`） |
| `M2-03` | **Carbon** | `tests/unit/test_core_analysis.py`、`tests/unit/test_core_traditional_seg.py` | `src/`、`gui/` | **Gate A 合成真值測試**（獨立調參集與驗收集）：純色可分案例 IoU ≥ 0.99、前景保留率 ≥ 99%、背景移除率 ≥ 99%；胸上靠底接觸保護、內部白衣/眼白保護、封閉空隙與極端圖測試全數通過 |
| `M2-04` | **Orchestrator** | `tests/integration/test_user_fixtures_m2.py`、`docs/M2_GATE_REPORT.md` | 不覆蓋 `Carbon` 模組 | 針對使用者 16 張高解析原圖執行 M2 傳統分析與去背，輸出並檢查胸上圖底部保護、雙腿/臂間空隙、白衣與原圖 RGB/SHA-256 保護，產出 M2 Gate 報告 |
