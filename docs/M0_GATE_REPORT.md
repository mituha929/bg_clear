# M0 Gate 交付報告與 M1 任務計畫

- 規格依據：`SMART_BACKGROUND_REMOVAL_SPEC_v1.1.md`（v1.1）
- 報告日期：2026-12-03
- 負責角色：Orchestrator（主代理）

---

## 1. 本階段完成項目與實際變更檔案

1. **版本控制與專案骨架**：
   - 初始化 Git 倉庫（分支 `main`），建立 `.gitignore`（排除 `.venv/`、`models_cache/`、`.pytest_tmp/`、模型權重、金鑰及 `tests/fixtures/user/` 原始圖檔）。
   - 建立 `src/bgtool/{core,models,io,services,gui}/`、`tests/{unit,integration,gui}/`、`docs/`、`scripts/`。
2. **64-bit Python 3.11 可重現虛擬環境**：
   - 解決本機 PATH 預設指向 32-bit `Python311-32` 的環境風險，明確採用 `C:\Users\una91\AppData\Local\Programs\Python\Python311\python.exe` 建立 `.venv`（Python 3.11.7 64-bit AMD64）。
   - 撰寫 `pyproject.toml`（設定 `bgtool` 套件與 `pytest` 組態）並匯出鎖定檔 `requirements-lock.txt`。
3. **共用介面契約與單元測試**：
   - `src/bgtool/core/contracts.py`（嚴格與 Qt 解耦；實作 `CropRect`、`ImageDocument` 只讀鎖定、`Mask`、`ObjectInstance`、`SegmentationResult`、`JobRequest`/`JobResult`、`ModelInfo` 與各服務 `Protocol`）。
   - `tests/unit/test_contracts.py`（13 項單元測試）。
4. **附件核對、模型安全審查與受控 CPU Smoke Tests**：
   - `scripts/verify_m0_fixtures.py`、`tests/fixtures/user/README.md`、`tests/fixtures/chat_preview/README.md`（與 2 張非原始對話預覽圖）。
   - `scripts/run_m0_cpu_smoke_tests.py`。
5. **治理與計畫文件**：
   - `docs/M0_ARCHITECTURE_AND_OWNERSHIP.md`
   - `docs/MODEL_REGISTRY_AND_LICENSES.md`
   - `docs/TEST_PLAN.md`
   - `docs/M0_GATE_REPORT.md`（本文件）

---

## 2. 執行環境與套件版本

| 項目 | 開發環境實測 | 規格目標參考機（對照基準） |
|---|---|---|
| OS / 架構 | Windows 11 x64 (`Windows-10-10.0.26200-SP0`, AMD64) | Windows 11 x64 |
| CPU / 邏輯核心 | 28 執行緒 | MSI Cubi Z AI / Ryzen 7 255 |
| 系統實體記憶體 | 31.71 GiB（測試前可用 14.05 GiB） | 16 GB RAM（不假設獨顯） |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB, Driver 591.59) | 無 NVIDIA GPU（CPU 基準） |
| Python | 3.11.7 64-bit（`.venv\Scripts\python.exe`） | Python 3.11 x64 |
| 核心 / GUI 套件 | `PySide6==6.12.1`、`Pillow==13.0.0`、`opencv-python-headless==5.1.0.95`、`numpy==2.2.6`、`scipy==1.17.1`、`psutil==7.2.2` | — |
| AI / 測試套件 | `torch==2.6.0+cu124`、`torchvision==0.21.0+cu124`、`onnxruntime==1.32.0`、`rembg==2.0.69`、`SAM-2==1.0` (`2b90b9f5`)、`transformers==5.25.0`、`timm==1.0.31`、`kornia==0.9.2`、`safetensors==0.8.0`、`google-genai==3.6.1`、`pytest==9.2.0`、`pytest-qt==4.5.0` | — |

---

## 3. 測試、相容性與 CPU Smoke Test 實測證據

### 3.1 契約單元測試與環境相容性
- `.\.venv\Scripts\pytest.exe --basetemp=.pytest_tmp tests/unit/test_contracts.py -v`：**13 passed, 0 failed, 0 skipped**（耗時 `0.49s`）。
  - 注：沙盒內預設系統 `%TEMP%` 權限受限（`WinError 5`），以 `--basetemp=.pytest_tmp`（已加入 `.gitignore`）執行完全正常。
- 相容性腳本（`$env:QT_QPA_PLATFORM="offscreen"`）：退出碼 `0`，驗證 `PySide6` offscreen `QApplication`、`rembg` 必要 sessions（`birefnet-general`, `birefnet-general-lite`, `isnet-anime`, `u2net`）、`U2NET_HOME` 覆寫、`torch` CPU 與 CUDA 矩陣乘法、`sam2` / `transformers` / `google.genai` 皆可正常運作。

### 3.2 參考附件核對（`scripts/verify_m0_fixtures.py`）
- `YC-B01.webp`（預期 `63654` bytes, SHA-256 `4f827c88...`）：**BLOCKED（工作區缺檔）**
- `YC-F01.webp`（預期 `43820` bytes, SHA-256 `bc190ae8...`）：**BLOCKED（工作區缺檔）**
- `test.HTML`（預期 `10454` bytes, SHA-256 `373f158f...`）：**BLOCKED（工作區缺檔）**
- 臨時開發素材：`chat_preview_B01_824x1024.jpg`（`82322` bytes）、`chat_preview_F01_686x1024.jpg`（`56978` bytes），已隔離存放並標記為非原始附件。

### 3.3 受控 CPU FP32 Smoke Tests（`scripts/run_m0_cpu_smoke_tests.py`）

測試於獨立子行程、`device="cpu"`、`float32`（無 CUDA autocast）下執行，統一快取設於 `<workspace>/models_cache/`：

| 項目 | `ZhengPeng7/BiRefNet-matting` (`eccde0a8`) | `sam2.1_hiera_tiny` (`2b90b9f5`) |
|---|---|---|
| 輸入規格 | `1×3×1024×1024`（合成 512×512 圖縮放輸入） | `512×512×3`（合成 3 物件圖） |
| 冷載入耗時 | `1.536 s` | `0.768 s` |
| 首次推論耗時 | `13.524 s` | `0.700 s`（`set_image` + 正負點 + 框選） |
| 熱推論耗時 | `13.875 s` | `0.028 s`（同圖重覆點選提示）；`2.369 s`（8×8 自動遮罩生成） |
| 輸出實測 | `[1024, 1024] uint8`（min `0`, max `235`） | 點選 `[3, 512, 512]` (score `0.9888`)、框選 `[1, 512, 512]` (score `0.9949`)、自動候選 `4` 個 |
| 行程峰值 RSS / Private Bytes | `5.0665 GiB` / `7.5179 GiB` | `1.6780 GiB` / `3.4712 GiB` |
| 當時系統可用 RAM | `7.7843 GiB`（總 `31.7099 GiB`） | `10.6062 GiB`（總 `31.7099 GiB`） |
| 備註 | 已通過離線程式碼安全審查，不含未審查遠端程式 | `min_mask_region_area > 0` 缺少 `_C` 會跳過內建後處理並發 `UserWarning`（M5 改由 CPU OpenCV 處理） |

> ⚠️ **關鍵記憶體發現**：`BiRefNet-matting` 單獨執行 CPU FP32 推論時 Private Bytes 達 `7.52 GiB`（RSS `5.07 GiB`）。這直接驗證了規格第 7 節「**同一時間僅允許單一高負載模型 + 循序載入／釋放 + 必要時獨立 worker process 退出回收**」的必要性；若未嚴格卸載而與其他模型並存，16 GB RAM 機器極易超過 10 GB 上限或 OOM。

---

## 4. M0 Gate 總結狀態（Gate Status Summary）

| Gate 項目 | 狀態 | 說明 |
|---|---|---|
| 環境、64-bit Python 3.11、鎖定依賴 | **PASS** | `.venv` 與 `requirements-lock.txt` 已驗證 |
| 架構分層、模組所有權與 `contracts.py` | **PASS** | 13 項契約單元測試全數通過且無 Qt 依賴 |
| 統一模型快取 (`U2NET_HOME` / `HF_HOME` / `TORCH_HOME` / `sam2`) | **PASS** | 實測完全隔離於指定目錄，未寫入 `~/.u2net` |
| `BiRefNet-matting` 安全審查與 CPU smoke test | **PASS** | Commit 鎖定 + 離線審查 + CPU FP32 實測通過 |
| `SAM 2.1 tiny` (`SAM2_BUILD_CUDA=0`) CPU smoke test | **PASS** | 點選、框選、自動遮罩皆於 CPU FP32 通過 |
| 使用者原始參考附件（`YC-B01.webp` / `YC-F01.webp` / `test.HTML`） | **BLOCKED** | 尚未放入 `tests/fixtures/user/`；已提供 SHA-256 驗證腳本 |
| 真實測試集 (≥20 張) 與人工 GT（Gate C） | **BLOCKED** | 待使用者提供或核准合法測試圖來源與確認分層 GT 標註計畫（詳見 `docs/TEST_PLAN.md`） |

### 阻塞項處理與可先行工作建議（依第 12.2 / 13 / 16 節）
1. **可獨立先行工作**：**M1（安全 I/O、精確裁切、基礎 GUI）** 與 **M2（傳統背景分析與 Gate A 合成量化測試）** 不依賴原始 `.webp` 附件或 Gate C 真實 GT，可在取得您同意後先行實作與驗證。
2. **阻塞項回補計畫**：請您將 `YC-B01.webp`、`YC-F01.webp`、`test.HTML` 放入 `tests/fixtures/user/` 並確認真實測試集授權來源與 GT 標註子集計畫後，立即補跑 `verify_m0_fixtures.py`、原始圖視覺／像素保護驗收（Gate B）及後續 M3/M4/M9 完整對照測試。

---

## 5. 風險清單與回滾點

| 風險 | 等級 | 緩解策略 |
|---|---|---|
| `BiRefNet-matting` CPU Private Bytes 達 `7.52 GiB` | 高 | 嚴格執行單模型常駐、推論後立即釋放並於模型切換／記憶體高水位時採用 worker process 退出回收 |
| `rembg` ONNX 必要模型權重尚未下載實測 | 中 | 已於 M0 確認 session 名稱與 `U2NET_HOME` 路徑，將於 M3 Gate 逐一實測 CPU/RAM 耗時 |
| 缺少原始 `.webp`、`test.HTML` 與真實 GT | 高 | 標記為 `BLOCKED`，絕不以預覽 JPEG 或合成圖取代正式驗收 |
| `SAM 2` 缺 `_C` 無法使用內建 `min_mask_region_area` | 低 | M5 固定設 `min_mask_region_area=0`，改用 OpenCV CPU 連通域過濾 |

- **回滾點**：`main` 分支 M0 基線 commit（包含完整契約、環境鎖定檔與 M0 文件）。

---

## 6. M1 任務計畫（待使用者核准後執行）

- **里程碑目標**：實作安全影像讀寫、EXIF 無損方向正規化、原始像素保護、整數精確裁切、PNG 無壓縮輸出（level 0）與基礎 PySide6 GUI（棋盤格預覽、縮放平移、像素座標顯示、拖曳與數值雙向同步裁切）。
- **預計涵蓋測試**：`T01, T13, T14, T15, T16, T18, T19, T20, T29, T31`。

| 任務 ID | 負責 Agent | 允許修改檔案（獨佔） | 禁止修改範圍 | 驗收條件與驗證命令 |
|---|---|---|---|---|
| `M1-01` | **Hydrogon** | `src/bgtool/io/image_loader.py`、`src/bgtool/io/__init__.py` | `gui/`、`core/`、`models/` | 支援 PNG/WebP/JPEG/BMP/靜態 TIFF、Unicode/長路徑、SHA-256、EXIF 方向正規化一次、單張詢問/批次拒絕（多頁/動態/16-bit/CMYK/RAW/SVG），ICC 保留檢查（T01, T18, T29, T31） |
| `M1-02` | **Hydrogon** | `src/bgtool/io/exporter.py`、`src/bgtool/io/naming.py` | `gui/`、`core/`、`models/` | 整數半開裁切、不插值、預設保留正規化後全畫布 RGB（含 Alpha=0）、8-bit RGBA PNG (`compress_level=0`, 無最佳化, 無敏感 EXIF)、同目錄暫存檔驗證與不覆蓋命名（`原名_bgremoved.png` / `_crop_x_y_w_h.png`）（T13, T14, T15, T18, T19, T20, T29） |
| `M1-03` | **Hydrogon** | `tests/unit/test_io_loader.py`、`tests/unit/test_io_exporter.py` | `src/`、GUI | `pytest --basetemp=.pytest_tmp tests/unit/test_io_*.py -v` 全數通過，覆蓋 1×1 邊界、負數/浮點/超界拒絕、SHA-256 與逐像素比對、zlib level 0 檢查 |
| `M1-04` | **Neon** | `src/bgtool/gui/main_window.py`、`src/bgtool/gui/image_canvas.py`、`src/bgtool/gui/crop_panel.py`、`src/bgtool/gui/app.py`、`src/bgtool/gui/__init__.py` | `core/`、`models/`、`io/`（僅透過介面呼叫） | 棋盤格/黑底/白底背景切換（絕不寫入輸出、不用 premultiplied 顯示緩衝區匯出）、HiDPI/縮放/平移之真實像素座標映射、數值 X/Y/W/H 與拖曳框選（左上 floor/右下 ceil、支援反向拖曳）雙向同步、不支援格式單張確認對話框、狀態列即時 X/Y 與 RGBA（T16） |
| `M1-05` | **Neon** | `tests/gui/test_crop_canvas.py`、`tests/gui/test_main_window.py` | `src/` | `$env:QT_QPA_PLATFORM="offscreen"; .\.venv\Scripts\pytest.exe --basetemp=.pytest_tmp tests/gui/ -v` 全數通過（含 HiDPI 縮放、平移、反向拖曳座標映射與無損裁切整合驗證） |

- **M1 整合與回滾**：`Hydrogon` 與 `Neon` 於獨立分支/worktree 並行開發（皆唯讀 `src/bgtool/core/contracts.py`），完成測試並提交證據後由 `Orchestrator` 審查合併至 `main`。
