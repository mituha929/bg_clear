# bgtool — Windows 智慧去背與像素精準裁切桌面工具

**目前版本：`v1.2.0-rc`（待使用者人工驗收，尚未發布）**（版本異動請見 [CHANGELOG.md](CHANGELOG.md)，v1.2 實測報告請見 [V1.2_VALIDATION.md](docs/V1.2_VALIDATION.md)）

`bgtool` 是一款專為 Windows 10/11 (64-bit) 打造的本地優先（local-first）智慧去背、像素級整數裁切與多物件編修桌面工具（PySide6 + Python 3.11），支援傳統色彩空間演算法與離線 AI 模型混合路由，並嚴格保護原始檔案與未去背 RGB 像素。

---

## 核心功能摘要（P0 / P1 / P2）

### P0 基礎與安全保證
- **原檔零修改與無損輸出**：載入計算原始 SHA-256，嚴禁原地覆蓋來源檔或同名檔案；預設輸出 8-bit RGBA 無壓縮 PNG（`compress_level=0`，zlib stored block），保留 ICC 色彩描述檔並移除敏感 EXIF（GPS / 相機資訊）。
- **EXIF 轉正與格式防護**：自動依 EXIF Orientation 進行無損轉正；拒絕 GIF、SVG、RAW 與動態 WebP／多頁 TIFF；16-bit／CMYK 單張模式可詢問轉換，批次模式自動拒絕。
- **像素級整數裁切**：以嚴格半開整數矩形 `[X, X+W) × [Y, Y+H)` 執行零插值裁切，支援即時縮放、平移與數值同步。
- **傳統純色去背（`SOLID_MANUAL`）**：CIE L*a*b*（ΔE76）邊界連通域偵測與漸層柔邊，保留物體內部亮區與貼邊前景。

### P1 智慧混合、多物件、手動筆刷與批次處理
- **智慧混合路由（`SMART_AUTO` / `FAST` / `ANIME` / `HIGH_QUALITY`）**：依背景分析在傳統演算法、`birefnet-general`、`birefnet-general-lite`、`isnet-anime` 與本地已審查 `BiRefNet-matting` 間單模型輪流載入，偵測模型分歧並標記 `NEEDS_REVIEW`。
- **邊緣去色溢（Edge Decontamination）**：預設 `OFF`（100% 保留原圖 RGB），可選 `SEMI_TRANSPARENT_ONLY` 僅對半透明邊界（`0 < alpha < 255`）降低背景色偏。
- **SAM 2.1 多物件分割與 Mode A/B/C/D 匯出**：支援自動候選生成、點／框提示詞、改名／合併／分割（8-連通域）／面積排序過濾，以及 `KEEP_ALL`、`KEEP_SELECTED`、`EXPORT_INDIVIDUAL`（含緊密裁切 padding 與零偏移 `manifest.json`）與 `REMOVE_SELECTED`。
- **非破壞式 Alpha 筆刷**：提供「還原（Restore）」與「擦除（Erase）」筆刷、大小／硬度／強度調整、複合遮罩或單一物件目標切換，以及可撤銷重做的 Patch 歷史堆疊（`Undo`/`Redo`）。
- **單張序列批次處理**：嚴格一次載入一張、個別錯誤隔離、`retry_failed` 僅重試失敗項、合作式取消、支援固定裁切座標對齊立繪差分，並產出 `batch_summary.json`。

### P2 選用擴充工具
- **Grounding DINO 本地文字框選**：以自然語言文字提示偵測目標框後，自動卸載再交由 SAM 2.1 精細分割（單模型互斥記憶體管理）。
- **Gemini 雲端輔助（預設嚴格關閉）**：需同時滿足「手動啟用」、「逐檔上傳與費用明確同意（`CLOUD_CONSENT_REQUIRED`）」及「執行期 API Key」方能傳送縮圖；僅回傳場景分析與建議框，不改寫像素且自動遮罩錯誤訊息中的金鑰。

---

## 快速啟動（Windows）

若已完成 `.venv` 建置，直接執行啟動腳本：

```bat
scripts\run_bgtool.bat
```

腳本會自動切換至專案根目錄，若偵測到 `<repo>\models_cache` 且未手動設定 `BGTOOL_MODELS_DIR`，將自動把模型快取指向 `models_cache`；否則使用 `%LOCALAPPDATA%\bgtool\models`。

---

## 可重現環境建置

請於 Windows PowerShell（使用 **64-bit Python 3.11**）執行：

```powershell
# CPU-only 環境（無 NVIDIA GPU）
powershell -ExecutionPolicy Bypass -File scripts\setup_venv_windows.ps1 -CpuOnly

# 或具備 NVIDIA CUDA 12.4 GPU（含選用 P2 套件）
powershell -ExecutionPolicy Bypass -File scripts\setup_venv_windows.ps1 -IncludeOptionalP2
```

安裝完成後腳本會自動執行 `pip check` 與 [`scripts/verify_clean_startup.py`](scripts/verify_clean_startup.py) 驗證無頭啟動與快取隔離。詳細說明請見 [安裝與模型配置指南](docs/INSTALL_AND_MODELS_ZH.md)。

---

## 模組架構概覽

| 模組路徑 | 職責 |
|---|---|
| `src/bgtool/core/` | 核心契約（`contracts.py`）、背景分析、傳統/混合分割、局部邊緣 Matting、多物件管理與 Alpha 筆刷 |
| `src/bgtool/io/` | 檔名防撞（`naming.py`）、安全讀圖與 EXIF 轉正（`image_loader.py`）、無壓縮 RGBA PNG 原子匯出（`exporter.py`） |
| `src/bgtool/models/` | 統一模型快取（`cache_manager.py`）、單模型互斥註冊表（`registry.py`）、`rembg` / `BiRefNet-matting` / `SAM 2.1` / `Grounding DINO` / 選用 `Gemini` 配接器 |
| `src/bgtool/services/` | 無 Qt 編輯歷史（`edit_history.py`）、序列批次服務（`batch_service.py`）、選用 P2 協調服務（`optional_p2_service.py`） |
| `src/bgtool/gui/` | PySide6 主視窗、縮放平移/裁切/筆刷畫布、分割/物件/批次工作區面板 |

---

## 測試執行指令

在 Windows 無頭（offscreen）環境執行測試時，建議指定 `--basetemp=.pytest_tmp`：

```powershell
$env:QT_QPA_PLATFORM = "offscreen"

# 單元測試
.\.venv\Scripts\pytest.exe --basetemp=.pytest_tmp tests/unit -v

# GUI 測試
.\.venv\Scripts\pytest.exe --basetemp=.pytest_tmp tests/gui -v

# 整合測試（含真實素材與離線模型推論）
.\.venv\Scripts\pytest.exe --basetemp=.pytest_tmp tests/integration -v

# 啟動與封裝驗證
.\.venv\Scripts\pytest.exe --basetemp=.pytest_tmp tests/unit/test_m9_packaging_and_startup.py -v
```

---

## 離線模型快取政策

- 統一快取根目錄預設為 `%LOCALAPPDATA%\bgtool\models`，可透過 `BGTOOL_MODELS_DIR` 覆寫；開發驗證使用專案內 `models_cache\`（不納入 Git）。
- 所有後端快取環境變數（`U2NET_HOME`、`HF_HOME`、`TORCH_HOME`）均於行程啟動模型前由 `ModelCacheManager.apply_process_env()` 導向快取根目錄下之獨立子目錄（`rembg/`、`huggingface/`、`torch/`、`sam2/`），不會污染使用者家目錄（`~/.u2net`、`~/.cache`）。
- 本地已審查的 `ZhengPeng7/BiRefNet-matting`（`eccde0a8cbdce7ac5fecfeb06340fe7b949e85d9`）僅以靜態審查快照與 `model.safetensors` 載入，嚴禁於執行期開啟 `trust_remote_code=True`。

---

## 品質閘門狀態（Gate C）

- **Gate C（真實世界去背品質量化門檻）狀態：`BLOCKED`** —— 量化驗收待補，尚無人工標註像素真值（ground-truth alpha mattes）；目前已完成多場景人工檢視與自動化迴歸測試，尚未進行 IoU / SAD / MSE 等人工真值量化評測。

---

## 相關文件

- [版本異動紀錄（CHANGELOG）](CHANGELOG.md)
- [v1.2 效能與功能驗收報告（待人工驗收）](docs/V1.2_VALIDATION.md)
- [去白邊加強與圖片繪畫功能規劃書（待確認）](docs/FEATURE_PLAN_HALO_AND_DRAWING_ZH.md)
- [安裝與模型配置指南](docs/INSTALL_AND_MODELS_ZH.md)
- [使用者操作手冊](docs/USER_GUIDE_ZH.md)
- [第三方套件與預訓練模型授權清單](docs/THIRD_PARTY_LICENSES.md)
- [模型清單與安全審查紀錄](docs/MODEL_REGISTRY_AND_LICENSES.md)
- [測試計畫](docs/TEST_PLAN.md)
