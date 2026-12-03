# M8（選用 P2）Gate 交付報告與 M9 最終交付／穩定性實測計畫

- 規格依據：`SMART_BACKGROUND_REMOVAL_SPEC_v1.1.md`（v1.1）
- 報告日期：2026-12-03
- 負責角色：Orchestrator（權重下載管理、整合審查與全系統回歸驗收）、Carbon（`GroundingDinoAdapter` 與離線 `Grounding DINO → SAM 2.1` CPU 實測）、Hydrogon（`GeminiAssistantAdapter` 安全防護欄與 `OptionalP2Service`）、Neon（`OptionalP2Dialog` 與 `MainWindow` 延遲非阻塞整合）

---

## 1. 本階段完成任務與實際變更檔案

| 任務 ID | 負責 Agent | 變更檔案 | 摘要 |
|---|---|---|---|
| `M8-00` | Orchestrator | [download_grounding_dino.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/scripts/download_grounding_dino.py)、[MODEL_REGISTRY_AND_LICENSES.md](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/docs/MODEL_REGISTRY_AND_LICENSES.md) | 受控下載 `IDEA-Research/grounding-dino-tiny`（Apache 2.0，revision `a2bb814dd30d776dcf7e30523b00659f4f141c71`，`model.safetensors` `689,359,096` bytes，SHA-256 `1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3`）至 `models_cache/huggingface/grounding_dino_tiny/` 並登錄 `models_cache/manifest.json`（權重不入 Git）。 |
| `M8-01` | Carbon | [grounding_dino_adapter.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/models/grounding_dino_adapter.py)、[models/__init__.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/models/__init__.py)、[test_models_grounding_dino.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/tests/unit/test_models_grounding_dino.py)、[test_models_p2_m8.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/tests/integration/test_models_p2_m8.py) | 實作嚴格獨立於 Qt 之 `GroundingDinoAdapter`：載入時驗證 `model.safetensors` SHA-256、禁止 `trust_remote_code=True`、以 `isolated_worker=True` 獨立子行程執行 `transformers==5.25.0` CPU FP32 推論並於結束後完整釋放記憶體（IPC 置於 `models_cache/huggingface/_worker_tmp/`），支援 `0.1s` 輪詢合作式取消。新增 6 項單元測試與 2 項離線真實 CPU 串接 `SAM 2.1` 測試全數通過。 |
| `M8-02` | Hydrogon | [gemini_helper.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/models/gemini_helper.py)、[optional_p2_service.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/services/optional_p2_service.py)、[services/__init__.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/services/__init__.py)、[test_gemini_guardrails.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/tests/unit/test_gemini_guardrails.py) | 實作 `GeminiAssistantAdapter` 與 `OptionalP2Service`：預設 `GeminiConfig.enabled=False`（`T28`）、無當次上傳與費用明確同意即以 `CLOUD_CONSENT_REQUIRED` 阻擋、無執行期金鑰不觸發請求、所有錯誤訊息與日誌均通過 `redact_secret` 遮罩金鑰、逾時與合作式取消不卡死、且僅分析縮放預覽圖與輸出經尺寸驗證之 `CropRect`（絕不生成替代圖或改動原圖 RGB）；`segment_by_text` 實作單一活躍模型交替載入（Grounding DINO 卸載後才載入 SAM 2.1）。新增 7 項離線防護欄測試全數通過。 |
| `M8-03` | Neon | [optional_p2_dialog.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/gui/optional_p2_dialog.py)、[main_window.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/gui/main_window.py)、[gui/__init__.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/gui/__init__.py)、[test_optional_p2_ui.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/tests/gui/test_optional_p2_ui.py) | 新增「文字／雲端輔助 (P2)」工具列入口與 `OptionalP2Dialog`：本地文字偵測區與預設未勾選 Gemini 雲端輔助區（`Password` 遮罩輸入框、明確上傳檔案/尺寸/目的/費用確認對話框）、延遲載入不增加啟動肥大、`QThread` 非阻塞 worker（含 `T25` 過期文件版本防護）。新增 3 項 GUI 測試全數通過。 |
| `M8-Gate` | Orchestrator | [M8_GATE_REPORT.md](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/docs/M8_GATE_REPORT.md)、[TEST_PLAN.md](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/docs/TEST_PLAN.md) | 完成全系統 220 項回歸測試與文件更新。 |

---

## 2. 全系統回歸測試與 M8 離線實測數據（`T28` + 本地文字偵測串接）

### 2.1 全系統回歸測試（無網路沙盒環境）
- **測試指令**：
  ```powershell
  $env:QT_QPA_PLATFORM="offscreen"; .\.venv\Scripts\pytest.exe --basetemp=.pytest_tmp tests/ -v
  ```
- **結果**：**220 passed, 0 failed, 0 skipped**（耗時 `454.82s / 0:07:34`）
  - 較 M7（202 項）新增 **18 項** M8 測試：6 項 Grounding DINO 單元測試 + 2 項真實離線 CPU `Grounding DINO → SAM 2.1` 整合測試 + 7 項 Gemini 防護欄與 `OptionalP2Service` 測試 + 3 項選用 P2 GUI 測試，全數通過。

### 2.2 離線 CPU FP32 `Grounding DINO → SAM 2.1` 實測指標（`tests/integration/test_models_p2_m8.py`）

| 測試圖片 | 文字提示 | Grounding DINO 偵測結果與耗時 | Grounding DINO 組合 RSS | SAM 2.1 框選分割與耗時 | SAM 2.1 組合 RSS | 卸載後主程序 RSS |
|---|---|---|---:|---|---:|---:|
| `open_cat_fur.jpg` (`1280×957`) | `"cat"` (`threshold=0.25`) | `2` 個偵測框，最高分 `score=0.7991` (`CropRect(317,100,741,809)`), `13.52s` | `2,362.9 MB`（Worker `2,265.13 MB`） | `fg_px=303,534`, `score=0.962`, `8.14s` | `1,483.4 MB`（Worker `1,383.79 MB`） | `99.6 MB` |
| `open_touching_chess_pieces.jpg` (`1280×787`) | `"chess piece"` (`threshold=0.20`) | `16` 個偵測框，最高分 `score=0.3669` (`CropRect(117,42,1039,700)`), `15.83s` | `2,227.9 MB`（Worker `2,131.12 MB`） | `fg_px=596,978`, `score=0.947`, `9.51s` | `1,481.3 MB`（Worker `1,384.07 MB`） | `98.2 MB` |

- 全程嚴格維持**單一活躍模型循序推論**，最高組合 RSS **`2.36 GB < 10 GB`**，且每次皆完整清理 `_worker_tmp`。

---

## 3. Gate A / B / C 狀態與回滾點

- **Gate A（合成量化）**：**PASS**
- **Gate B（真實視覺／推論複核）**：**PASS**（`Grounding DINO → SAM 2.1` 於真實貓咪與西洋棋圖片完成非 Mock 推論）
- **Gate C（真實量化 IoU）**：**BLOCKED（待補人工像素 GT；須於 M9 誠實揭露此缺口）**
- **M8 Gate 狀態**：**PASS**（P2 選用功能全數通過且預設關閉，完全不影響核心離線作業）
- **回滾點**：`main` 分支 M8 完成 commit（M7 commit `eadec22`）。

---

## 4. M9 最終交付、穩定性壓測與完整報告計畫（待確認後執行）

- **里程碑目標（Spec 第 14.4、15 節）**：完成 Windows 虛擬環境交付文件與啟動入口、授權與模型取得說明、三輪以上模型切換與 ≥20 張實圖連續批次穩定性壓測（記錄實機 CPU/RAM、RSS、Private Bytes 與系統可用 RAM）、乾淨環境重建檢查（驗證依賴與離線模型路徑），並產出完整 M9 驗收報告（誠實揭露 Gate C 狀態，不誇大通過）。

| 任務 ID | 負責 Agent | 預計產出與變更範圍 | 驗收條件 |
|---|---|---|---|
| `M9-01` | **Orchestrator + Hydrogon** | `scripts/run_bgtool.bat`、`scripts/run_m9_stability_benchmark.py`、`README.md`、`docs/INSTALL_AND_MODELS_ZH.md`、`docs/USER_GUIDE_ZH.md`、`docs/THIRD_PARTY_LICENSES.md` | 一鍵虛擬環境啟動腳本、Windows CPU 重現安裝說明（含 64-bit Python 與 `SAM2_BUILD_CUDA=0`）、離線模型匯入與快取說明、使用手冊、第三方程式庫與模型授權清單、乾淨目錄重建匯入/CLI 啟動檢查 |
| `M9-02` | **Orchestrator** | `scripts/run_m9_stability_benchmark.py` 實測、全系統 `T01–T32` 總表、[TEST_PLAN.md](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/docs/TEST_PLAN.md)、`docs/M9_FINAL_DELIVERY_REPORT.md` | 執行 ≥3 輪模型切換壓測（`SMART_AUTO` / `ANIME` / `HIGH_QUALITY` / `SPECIFIED_OBJECTS`）與 ≥20 張真實圖片（16 張高解析原圖 + 4–6 張 `open_diverse`）連續循序批次實測，記錄每輪 RSS / Private Bytes / 可用 RAM（目標 `< 10 GB` RSS 無持續成長）、完整測試通過率與誠實 Gate A/B/C 總結（明確標示 Gate C `BLOCKED`） |
