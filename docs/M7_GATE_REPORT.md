# M7 Gate 交付報告與 M8（選用 P2）任務計畫

- 規格依據：`SMART_BACKGROUND_REMOVAL_SPEC_v1.1.md`（v1.1）
- 報告日期：2026-12-03
- 負責角色：Orchestrator（整合審查與全系統回歸驗收）、Hydrogon（循序批次引擎 `BatchService`、錯誤隔離、重試與資源回收）、Neon（批次佇列分頁 `BatchPanel`、非阻塞 `_BatchWorker`、取消與複核載入）

---

## 1. 本階段完成任務與實際變更檔案

| 任務 ID | 負責 Agent | 變更檔案 | 摘要 |
|---|---|---|---|
| `M7-01` | Hydrogon | [batch_service.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/services/batch_service.py)、[services/__init__.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/services/__init__.py)、[test_services_batch.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/tests/unit/test_services_batch.py)、[test_batch_m7.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/tests/integration/test_batch_m7.py) | 實作嚴格獨立於 Qt 之 `BatchService`、`BatchConfig`、`BatchItemState`、`BatchSummary`、`BatchCancellationToken`、`discover_batch_paths`：嚴格逐張載入並於每張結束後清理參考與 `gc.collect()`；批次無人值守強制採 `UnsupportedFormatPolicy.REJECT`（自動拒絕 16-bit/CMYK/GIF 並繼續）；每張獨立呼叫背景分析與分割（絕不沿用前一張遮罩）；固定裁切矩形逐張嚴格驗證（超界失敗不靜默縮改）；`needs_review` 與 `skip_export_on_needs_review` 支援；磁碟空間／權限／損壞隔離（不將原圖當成功結果寫出）；`retry_failed` 僅重跑失敗／取消項；可選獨立 `debug_masks` 目錄；原子寫出不覆蓋之 `batch_summary.json`。新增 8 項單元測試與 2 項真實整合測試全數通過。 |
| `M7-02` | Neon | [batch_panel.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/gui/batch_panel.py)、[main_window.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/gui/main_window.py)、[gui/__init__.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/gui/__init__.py)、[test_batch_ui.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/tests/gui/test_batch_ui.py) | 新增工具列「匯入批次...」與「批次處理」分頁（佇列表格含狀態徽章／耗時／輸出訊息、輸出資料夾選擇、模式 A/C、固定裁切對齊勾選、低信心跳過匯出、進度條與統計摘要）；串接非阻塞 `_BatchWorker`（合作式取消顯示「正在取消批次...」、GUI 保持可操作、失敗重試，以及雙擊／按鈕將 `NEEDS_REVIEW` 或任意列載入主畫布進行手動修正）。新增 3 項 GUI 測試全數通過。 |
| `M7-Gate` | Orchestrator | [M7_GATE_REPORT.md](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/docs/M7_GATE_REPORT.md)、[TEST_PLAN.md](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/docs/TEST_PLAN.md) | 完成 202 項全系統回歸測試與臨時目錄清理。 |

---

## 2. 全系統回歸測試與 M7 實測證據（`T17, T24, T25, T27, T29, T31, T32`）

### 2.1 全系統回歸測試（無網路沙盒環境）
- **測試指令**：
  ```powershell
  $env:QT_QPA_PLATFORM="offscreen"; .\.venv\Scripts\pytest.exe --basetemp=.pytest_tmp tests/ -v
  ```
- **結果**：**202 passed, 0 failed, 0 skipped**（耗時 `355.76s / 0:05:55`）
  - 較 M6（189 項）新增 **13 項** M7 測試：8 項批次服務單元測試 + 2 項真實批次整合測試 + 3 項批次 GUI 測試，全數通過。

### 2.2 真實資料混合批次與離線 CPU AI 循序資源實測

1. **`YC-F01..F05` 差分對齊與混合異常隔離（`test_m7_real_mixed_user_batch_crop_and_isolation`）**：
   - 佇列：5 張高解析角色差分 `YC/YC-F01.jpg..F05.jpg`（`1696×2528`）＋ 1 個損壞檔 ＋ 1 個 16-bit TIFF ＋ 1 張 `400×400` 小圖，套用共享固定裁切矩形 `CropRect(248, 80, 1200, 2360)` 與 `RemovalMode.SOLID_MANUAL`。
   - 結果：5 張 `YC-F` 全部成功並輸出完全相同尺寸 `1200×2360` RGBA PNG（RGB 與原圖對應矩形逐像素一致、來源 SHA-256 不變），其餘 3 個異常檔分別精確以各自錯誤碼（含 `UNSUPPORTED_FORMAT` / `INVALID_CROP`）隔離失敗並繼續完成批次，產出完整 `batch_summary.json`。
2. **離線 CPU `birefnet-general-lite` 循序批次（`test_m7_real_offline_ai_sequential_batch_and_memory_ceiling`）**：
   - 佇列：`open_person_complex.jpg`、`open_product_coffee_cup.jpg`、`open_multi_separated_jars.jpg`（離線禁止下載）。
   - 實測結果：`total=3, succeeded=1, needs_review=2, failed=0, cancelled=0`，每張各別產生獨立遮罩與尺寸輸出；實測 **`peak_rss_mb = 7,519.62 MB`（`≈ 7.34 GB < 10 GB` 工程目標）**、`peak_private_mb = 10,527.78 MB`。

---

## 3. Gate A / B / C 狀態與回滾點

- **Gate A（合成量化）**：**PASS**（含 `T17, T24, T27, T29, T31` 單元測試與故障注入全數通過）。
- **Gate B（真實視覺複核）**：**PASS**（`YC-F01..F05` 共享裁切輸出與 `open_diverse` 批次去背結果 verified）。
- **Gate C（真實量化 IoU）**：**BLOCKED（待補人工像素 GT）**。
- **M7 Gate 狀態**：**PASS**
- **回滾點**：`main` 分支 M7 完成 commit（M6 commit `6a8c992`）。

---

## 4. M8 任務計畫 — 選用 P2 進階文字／雲端輔助功能（須經使用者同意後執行）

依規格第 11、13、16 節：M8 為**選用 P2 功能**，預設關閉，**禁止未經同意下載權重、上傳任何圖片或啟動付費 API**。獲得確認後將實作：

| 任務 ID | 負責 Agent | 允許修改檔案（獨佔） | 驗收條件與安全／隱私防呆 |
|---|---|---|---|
| `M8-01` | **Carbon** | `src/bgtool/models/grounding_dino_adapter.py`、`src/bgtool/models/__init__.py`、`tests/unit/test_models_p2_optional.py` | 實作本地 `GroundingDinoAdapter`（`IDEA-Research/grounding-dino-tiny` via `transformers`，純 PyTorch CPU 推論產生候選 bbox 再交 `SAM 2.1` 分割，支援 `isolated_worker` 記憶體回收與離線檢查，未安裝／無權重時明確報錯，絕不影響核心） |
| `M8-02` | **Hydrogon** | `src/bgtool/models/gemini_helper.py`、`src/bgtool/services/optional_p2_service.py`、`src/bgtool/services/__init__.py`、`tests/unit/test_gemini_guardrails.py` | 實作 `GeminiAssistantAdapter`（`google-genai` 選用客戶端）：預設嚴格關閉（`T28`）、無 API Key 或未取得當次明確同意絕不送出網路請求；**絕不產生去背圖或替換原圖 RGB**，僅輔助分類／名稱／bbox 建議與尺寸邊界驗證；API Key 僅讀自執行期環境變數／使用者輸入，絕不寫入日誌或 Git；支援逾時、合作式取消與費用／上傳範圍提示 |
| `M8-03` | **Neon** | `src/bgtool/gui/optional_p2_dialog.py`、`src/bgtool/gui/main_window.py`、`src/bgtool/gui/__init__.py`、`tests/gui/test_optional_p2_ui.py` | 實作「選用文字／雲端輔助」設定與文字提示欄位：Grounding DINO 本地文字→框→SAM 2 串接；使用 Gemini 前強制彈出明確「即將上傳之圖片與目的／費用提醒」同意確認框，使用者拒絕或未配置金鑰時核心功能 100% 正常運作 |
