# M6 Gate 交付報告與 M7 任務計畫

- 規格依據：`SMART_BACKGROUND_REMOVAL_SPEC_v1.1.md`（v1.1）
- 報告日期：2026-12-03
- 負責角色：Orchestrator（整合審查、視覺複核與回歸測試）、Carbon（純 CPU Alpha 筆刷引擎）、Hydrogon（非破壞式編輯歷史服務）、Neon（手動修正 GUI、畫布筆刷互動、Undo/Redo 與重跑確認）

---

## 1. 本階段完成任務與實際變更檔案

| 任務 ID | 負責 Agent | 變更檔案 | 摘要 |
|---|---|---|---|
| `M6-01` | Hydrogon | [edit_history.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/services/edit_history.py)、[services/__init__.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/services/__init__.py)、[test_services_edit_history.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/tests/unit/test_services_edit_history.py) | 實作嚴格獨立於 Qt 之 `EditHistoryService`：分離維護不可變 `original_alpha`、模型 `base_masks` 與即時 `current_masks`；支援局部 patch 級可逆 `EditCommand`（`Undo / Redo`、`reset_to_base`）、獨立追蹤 `COMPOSITE_TARGET_ID` 與個別 `instance_id`、以及 `set_base_masks(..., preserve_manual_edits=True/False)` 保留手動修改（且仍可一鍵復原至新模型基準）。新增 6 項單元測試全數通過。 |
| `M6-02` | Carbon | [brush.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/core/brush.py)、[core/__init__.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/core/__init__.py)、[test_core_brush.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/tests/unit/test_core_brush.py) | 實作純 CPU NumPy 局部 ROI Alpha 筆刷引擎（`BrushMode.RESTORE` / `ERASE`、`BrushStroke`、`apply_brush_stroke`、`apply_brush_dab`）：連續線段最近距離計算（無高速拖曳斷點）、C1 餘弦平滑硬度衰減、`strength` 混合、筆刷半徑外像素逐位元不變、嚴格僅計算 Alpha 且恢復永遠受限於 `document.original_alpha` 上限（不修改 RGB）。新增 7 項單元測試全數通過。 |
| `M6-03` | Neon | [brush_panel.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/gui/brush_panel.py)、[image_canvas.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/gui/image_canvas.py)、[main_window.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/gui/main_window.py)、[gui/__init__.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/gui/__init__.py)、[test_manual_brush_ui.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/tests/gui/test_manual_brush_ui.py) | 新增「手動修正」面板（恢復／擦除切換、大小/硬度/力道、醒目編輯目標提示 `target_indicator_label` + 目標下拉選單、Undo/Redo/重設回模型基準）、工具列 `Ctrl+Z` / `Ctrl+Y`、`ImageCanvas` 雙對比圓形筆刷預覽游標與不碰觸裁切/原圖 RGB 之筆畫訊號、即時預覽與真實 PNG/Mode C 匯出同步，以及重跑模型前保留／清除／取消提醒對話框。新增 4 項 GUI 測試全數通過。 |
| `M6-Gate` | Orchestrator | [generate_m6_visual_review.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/scripts/generate_m6_visual_review.py)、[M6_GATE_REPORT.md](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/docs/M6_GATE_REPORT.md)、[TEST_PLAN.md](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/docs/TEST_PLAN.md) | 建立並執行 M6 視覺複核與不破壞原圖基準驗證，通過全系統 189 項回歸測試。 |

---

## 2. 全系統回歸測試與 M6 視覺／精度實測證據（`T21`）

### 2.1 全系統回歸測試（無網路沙盒環境）
- **測試指令**：
  ```powershell
  $env:QT_QPA_PLATFORM="offscreen"; .\.venv\Scripts\pytest.exe --basetemp=.pytest_tmp tests/ -v
  ```
- **結果**：**189 passed, 0 failed, 0 skipped**（耗時 `284.87s / 0:04:44`）
  - 較 M5（172 項）新增 **17 項** M6 測試：7 項筆刷核心測試 + 6 項編輯歷史服務測試 + 4 項手動修正 GUI 測試，全數通過。

### 2.2 視覺複核與效能／像素不變性指標（[generate_m6_visual_review.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/scripts/generate_m6_visual_review.py)）

| 測試圖片 | 尺寸 | 驗證流程 | 實測耗時 | 像素與原檔驗證 |
|---|---|---|---:|---|
| `open_existing_transparent_penguin.png` | `512×512` | 擦除筆刷 → 跨原透明邊緣恢復筆刷 → Undo×2 → Redo×2 → 裁切匯出 (`384×384`) | 2 筆合計 `6.25 ms` | `original_alpha_ceiling_ok=True`、`transparent_bg_stays_zero=True`、`undo_redo_exact=True`、`exported_rgb_pixel_exact=True`、`source_sha256_unchanged=True` |
| `YC/YC-B01.jpg` | `1856×2304` | 純色基準 → 跨立繪高解析長筆畫擦除 → `set_base_masks(..., preserve_manual_edits=True)` → Undo 至新基準 → Redo → 裁切匯出 (`1400×2000`) | 單筆 `11.32 ms`（遠低於 `< 200 ms`） | `rerun_preserve_and_undo_to_base_ok=True`、`exported_rgb_pixel_exact=True`、`source_sha256_unchanged=True` |

---

## 3. Gate A / B / C 狀態與回滾點

- **Gate A（合成量化）**：**PASS**（沿用 M2 純色合成驗收，加上 M6 `T21` 筆刷幾何／上限／Undo-Redo 測試全數通過）。
- **Gate B（真實視覺複核）**：**PASS**（`debug_outputs/m6_visual_review/`：`penguin_brush_review.png`、`yc_b01_brush_review.png` 已人工檢視；漸層邊緣與原圖透明區域保護正常）。
- **Gate C（真實量化 IoU）**：**BLOCKED（待補人工像素 GT）**。
- **M6 Gate 狀態**：**PASS**
- **回滾點**：`main` 分支 M6 完成 commit（M5 commit `d6eed0b`）。
