# 版本異動紀錄（Changelog）

本文件記錄 `bgtool` 各版本號與對應的修改內容。

---

## v1.2.0（2026-12-12，待人工驗收／尚未發布）— 筆刷、去白邊與 GUI 即時預覽效能全面修正

### 本版新增與修改項目
- **獨立繪畫 `QImage` 快取（R03）**：`ImageCanvas` 建立獨立的 `Format_RGBA8888` `_drawing_qimage`，由 Qt `QPainter` 直接疊加，徹底移除預覽端全圖 NumPy `composite_rgba_over`（`B03/B04` 拖曳耗時從 `847–1081 ms` 降至 `1.18–1.24 ms`）；匯出仍維持無損 NumPy 精確合成。
- **三檢視模式全面局部 ROI 與區域重繪（R02 / R08）**：`side_by_side`、`result_only` 與 `overlay` 皆改走局部 ROI 更新與 `update(QRect)` 區域重繪（含 DPR 1.5 外擴與游標新舊聯集重繪）、狀態列節流與 Escape/focusOut 筆畫取消保護；消除單次放開 6–10 次重複全圖重建。
- **非同步單工去白邊協調器與匯出快照隔離（R01 / R04 / R06 / R07）**：新增 `PreviewRefinementCoordinator`（single-flight + latest-wins + 50ms debounce + 單調遞增 `mask_revision` 防過期覆蓋），並新增非阻塞 `_ExportWorker` 確保匯出使用請求當下之權威快照。
- **多物件局部 ROI 等價合成（R05）**：新增 `MultiObjectRoiCache`、`build_multi_object_roi_cache` 與 `compose_roi_alpha_from_cache`，完整覆蓋 4 種輸出模式與 `REMOVE_SELECTED` 保留背景 ON/OFF，逐像素等價於 `compose_mask_with_warnings`。
- **驗證報告與測試**：新增多物件 ROI、確定性非同步競態與熱路徑自動化測試（共 204 項全數通過），並產出 [docs/V1.2_VALIDATION.md](docs/V1.2_VALIDATION.md)。

---

## v1.1.0（2026-12-10）— 可調式去白邊、魔術橡皮擦、非破壞式圖片繪畫與 `Ctrl+Z` 快捷鍵

### 本版新增與修改項目
- **版本定位**：將 `pyproject.toml` 與 `bgtool.__version__` 更新為 `1.1.0`。
- **可調式去白邊（Edge Defringe / Choke）與即時預覽**：
  - 於 `OutputConfig` 與 `SegmentationPanel` 新增「去白邊內縮（`0.0–3.0 px`，預設 `0.0`）」、「雜邊截斷門檻（`0–40`，預設 `0`）」與「去色溢強度（`0–100%`，預設 `100%`）」，並延伸去溢色至 `alpha <= 254`。
  - 右側與左側 `ImageCanvas` 即時預覽去白邊效果，且與 `PngExporter` 匯出完全一致；預設全 `0 / OFF` 時維持 100% 原圖逐像素不變。
- **魔術橡皮擦（Magic Eraser）**：
  - 於 `src/bgtool/core/brush.py`（`apply_magic_erase`）與 `BrushPanel` 新增「魔術橡皮擦」與 `ΔE` 容許度（`2–40`，預設 `12`），點擊封閉空白空洞可清除單一連通透明區域，不跨界誤刪白衣或眼白，並納入 `EditHistoryService` Undo/Redo。
- **非破壞式圖片繪畫系統（`DrawingLayerService` / `DrawingPanel`）**：
  - 新增獨立 RGBA 繪畫圖層（[drawing.py](src/bgtool/core/drawing.py)、[drawing_layer.py](src/bgtool/services/drawing_layer.py)、[drawing_panel.py](src/bgtool/gui/drawing_panel.py)），支援在整張畫布（含透明區）自由繪畫且不污染原圖與去背遮罩。
  - 支援工具：**自由畫筆**（半徑 `0.5–200.0 px`、步進 `0.5`、預設 `2.0`、子像素抗鋸齒）、**繪畫橡皮擦**、**顏料桶（連通填色）**、**直線／矩形／圓形（空心／實心）** 與 **文字輸入工具**。
  - 支援圖層顯示切換、清空圖層、使用者自選「匯出 PNG 時合併繪畫圖層」，以及全域 **`Ctrl+Z` 還原／`Ctrl+Y` 重做**快捷鍵。

---

## v1.0.0（2026-12-10）— 初始正式基準版（M0–M9 完整交付）

本版為專案首個正式基準版本（`1.0.0`），整合 M0 至 M9 全部核心、AI 混合路由、多物件編修、手動筆刷、批次處理與 Windows 封裝驗證功能：

### 本版包含與修改項目
- **版本定位與檔案標註**：將 `pyproject.toml` 與 `bgtool.__version__` 正式定位為 `1.0.0`，並於 `README.md` 與 `CHANGELOG.md` 補齊版本異動說明。
- **P0 基礎與原圖保護**：
  - 原檔 SHA-256 驗證、防覆蓋防撞命名、EXIF 無損轉正、GIF/SVG/RAW 與動態 WebP/多頁 TIFF 防護。
  - 無損 8-bit RGBA 無壓縮 PNG 匯出（`compress_level=0`），保留 ICC 色彩描述檔並移除敏感 EXIF。
  - 像素級整數矩形裁切 `[X, X+W) × [Y, Y+H)` 與 CIE L\*a\*b\* 純色去背（`SOLID_MANUAL`）。
- **P1 智慧混合去背、多物件、手動筆刷與批次處理**：
  - 智慧混合路由（`SMART_AUTO` / `FAST` / `ANIME` / `HIGH_QUALITY`），整合 `birefnet-general`、`birefnet-general-lite`、`isnet-anime` 與本地已審查 `BiRefNet-matting` 局部邊緣細化，並提供 `EdgeDecontaminationMode`（預設 `OFF` / `SEMI_TRANSPARENT_ONLY`）。
  - SAM 2.1 多物件分割、點／框提示詞、物件合併／8-連通域分割與 Mode A/B/C/D 匯出（含 `manifest.json`）。
  - 非破壞式手動 Alpha 筆刷（還原／擦除、大小／硬度／強度、Patch Undo/Redo 歷史）。
  - 單張序列批次處理、失敗重試（`retry_failed`）、合作式取消、固定裁切座標對齊與 `batch_summary.json`。
- **P2 選用工具與 Windows 交付**：
  - Grounding DINO 本地文字框選 + 預設嚴格關閉的 Gemini 雲端輔助（`CLOUD_CONSENT_REQUIRED`）。
  - ONNX Runtime CPU arena 記憶體最佳化、統一模型快取（`models_cache` / `%LOCALAPPDATA%\bgtool\models`）與 Windows `.venv` 建置／啟動腳本。

### 待確認中的下一版規劃（尚未實作）
- 見 [去白邊加強與圖片繪畫功能規劃書](docs/FEATURE_PLAN_HALO_AND_DRAWING_ZH.md)。
