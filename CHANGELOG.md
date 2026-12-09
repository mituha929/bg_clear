# 版本異動紀錄（Changelog）

本文件記錄 `bgtool` 各版本號與對應的修改內容。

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
