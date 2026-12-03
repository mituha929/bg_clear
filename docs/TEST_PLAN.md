# 測試與驗收計畫（Test Plan, T01–T32 & Gate A/B/C）

- 版本：v1.8（M9 最終交付更新：完成 T01–T32 完整追蹤總表、231/231 全回歸、ONNX Arena 優化與三輪／22 張實圖穩定性實測；誠實標記 Gate C 為 BLOCKED）
- 日期：2026-12-03

---

## 1. 測試資料集 Manifest

### 1.1 使用者正式驗收基準（`tests/fixtures/user/`，已於 2026-12-03 獲使用者確認）

| 樣本 ID | 相對路徑 | 格式 / 尺寸 | 位元組數 | SHA-256（前 16 碼或完整） | 場景分類 | GT 狀態 | 狀態 |
|---|---|---|---:|---|---|---|---|
| `USER-HTML` | `test.HTML` | HTML | `10454` | `373f158f14026c4533d7b87c132efb36b19f65b31ecd99bbd56d2260a5b59708` | 原始 HTML 裁切對照基準 | N/A | **PASS** |
| `USR-POL-B01` | `POL/PO-B01.jpg` | JPEG `1856×2304` | `1752716` | `1ea0733adba122e8...` | 白底胸上立繪、底部接觸 (`0.85`) | 無人工 GT（Gate B 視覺複核） | **PASS** |
| `USR-POL-F01` | `POL/PO-F01.jpg` | JPEG `1696×2528` | `1494248` | `63d0b809207eac28...` | 白底全身立繪 | 無人工 GT | **PASS** |
| `USR-XY-B01J` | `XY/XY-B01.jpg` | JPEG `1856×2304` | `1714712` | `1ff49e4131b3849b...` | 白底胸上立繪、白色內搭衣靠底 | 無人工 GT | **PASS** |
| `USR-XY-B01P` | `XY/XY-B01.png` | PNG RGBA `1856×2304` | `3557175` | `e9bc07919fcefc75...` | PNG RGBA（目前 A=255） | 無人工 GT | **PASS** |
| `USR-XY-F01J` | `XY/XY-F01.jpg` | JPEG `1696×2528` | `1423352` | `ff5e28247b3d89fa...` | 白底全身立繪 | 無人工 GT | **PASS** |
| `USR-XY-F01P` | `XY/XY-F01.png` | PNG RGBA `1696×2528` | `3221181` | `c56eaed98932f86b...` | PNG RGBA（目前 A=255） | 無人工 GT | **PASS** |
| `USR-YC-B01` | `YC/YC-B01.jpg` | JPEG `1856×2304` | `1453321` | `bc99bcc777e9ce1d...` | 白底胸上立繪、白色內搭衣靠底 | 無人工 GT | **PASS** |
| `USR-YC-F01`..`F05` | `YC/YC-F01.jpg`..`F05.jpg` | JPEG `1696×2528` | `1353742`–`1832146` | `ca9d3f55...` 等 5 張 | 白底全身立繪差分組（`T17` 共享裁切對齊） | 無人工 GT | **PASS** |
| `USR-YT-B01` | `YT/YT-B01.jpg` | JPEG `1856×2304` | `1685748` | `af376d36636f5f89...` | 白底胸上立繪、白色內搭衣靠底 | 無人工 GT | **PASS** |
| `USR-YT-F01` | `YT/YT-F01.jpg` | JPEG `1696×2528` | `1344117` | `9ff10ca4cdc21fe3...` | 白底全身立繪 | 無人工 GT | **PASS** |
| `USR-ZW-B01` | `ZW/ZW-B01.jpg` | JPEG `1856×2304` | `1710057` | `ebe3c028baf2bd3f...` | 白底胸上立繪、白色襯衫靠底 | 無人工 GT | **PASS** |
| `USR-ZW-F01` | `ZW/ZW-F01.jpg` | JPEG `1696×2528` | `1435401` | `7ff6cd29e4fdd55a...` | 白底全身立繪、臂間封閉三角空隙 | 無人工 GT | **PASS** |

> 註：v1.1 規格書原列 `YC-B01.webp`（`1649×2048`）與 `YC-F01.webp`（`1373×2048`）已於 2026-12-03 獲使用者正式確認由上述 16 張高解析原圖取代。

### 1.2 多樣真實圖片測試集（第 14.2 節）擴充狀態（共 22 張實圖已就位）

- **已建立 CC0 開源多樣測試子集（6 張，位於 `tests/fixtures/open_diverse/`，詳見 `manifest.json`）**：
  - `open_person_complex.jpg`（`1280×853`，CC0，戶外捲髮人物與複雜背景）
  - `open_cat_fur.jpg`（`1280×957`，CC0，毛髮細邊與兩隻相接貓咪）
  - `open_product_coffee_cup.jpg`（`1280×1920`，CC0，桌面商品與陰影）
  - `open_multi_separated_jars.jpg`（`1280×503`，CC0，5 份分離果醬樣本與透明尺）
  - `open_touching_chess_pieces.jpg`（`1280×787`，CC0，多件相接／遮擋西洋棋子）
  - `open_existing_transparent_penguin.png`（`512×512`，CC0，既有半透明 PNG RGBA）
- **聲明**：嚴格遵循使用者規定，僅供本地測試驗證，**絕不用於 AI 訓練，亦不將外部圖片提交至版本庫**。
- **Gate C 人工標註 GT**：目前尚未建立人工確認像素級 GT，真實量化 IoU 仍標記為 **BLOCKED（僅執行 Gate B 視覺複核與模型間一致性比對）**。

---

## 2. 三軌品質驗收 Gate（第 14.3 節）

- **Gate A — 合成量化**：獨立場景生成器同步產出來源圖與已知 Alpha 真值（調參集與驗收集分離）；純色可分案例目標 IoU ≥ 0.99。**M2 已達成（IoU `0.9921–0.9950`）**。
- **Gate B — 真實視覺複核**：逐張保存原圖 / 棋盤格去背 / Alpha / 黑底 / 白底；自動結果與手動修正分開紀錄。
- **Gate C — 真實量化**：12 張分層抽樣人工 GT 驗收集，禁止以待評估模型輸出直接充當 GT；目前尚未建立（待多樣真實圖集補齊與人工標註）。

---

## 3. 自動化驗收案例（T01–T32）與里程碑進度

| 里程碑 | 涵蓋測試編號 | 狀態 |
|---|---|---|
| **M0** | 契約單元測試 + 預檢 | **PASS**（13/13，CPU smoke tests 完成） |
| **M1** | T01, T13, T14, T15, T16, T17, T18, T19, T20, T29, T31 | **PASS**（含 `test.HTML` 與 16 張原圖實測） |
| **M2** | T02, T03, T04, T05, T06, T26 | **PASS**（全套 129/129 通過；Gate A IoU `0.9921–0.9950`，16 張實圖底邊保留率 `0.9996–0.9999`） |
| **M3** | T22, T23, T32（部分） | **PASS**（全套 140/140 通過；非 Mock 離線 CPU 實測 + 22 張實圖比較完成） |
| **M4** | T04, T06, T12, T30 | **PASS**（全套 154/154 通過；`BiRefNet-Matting` 子行程回收峰值 ≤ 8.33 GB、融合警告、半透明邊緣去色與 GUI 串接完成） |
| **M5** | T07, T08, T09, T10, T11 | **PASS**（全套 172/172 通過；`SAM 2.1 Hiera Tiny` 離線 CPU 子行程實測峰值 ≤ 1.87 GB、點/框提示、模式 A/B/C/D 與 manifest 無位移還原驗證完成） |
| **M6** | T21 | **PASS**（全套 189/189 通過；純 CPU Alpha 筆刷、高解析 11.32 ms/筆、非破壞式 Undo/Redo 與重跑保留確認完成） |
| **M7** | T17, T24, T25, T27, T29, T31, T32 | **PASS**（全套 202/202 通過；逐張循序批次、混合異常隔離與重試、固定裁切對齊、合作式取消、`NEEDS_REVIEW` 複核載入、離線 AI 峰值 RSS `7.34 GB` `< 10 GB`） |
| **M8** | T28（及選用 P2 功能測試） | **PASS**（全套 220/220 通過；`Grounding DINO → SAM 2.1` 離線 CPU 組合峰值 `2.36 GB` `< 10 GB`、`T28` 預設關閉／同意確認／金鑰遮罩防護欄驗證完成） |
| **M9** | T01–T32 全回歸 | **PASS（量化 GT Gate C 維持 BLOCKED）**（全套 `231/231` 通過、`pip check` `0` 衝突、`verify_clean_startup.py` 通過；三輪跨模式切換最高組合 RSS `4.488 GB`、22 張連續批次峰值 RSS `0.599 GB`，均嚴格 `< 10 GB`） |

---

## 4. T01–T32 驗收追蹤對照表（Traceability Matrix）

| 編號 | 測試場景摘要 | 對應實測／測試檔案 | 狀態 |
|---|---|---|---|
| **T01** | 讀取 PNG、WebP、JPEG、BMP、靜態 TIFF | `tests/unit/test_io_loader.py`、`tests/integration/test_user_fixtures_m1.py` | **PASS** |
| **T02** | 純色背景、單一前景（Gate A 合成 IoU ≥ 0.99） | `tests/unit/test_core_traditional_seg.py`（IoU `0.9921–0.9950`） | **PASS** |
| **T03** | 背景微小色差、漸層分類與不誤刪前景 | `tests/unit/test_core_analysis.py`、`test_core_traditional_seg.py` | **PASS** |
| **T04** | 白衣／眼白與白背景內部同色保護 | `tests/unit/test_core_traditional_seg.py`、`test_core_fusion.py`、`tests/integration/test_user_fixtures_m2.py` | **PASS** |
| **T05** | 前景接觸四邊／四角（胸上立繪底邊保留） | `tests/unit/test_core_traditional_seg.py`、`tests/integration/test_user_fixtures_m2.py`（底邊保留率 `0.9996–0.9999`） | **PASS** |
| **T06** | 封閉孔洞／臂間與腿間空隙一致移除 | `tests/unit/test_core_traditional_seg.py`、`test_core_fusion.py`、`scripts/generate_m4_visual_review.py` | **PASS** |
| **T07** | 多個分離物件含小物件保留 | `tests/unit/test_core_instances.py`、`tests/integration/test_models_sam2_m5.py`（`open_multi_separated_jars.jpg` 產生 10 候選） | **PASS** |
| **T08** | 相接／重疊多物件與點／框修正 | `tests/unit/test_core_instances.py`、`test_models_sam2_m5.py`、`tests/gui/test_multi_object_ui.py` | **PASS** |
| **T09** | 選取多物件（模式 A/B Alpha 最大值合併） | `tests/unit/test_core_instances.py`、`test_io_multi_object.py` | **PASS** |
| **T10** | 個別獨立輸出（模式 C + manifest 無位移還原） | `tests/unit/test_io_multi_object.py`、`scripts/generate_m5_visual_review.py` | **PASS** |
| **T11** | 指定物件移除（模式 D 重疊保護與原背景選項） | `tests/unit/test_core_instances.py`、`test_io_multi_object.py`、`tests/gui/test_multi_object_ui.py` | **PASS** |
| **T12** | 原有透明／半透明像素不超上限 | `tests/unit/test_io_exporter.py`、`test_core_fusion.py`、`tests/integration/test_open_diverse_m3.py`、`test_models_sam2_m5.py` | **PASS** |
| **T13** | 未裁切去背寬高與位置不變 | `tests/unit/test_io_exporter.py`、`tests/integration/test_user_fixtures_m1.py` | **PASS** |
| **T14** | 整數精確裁切及 1×1 邊界逐像素一致 | `tests/unit/test_io_exporter.py`、`tests/gui/test_crop_canvas.py`、`tests/gui/test_main_window.py` | **PASS** |
| **T15** | 負數、非整數、零、超界裁切阻止匯出 | `tests/unit/test_contracts.py`、`test_io_exporter.py`、`tests/gui/test_crop_canvas.py`、`test_main_window.py` | **PASS** |
| **T16** | 縮放、平移、HiDPI、反向拖曳座標映射 | `tests/gui/test_crop_canvas.py` | **PASS** |
| **T17** | 同一裁切套用角色差分（`YC-F01..F05`）與超界單張失敗 | `tests/integration/test_user_fixtures_m1.py`、`tests/integration/test_batch_m7.py`、`tests/gui/test_batch_ui.py` | **PASS** |
| **T18** | 原始 RGB（含 Alpha=0）與原檔 SHA-256 逐像素一致 | `tests/unit/test_io_loader.py`、`test_io_exporter.py`、`tests/integration/test_user_fixtures_m1.py`、`test_user_fixtures_m2.py` | **PASS** |
| **T19** | PNG 8-bit RGBA、zlib level 0、重新讀取驗證 | `tests/unit/test_io_exporter.py`、`tests/integration/test_user_fixtures_m1.py` | **PASS** |
| **T20** | 同名防覆蓋、暫存寫入驗證與失敗清理 | `tests/unit/test_io_exporter.py`、`tests/unit/test_io_multi_object.py` | **PASS** |
| **T21** | 手動筆刷恢復／擦除、Undo/Redo 與重跑保留確認 | `tests/unit/test_core_brush.py`、`test_services_edit_history.py`、`tests/gui/test_manual_brush_ui.py`、`scripts/generate_m6_visual_review.py` | **PASS** |
| **T22** | 模型不存在／下載失敗／SHA-256 錯誤提示 | `tests/unit/test_models_registry.py`、`test_models_grounding_dino.py` | **PASS** |
| **T23** | 已下載模型離線 CPU 推論（`rembg` / `Matting` / `SAM 2` / `Grounding DINO`） | `tests/integration/test_models_rembg_m3.py`、`test_models_matting_m4.py`、`test_models_sam2_m5.py`、`test_models_p2_m8.py` | **PASS** |
| **T24** | 批次混合損壞檔案隔離與失敗重試 | `tests/unit/test_services_batch.py`、`tests/integration/test_batch_m7.py`、`tests/gui/test_batch_ui.py` | **PASS** |
| **T25** | GUI 合作式取消與快速切換文件版本鎖定 | `tests/gui/test_main_window.py`、`test_segmentation_ui.py`、`test_multi_object_ui.py`、`test_batch_ui.py`、`test_optional_p2_ui.py` | **PASS** |
| **T26** | 全背景、全前景、全透明、極小尺寸圖防護 | `tests/unit/test_core_analysis.py`、`test_core_traditional_seg.py` | **PASS** |
| **T27** | 磁碟空間不足、權限錯誤與超大尺寸拒絕 | `tests/unit/test_io_loader.py`、`test_io_exporter.py`、`test_services_batch.py` | **PASS** |
| **T28** | Gemini 預設關閉、未同意／無金鑰阻擋與金鑰遮罩 | `tests/unit/test_gemini_guardrails.py`、`tests/gui/test_optional_p2_ui.py` | **PASS** |
| **T29** | Unicode／中文／空白／長路徑與同名不同來源 | `tests/unit/test_io_loader.py`、`test_io_exporter.py`、`test_services_batch.py` | **PASS** |
| **T30** | 模型融合差異過大低信心複核與差異標示 | `tests/unit/test_core_fusion.py`、`tests/gui/test_segmentation_ui.py` | **PASS** |
| **T31** | 多頁 TIFF、動態 WebP、GIF、16-bit、CMYK 與 ICC／EXIF 策略 | `tests/unit/test_io_loader.py`、`test_io_exporter.py`、`test_services_batch.py`、`test_batch_m7.py` | **PASS** |
| **T32** | 實機多輪切換／批次資源回收、統一快取與未審查程式拒絕 | `tests/integration/test_models_rembg_m3.py`、`test_models_matting_m4.py`、`test_models_sam2_m5.py`、`test_models_p2_m8.py`、`scripts/run_m9_stability_benchmark.py` | **PASS** |
