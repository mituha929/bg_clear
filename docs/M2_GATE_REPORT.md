# M2 Gate 交付報告與 M3 任務計畫

- 規格依據：`SMART_BACKGROUND_REMOVAL_SPEC_v1.1.md`（v1.1）
- 報告日期：2026-12-03
- 負責角色：Orchestrator（整合審查、實圖測試與視覺複核）、Carbon（`bgtool/core/` 演算法與 Gate A 測試）

---

## 1. 本階段完成任務與實際變更檔案

| 任務 ID | 負責 Agent | 變更檔案 | 摘要 |
|---|---|---|---|
| `M2-01` | Carbon | `src/bgtool/core/analysis.py` | 真實 CIE L\*a\*b\* (`rgb_to_cie_lab`, `compute_delta_e76`)、四邊帶狀取樣與量化聚類、選擇性外框雙門檻種子 (`build_perimeter_seed_mask`, `extract_border_connected_bg`)、背景類型分類與多前景 bbox 擷取 |
| `M2-02` | Carbon | `src/bgtool/core/segmentation.py`、`src/bgtool/core/__init__.py` | `TraditionalSolidSegmenter`：雙門檻柔邊過渡、內部白色衣物/眼白保護、封閉背景孔洞偵測與可切換移除、保守型外連陰影處理、原始 Alpha 上限保護、複雜背景警告與合作式取消 |
| `M2-03` | Carbon | `tests/unit/test_core_analysis.py`、`tests/unit/test_core_traditional_seg.py` | 30 項單元測試與 Gate A 合成真值定量驗證（含胸上白衣與底邊反光摺痕保護回歸測試） |
| `M2-04` | Orchestrator | `tests/integration/test_user_fixtures_m2.py`、`scripts/generate_m2_visual_review.py`、`scripts/verify_m0_fixtures.py`、`docs/TEST_PLAN.md`、`docs/M2_GATE_REPORT.md` | 正式記錄 16 張高解析原圖驗收基線、執行全數 16 張實圖整合測試與 Gate B 視覺複核輸出 |

---

## 2. Gate A 合成真值定量驗收與全套件測試結果

### 2.1 全系統測試執行結果
- **測試指令**：
  ```powershell
  $env:QT_QPA_PLATFORM="offscreen"; .\.venv\Scripts\pytest.exe --basetemp=.pytest_tmp tests/ -v
  ```
- **結果**：**129 passed, 0 failed, 0 skipped**（耗時 `53.24s`）
  - 契約測試（`test_contracts.py`）：13 passed
  - 核心分析與傳統去背 + Gate A 測試（`test_core_analysis.py`, `test_core_traditional_seg.py`）：30 passed
  - I/O 單元測試（`test_io_loader.py`, `test_io_exporter.py`）：33 passed
  - GUI 測試（`test_crop_canvas.py`, `test_main_window.py`）：14 passed
  - 使用者實圖整合測試（`test_user_fixtures_m1.py` 19 + `test_user_fixtures_m2.py` 20）：39 passed

### 2.2 Gate A 合成定量指標（獨立驗證種子 2001–2009，目標 IoU ≥ 0.99）

| 案例 | 驗證種子 | 二值遮罩 IoU | 核心前景保留率 | 核心背景移除率 | 達標 |
|---|---|---:|---:|---:|---|
| `T02` 純白背景 | 2001 | `0.9950` | `1.0000` | `1.0000` | **PASS** |
| `T02` 綠幕背景 | 2002 | `0.9921` | `1.0000` | `1.0000` | **PASS** |
| `T02` 藍幕背景 | 2003 | `0.9921` | `1.0000` | `1.0000` | **PASS** |
| `T02` 深灰背景 | 2004 | `0.9921` | `1.0000` | `1.0000` | **PASS** |
| `T03` 近純色微噪 | 2005 | `0.9937` | `1.0000` | `0.9995` | **PASS** |
| `T04` 內部白衣/眼白 | 2007 | `0.9950` | `1.0000` | — | **PASS** |
| `T05` 胸上靠底接觸 | 2008 | `0.9948` | `1.0000` | `1.0000` | **PASS** |
| `T05` 多邊同時接觸 | 2009 | `0.9921` | `1.0000` | `1.0000` | **PASS** |

---

## 3. 使用者 16 張高解析原圖實測與視覺複核發現

### 3.1 實測修復的兩個真實邊界問題
在針對 16 張實際人物立繪進行整合測試與視覺檢查時，成功抓出並當場修復兩項合成測試未涵蓋的實務盲點：
1. **胸上立繪底邊內搭白衣被投影誤連通**：原 `ShadowPolicy.REMOVE_CAST_SHADOW` 使用全外框洪水填充，將接觸畫面底邊的白色/淺灰內搭 T-shirt 誤判為外部投影。已修正為僅從已確認背景 `bg_bool` 鄰接起種、排除被前景截斷之邊界（`edge_*_bg_ratio < 0.50`）並限制單一陰影面積上限。
2. **底邊高光摺痕（`ΔE ≈ 7~11`）被外框種子滲透**：原 `extract_border_connected_bg` 對所有 4 邊使用 `high_de`（`12.0`）起種，使底邊白衣高光摺痕從底邊往內滲透約 100 px。已升級為**選擇性雙門檻外框種子**（`build_perimeter_seed_mask`）：僅在背景佔比 ≥ 50% 的邊界採用嚴格低門檻 `low_de` 起種。修復後全數 6 張胸上圖底邊保留率皆達 **`0.9996–0.9999`**。

### 3.2 16 張原圖實測數據表（`debug_outputs/m2_visual_review/m2_metrics.json`）

| 檔案 | 尺寸 | 分類 | 主背景 RGB | 前景比例 | 底邊保留率 | 偵測封閉孔洞 (px) | 投影移除 (px) | 耗時 (s) |
|---|---|---|---|---:|---:|---:|---:|---:|
| `POL/PO-B01.jpg` | `1856×2304` | `solid` | `(255,255,255)` | `0.5427` | `0.9999` | `27223` | `885` | `0.299` |
| `POL/PO-F01.jpg` | `1696×2528` | `solid` | `(255,255,255)` | `0.2572` | — | `8178` | `1324` | `0.281` |
| `XY/XY-B01.jpg` | `1856×2304` | `solid` | `(255,255,255)` | `0.4814` | `0.9999` | `8844` | `938` | `0.791` |
| `XY/XY-B01.png` | `1856×2304` | `solid` | `(255,255,255)` | `0.4814` | `0.9999` | `8844` | `938` | `0.641` |
| `XY/XY-F01.jpg` | `1696×2528` | `solid` | `(255,255,255)` | `0.2252` | — | `2819` | `1331` | `0.816` |
| `XY/XY-F01.png` | `1696×2528` | `solid` | `(255,255,255)` | `0.2252` | — | `2819` | `1331` | `0.634` |
| `YC/YC-B01.jpg` | `1856×2304` | `solid` | `(255,255,255)` | `0.4721` | `0.9998` | `6902` | `817` | `0.484` |
| `YC/YC-F01.jpg` | `1696×2528` | `solid` | `(255,255,254)` | `0.2209` | — | `1713` | `3399` | `0.551` |
| `YC/YC-F02.jpg` | `1696×2528` | `solid` | `(255,255,255)` | `0.2210` | — | `1760` | `3939` | `0.771` |
| `YC/YC-F03.jpg` | `1696×2528` | `solid` | `(255,255,255)` | `0.2209` | — | `1751` | `3878` | `0.565` |
| `YC/YC-F04.jpg` | `1696×2528` | `solid` | `(255,255,254)` | `0.2207` | — | `1693` | `3115` | `0.487` |
| `YC/YC-F05.jpg` | `1696×2528` | `solid` | `(255,255,255)` | `0.2207` | — | `1289` | `4462` | `0.538` |
| `YT/YT-B01.jpg` | `1856×2304` | `solid` | `(255,255,255)` | `0.4896` | `0.9996` | `3890` | `820` | `0.607` |
| `YT/YT-F01.jpg` | `1696×2528` | `solid` | `(255,255,255)` | `0.2163` | — | `482` | `1922` | `0.528` |
| `ZW/ZW-B01.jpg` | `1856×2304` | `solid` | `(255,255,255)` | `0.5266` | `0.9998` | `35964` | `900` | `0.516` |
| `ZW/ZW-F01.jpg` | `1696×2528` | `solid` | `(255,255,255)` | `0.2364` | — | `8576` | `1190` | `0.621` |

- **Gate B 視覺複核輸出**（位於 `debug_outputs/m2_visual_review/`，已核對 `YC-B01`、`XY-B01`、`PO-B01`、`YC-F01`、`YT-F01`、`ZW-F01`）：
  - 人物主體、白色內搭上衣、眼白與底邊截斷處完整保留且邊緣平滑。
  - **傳統演算法合理邊界（將於 M3/M4 AI 接手）**：如 `ZW-F01` 手臂與腰間的封閉三角白底（`8576 px`）、`YC-B01` 髮絲與頸間封閉白底（`6902 px`），預設採保護原則保留並發出 `ENCLOSED_BG_HOLES_DETECTED` 警告（未經 AI 語意證據不自動挖空，避免誤刪同色白衣）。

---

## 4. M2 Gate 狀態與回滾點

- **M2 Gate 狀態**：**PASS**（Gate A 合成 IoU ≥ `0.9921`；全套 129 項測試全過；16 張使用者實圖全部通過且底邊保留率 ≥ `0.9996`）。
- **回滾點**：`main` 分支 M2 完成 commit（M1 commit `2394939`）。

---

## 5. M3 任務計畫 — 本地 AI 模型（General / Lite / Anime、統一快取與離線推論）

- **里程碑目標**：實作 `rembg` ONNX Runtime Adapters（`birefnet-general`、`birefnet-general-lite`、`isnet-anime`、`u2net`），完成統一快取（`U2NET_HOME`）、模型雜湊與 manifest 管理、下載失敗重試／本地匯入與離線推論測試（`T22, T23, T32`），並開始搜集具公開測試授權之多樣真實圖片（僅作本地測試，不作訓練）。

| 任務 ID | 負責 Agent | 允許修改檔案（獨佔） | 禁止修改範圍 | 驗收條件與驗證方式 |
|---|---|---|---|---|
| `M3-01` | **Carbon** | `src/bgtool/models/cache_manager.py`、`src/bgtool/models/registry.py` | `contracts.py`、`gui/`、`io/` | 統一快取路徑解析（預設 `%LOCALAPPDATA%/bgtool/models`，可覆寫如 `./models_cache`）、設定 `U2NET_HOME`/`HF_HOME`/`TORCH_HOME`、模型 manifest 讀寫、本地權重匯入驗證與 SHA-256 核對、下載失敗明確 `ModelDownloadError`（`T22`） |
| `M3-02` | **Carbon** | `src/bgtool/models/rembg_adapter.py`、`src/bgtool/models/__init__.py` | `contracts.py`、`gui/`、`io/` | 實作 `RembgModelAdapter`（支援 `birefnet-general`、`birefnet-general-lite`、`isnet-anime`、`u2net`），確保模型僅輸出原始解析度單通道 Alpha `Mask`（不更動原圖 RGB）、循序載入與 `unload()` 資源釋放（支援 `CPUExecutionProvider` 基準）、離線模式（禁止網路仍可推論） |
| `M3-03` | **Carbon** | `tests/unit/test_models_registry.py`、`tests/integration/test_models_rembg_m3.py` | `src/`、`gui/` | **非 Mock 實機推論驗證**：實際下載/載入 `birefnet-general`、`birefnet-general-lite`、`isnet-anime` 至統一快取，對真實測試圖執行 CPU 推論並記錄冷載入、熱推論耗時、RSS / Private Bytes、模型檔案大小與 SHA-256，並驗證離線模式與缺失模型錯誤提示（`T22, T23, T32`） |
| `M3-04` | **Orchestrator** | `scripts/fetch_open_diverse_fixtures.py`、`docs/M3_GATE_REPORT.md`、`docs/TEST_PLAN.md` | 不覆蓋 `Carbon` 模組 | 搜集至少 6 張具明確公開授權（CC0 / Unsplash / Wikimedia 等）涵蓋一般人物、複雜背景、商品、毛髮實拍、多物件與既有透明之真實測試圖（僅供本地測試不入 Git），連同使用者 16 張原圖一併比較 `isnet-anime` 與 `birefnet-general` 表現並產出 M3 Gate 報告 |
