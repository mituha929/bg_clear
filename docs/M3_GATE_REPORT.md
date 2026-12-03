# M3 Gate 交付報告與 M4 任務計畫

- 規格依據：`SMART_BACKGROUND_REMOVAL_SPEC_v1.1.md`（v1.1）
- 報告日期：2026-12-03
- 負責角色：Orchestrator（權重下載核對、CC0 多樣圖集策展、22 張跨模型比較）、Carbon（`bgtool/models/` 實作、單元與離線整合測試）

---

## 1. 本階段完成任務與實際變更檔案

| 任務 ID | 負責 Agent | 變更檔案 | 摘要 |
|---|---|---|---|
| `M3-01` | Carbon | `src/bgtool/models/cache_manager.py`、`src/bgtool/models/registry.py` | `ModelCacheManager`（`BGTOOL_MODELS_DIR` / `%LOCALAPPDATA%/bgtool/models` 統一根目錄、`U2NET_HOME`/`HF_HOME`/`TORCH_HOME` 程序層設定、SHA-256/MD5 檢驗、原子 `manifest.json`、安全本地權重匯入）與 `ModelRegistry`（單一高負載模型互斥載入 `acquire_exclusive` + `unload_all`） |
| `M3-02` | Carbon | `src/bgtool/models/rembg_adapter.py`、`src/bgtool/models/__init__.py` | `RembgModelAdapter`（`birefnet-general`、`birefnet-general-lite`、`isnet-anime`、`u2net`），支援 `offline_only` 離線檢查、下載失敗明確 `ModelDownloadError`、原圖 RGB 零修改、Alpha 上限 `original_alpha` 保護、合作式取消 |
| `M3-03` | Carbon | `tests/unit/test_models_registry.py`、`tests/integration/test_models_rembg_m3.py` | 快取隔離/故障注入單元測試（6 項）與沙盒無網路離線實際 CPU 推論測試（4 項，`T22, T23, T32`） |
| `M3-04` | Orchestrator | `scripts/fetch_open_diverse_fixtures.py`、`scripts/generate_m3_visual_review.py`、`tests/integration/test_open_diverse_m3.py`、`tests/fixtures/open_diverse/{README.md,manifest.json}`、`.gitignore`、`docs/{MODEL_REGISTRY_AND_LICENSES.md,TEST_PLAN.md,M3_GATE_REPORT.md}` | 策展 6 張 Wikimedia Commons CC0 多樣實拍/透明圖（加上 16 張人物立繪共 **22 張**），於純離線沙盒環境執行三模型比較與視覺複核 |

---

## 2. 全系統測試與模型實機基準數據

### 2.1 全系統測試結果（無網路沙盒執行）
- **測試指令**：
  ```powershell
  $env:QT_QPA_PLATFORM="offscreen"; .\.venv\Scripts\pytest.exe --basetemp=.pytest_tmp tests/ -v
  ```
- **結果**：**140 passed, 0 failed, 0 skipped**（耗時 `123.83s / 0:02:03`）
  - 含 M0 契約 (13) + M1 I/O/GUI/實圖 (47) + M2 核心/實圖 (50) + M3 模型註冊單元 (6) + M3 離線 CPU 推論與切換 (4) + CC0 多樣圖離線測試 (1) + 既有單元擴充。

### 2.2 必要模型離線實測數據（CPU `CPUExecutionProvider`，`tests/integration/test_models_rembg_m3.py`）

| 模型 ID | 權重大小 / SHA-256（前 16 碼） | 冷載入 | 單張推論 (`1856×2304` / `1696×2528`) | 行程峰值 RSS / Private Bytes | `unload_all()` 後 RSS / Private |
|---|---|---|---|---|---|
| `isnet-anime` | `176,069,933` B / `f15622d853e82601...` | `0.61–2.33 s` | `0.57 – 0.66 s` | `1.11 GB` / `2.94 GB` | `0.28 GB` / `1.72 GB` |
| `birefnet-general-lite` | `224,005,088` B / `5600024376f572a5...` | `2.16–12.26 s` | `3.66 – 5.91 s` | `7.46 GB` / `10.46 GB` | `0.29 GB` / `1.72 GB` |
| `birefnet-general` | `972,666,916` B / `58f621f00f5d7560...` | `4.82–5.25 s` | `6.71 – 8.51 s` | `8.48 GB` / `11.24 GB` | `0.28 GB` / `1.70 GB` |

- **記憶體管理結論（第 14.4 節）**：嚴格透過 `ModelRegistry.acquire_exclusive` 確保單一模型駐留，CPU 推論峰值 RSS 控制於 **`8.48 GB`（< 10 GB 工程目標）**，且釋放後 RSS 立即回落至 **`275 MB`**，三輪切換後無持續膨脹。

---

## 3. 22 張真實圖片跨模型比較發現（`debug_outputs/m3_visual_review/`）

1. **16 張使用者高解析人物立繪**：
   - `isnet-anime` 與 `birefnet-general` 二值遮罩一致度極高：**IoU `0.9922 – 0.9977`**（`birefnet-general-lite` vs `general` 更達 **`0.9973 – 0.9995`**）。
   - **顯著優於 M2 傳統演算法之處**：兩款 AI 模型均能精準辨識並移除 M2 保守保留的封閉白底空隙（如 `ZW/ZW-F01.jpg` 手臂與腰間三角空隙、`YC/YC-B01.jpg` 髮頸間空隙），同時完整保留白色襯衫與眼白。
2. **6 張 CC0 多樣實拍／透明場景**：
   - `birefnet-general-lite` 與 `birefnet-general` 在一般人物、毛髮貓咪、咖啡杯、多件果醬與西洋棋子上維持高度一致（**IoU `0.9614 – 0.9969`**）。
   - `isnet-anime` 因專精動漫線條，在真實貓毛（`fg=0.0002`）、咖啡杯（`fg=0.0033`）、西洋棋（`fg=0.0084`）上會大幅漏抓（vs `general` 差異達 `87%–99.9%`），實證 **M4 智慧模式必須依圖像性質與雙模型差異訊號選型／觸發複核**。
   - **視覺複核限制實證**：`open_person_complex.jpg` 捲髮邊緣仍有細微背景殘留，以及 `open_multi_separated_jars.jpg` 中 `BiRefNet` 漏掉底部透明塑膠尺，分別驗證了 **M4 `BiRefNet-matting`** 與 **M5 `SAM 2` 多物件提示** 的必要性。

---

## 4. M3 Gate 狀態與回滾點

- **M3 Gate 狀態**：**PASS**（`T22`, `T23`, `T32` 全數以真實權重於無網路沙盒通過，統一快取隔離與 22 張實圖跨模型比較完成；Gate C 人工標註 GT 仍待後續建立）。
- **回滾點**：`main` 分支 M3 完成 commit（M2 commit `e691efd`）。

---

## 5. M4 任務計畫 — 智慧混合融合策略與 `BiRefNet-Matting` 精細化（待確認後執行）

- **里程碑目標**：實作 M4 智慧混合引擎與局部邊緣 Matting 精細化（`T04, T06, T12, T30`），支援 `SMART_AUTO`、`FAST`、`ANIME`、`HIGH_QUALITY`、`SOLID_MANUAL` 模式，並串接至 GUI 讓使用者實際在視窗內執行去背、預覽模型差異警告與切換模式。

| 任務 ID | 負責 Agent | 允許修改檔案（獨佔） | 禁止修改範圍 | 驗收條件與驗證方式 |
|---|---|---|---|---|
| `M4-01` | **Carbon** | `src/bgtool/models/birefnet_matting_adapter.py`、`src/bgtool/models/__init__.py` | `contracts.py`、`gui/`、`io/`、`services/` | 實作 `BiRefNetMattingAdapter`（嚴格載入 M0 已審查之本地快照 `eccde0a8...` + `model.safetensors`，禁止遠端 `trust_remote_code=True`），提供 `refine()` 局部高解析邊緣融合與 `ModelRegistry.acquire_exclusive` 釋放管理 |
| `M4-02` | **Carbon** | `src/bgtool/core/matting.py`、`src/bgtool/core/hybrid_segmenter.py`、`src/bgtool/core/__init__.py` | `contracts.py`、`gui/`、`io/`、`services/` | 實作 `LocalEdgeMattingRefiner`（局部邊緣帶 / trimap 與 `BiRefNet-Matting` 精細化，不對全圖做模糊/腐蝕；支援可選邊緣去色 `EdgeDecontaminationMode` 僅作用於半透明像素）與 `SmartHybridSegmenter`（整合 M2 分析與 M3/M4 循序模型推論；封閉孔洞僅在傳統與 AI 證據一致時移除；雙模型 IoU `< 0.85` 或差異 `> 15%` 標示 `needs_review=True` 與警告 `T30`） |
| `M4-03` | **Carbon** | `tests/unit/test_core_fusion.py`、`tests/integration/test_models_matting_m4.py` | `src/`、`gui/` | 測試 `T04, T06, T12, T30`（雙模型不一致強制觸發 `needs_review`、白衣保護、封閉孔洞一致性決策、`original_alpha` 上限），並在 `open_person_complex.jpg`、`open_cat_fur.jpg` 與 `YC-B01.jpg` 上實際執行 `BiRefNet-Matting` 推論比較 |
| `M4-04` | **Neon** | `src/bgtool/gui/segmentation_panel.py`、`src/bgtool/gui/main_window.py`、`src/bgtool/gui/image_canvas.py`、`src/bgtool/gui/__init__.py`、`tests/gui/test_segmentation_ui.py` | `core/`、`models/`、`io/` | 在 GUI 主視窗整合「去背執行、模式切換（智慧自動/快速/動漫/高品質/純色手動）、模型選單、背景分析與低信心警告顯示、原圖/結果並排或疊加預覽、背景 worker 與合作式取消（`T25` 防過期覆蓋）」並補齊 GUI 測試 |
