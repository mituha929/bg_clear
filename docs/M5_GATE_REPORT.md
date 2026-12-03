# M5 Gate 交付報告與 M6 任務計畫

- 規格依據：`SMART_BACKGROUND_REMOVAL_SPEC_v1.1.md`（v1.1）
- 報告日期：2026-12-03
- 負責角色：Orchestrator（整合審查、視覺複核與回歸測試）、Carbon（`Sam2ModelAdapter`、`DefaultInstanceService`、`SmartHybridSegmenter` 多物件串接）、Hydrogon（模式 A/B/C/D 匯出與座標清單 manifest）、Neon（`ObjectListPanel`、畫布點／框提示互動、非同步 `_PromptWorker` 與即時模式切換）

---

## 1. 本階段完成任務與實際變更檔案

| 任務 ID | 負責 Agent | 變更檔案 | 摘要 |
|---|---|---|---|
| `M5-01` | Carbon | [sam2_adapter.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/models/sam2_adapter.py)、[__init__.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/models/__init__.py) | 實作 `Sam2ModelAdapter`：載入時驗證 `sam2.1_hiera_tiny.pt` SHA-256（`7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69`），採 `isolated_worker=True` 獨立子行程執行 PyTorch CPU FP32 推論並於結束後完全歸還記憶體（IPC 置於 `models_cache/sam2/_worker_tmp/`），支援 `0.1s` 輪詢合作式取消；強制設定 `min_mask_region_area=0` 並改以 CPU OpenCV `connectedComponentsWithStats` 過濾雜訊斑點，消除 Windows 缺少 `_C` 編譯擴充之警告；保留小物件並僅排除滿版背景及極高重疊重複框（`IoU >= 0.95`），不杜撰語意類別（僅命名「物件 01」…）。 |
| `M5-02` | Carbon | [instances.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/core/instances.py)、[__init__.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/core/__init__.py)、[hybrid_segmenter.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/core/hybrid_segmenter.py) | 實作 `DefaultInstanceService`（`InstanceService`）：IoU（`>= 0.30`）與包含率（`>= 0.70`）重疊偵測警告、不可變候選新增／刪除／重新命名／選取／篩選／排序／合併／拆分（8-連通域或顯式提示遮罩），以及模式 A/B/C/D 遮罩合成；模式 D 重疊時保護明確保留之物件像素並發出 `REMOVE_OVERLAP_PROTECTED` 警告，提供 `preserve_original_bg` 透明衰減選項且絕不進行 AI 補畫；`SmartHybridSegmenter` 串接 `RemovalMode.SPECIFIED_OBJECTS`。 |
| `M5-03` | Hydrogon | [exporter.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/io/exporter.py)、[test_io_multi_object.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/tests/unit/test_io_multi_object.py) | 擴充 `PngExporter.export()` 支援模式 A/B/C/D：模式 C 逐一驗證選取物件與 `crop_padding` 並於寫入前檢查總磁碟空間，支援預設原始畫布或緊密裁切 + 邊界夾緊留白（無插值、8-bit 無壓縮 `compress_level=0`、`original_alpha` 上限），原子輸出 `<stem>_obj001.png`… 與 `<stem>_objects_manifest.json`（含 `canvas_width`、`canvas_height`、`offset_x`、`offset_y`、`output_width`、`output_height`、`bbox`），實測還原回原畫布零位移逐像素一致。 |
| `M5-04` | Carbon | [test_core_instances.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/tests/unit/test_core_instances.py)、[test_models_sam2_m5.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/tests/integration/test_models_sam2_m5.py) | `7` 項多物件與實例管理單元測試（`T07–T11`）及 `2` 項非 Mock 離線真實 CPU FP32 `SAM 2.1` 整合測試（涵蓋 3+ 分離果醬罐、相接雙貓、遮擋西洋棋子與既含透明通道企鵝圖）。 |
| `M5-05` | Neon | [object_list_panel.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/gui/object_list_panel.py)、[segmentation_panel.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/gui/segmentation_panel.py)、[image_canvas.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/gui/image_canvas.py)、[main_window.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/gui/main_window.py)、[__init__.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/src/bgtool/gui/__init__.py)、[test_multi_object_ui.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/tests/gui/test_multi_object_ui.py) | 新增「多物件管理」分頁（縮圖、中性名稱、bbox、重疊警告提示、全選／取消／重新命名／合併／拆分／刪除、面積篩選與排序）、畫布「預設/裁切」、「`+` 正向點」、「`-` 負向點」、「`□` 框選」互動與高亮同步、非阻塞 `_PromptWorker`（含 `T25` 過期文件版本鎖定與合作式取消）、模式 A/B/C/D 即時預覽與真實 PNG 匯出串接。 |
| `M5-Gate` | Orchestrator | [generate_m5_visual_review.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/scripts/generate_m5_visual_review.py)、[M5_GATE_REPORT.md](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/docs/M5_GATE_REPORT.md)、[TEST_PLAN.md](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/docs/TEST_PLAN.md) | 建立並執行三場景 Gate B 視覺複核與指標收集，完成全系統 172 項回歸測試與暫存清理。 |

---

## 2. 全系統回歸測試與離線 CPU `SAM 2.1` 實測證據

### 2.1 全系統回歸測試（無網路沙盒環境）
- **測試指令**：
  ```powershell
  $env:QT_QPA_PLATFORM="offscreen"; .\.venv\Scripts\pytest.exe --basetemp=.pytest_tmp tests/ -v
  ```
- **結果**：**172 passed, 0 failed, 0 skipped**（耗時 `268.73s / 0:04:28`）
  - 較 M4（154 項）新增 **18 項** M5 測試：7 項多物件核心單元測試 + 5 項 I/O 多物件輸出測試 + 4 項多物件 GUI 測試 + 2 項真實離線 CPU `SAM 2.1` 整合測試，全數通過。

### 2.2 離線 CPU FP32 `SAM 2.1 Hiera Tiny` 實測數據（[generate_m5_visual_review.py](file:///c:/Users/una91/Desktop/大學_學習資料/資訊安全/去背程式碼/scripts/generate_m5_visual_review.py)）

| 真實測試場景（`tests/fixtures/open_diverse/`） | 操作流程 | 端到端耗時 | Worker Load / Infer | 候選數 / 提示結果 | Worker RSS / Private | 主程序 RSS / 系統可用 RAM |
|---|---|---:|---:|---|---:|---:|
| `open_multi_separated_jars.jpg` (`1280×503`) | 自動候選 (`points_per_side=12`) + 模式 A/B/C/D | `10.282s` | `4.983s` / `3.803s` | `10` 個候選（涵蓋 5 份分離果醬、尺規與嵌套標籤），`4` 個重疊包含提醒 | `1,679.06 MB` / `3,523.80 MB` | `77.59 MB` / `17.186 GB` |
| `open_cat_fur.jpg` (`1280×957`) | 自動候選 (`points_per_side=10`) + 正向點 `[450,260]`／負向點 `[880,420]` | 自動 `8.913s` / 提示 `6.311s` | 自動 `4.666s` / `2.918s`；提示 `4.651s` / `0.616s` | 自動 `16` 候選；提示單獨分離幼貓 (`54,423 px`, score=`0.889`) | 自動 `1,760.46 MB` / 提示 `1,386.45 MB` | `110.23 MB` / `17.026 GB` |
| `open_touching_chess_pieces.jpg` (`1280×787`) | 自動候選 (`points_per_side=10`) + 框選 `(625,445,120,210)` | 自動 `8.847s` / 提示 `6.658s` | 自動 `4.601s` / `2.936s`；提示 `4.839s` / `0.636s` | 自動 `16` 候選；框選精準分離單一棋子 (`11,706 px`, score=`0.928`) | 自動 `1,776.33 MB` / 提示 `1,382.48 MB` | `139.59 MB` / `17.276 GB` |

- **峰值記憶體與 `_C` 警告檢查**：
  - 單次最高組合 RSS：`139.59 MB + 1,776.33 MB ≈ 1.87 GB`（嚴格低於 `< 10 GB` 工程目標）。
  - 所有推論全程零 SAM 2 `_C` 遺失 `UserWarning`，且 `models_cache/sam2/_worker_tmp` 於每次呼叫結束後完整清除。
- **模式 C 緊密裁切 + 留白無位移還原驗證**：
  - `open_multi_separated_jars_objects_manifest.json` 記錄 `canvas_width=1280, canvas_height=503` 及各物件 `offset_x, offset_y, output_width, output_height`；將 `<stem>_obj001.png`（`crop_padding=6`）貼回空白原尺寸畫布 `(offset_x, offset_y)` 後，Alpha 全圖及緊密裁切區域 RGBA（含可見前景像素與留白）與原圖遮罩切片**逐像素完全一致（`zero_shift_reconstruction_exact=True`）**。

---

## 3. Gate A / B / C 狀態與已知限制

- **Gate A（合成量化）**：**PASS**（沿用 M2 純色合成驗收，加上 M5 合成單元案例通過 `T07–T11`）。
- **Gate B（真實視覺複核）**：**PASS**（`debug_outputs/m5_visual_review/`：`jars_modes_review.png`、`cat_prompt_review.png`、`chess_box_review.png` 已人工檢視；果醬分離、雙貓正負點分離、棋子框選與模式 D 重疊保護均符合預期）。
- **Gate C（真實量化 IoU）**：**BLOCKED（待補人工像素 GT）** — 22 張實圖目前無人工確認 GT，不偽造 IoU。
- **已知限制**：
  1. `SAM2AutomaticMaskGenerator` 採網格自動產生候選時，對占畫布比例 `< 85%` 的大片桌面／白紙背景或棋盤方格亦可能產出候選（實測已印證 `obj_05`），需配合多物件清單勾選／刪除或點／框提示收斂至目標主體（符合規格第 8.2 節設計）。
  2. 多物件 `export_individual`（模式 C）在緊密裁切下，裁切框外透明區依定義已被裁剪（節省磁碟與符合緊密尺寸）；未裁切原畫布或裁切框內（含 padding 透明邊）保留完整原始 RGB。

---

## 4. M5 Gate 狀態與回滾點

- **M5 Gate 狀態**：**PASS**（`T07, T08, T09, T10, T11`、`SAM 2.1` 離線 CPU 真實推論、點／框提示、四種輸出與無位移還原 manifest、GUI 多物件清單及全套 172 項測試全數通過）。
- **回滾點**：`main` 分支 M5 完成 commit（M4 commit `76846fb`）。

---

## 5. M6 任務計畫 — 手動遮罩修正與非破壞式編輯歷史（`T21`，待確認後執行）

- **里程碑目標**：實作恢復／擦除筆刷（含大小、硬度調整）、只修改 Alpha（恢復受原始 Alpha 上限限制）、非破壞式編輯歷史（Undo / Redo 與模型基準遮罩分離）、重跑模型前提醒保留或清除手動修改，以及多物件編輯時明確標示正在修改哪一個物件遮罩或綜合遮罩（`T21`）。

| 任務 ID | 負責 Agent | 允許修改檔案（獨佔） | 禁止修改範圍 | 驗收條件與驗證方式 |
|---|---|---|---|---|
| `M6-01` | **Hydrogon** | `src/bgtool/services/edit_history.py`、`src/bgtool/services/__init__.py`、`tests/unit/test_services_edit_history.py` | `contracts.py`、`core/`、`models/`、`io/`、`gui/` | 實作 `EditHistoryService`（維護不可變原圖引用、`base_mask`、每筆刷筆畫之可逆 Undo/Redo 命令堆疊、與目標遮罩識別：`composite` 或指定 `instance_id`），支援清除歷史、狀態查詢（`is_dirty`, `can_undo`, `can_redo`）與 `original_alpha` 上限強制 |
| `M6-02` | **Carbon** | `src/bgtool/core/brush.py`、`src/bgtool/core/__init__.py`、`tests/unit/test_core_brush.py` | `contracts.py`、`models/`、`io/`、`gui/`、`services/` | 實作純 NumPy/OpenCV CPU Alpha 筆刷核心（`apply_brush_stroke`：恢復／擦除、圓形筆刷半徑與邊緣硬度衰減 `0.0–1.0`、兩點插值連續筆跡、嚴格僅計算 Alpha 變更並以 `original_alpha` 為恢復上限），不觸及 RGB 陣列 |
| `M6-03` | **Neon** | `src/bgtool/gui/brush_panel.py`、`src/bgtool/gui/image_canvas.py`、`src/bgtool/gui/main_window.py`、`src/bgtool/gui/__init__.py`、`tests/gui/test_manual_brush_ui.py` | `core/`、`io/`、`models/`、`services/` | 新增手動筆刷控制面板與工具列 Undo/Redo（恢復／擦除切換、大小與硬度滑桿、明確目標顯示：「綜合遮罩」或指定「物件 XX」）；畫布支援筆刷互動游標、拖曳塗抹與座標映射；重跑 AI 模型前若已有手動修改則彈窗詢問保留（僅重算基準或放棄修改）或清除並記錄（`T21`） |
