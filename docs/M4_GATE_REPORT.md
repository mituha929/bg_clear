# M4 Gate 交付報告與 M5 任務計畫

- 規格依據：`SMART_BACKGROUND_REMOVAL_SPEC_v1.1.md`（v1.1）
- 報告日期：2026-12-03
- 負責角色：Orchestrator（整合審查與視覺複核）、Carbon（`BiRefNetMattingAdapter`、`LocalEdgeMattingRefiner`、`SmartHybridSegmenter`）、Neon（GUI 去背與並排／疊加預覽）、Hydrogon（匯出半透明去色整合）

---

## 1. 本階段完成任務與實際變更檔案

| 任務 ID | 負責 Agent | 變更檔案 | 摘要 |
|---|---|---|---|
| `M4-01` | Carbon | `src/bgtool/models/birefnet_matting_adapter.py`、`src/bgtool/models/__init__.py` | `BiRefNetMattingAdapter`：載入前嚴格比對 4 個已審查檔案之 SHA-256（禁止未審查 `trust_remote_code=True`），採獨立 worker 子行程執行 PyTorch 推論並在結束後完整歸還記憶體，支援 `0.1s` 輪詢合作式取消 |
| `M4-02` | Carbon | `src/bgtool/core/matting.py`、`src/bgtool/core/hybrid_segmenter.py`、`src/bgtool/core/__init__.py` | `LocalEdgeMattingRefiner`（僅針對 `compute_local_edge_band` 局部邊緣帶替換 Alpha，不做全圖模糊或腐蝕）、`decontaminate_semi_transparent_edges`（限定於 `5 <= alpha <= 245` 邊緣帶內去色，不影響實心前景 `> 245` 與深層背景 `< 5`）、`SmartHybridSegmenter`（支援 `SMART_AUTO`、`FAST`、`ANIME`、`HIGH_QUALITY`、`SOLID_MANUAL`，雙模型 IoU `< 0.85` 或差異 `> 15%` 強制標記 `needs_review=True` + `MODEL_DISAGREEMENT`） |
| `M4-03` | Carbon | `tests/unit/test_core_fusion.py`、`tests/integration/test_models_matting_m4.py` | 單元測試（6 項）與非 Mock 離線 CPU Matting + 融合實測（3 項） |
| `M4-04` | Neon | `src/bgtool/gui/segmentation_panel.py`、`image_canvas.py`、`main_window.py`、`__init__.py`、`tests/gui/test_segmentation_ui.py` | 去背模式／模型／預覽模式切換、並排／單圖／疊加／模型差異檢視、非阻塞 `QThread` 去背與「正在取消」保護、切換文件版本防覆蓋（`T25`）、低信心警告橫幅（`T30`） |
| `M4-05` | Hydrogon | `src/bgtool/io/exporter.py`、`tests/unit/test_io_exporter.py` | `PngExporter` 串接 `EdgeDecontaminationMode.SEMI_TRANSPARENT_ONLY`，並驗證 `alpha == 255` 與 `alpha == 0` 像素 RGB 完全不變 |

---

## 2. 全系統測試與記憶體工程目標驗證（`154 passed`）

### 2.1 全系統回歸測試（無網路沙盒環境）
- **測試指令**：
  ```powershell
  $env:QT_QPA_PLATFORM="offscreen"; .\.venv\Scripts\pytest.exe --basetemp=.pytest_tmp tests/ -v
  ```
- **結果**：**154 passed, 0 failed, 0 skipped**（耗時 `257.53s / 0:04:17`）

### 2.2 記憶體回收突破（第 7、14.4 節）
- **實測問題**：早期同行程執行 PyTorch CPU `BiRefNetMattingAdapter` 後，`unload()` 仍受限於 Windows PyTorch CPU allocator 堆積而殘留 `4,163.5 MB` RSS，導致同行程接著跑 `SMART_AUTO` / `ANIME` 時累計 RSS 衝上 `11.53–12.56 GB`（超出 10 GB 目標）。
- **解法與實測驗證**（啟用 `isolated_worker=True` 獨立子行程退出回收）：
  - `BiRefNetMattingAdapter` 獨立執行：`main_RSS = 111.1–142.7 MB`，`worker_rss = 4,208–4,399 MB`，`combined_RSS = 4.25–4.44 GB`，結束後 `main_RSS` 回落至 `111.1 MB`。
  - `SmartHybridSegmenter` 依序切換三種高負載模式：
    - `SMART_AUTO`（`YC/YC-B01.jpg`）：`8.79s`，`main_RSS = 7,510.2 MB`（`7.33 GB`）
    - `ANIME`（`ZW/ZW-F01.jpg`）：`14.90s`，`main_RSS = 8,534.5 MB`（`8.33 GB`）
    - `HIGH_QUALITY`（`open_person_complex.jpg`：`birefnet-general` 釋放後 → `birefnet-matting` worker）：`35.87s`，`main_RSS = 281.3 MB` + `worker_rss = 2,996.3 MB` = **`combined_RSS = 3.20 GB`**
  - **全部模式峰值均嚴格低於 `10 GB`（最大 `8.33 GB`）**，且 `unload_all()` 後主程序回落至 `281.3 MB`。

---

## 3. M4 視覺複核重點（`debug_outputs/m4_visual_review/`）

- **`open_person_complex.jpg`（`HIGH_QUALITY`，`41.6s`）**：相較粗略分割（`birefnet-general`），`BiRefNet-Matting` 局部邊緣帶明顯柔化並保留捲髮細絲；去色選項僅針對邊緣半透明過渡像素作用，消除暗背景溢色。
- **`open_cat_fur.jpg`（`HIGH_QUALITY`，`39.7s`）**：`BiRefNet-Matting` 成功濾除 `birefnet-general` 誤抓的左下角細白線，同時保有貓耳與爪部細毛。
- **`user_YC_B01_auto.jpg`（`SMART_AUTO`，`6.9s`）** 與 **`user_ZW_F01_anime.jpg`（`ANIME`，`14.4s`）**：成功保留白衣與胸上底邊，並於一致性驗證後乾淨移除臂間／髮頸封閉白底空隙。

---

## 4. M4 Gate 狀態與回滾點

- **M4 Gate 狀態**：**PASS**（`T04, T06, T12, T30`、局部 Matting 與半透明邊緣去色、子行程記憶體 `< 10 GB`、GUI 串接與全套 154 項測試全過）。
- **回滾點**：`main` 分支 M4 完成 commit（M3 commit `f8217d8`）。

---

## 5. M5 任務計畫 — 多物件分割（`SAM 2.1`）與四種輸出操作（待確認後執行）

- **里程碑目標**：整合 `SAM 2.1 tiny`（支援獨立子行程或低記憶體 CPU FP32 模式與點／框提示）、多物件實例管理（合併／拆分／刪除／全選）、四種輸出模式（`A 保留全部`、`B 指定多物件`、`C 獨立輸出 + manifest`、`D 指定物件移除`）與 GUI 物件清單互動（`T07, T08, T09, T10, T11`）。

| 任務 ID | 負責 Agent | 允許修改檔案（獨佔） | 禁止修改範圍 | 驗收條件與驗證方式 |
|---|---|---|---|---|
| `M5-01` | **Carbon** | `src/bgtool/models/sam2_adapter.py`、`src/bgtool/models/__init__.py` | `contracts.py`、`gui/`、`io/`、`services/` | 實作 `Sam2ModelAdapter`（使用 M0 驗證之 `sam2.1_hiera_tiny.pt`、`min_mask_region_area=0` + OpenCV CPU 連通域過濾取代 `_C`、支援自動候選生成與正/負點選、框選提示，並支援子行程或受控卸載控管 `< 10 GB`） |
| `M5-02` | **Carbon** | `src/bgtool/core/instances.py`、`src/bgtool/core/__init__.py`、`src/bgtool/core/hybrid_segmenter.py` | `contracts.py`、`gui/`、`io/`、`services/` | 實作 `DefaultInstanceService`（`InstanceService`）：IoU/包含關係重疊警告、合併/拆分/刪除候選、無語意分類時僅命名 `"物件 01"`、模式 A/B 逐像素最大值合併、模式 C 個別可見遮罩、模式 D 預設保護保留遮罩（重疊未確定標記警告，不補畫，提供「保留原圖其餘背景」選項）並串接 `RemovalMode.SPECIFIED_OBJECTS`（`T07–T11`） |
| `M5-03` | **Hydrogon** | `src/bgtool/io/exporter.py`、`tests/unit/test_io_multi_object.py` | `core/`、`gui/`、`models/` | 擴充 `PngExporter` 支援模式 C（`<stem>_obj001.png`、原始畫布或緊密裁切 + padding，並寫出含原畫布尺寸、`bbox`、`instance_id`、offset `x`/`y` 之 JSON manifest 供無位移還原）與模式 D 輸出驗證（`T10, T11`） |
| `M5-04` | **Carbon** | `tests/unit/test_core_instances.py`、`tests/integration/test_models_sam2_m5.py` | `src/`、`gui/` | 實機離線 CPU `SAM 2.1` 測試：≥3 分離物件（`open_multi_separated_jars.jpg`）、相接/遮擋物件（`open_cat_fur.jpg`、`open_touching_chess_pieces.jpg`）、點選與框選修正（`T07–T11`） |
| `M5-05` | **Neon** | `src/bgtool/gui/object_list_panel.py`、`src/bgtool/gui/image_canvas.py`、`src/bgtool/gui/main_window.py`、`src/bgtool/gui/__init__.py`、`tests/gui/test_multi_object_ui.py` | `core/`、`io/`、`models/` | GUI 物件清單（縮圖、ID、重疊警告、勾選、全選/取消、合併/拆分/刪除）、畫布同步高亮與正/負點選/框選提示互動、模式 A/B/C/D 輸出切換與 GUI 測試 |
