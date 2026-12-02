# M0 架構設計、模組所有權與任務依賴圖

- 文件版本：v1.1（對齊 `SMART_BACKGROUND_REMOVAL_SPEC_v1.1.md`）
- 適用專案：智慧圖片去背與精確裁切工具（`bgtool`）
- 日期：2026-12-02

---

## 1. 分層架構與依賴邊界

```
GUI (src/bgtool/gui/)
  │  僅提交 JobRequest、接收進度與 JobResult；不直接呼叫模型或修改原始像素；
  │  嚴禁以 premultiplied Alpha 顯示緩衝區作為匯出來源
  ▼
Application Service / Job Manager (src/bgtool/services/)
  │  狀態管理、編輯歷史、取消協作、文件版本鎖定、批次佇列、品質報告
  ▼
Core Engine & Model Adapters (src/bgtool/core/ , src/bgtool/models/)
  │  背景分析、傳統/AI 分割、融合、Matting、多物件實例；完全不依賴 Qt (PySide6)
  ▼
Image I/O & Safe Storage (src/bgtool/io/)
     EXIF 方向正規化、SHA-256 保護、安全暫存寫入、整數半開裁切、無壓縮 8-bit RGBA PNG
```

### 已拍板的設計決策（v1.1 M0 確認）

1. **原始 RGB 保護範圍（第 2 節、T18）**：
   - 預設模式（`EdgeDecontaminationMode.OFF`）保留**方向正規化後來源 RGBA 的全部 RGB 像素完全不變**（包含輸出 `Alpha == 0` 的像素），僅改變 Alpha。
   - `ImageDocument` 在 `__post_init__` 將 `rgba` 與 `original_alpha` 設為 `writeable = False`，防止任何模組意外改寫原始像素。
2. **不支援／高位深／CMYK／動態輸入處理策略（第 10 節、T31）**：
   - 單張互動 GUI 模式：`UnsupportedFormatPolicy.ASK_USER`——對支援轉換者提供確認對話框並說明影響，預設拒絕；動態、多頁、RAW、SVG 等直接拒絕。
   - 批次無人值守模式：`UnsupportedFormatPolicy.REJECT`——不詢問即拒絕需要額外同意或未支援的檔案，標示失敗原因並繼續下一張，不彈窗阻塞、不靜默轉換。
3. **統一模型快取目錄（第 4.4 節）**：
   - 預設根目錄為 `%LOCALAPPDATA%/bgtool/models`，可透過 GUI／專案設定指定為絕對路徑（例如開發環境 `<workspace>/models_cache/`）；不得依賴目前工作目錄或套件預設家目錄（如 `~/.u2net`、`~/.cache`）。
   - 各後端共用同一根目錄並以獨立子目錄隔離：`rembg/`、`huggingface/`、`torch/`、`sam2/`，於後端初始化前以程序層級環境變數／顯式參數設定。
4. **記憶體控管、循序推論與程序回收策略（第 7、14.4 節）**：
   - 目標參考機為 16 GB RAM（無 GPU），程式及其 worker 合計峰值 RSS 工程目標控管於 **10 GB 內**（同時記錄系統可用 RAM 與程序 private bytes）。
   - 同一時間只允許一個高負載推論模型；多模型模式採「推論 A → 遮罩留存 CPU → 釋放 A → 載入 B」循序執行。若釋放後記憶體仍未回收，採獨立 worker process 退出回收，避免反覆切換殘留。
5. **執行環境與加速雙軌驗證（第 2、4.3 節）**：
   - 開發機配備 RTX 4060 Laptop GPU（CUDA），安裝 PyTorch CUDA 版本作為可選加速；所有核心功能、自動化測試與基準驗收均以 **CPU 推論**為必要基準並獨立驗證。

---

## 2. 多 Agent 協作與模組所有權（M1 起啟用）

`Carbon`、`Neon`、`Hydrogon` 為職責代號。主代理擔任 **Orchestrator**；M1 起透過 `define_subagent` / `invoke_subagent` 建立對應專責子 Agent，搭配獨立 Git 分支／worktree 開發（若工具隔離不可用則由 Orchestrator 嚴格依模組邊界循序執行）。嚴格遵守「**同一檔案同時僅一位 Agent 擁有寫入權**」：

| 角色（職責代號） | 責任範圍 | 獨佔寫入權限（Allowed Paths） | 禁止修改範圍 |
|---|---|---|---|
| **Orchestrator**（主代理） | 架構治理、契約維護、任務派工、跨模組審查與合併、Gate 驗收 | `src/bgtool/core/contracts.py`、`pyproject.toml`、`requirements-lock.txt`、`docs/` | 不直接混寫子 Agent 負責之實作檔，除非明確回收所有權 |
| **Carbon**（演算法與模型） | 背景分析、傳統去背、本地/雲端模型 Adapters、多模型融合、Matting、多物件分割 | `src/bgtool/core/`（除 `contracts.py`）、`src/bgtool/models/`、`tests/unit/test_core_*`、`tests/integration/test_models_*` | `src/bgtool/gui/`、`src/bgtool/io/`、`contracts.py` |
| **Neon**（GUI 與互動） | Qt 主視窗、棋盤格畫布、DPI/縮放座標映射、拖曳裁切、筆刷修正、物件清單 | `src/bgtool/gui/`、`tests/gui/` | `src/bgtool/core/`、`src/bgtool/models/`、`src/bgtool/io/` |
| **Hydrogon**（I/O、服務與交付） | 安全讀檔/存檔、裁切匯出、編輯歷史、批次佇列、取消、品質報告、虛擬環境交付腳本 | `src/bgtool/io/`、`src/bgtool/services/`、`scripts/`、`tests/unit/test_io_*`、`tests/unit/test_services_*`、`tests/integration/test_batch_*` | `src/bgtool/gui/`、`src/bgtool/models/`、`contracts.py` |

> Gate 狀態統一使用：`PASS` / `FAIL` / `BLOCKED` / `NOT RUN` / `N/A`（僅不適用的選用項）。缺附件、GT、硬體或權限不可標記為 `PASS`。

---

## 3. M0–M9 任務依賴圖

```
[M0: 架構、64-bit 環境、安全審查、CPU smoke test、contracts.py] <-- 當前階段（須使用者核准）
        │
        ▼
[M1: 安全 I/O + 精確裁切 + 基礎 PySide6 GUI]  (Hydrogon ∥ Neon)
        │
        ├──────────────────────────────┐
        ▼                              ▼
[M2: 傳統背景分析與純色去背]     [M3: 本地 AI Adapters (General/Lite/Anime/離線)]
  (Carbon)                         (Carbon)
        │                              │
        └──────────────┬───────────────┘
                       ▼
        [M4: 智慧混合策略 + BiRefNet-Matting] (Carbon + Neon 串接)
                       │
                       ▼
        [M5: 多物件分割 SAM 2 + 四種輸出模式] (Carbon + Hydrogon + Neon)
                       │
                       ▼
        [M6: 手動遮罩筆刷修正與非破壞編輯歷史] (Hydrogon + Neon)
                       │
                       ▼
        [M7: 批次佇列、取消、錯誤隔離、記憶體回收] (Hydrogon + Neon)
                       │
                       ├──────────────────────────────┐
                       ▼                              ▼
        [M8 (P2 選用): Grounding DINO / Gemini API]   │
          (Carbon，需使用者另行同意)                    │
                       │                              │
                       └──────────────┬───────────────┘
                                      ▼
        [M9: 全回歸測試、CPU/RAM 效能報告、Windows 虛擬環境交付] (All；EXE 為選用)
```
