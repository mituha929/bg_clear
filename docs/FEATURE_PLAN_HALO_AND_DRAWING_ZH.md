# 新功能設計與確認書：可調式去白邊 ＆ 圖片繪畫功能（規劃用於 v1.1.0）

> **文件狀態**：待使用者確認工作細節（確認前**不會**修改任何 `src/` 核心與介面程式碼）  
> **基準版本**：`v1.0.0`

---

## 一、為何去背完後旁邊仍有小白邊？這是「去背與保留圖片」的取捨嗎？

**是的，這同時是「技術物理限制」與「本專案刻意保留原圖不失真的設計取捨」。**

在原本的圖片（尤其白底 JPG / PNG 角色立繪）中，物件邊緣通常有 1–3 px 的**反鋸齒（Anti-aliasing）混合像素**：這些像素的 RGB 已經混入白色背景（例如深色鞋底或髮絲外緣像素的 RGB 偏亮，落在 `210–255`），同時半透明邊緣的 Alpha 值介於 `1–254` 之間。

目前 `v1.0.0` 程式行為（見 `src/bgtool/core/matting.py` 與 `src/bgtool/gui/image_canvas.py`）造成小白邊仍會出現的 3 個具體原因如下：

1. **預設關閉去色溢（`EdgeDecontaminationMode.OFF`）的原圖保護取捨**
   - 為確保「原圖 RGB 100% 不被修改」，預設不更動任何邊緣像素顏色。如果直接做激進的「全域去白／內縮」，雖然白邊會不見，但人物身上的**白色上衣、鞋頭白邊、眼白、高光髮絲**很容易一起被誤刪或變灰。
2. **現有 `decontaminate_semi_transparent_edges` 的覆蓋盲區**
   - 目前僅針對 `5 <= alpha <= 245` 的像素做單一強度的前景色估計替換（`fg_solid = alpha > 245`）。
   - 但 AI 模型（`birefnet-general` / `BiRefNet-matting`）常在貼邊處給出 `246–254`（仍帶有一圈微亮反鋸齒白邊）或外圍 `1–40` 的極淡透明霧邊，在深色背景下就會看成一圈白邊。
3. **預覽畫布與匯出脫節**
   - 目前 `decontaminate_semi_transparent_edges` 只在「匯出 PNG（`PngExporter`）」時才執行；右側 `ImageCanvas` 即時預覽畫面直接顯示原圖 RGB + Alpha 遮罩，因此使用者在介面上無法即時微調或看到去白邊後的效果。

---

## 二、功能一規劃：可調式去白邊（Edge Defringe / Choke）與即時預覽

為了在不破壞「預設 100% 保留原圖」原則下解決白邊問題，規劃新增**可調式、非破壞式**的去白邊後處理控制：

### 1. 預計新增的控制項（位於左側「分割與去背」面板）
- **邊緣去溢色模式**：保留現有 `OFF（保留原圖 RGB）` 與 `SEMI_TRANSPARENT_ONLY（半透明去色溢）`，預設仍為 `OFF`。
- **邊緣內縮（`edge_choke_px`：`0.0` – `3.0` px，預設 `0.0`）**：
  - 針對 Alpha 邊界做細微向內收縮（距離場 / 腐蝕羽化），直接削掉貼邊 1–2 px 的白底反鋸齒殘影。
- **低 Alpha 雜邊截斷（`alpha_cutoff`：`0` – `40`，預設 `0`）**：
  - 將低於門檻的極淡外圍霧邊直接歸零（`alpha = 0`），消除暗背景下的灰白光暈。
- **去溢色強度（`defringe_strength`：`0%` – `100%`，預設當開啟去色溢時為 `100%`）**：
  - 擴展至包含 `alpha` 介於 `246–254` 的貼邊亮色像素，以鄰近實心前景色彩取代白底混色，減少黑髮與深色鞋邊白邊。

### 2. 即時預覽與非破壞式架構
- **右側畫布即時預覽**：`ImageCanvas` 在預覽合成階段套用與匯出一致的去白邊／去色溢預覽緩衝區，滑桿調整時畫面即時反映（深色／淺色／棋盤格背景皆可驗證）。
- **原圖不可變保證**：`ImageDocument.rgba` 維持唯讀不變；所有參數皆為 `0 / OFF` 時，輸出與 `v1.0.0` 完全逐像素一致。

### 3. 預計修改檔案清單（功能一）
- `src/bgtool/core/contracts.py`：於 `OutputConfig` 擴充可調去白邊參數（預設為 `0` / `0.0`）。
- `src/bgtool/core/matting.py`：實作可調 `edge_choke_px`、`alpha_cutoff` 與改良版邊緣去色溢函式。
- `src/bgtool/io/exporter.py`：匯出時依 `OutputConfig` 套用一致的去白邊管線（單張與多物件匯出皆適用）。
- `src/bgtool/gui/segmentation_panel.py`、`src/bgtool/gui/image_canvas.py`、`src/bgtool/gui/main_window.py`：新增控制項與即時預覽連動。
- `tests/unit/` 與 `tests/gui/`：補齊邊緣縮減、數值預設不變性與預覽/匯出一致性測試。

---

## 三、功能二規劃：非破壞式圖片繪畫功能（Drawing Overlay Layer）

讓使用者能在目前圖片（原圖或去背後的圖）上直接繪製圖案、標記或修補，同時**絕不污染原始圖片 `ImageDocument.rgba` 與 Alpha 去背遮罩**。

### 1. 圖層隔離設計（Non-Destructive Architecture）
- 新增獨立的 **RGBA 繪畫覆蓋層（`DrawingLayerService`）**，與圖片同解析度（`H × W × 4` uint8 RGBA），獨立於 `ImageDocument.rgba` 與 `Alpha 遮罩` 之外。
- 畫面顯示與匯出順序（由底到頂）：
  1. 原圖 RGBA × 去背 Alpha 遮罩（可含去白邊處理）
  2. 繪畫覆蓋層（Alpha Porter-Duff `source-over` 疊加在上方）

### 2. 預計提供之繪畫工具與操作
- **互動模式切換**（整合進工具列 / 新增「繪畫工具」分頁或面板 `DrawingPanel`）：
  - **自由畫筆（Pen / Brush）**：平滑連續筆畫（點間線段插值，避免快速拖曳斷裂）。
  - **繪畫橡皮擦（Drawing Eraser）**：只擦除繪畫圖層上的筆跡，**絕對不會擦到原圖或破壞去背遮罩**。
  - **幾何圖形（可選，請確認是否需要）**：直線、空心／實心矩形、空心／實心圓形／橢圓。
- **筆刷屬性**：
  - **顏色選擇**：常用色票 + 系統調色盤（`QColorDialog`）。
  - **筆刷半徑**：`0.5` – `200.0 px`（步進單位 **`0.5 px`**，預設初始半徑 **`2.0 px`**；支援子像素抗鋸齒繪製以精準呈現 `0.5`–`2.0 px` 細筆觸）。
  - **不透明度（Opacity）**：`1%` – `100%`。
  - **筆刷硬度（Hardness）**：硬邊 / 柔邊抗鋸齒。
- **圖層與歷史控制**：
  - 獨立的 **復原（Undo）／重做（Redo）**（以最小變更包圍盒 Patch 儲存，避免高解析度圖記憶體暴增）。
  - **顯示／隱藏繪畫圖層** 核取方塊、**清空繪畫圖層** 按鈕。
  - **匯出合併選項**：「匯出 PNG 時合併繪畫圖層」（預設開啟；仍保持無壓縮 `compress_level=0` RGBA PNG 輸出，原檔零修改）。

### 3. 預計修改檔案清單（功能二）
- `src/bgtool/core/drawing.py`：純資料結構與像素級筆畫／線段／幾何圖形／橡皮擦／Porter-Duff `source-over` 合成演算法。
- `src/bgtool/services/drawing_layer.py`：無 Qt 的繪畫圖層與 Patch Undo/Redo 服務。
- `src/bgtool/gui/drawing_panel.py`：右側或左側停靠面板（工具切換、顏色、大小、透明度、硬度、顯示/清空/Undo/Redo）。
- `src/bgtool/gui/image_canvas.py`：新增 `draw_pen` / `draw_eraser`（及確認後之幾何圖形）滑鼠拖曳互動、筆刷圓圈游標與即時疊加預覽。
- `src/bgtool/gui/main_window.py`、`src/bgtool/io/exporter.py`：快捷鍵、切換圖片時重置或提示、匯出合併合成。
- `tests/unit/` 與 `tests/gui/`：筆畫插值、橡皮擦不影響原圖/Alpha、Undo/Redo Patch 與匯出合併測試。

---

## 四、開始實作前，請您確認以下 3 項細節

1. **繪畫功能範圍**：
   - 您希望第一版繪畫功能先包含「**自由畫筆、繪畫橡皮擦、顏色、粗細、透明度、硬度、復原/重做**」，還是也希望同時加上「**直線／矩形／圓形**」或「**文字輸入工具**」？
2. **繪畫範圍與去背透明區**：
   - 當圖片已經去背（周圍為透明）時，您希望畫筆「**可以在整張畫布包含透明區自由畫圖**」（建議），還是「僅限畫在未去背的主體物件範圍內」？
   - 匯出時是否預設將繪畫圖層一起合併輸出到 PNG？
3. **去白邊預設值**：
   - 新增的「邊緣內縮（`edge_choke_px`）」與「低 Alpha 雜邊截斷（`alpha_cutoff`）」預設皆設為 `0`（完全保留原圖），有白邊時再手動往右拉動滑桿並即時在右側預覽效果，這樣的設計您是否接受？
