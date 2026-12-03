# bgtool 安裝與離線模型配置指南（Windows）

本文件說明如何在 Windows 10/11 64-bit 環境從零建置可重現的 `bgtool` 執行環境、設定統一離線模型快取，以及常見疑難排解。

---

## 1. 系統需求與 Python 版本注意

- **作業系統**：Windows 10 / Windows 11（64-bit）
- **Python 版本**：**必須使用 64-bit Python 3.11.x**（例如官方 `Python 3.11.7` amd64）
- **硬體參考目標**：
  - **CPU-only 環境**：AMD Ryzen 7 255 / 16 GB RAM（專案採用單模型互斥載入與批次逐張卸載，離線 `birefnet-general-lite` CPU 序列批次實測峰值 RSS 約 7.5 GB，低於 10 GB 安全上限）
  - **GPU 加速環境**：支援 CUDA 12.4 之 NVIDIA GPU（使用 PyTorch `2.6.0+cu124`）

> **重要警告（32-bit Python PATH 陷阱）**：
> 若系統 `PATH` 同時存在 32-bit Python（例如 `Python311-32`），`PySide6`、`onnxruntime` 與 `torch` 將無法正常安裝或執行。
> 本專案提供的 [`scripts/setup_venv_windows.ps1`](../scripts/setup_venv_windows.ps1) 會以 `struct.calcsize("P") * 8 == 64` 與 `sys.version_info[:2] == (3, 11)` 嚴格檢查並**明確拒絕 32-bit Python**；亦可透過 `-PythonExe` 直接指定 64-bit `python.exe` 路徑。

---

## 2. 一鍵建置虛擬環境（`.venv`）

於專案根目錄開啟 PowerShell：

### 2.1 CPU-only 安裝（無 NVIDIA GPU）

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_venv_windows.ps1 -CpuOnly
```

### 2.2 CUDA 12.4 安裝（含選用 P2 `google-genai`）

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_venv_windows.ps1 -IncludeOptionalP2
```

### 2.3 指定特定 64-bit Python 3.11 執行檔

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_venv_windows.ps1 -CpuOnly -PythonExe "C:\Users\<user>\AppData\Local\Programs\Python\Python311\python.exe"
```

### 2.4 建置腳本執行內容與 `SAM2_BUILD_CUDA=0`

1. 自動定位 64-bit Python 3.11 並建立 `.venv`。
2. 升級 `pip`、`setuptools`、`wheel`。
3. 依 `-CpuOnly` 旗標安裝 `torch==2.6.0` / `torchvision==0.21.0`（`whl/cpu` 或 `whl/cu124`）。
4. 安裝 [`requirements-lock.txt`](../requirements-lock.txt) 鎖定版之 GUI、影像 I/O 與 AI 核心相依套件。
5. 設定**程序層級** `$env:SAM2_BUILD_CUDA = "0"`（不更動系統全域環境變數），以 `--no-build-isolation` 安裝鎖定 commit `2b90b9f5ceec907a1c18123530e92e794ad901a4` 之 `SAM-2` 純 Python wheel，避免 Windows 缺少 `nvcc` 編譯失敗。
6. 執行 `pip install --no-build-isolation --no-deps -e .`、`pip check` 與 [`scripts/verify_clean_startup.py`](../scripts/verify_clean_startup.py)。

---

## 3. 統一模型快取架構（Unified Model Cache）

所有模型權重皆集中管理於單一快取根目錄，避免散落於 `%USERPROFILE%\.u2net` 或 `%USERPROFILE%\.cache`：

- **預設位置**：`%LOCALAPPDATA%\bgtool\models`
- **環境變數覆寫**：設定 `BGTOOL_MODELS_DIR` 為絕對路徑（例如 `<repo>\models_cache`）。
  - 使用 [`scripts/run_bgtool.bat`](../scripts/run_bgtool.bat) 啟動時，若未設定 `BGTOOL_MODELS_DIR` 且專案根目錄存在 `models_cache\`，會自動指向該目錄。

快取子目錄結構如下：

| 子目錄 | 對應後端 | 行程環境變數 |
|---|---|---|
| `<root>/rembg/` | `rembg==2.0.69`（`birefnet-general`、`birefnet-general-lite`、`isnet-anime`、`u2net`） | `U2NET_HOME` |
| `<root>/huggingface/` | `huggingface_hub==2.5.0`、`transformers==5.25.0`（`grounding-dino-tiny`、`BiRefNet-matting`） | `HF_HOME` |
| `<root>/torch/` | `torch==2.6.0` | `TORCH_HOME` |
| `<root>/sam2/` | `SAM-2==1.0`（`sam2.1_hiera_tiny.pt`） | 本地路徑顯式傳入 |

`ModelCacheManager.apply_process_env()` 會在載入模型前統一寫入上述環境變數，且所有記錄皆登記於 `<root>/manifest.json`。

---

## 4. 離線匯入與 SHA-256 校驗

若目標機器無網路連線或需預先部署權重，可使用 `ModelCacheManager.import_local_weight(...)` 匯入本地權重檔並於匯入時強制校驗 SHA-256 / MD5：

```python
from pathlib import Path
from bgtool.models.cache_manager import ModelCacheManager

cm = ModelCacheManager()  # 讀取 BGTOOL_MODELS_DIR 或 %LOCALAPPDATA%/bgtool/models

# 範例 1：匯入 SAM 2.1 Hiera Tiny
cm.import_local_weight(
    model_id="sam2.1-hiera-tiny",
    src_path=Path(r"D:\weights\sam2.1_hiera_tiny.pt"),
    backend="sam2",
    target_rel_path="sam2/sam2.1_hiera_tiny.pt",
    source_url="https://github.com/facebookresearch/sam2",
    revision="2b90b9f5ceec907a1c18123530e92e794ad901a4",
    license_name="Apache 2.0",
    expected_sha256="7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69",
)
```

### 已審查 / 鎖定模型 SHA-256 對照表

| 模型識別碼 | 相對快取路徑 | 鎖定 Revision | SHA-256（小寫十六進位） |
|---|---|---|---|
| `birefnet-general` | `rembg/birefnet-general.onnx` | `v0.0.0` | `58f621f00f5d756097615970a88a791584600dcf7c45b18a0a6267535a1ebd3c` |
| `birefnet-general-lite` | `rembg/birefnet-general-lite.onnx` | `v0.0.0` | `5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333` |
| `isnet-anime` | `rembg/isnet-anime.onnx` | `v0.0.0` | `f15622d853e8260172812b657053460e20806f04b9e05147d49af7bed31a6e99` |
| `u2net` | `rembg/u2net.onnx` | `v0.0.0` | `8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491` |
| `birefnet-matting` | `huggingface/birefnet_matting/model.safetensors` | `eccde0a8cbdce7ac5fecfeb06340fe7b949e85d9` | `a9875de5b1e6c8eb5fdaa8c727a82927ce442cdc87ba3abee6a77e6fa46c25bb` |
| `sam2.1-hiera-tiny` | `sam2/sam2.1_hiera_tiny.pt` | `2b90b9f5ceec907a1c18123530e92e794ad901a4` | `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69` |
| `grounding-dino-tiny` | `huggingface/grounding_dino_tiny/model.safetensors` | `a2bb814dd30d776dcf7e30523b00659f4f141c71` | `1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3` |

> **安全政策**：`ZhengPeng7/BiRefNet-matting` 採用本地已審查之靜態快照（`"bb_pretrained": false`，不載入 `handler.py`，亦不允許 `trust_remote_code=True`），詳細逐檔雜湊紀錄請參閱 [模型清單與安全審查紀錄](MODEL_REGISTRY_AND_LICENSES.md)。

---

## 5. 啟動與健康檢查

建置完成後，可隨時透過無頭指令驗證執行環境、延遲載入（啟動視窗時不預先載入 `torch`／`rembg`／`sam2`／`transformers`）與快取路徑隔離：

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
.\.venv\Scripts\python.exe scripts\verify_clean_startup.py
.\.venv\Scripts\python.exe -m pip check
```

預期輸出 JSON 中 `"ok": true`、`"is_64bit": true`、`"heavy_ai_imported_at_init": false` 與 `"env_isolated": true`。

---

## 6. 常見問題排除（Troubleshooting）

1. **`opencv-python-headless` 與 `opencv-python` 衝突**：
   - 本專案 GUI 使用 `PySide6`（Qt 6），不應安裝含 HighGUI 的 `opencv-python`（可能引入 Qt plugin / DLL 衝突）。
   - 若不慎安裝了 `opencv-python`，請執行：
     ```powershell
     .\.venv\Scripts\python.exe -m pip uninstall -y opencv-python opencv-contrib-python
     .\.venv\Scripts\python.exe -m pip install --force-reinstall opencv-python-headless==5.1.0.95
     ```
2. **SAM 2 安裝時出現 CUDA / `nvcc` 編譯錯誤**：
   - 請確認安裝 `SAM-2` 前於同一 PowerShell 工作階段設定 `$env:SAM2_BUILD_CUDA = "0"` 並加上 `--no-build-isolation`。
   - 執行 `SAM2AutomaticMaskGenerator` 若見到缺少 `_C` extension 提示屬預期行為，本專案已在 CPU 後處理改以 OpenCV `cv2.connectedComponentsWithStats` 實作等價小區域過濾（`min_mask_region_area=0`）。
3. **執行期誤抓到 32-bit Python**：
   - 請檢查 `where.exe python` 或執行 `.\.venv\Scripts\python.exe -c "import struct; print(struct.calcsize('P')*8)"`，結果必須為 `64`。
4. **離線環境提示缺少模型權重（`ModelNotAvailableError`）**：
   - 確認 `BGTOOL_MODELS_DIR` 指向正確的快取目錄，且對應檔案與 SHA-256 符合上表。
