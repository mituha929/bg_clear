# 模型清單、官方來源、安全審查與統一快取規範（M0）

- 版本：v1.1（M0 實測與鎖定紀錄）
- 核對日期：2026-12-02 / 2026-12-03
- 預設統一快取根目錄：`%LOCALAPPDATA%/bgtool/models`（可設定為絕對路徑；開發驗證環境使用 `<workspace>/models_cache/`，權重不入 Git）

---

## 1. 統一模型快取與環境變數驗證（第 4.4 節）

已實測確認鎖定套件版本之快取控制機制，各後端共用同一根目錄並以獨立子目錄隔離：

| 子目錄 | 對應後端 | 控制方式（M0 實測確認） | 備註 |
|---|---|---|---|
| `<root>/rembg/` | `rembg==2.0.69` | `U2NET_HOME` 環境變數（啟動 session 前設定） | 經檢視 `.venv/Lib/site-packages/rembg/sessions/base.py` 第 74–80 行確認實際讀取 `U2NET_HOME`（非 `REMBG_HOME`）；已驗證 `BaseSession.u2net_home()` 回傳指定路徑且 `~/.u2net` 未建立 |
| `<root>/huggingface/` | `huggingface-hub==2.5.0`、`transformers==5.25.0` | `HF_HOME` + 顯式 `local_dir` | 已驗證實測檔案均落於 `models_cache/huggingface/`，系統預設 `~/.cache/huggingface` 無任何權重 |
| `<root>/torch/` | `torch==2.6.0+cu124` | `TORCH_HOME` + 顯式本地路徑 | 統一收斂 Torch Hub 快取 |
| `<root>/sam2/` | `SAM-2==1.0` | 顯式傳入本地 checkpoint 絕對路徑 | 已驗證 `sam2.1_hiera_tiny.pt` 置於 `models_cache/sam2/` |

---

## 2. 預訓練模型盤點與 M0 驗證紀錄

| 模型 / 識別名稱 | 優先級 | 後端與鎖定套件 | 官方來源 URL | 鎖定 Revision / 版本 | 檔案大小與 SHA-256 | 授權 | M0 狀態 |
|---|---|---|---|---|---|---|---|
| `birefnet-general` | P0/P1 必要 | `rembg==2.0.69` + `onnxruntime==1.32.0` | https://github.com/ZhengPeng7/BiRefNet <br> https://github.com/danielgatis/rembg | `v0.0.0` (`BiRefNet-general-epoch_244.onnx`) | `972,666,916` bytes <br> MD5: `7a35a0141cbbc80de11d9c9a28f52697` <br> SHA-256: `58f621f00f5d756097615970a88a791584600dcf7c45b18a0a6267535a1ebd3c` | MIT | **PASS（M3 離線 CPU 推論與釋放驗證完成）** |
| `birefnet-general-lite` | P0/P1 必要 | `rembg==2.0.69` + `onnxruntime==1.32.0` | 同上 | `v0.0.0` (`BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx`) | `224,005,088` bytes <br> MD5: `4fab47adc4ff364be1713e97b7e66334` <br> SHA-256: `5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333` | MIT | **PASS（M3 離線 CPU 推論與釋放驗證完成）** |
| `isnet-anime` | P0/P1 必要 | `rembg==2.0.69` + `onnxruntime==1.32.0` | https://github.com/SkyTNT/anime-segmentation | `v0.0.0` (`isnet-anime.onnx`) | `176,069,933` bytes <br> MD5: `6f184e756bb3bd901c8849220a83e38e` <br> SHA-256: `f15622d853e8260172812b657053460e20806f04b9e05147d49af7bed31a6e99` | Apache 2.0 / MIT | **PASS（M3 離線 CPU 推論與釋放驗證完成）** |
| `u2net` | 選用備援 | `rembg==2.0.69` + `onnxruntime==1.32.0` | https://github.com/xuebinqin/U-2-Net | `v0.0.0` (`u2net.onnx`) | `175,997,641` bytes <br> MD5: `60024c5c889badc19c04ad937298a77b` <br> SHA-256: `8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491` | Apache 2.0 | **已快取並通過 MD5/SHA-256 核驗（備援）** |
| `ZhengPeng7/BiRefNet-matting` | P1 高品質必要 | 本地已審查定義 + `safetensors==0.8.0` + `torch==2.6.0+cu124` | https://huggingface.co/ZhengPeng7/BiRefNet-matting | `eccde0a8cbdce7ac5fecfeb06340fe7b949e85d9` | `model.safetensors`: `884,878,856` bytes <br> SHA-256: `a9875de5b1e6c8eb5fdaa8c727a82927ce442cdc87ba3abee6a77e6fa46c25bb` | MIT | **PASS（安全審查 + CPU FP32 smoke test 完成）** |
| `ZhengPeng7/BiRefNet_HR-matting` | 選用 | PyTorch 獨立 adapter | https://huggingface.co/ZhengPeng7/BiRefNet_HR-matting | M4 依資源實測決定 | M4 記錄 | MIT | 選用（待 M4） |
| `sam2.1_hiera_tiny` | P0/P1 多物件必要 | `SAM-2==1.0`（`SAM2_BUILD_CUDA=0`）+ `torch==2.6.0+cu124` | https://github.com/facebookresearch/sam2 | `sam2` commit `2b90b9f5ceec907a1c18123530e92e794ad901a4` <br> `configs/sam2.1/sam2.1_hiera_t.yaml` | `sam2.1_hiera_tiny.pt`: `156,008,466` bytes <br> SHA-256: `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69` | Apache 2.0 | **PASS（CPU FP32 點/框/自動遮罩 smoke test 完成）** |
| `Grounding DINO` | P2 選用（M8） | `transformers==5.25.0`（`AutoModelForZeroShotObjectDetection`，本地離線無 `trust_remote_code`） | https://huggingface.co/IDEA-Research/grounding-dino-tiny <br> https://github.com/IDEA-Research/GroundingDINO | `a2bb814dd30d776dcf7e30523b00659f4f141c71` | `model.safetensors`: `689,359,096` bytes <br> SHA-256: `1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3` | Apache 2.0 | **PASS（M8 離線 CPU FP32 子行程 + SAM 2.1 串接實測完成）** |
| `Gemini API` | P2 選用（M8） | `google-genai==3.6.1` | https://ai.google.dev/gemini-api/docs/image-understanding | 使用者執行期金鑰 + 當次同意 | 雲端 API（預設嚴格關閉） | 商業 API 條款 | **PASS（M8 `T28` 預設關閉、上傳同意確認與金鑰遮罩防護欄驗證完成）** |

---

## 3. `ZhengPeng7/BiRefNet-matting` 離線原始碼安全審查紀錄（第 4.3 節）

- **審查範圍**：commit `eccde0a8cbdce7ac5fecfeb06340fe7b949e85d9` 之全部程式碼與設定檔（未啟用 `trust_remote_code=True` 執行遠端下載）。
- **審查人**：Orchestrator
- **各檔案雜湊與審查結果**：

| 檔案 | 大小 (bytes) | SHA-256 | 審查結論 |
|---|---:|---|---|
| `BiRefNet_config.py` | `298` | `e7b8c2a74f6cea6a59553d517f71d47f2c1d90e670a13416af17c25fe2f3dc52` | 安全：純 `PretrainedConfig` 子類，`bb_pretrained=False` |
| `config.json` | `413` | `b2b235983b80fbff325976ca517bb7eda25e915b84a97b150eca41266cf8a13b` | 安全：設定 `"bb_pretrained": false` |
| `birefnet.py` | `92134` | `2a45b4e0ece72d7c4212bca1a988e7d7e52bfe9f98ec59c58b8809c8a8b7a831` | 安全（條件限制）：無 `subprocess`/`socket`/`requests`/`urllib`/`open()`；`torch.load` 僅在 `bb_pretrained=True` 時觸發（已固定設為 `False`）；`eval()` 僅解析內部常數類別名稱；搭配 `model.safetensors` 非 pickle 格式載入 |
| `handler.py` | `4707` | `43319b954403f90a8824a162c59018134750964a70d2f981668525bce9b3ed38` | **不使用**：HF Inference Endpoint 範例檔（含 `requests.get` 與 `trust_remote_code=True`），不納入本專案匯入路徑 |
| `README.md` | `4724` | `e43576e298fcfd143239f7c1dc080e1d03f4eef5e78156da4f0466d93f2c45a1` | 確認 `license: mit` |
| `requirements.txt` | `149` | `bdfdd83a090d31a2acf64f7350653fa63cd8b5d9d6e0ff3e135bea7ce3786341` | 參考依賴清單 |

- **執行政策**：實作時嚴禁呼叫追蹤 `main` 的遠端 `trust_remote_code=True`；僅能載入經 SHA-256 驗證之本地審查快照與 `model.safetensors`。

---

## 4. `SAM 2` Windows CPU (`SAM2_BUILD_CUDA=0`) 行為紀錄（第 4.3 節）

- 使用程序層級 `$env:SAM2_BUILD_CUDA="0"`（未改系統環境變數）從 `https://github.com/facebookresearch/sam2.git` commit `2b90b9f5ceec907a1c18123530e92e794ad901a4` 編譯安裝純 Python wheel 成功。
- `SAM2ImagePredictor`（點選/框選）與 `SAM2AutomaticMaskGenerator`（預設 `min_mask_region_area=0`）在 CPU FP32 可正常產出遮罩且無警告。
- **缺少 `_C` extension 差異實測**：當 `SAM2AutomaticMaskGenerator(..., min_mask_region_area=100)` 時，`sam2` 會發出 `UserWarning: cannot import name '_C' from 'sam2' ... Skipping the post-processing step`，略過其內建連通域小孔填補後處理。M5 實作時應將 `min_mask_region_area=0`，改於 `bgtool` CPU 後處理中以 `cv2.connectedComponentsWithStats` 實作等效且可控的小區域過濾。
