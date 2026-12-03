# 第三方套件與預訓練模型授權清單（Third-Party Licenses）

本文件彙整 [`requirements-lock.txt`](../requirements-lock.txt) 中鎖定之全部 Python 套件，以及 [`MODEL_REGISTRY_AND_LICENSES.md`](MODEL_REGISTRY_AND_LICENSES.md) 與 `models_cache/manifest.json` 中登記之全部預訓練模型／雲端 API 授權與來源資訊。

---

## 1. 預訓練模型與雲端服務清單

| 模型識別碼 / 名稱 | 後端與套件版本 | 官方來源 URL | 鎖定 Revision / 版本 | SHA-256 | 授權（License） |
|---|---|---|---|---|---|
| `birefnet-general` | `rembg==2.0.69` + `onnxruntime==1.32.0` | https://github.com/ZhengPeng7/BiRefNet <br> https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx | `v0.0.0` (`BiRefNet-general-epoch_244.onnx`) | `58f621f00f5d756097615970a88a791584600dcf7c45b18a0a6267535a1ebd3c` | MIT |
| `birefnet-general-lite` | `rembg==2.0.69` + `onnxruntime==1.32.0` | https://github.com/ZhengPeng7/BiRefNet <br> https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx | `v0.0.0` (`BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx`) | `5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333` | MIT |
| `isnet-anime` | `rembg==2.0.69` + `onnxruntime==1.32.0` | https://github.com/SkyTNT/anime-segmentation <br> https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-anime.onnx | `v0.0.0` (`isnet-anime.onnx`) | `f15622d853e8260172812b657053460e20806f04b9e05147d49af7bed31a6e99` | Apache 2.0 / MIT |
| `u2net` | `rembg==2.0.69` + `onnxruntime==1.32.0` | https://github.com/xuebinqin/U-2-Net <br> https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx | `v0.0.0` (`u2net.onnx`) | `8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491` | Apache 2.0 |
| `ZhengPeng7/BiRefNet-matting` | `torch==2.6.0+cu124` + `safetensors==0.8.0`（本地已審查快照） | https://huggingface.co/ZhengPeng7/BiRefNet-matting | `eccde0a8cbdce7ac5fecfeb06340fe7b949e85d9` | `a9875de5b1e6c8eb5fdaa8c727a82927ce442cdc87ba3abee6a77e6fa46c25bb` | MIT |
| `sam2.1_hiera_tiny` | `SAM-2==1.0` + `torch==2.6.0+cu124` | https://github.com/facebookresearch/sam2 <br> https://huggingface.co/facebook/sam2.1-hiera-tiny | `2b90b9f5ceec907a1c18123530e92e794ad901a4` | `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69` | Apache 2.0 |
| `IDEA-Research/grounding-dino-tiny` | `transformers==5.25.0`（純 PyTorch 本地離線） | https://huggingface.co/IDEA-Research/grounding-dino-tiny <br> https://github.com/IDEA-Research/GroundingDINO | `a2bb814dd30d776dcf7e30523b00659f4f141c71` | `1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3` | Apache 2.0 |
| `Gemini API`（選用雲端輔助） | `google-genai==3.6.1` | https://ai.google.dev/gemini-api/docs/image-understanding | `gemini-2.5-flash`（預設關閉，執行期金鑰） | N/A（雲端 API） | Google APIs 商業條款（Proprietary API） |

---

## 2. 鎖定 Python 套件授權清單（對應 `requirements-lock.txt`）

以下依字母順序列出專案鎖定之 98 個第三方 Python 套件（不含可編輯本體套件 `bgtool==0.1.0`）：

| 套件名稱 | 鎖定版本 | 授權（License） | 官方來源 URL |
|---|---|---|---|
| `annotated-doc` | `0.0.7` | MIT | https://github.com/fastapi/annotated-doc |
| `annotated-types` | `0.8.0` | MIT | https://github.com/annotated-types/annotated-types |
| `antlr4-python3-runtime` | `4.9.3` | BSD-3-Clause | http://www.antlr.org |
| `anyio` | `4.16.0` | MIT | https://anyio.readthedocs.io/en/latest/ |
| `attrs` | `26.1.0` | MIT | https://www.attrs.org/ |
| `certifi` | `2026.11.20` | MPL-2.0 | https://github.com/certifi/python-certifi |
| `cffi` | `2.1.1` | MIT-0 | https://cffi.readthedocs.io/ |
| `charset-normalizer` | `3.5.3` | MIT | https://github.com/jawah/charset_normalizer |
| `click` | `8.5.1` | BSD-3-Clause | https://click.palletsprojects.com/ |
| `colorama` | `0.4.6` | BSD-3-Clause | https://github.com/tartley/colorama |
| `cryptography` | `51.0.0` | Apache-2.0 OR BSD-3-Clause | https://cryptography.io/ |
| `distro` | `1.9.0` | Apache-2.0 | https://github.com/python-distro/distro |
| `einops` | `0.8.2` | MIT | https://github.com/arogozhnikov/einops |
| `filelock` | `4.2.4` | MIT | https://py-filelock.readthedocs.io |
| `flatbuffers` | `25.12.19` | Apache-2.0 | https://google.github.io/flatbuffers/ |
| `fsspec` | `2026.9.0` | BSD-3-Clause | https://filesystem-spec.readthedocs.io/ |
| `google-auth` | `2.63.1` | Apache-2.0 | https://github.com/googleapis/google-auth-library-python |
| `google-genai` | `3.6.1` | Apache-2.0 | https://github.com/googleapis/python-genai |
| `h11` | `0.16.0` | MIT | https://github.com/python-hyper/h11 |
| `hf-xet` | `1.8.0` | Apache-2.0 | https://huggingface.co/docs/hub/xet/index |
| `httpcore2` | `2.17.0` | BSD-3-Clause | https://github.com/pydantic/httpx2 |
| `httpx2` | `2.17.0` | BSD-3-Clause | https://github.com/pydantic/httpx2 |
| `huggingface_hub` | `2.5.0` | Apache-2.0 | https://github.com/huggingface/huggingface_hub |
| `hydra-core` | `1.3.8` | MIT | https://github.com/hydra-ecosystem/hydra |
| `idna` | `3.20` | BSD-3-Clause | https://github.com/kjd/idna |
| `ImageIO` | `2.38.2` | BSD-2-Clause | https://github.com/imageio/imageio |
| `iniconfig` | `2.3.1` | MIT | https://github.com/pytest-dev/iniconfig |
| `iopath` | `0.1.10` | MIT | https://github.com/facebookresearch/iopath |
| `Jinja2` | `3.1.6` | BSD-3-Clause | https://jinja.palletsprojects.com/ |
| `jsonschema` | `4.26.0` | MIT | https://github.com/python-jsonschema/jsonschema |
| `jsonschema-specifications` | `2025.9.1` | MIT | https://jsonschema-specifications.readthedocs.io/ |
| `kernels` | `0.19.1` | Apache-2.0 | https://github.com/huggingface/kernels |
| `kornia` | `0.9.2` | Apache-2.0 | https://github.com/kornia/kornia |
| `kornia_rs` | `0.2.0` | Apache-2.0 | http://kornia.org |
| `lazy-loader` | `0.6` | BSD-3-Clause | https://scientific-python.org/specs/spec-0001/ |
| `llvmlite` | `0.50.0` | BSD-2-Clause | http://llvmlite.readthedocs.io |
| `markdown-it-py` | `4.3.0` | MIT | https://markdown-it-py.readthedocs.io |
| `MarkupSafe` | `3.0.3` | BSD-3-Clause | https://palletsprojects.com/p/markupsafe/ |
| `mdurl` | `0.1.2` | MIT | https://github.com/executablebooks/mdurl |
| `mpmath` | `1.3.0` | BSD-3-Clause | http://mpmath.org/ |
| `networkx` | `3.6.1` | BSD-3-Clause | https://networkx.org/ |
| `numba` | `0.68.1` | BSD-2-Clause | https://numba.pydata.org |
| `numpy` | `2.2.6` | BSD-3-Clause | https://numpy.org |
| `omegaconf` | `2.3.1` | BSD-3-Clause | https://github.com/omry/omegaconf |
| `onnxruntime` | `1.32.0` | MIT | https://onnxruntime.ai |
| `opencv-python-headless` | `5.1.0.95` | Apache-2.0 | https://github.com/opencv/opencv-python |
| `packaging` | `26.4` | Apache-2.0 OR BSD-2-Clause | https://packaging.pypa.io/ |
| `pillow` | `13.0.0` | MIT-CMU | https://pillow.readthedocs.io/ |
| `platformdirs` | `4.14.9` | MIT | https://platformdirs.readthedocs.io/ |
| `pluggy` | `1.7.0` | MIT | https://github.com/pytest-dev/pluggy |
| `pooch` | `1.9.0` | BSD-3-Clause | https://www.fatiando.org/pooch |
| `portalocker` | `4.4.2` | BSD-3-Clause | https://github.com/wolph/portalocker/ |
| `protobuf` | `7.36.2` | BSD-3-Clause | https://developers.google.com/protocol-buffers/ |
| `psutil` | `7.2.2` | BSD-3-Clause | https://github.com/giampaolo/psutil |
| `pyasn1` | `0.6.5` | BSD-2-Clause | https://github.com/pyasn1/pyasn1 |
| `pyasn1_modules` | `0.4.2` | BSD-2-Clause | https://github.com/pyasn1/pyasn1-modules |
| `pycparser` | `3.12` | BSD-3-Clause | https://github.com/eliben/pycparser |
| `pydantic` | `2.14.4` | MIT | https://github.com/pydantic/pydantic |
| `pydantic_core` | `2.50.5` | MIT | https://github.com/pydantic/pydantic |
| `Pygments` | `2.21.0` | BSD-2-Clause | https://pygments.org |
| `PyMatting` | `1.1.16` | MIT | https://pymatting.github.io |
| `PySide6` | `6.12.1` | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | https://pyside.org |
| `PySide6_Addons` | `6.12.1` | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | https://pyside.org |
| `PySide6_Essentials` | `6.12.1` | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | https://pyside.org |
| `PySide6_Pdf` | `6.12.1.140` | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | https://pyside.org |
| `PySide6_WebEngine` | `6.12.1.140` | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | https://pyside.org |
| `pytest` | `9.2.0` | MIT | https://docs.pytest.org/ |
| `pytest-qt` | `4.5.0` | MIT | https://github.com/pytest-dev/pytest-qt |
| `PyYAML` | `6.0.4` | MIT | https://pyyaml.org/ |
| `referencing` | `0.37.0` | MIT | https://referencing.readthedocs.io/ |
| `regex` | `2026.11.30` | Apache-2.0 AND CNRI-Python | https://github.com/mrabarnett/mrab-regex |
| `rembg` | `2.0.69` | MIT | https://github.com/danielgatis/rembg |
| `requests` | `2.34.2` | Apache-2.0 | https://requests.readthedocs.io |
| `rich` | `15.0.0` | MIT | https://rich.readthedocs.io/ |
| `rpds-py` | `2026.9.1` | MIT | https://rpds.readthedocs.io/ |
| `safetensors` | `0.8.0` | Apache-2.0 | https://github.com/huggingface/safetensors |
| `SAM-2` | `1.0` (`2b90b9f5ceec907a1c18123530e92e794ad901a4`) | Apache-2.0 | https://github.com/facebookresearch/sam2 |
| `scikit-image` | `0.26.0` | BSD-3-Clause | https://scikit-image.org |
| `scipy` | `1.17.1` | BSD-3-Clause | https://scipy.org/ |
| `shellingham` | `1.5.4` | ISC | https://github.com/sarugaku/shellingham |
| `shiboken6` | `6.12.1` | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | https://pyside.org |
| `sniffio` | `1.3.1` | MIT OR Apache-2.0 | https://github.com/python-trio/sniffio |
| `sympy` | `1.13.1` | BSD-3-Clause | https://sympy.org |
| `tenacity` | `9.1.4` | Apache-2.0 | https://github.com/jd/tenacity |
| `tifffile` | `2026.3.3` | BSD-3-Clause | https://www.cgohlke.com |
| `timm` | `1.0.31` | Apache-2.0 | https://github.com/huggingface/pytorch-image-models |
| `tokenizers` | `0.23.3` | Apache-2.0 | https://github.com/huggingface/tokenizers |
| `tomlkit` | `0.15.3` | MIT | https://github.com/python-poetry/tomlkit |
| `torch` | `2.6.0+cu124` | BSD-3-Clause | https://pytorch.org/ |
| `torchvision` | `0.21.0+cu124` | BSD-3-Clause | https://github.com/pytorch/vision |
| `tqdm` | `4.70.1` | MPL-2.0 AND MIT | https://tqdm.github.io |
| `transformers` | `5.25.0` | Apache-2.0 | https://github.com/huggingface/transformers |
| `truststore` | `0.10.5` | MIT | https://truststore.readthedocs.io |
| `typer` | `0.29.3` | MIT | https://github.com/fastapi/typer |
| `typing-inspection` | `0.4.5` | MIT | https://github.com/pydantic/typing-inspection |
| `typing_extensions` | `4.16.0` | PSF-2.0 | https://github.com/python/typing_extensions |
| `urllib3` | `2.8.0` | MIT | https://github.com/urllib3/urllib3 |
| `websockets` | `17.4` | BSD-3-Clause | https://github.com/python-websockets/websockets |

> **LGPL-3.0 動態連結備註**：本專案透過標準 PyPI 動態相依套件引入 `PySide6`／`shiboken6`（LGPL-3.0-only），未對 Qt／PySide6 進行靜態連結或修改其原始碼。
