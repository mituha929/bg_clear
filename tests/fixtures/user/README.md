# User Acceptance Fixtures

請將以下三個原始驗收參考檔案放置於本資料夾（`tests/fixtures/user/`）：

| 檔名 | 預期位元組數 | 預期 SHA-256（檔案位元組） | 備註 |
|---|---:|---|---|
| `YC-B01.webp` | `63654` | `4f827c88b6f2d7ff5ccc0895c101cccb9761d04b138abe4b860be028ddeb9f19` | `1649 × 2048` 胸上立繪 |
| `YC-F01.webp` | `43820` | `bc190ae82bfb8fb478d2a6ceadf185d500656e9198b156149114629d47ced676` | `1373 × 2048` 全身立繪 |
| `test.HTML` | `10454` | `373f158f14026c4533d7b87c132efb36b19f65b31ecd99bbd56d2260a5b59708` | 原始裁切參考工具 |

> 注意：
> - 不可使用聊天預覽轉檔之 JPEG 替代上述原始附件。
> - 本目錄下除本 `README.md` 外的所有檔案已被 `.gitignore` 排除，不會提交至版本庫。
> - 可執行 `.\.venv\Scripts\python.exe scripts/verify_m0_fixtures.py` 驗證檔案存在性與 SHA-256。
