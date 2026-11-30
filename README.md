# AI 監測統計工具

需求單位可匯入監測設定與 LLM 使用紀錄，執行 P1 生成式指標，下載可編輯的附件九 Word 表單。專案開發者可在同一介面建立監測設定並下載對應的欄位範本。 [整體規劃](專案說明.md)

## 本機啟動

完整解壓縮交付包後再啟動。第一次執行需要連線下載套件。若電腦沒有 Python 3.11，`uv` 也會一併下載。

### Windows（x64）

先在 PowerShell 安裝 `uv`，已安裝可略過。 [uv 官方安裝方式](https://docs.astral.sh/uv/getting-started/installation/)

```powershell
winget install --id=astral-sh.uv -e
```

安裝完成後，雙擊專案資料夾內的 [start-monitor.bat](start-monitor.bat)。工具啟動後會開啟瀏覽器，使用期間請保留命令提示字元視窗。若瀏覽器未自動開啟，請使用視窗顯示的 Local URL。

### macOS

先安裝 `uv`。已有 Homebrew 可執行 `brew install uv`。 [uv 官方安裝方式](https://docs.astral.sh/uv/getting-started/installation/)

在專案資料夾的終端機執行以下指令。

```sh
uv run --locked python -m streamlit run app.py
```

開啟 <http://127.0.0.1:8501>。同一指令也可在 Windows 的 PowerShell 執行。

### 評估模式的套件與模型

預設環境可建立設定、驗證匯入，並執行 Basic 模式的一致性檢查。需要 LLM、嵌入或 NLP 模型時，先在專案根目錄執行 `uv sync --locked`，再由部署方依 P1 手冊準備所需套件及模型。手冊的 CUDA 安裝步驟適用於原始評估環境。 [P1 環境需求](Generative_Model_P1_Indicators_20261118/README.md#2-環境需求與準備)

安裝額外套件時，用 `uv pip install --python .venv` 指定工具的環境。完成設定後，從專案根目錄以 `uv run --no-sync python -m streamlit run app.py` 啟動，沿用已配置的套件版本。

以 `llm` 模式評估時，將 `.env.example` 複製為 `.env`，由工具部署方填寫可使用的評估端點、部署名稱與金鑰。評估程序會送出指標所需的原始問答或參考內容至該端點。每次執行使用獨立工作目錄，結束後清除輸入、中介檔及 P1 日誌。可用 `AI_MONITOR_DATA_DIR` 指定工作目錄的上層位置。

## 操作

初次建立設定時，可開啟「監測設定精靈」。依情境勾選想監測的問題、已有資料與評分資源，查看建議的指標與評分方式。可上傳少量 LLM 使用紀錄試算逐題分數，或依已訂定的標準填寫門檻。完成後可下載 JSON 設定檔、空白範本及符合設定的 LLM 使用紀錄 demo，或按「套用到附件九產製」並切換到該分頁。

1. 在「監測設定」選擇指標、模式與檔案載體，填寫逐題門檻與報表整體目標。下載監測設定 JSON 與空白紀錄範本，供紀錄提供者備妥資料。
2. 在「附件九產製」匯入 JSON 或沿用目前設定，並匯入 `raw_data`。可在上傳區上方下載符合本次設定的 LLM 使用紀錄 demo。啟用一致性時另需 `consistency_data`，Excel 使用同一活頁簿的兩個工作表。
3. 按「驗證使用紀錄」，確認檔案、欄位及可評估題數，再按「執行評估」。
4. 確認有效樣本、排除原因及達標情況，填寫必要資訊和評估意見，下載 Word。部分指標無法評估時，可預覽已有的結果並重跑。

需要先檢查匯入時，可以選用新聞摘要設定及現有 Excel。設定中的門檻和目標是操作範例。若要先試跑完整流程，可在介面用 Basic 模式單獨啟用 Consistency Check，沿用同一份 Excel。 [新聞摘要設定](config_examples/news-summary.monitoring.json)、[Excel 紀錄](upload_demo/LLM%20使用紀錄_demo.xlsx)
