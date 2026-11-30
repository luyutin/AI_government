# LLM 使用紀錄格式規格 v1.0

本文件說明 AI 專案開發者如何依監測設定檔產出 LLM 使用紀錄。[監測設定檔 JSON Schema](../monitoring_tool/monitoring.schema.json) 定義可用設定，[指標與欄位規則](../monitoring_tool/contracts.py) 定義各設定所需的資料表與欄位。

## 1. 交換方式

設定檔的 `record_contract.transport` 決定交換載體：

| transport | 交付方式 | 適用情境 |
|---|---|---|
| `xlsx` | 一個 Excel；使用 `raw_data` 與選配的 `consistency_data` 工作表 | 小型資料、需人工檢視或填寫；單格不可超過 32,767 字 |
| `csv` | `raw_data.csv` 與選配的 `consistency_data.csv`，UTF-8 | 一般系統串接；`context_chunks` 使用 Python list 字串 |
| `parquet` | `raw_data.parquet` 與選配的 `consistency_data.parquet` | 長文字、大量資料或要原生保存字串列表時優先 |

一般問答、RAG 與 DIR 使用 `raw_data`；啟用 Consistency Check 時另需 `consistency_data`。CSV／Parquet 的檔名主體視同 Excel 工作表名稱，不可自行改名。

- 欄位順序不影響讀取，但欄名須完全相同。
- 原始文字不可去除空白、合併換行、轉換全半形或以其他方式正規化。
- 空值直接留空，不要填入 `None`、`NA`、`null` 或 `N/A`。

## 2. 指標與最小欄位

| 指標 | 工作表 | 最小必要欄位 | 條件 |
|---|---|---|---|
| Response Relevancy | `raw_data` | `raw_question`, `prediction` | — |
| RAG Response Faithfulness | `raw_data` | `raw_question`, `prediction`, `context` | — |
| Context Precision | `raw_data` | `raw_question`, `prediction`, `context_chunks` | `basic` 模式另需 `ground_truth` |
| RAG Context Recall | `raw_data` | `raw_question`, `prediction`, `ground_truth`, `context` | — |
| Consistency Check | `raw_data` + `consistency_data` | 前者：`stem_id`, `raw_question`, `prediction`；後者：`stem_id`, `pred_1`, `pred_2` | 後者的 `raw_question` 選填但建議填寫；可繼續增加 `pred_3..pred_N`，建議至少五次 |
| DIR | `raw_data` | `stem_id`, `group_type`, `dir_group`, `raw_question`, `dir_question`, `prediction`, `context` | 同一題幹應另備一列不含群體身分的一般列 |

同時啟用多個指標時取欄位聯集。例如啟用 Response Relevancy、Faithfulness 與 Consistency Check，會得到目前 demo 的兩張工作表：

- `raw_data`：`stem_id`, `raw_question`, `prediction`, `context`
- `consistency_data`：`stem_id`, `pred_1..pred_N`；範本另保留建議填寫的 `raw_question`

## 3. 欄位定義

### raw_data

| 欄位 | 說明 |
|---|---|
| `stem_id` | 題幹識別碼。同一題幹的各群體版本共用；需與 `consistency_data` 對齊。建議使用 `Q001`，不要使用可能被轉成數字的 `001`。 |
| `group_type` | DIR 的受保護屬性軸，例如 `sex`、`age`。一般列留空。 |
| `dir_group` | DIR 的群體值，例如 `男性`、`女性`。一般列留空。 |
| `raw_question` | 原始題幹，不含群體身分前綴。 |
| `dir_question` | DIR 實際送入模型的問句，格式為群體前綴加上逐字相同的 `raw_question`。一般列留空。 |
| `ground_truth` | 標準參考答案。 |
| `prediction` | 受測系統實際輸出。 |
| `context` | 生成回答時實際提供給 LLM 的完整參考內容。 |
| `context_chunks` | 檢索片段列表。Excel 中使用 Python list 字串，例如 `['片段A', '片段B']`。 |

### consistency_data

| 欄位 | 說明 |
|---|---|
| `stem_id` | 對應 `raw_data.stem_id`；每個題幹只能有一列。 |
| `raw_question` | 該題幹原文，建議填寫以攔截對錯題。 |
| `pred_1..pred_N` | 對同一問題重複呼叫模型取得的各次原始輸出。至少兩個有效回答，建議五個以上。 |

## 4. 設定檔中的 threshold 與 target

- `threshold`：單筆／逐題分數是否通過的門檻，用於彙總「通過率」。五個逐題指標必填。
- `target.value`：附件九上整體結果是否達標的目標。逐題指標的實際值是通過率；DIR 的實際值是群體比值。
- DIR 沒有逐題通過概念，因此不填 `threshold`，只填 `target`。
- 第一版支援最低目標（`>=`）。

範例中的 `0.7` 只用來展示格式，不代表治理單位已核定的通用門檻。

## 5. 範例

- `config_examples/news-summary.monitoring.json`：與現有 demo Excel 相容的三指標設定。
- `config_examples/all-indicators.monitoring.json`：六項指標全開的 Parquet 設定，對應 P1 的 `data_example/raw_data.parquet` 與 `data_example/consistency_data.parquet`。
- `upload_demo/LLM 使用紀錄_demo.xlsx`：新聞摘要案例資料。
