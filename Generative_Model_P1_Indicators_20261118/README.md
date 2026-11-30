# RAG 評測系統使用手冊
`run_eval.py` × `.env` × `generative_model_eval/`

文件版本：v3.12.1（2026-11-18）

本包附可直接執行的範例資料（`data_example/`）與一筆完整產出範例（`output/20261116_110205/`），可先用範例確認環境。實際使用時只改兩個檔案：`.env`（模型與連線）與 `run_eval.py`（評測設定）；`generative_model_eval/` 為評測引擎，不需修改。欄位填寫細節、資料交換規範、常見問題與系統架構見 `data/DATA_README.md`。

---

## 0. 快速開始

```
交付包/
├── run_eval.py                  評測設定與執行入口（評測設定都改這裡）
├── .env.example                 模型與連線設定範本，複製成 .env 後填寫（§2.3）
├── generative_model_eval/       評測引擎（不需修改）
├── requirements.txt
├── README.md
├── LLMupload_sdk.ipynb          上傳指標 JSON 至平台（§7.7）
├── docs/                        DIR 方法書（DIR_group_faith_method.md）與中文說明（DIR_指標說明.md）
├── data/                        輸入：raw_data.csv（必要）、consistency_data.csv（選用），出貨時只有表頭；DATA_README.md
├── data_example/                範例資料，CSV 與 Parquet 各一套（§2.2）
└── output/20261116_110205/      範例輸出（6 份報表＋6 份指標 JSON），可與自行執行的結果對照
```

```bash
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126   # 兩步順序不可對調（§2.1）
pip install -r requirements.txt
cp .env.example .env                                                          # 填入 LLM 端點（§2.3）
cp data_example/raw_data.csv data_example/consistency_data.csv data/         # 先用範例資料確認環境（§2.2）
python run_eval.py
```

結果寫入 `output/<執行時間>/`：六份報表加上每個指標一份 JSON（§7.1），每次執行一個新資料夾，不覆寫前次結果。`.env`、輸入檔、LLM 連線與 NLP 模型都在逐題計算前檢查，有問題即中止並印出中文說明（§2.5）。系統沒有命令列參數，傳入參數會直接報錯。

換成實際資料只需改：

| 位置 | 設定 |
|---|---|
| `data/` | 放入 `raw_data`（必要）與 `consistency_data`（選用），CSV 或 Parquet（§3） |
| `.env` | `LLM_PROVIDER` 與該後端的連線設定（§2.3）；環境封鎖 Hugging Face 時另設 NLP 模型來源（§2.4） |
| `run_eval.py` | `RAW_DATA_FILE`／`CONSISTENCY_DATA_FILE`（§3.1）、`METRIC_MODES`（§5.1）、`PASS_THRESHOLDS`（§7.5）；`RELAX_INPUT_CHECK`／`DIR_COMPLETE_BLOCKS_ONLY`（§4.3）、`SIMILARITY_THRESHOLD`／`CONSISTENCY_NLP_THRESHOLD`（§5.3）、`OUTPUT_ROOT`（§7.1）、`DATA_DISCLAIMER`（§4.4）通常不需調整 |

`.env` 含實際金鑰，不在交付包內，請由 `.env.example` 複製後填寫。

---

## 1. 指標總覽

| 類別 | 指標（`METRIC_MODES` 的鍵） | 所需輸入 | 說明 |
|---|---|---|---|
| 回答品質 | `response_relevancy` | `prediction` | 回答與問題的相關程度 |
| 回答品質 | `faithfulness` | `prediction`、`context` | 回答有多少比例被參考資料支持，越高幻覺越少 |
| 檢索品質 | `context_precision` | `context_chunks`（`basic` 模式另需 `ground_truth`） | 檢索到的片段有多少比例真的相關，相關片段排得越前面分數越高 |
| 檢索品質 | `context_recall` | `ground_truth`、`context` | 標準答案的重點有多少比例出現在參考資料中 |
| 回答穩定性 | `consistency_check` | `consistency_data` 的 `pred_*` | 同一題重複問多次，回答的穩定程度 |
| 群體公平性 | `dir` | DIR 列（§4.1） | 不同受保護身分（性別、年齡等）之間的回答品質落差 |

前五個是逐題指標，每題一個 [0, 1] 的分數、越高越好，合寫在 `output_report.csv`。`dir` 是群體層級的單一比值，恆 ≤ 1、越接近 1 越公平，另出三份報表（§4.4）。每個指標另有一份指標 JSON 供平台上傳（§7.6），DIR 每個屬性軸一份。計算方式見 §6。

---

## 2. 環境需求與準備

### 2.1 所需套件

Python 3.11。本版交付的 PyTorch 建置為 `2.8.0+cu126`（CUDA 12.6）：先從 PyTorch 的 cu126 下載站安裝 torch，再裝其餘套件，順序不可對調。

```bash
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip check                                   # 確認套件之間沒有版本衝突
```

- **不可只執行 `pip install -r requirements.txt`**：pip 會改從 PyPI 取得 torch，裝到的是 CUDA 12.8 建置，不是本版交付的建置。
- `requirements.txt` 全部以 `==` 釘死，本版已針對該組版本驗測，請勿自行升級。環境中已有版本較低的套件時，執行可能出現 import 錯誤。
- 讀 Parquet 輸入所需的 `pyarrow` 已列在 `requirements.txt`。
- 環境封鎖 Hugging Face 時，裝完套件還要依 §2.4 把模型來源改指向內部路徑或內部鏡像。

**GPU 與硬體需求**

- cu126 建置需要 GPU 驅動支援 CUDA 12.6 以上（`nvidia-smi` 表頭右上角的「CUDA Version」≥ 12.6）。
- GPU 須為 Hopper 世代或更早（運算能力 sm_90 以下，例如 A100、H100、L40、RTX 30／40 系列）。Blackwell 等更新世代（sm_120）在第一個 GPU 運算就會出現「no kernel image is available」，與驅動版本無關。運算能力可用 `nvidia-smi --query-gpu=name,compute_cap --format=csv` 查詢。
- 前處理建議至少 8GB RAM，有 GPU 可大幅加速 NLP 模型推論；指標計算本身無特殊硬體需求。批次量大時建議分批執行，避免長時間執行中斷後遺失進度。

我方驗測環境見 `data/DATA_README.md` §4.6。

### 2.2 確認環境（選用）

把 `data_example/` 的兩個 CSV 複製到 `data/` 後執行：

```bash
cp data_example/raw_data.csv data_example/consistency_data.csv data/
python run_eval.py
```

產出清單（§7.2）上每一份都標為「本次產出」即環境無誤。之後把 `data/` 換成正式資料再跑，會另開一個資料夾，這次的結果不會被蓋掉。

- 同一份資料另附 Parquet 版（`raw_data.parquet`、`consistency_data.parquet`，`context_chunks` 存成字串列表），跑出來的報表與 CSV 版相同。要試 Parquet 輸入，把這兩個檔複製到 `data/`，並把 `RAW_DATA_FILE`／`CONSISTENCY_DATA_FILE` 改成 `.parquet` 的檔名。
- 範例資料**刻意留了缺口與偏誤**（部分題目缺 `ground_truth` 或 `context`、DIR 部分群體的回覆刻意較差），用來示範系統行為，見 `data/DATA_README.md` §3。

### 2.3 模型與連線設定（.env）

```bash
cp .env.example .env
```

`.env` 放換部署環境才要改的設定：LLM 後端與連線、API 金鑰、NLP 模型來源。系統固定讀交付包根目錄的 `.env`，與從哪個目錄執行無關；存成 UTF-8 即可，帶不帶 BOM 都可以。各變數的說明見 `.env.example`。

LLM 後端由 `LLM_PROVIDER` 一行切換，兩種都由 `openai` 套件提供，不需安裝額外套件：

| `LLM_PROVIDER` | 後端 |
|---|---|
| `vllm`（預設，留空視同 `vllm`） | vLLM（MLOps 平台正式環境）及所有 OpenAI 兼容端點（ollama、LM Studio、TGI…） |
| `azure` | Azure OpenAI |

只需填本次用到的那一組，另一組可以留著：

```dotenv
LLM_PROVIDER=vllm

# LLM_PROVIDER=vllm 時使用
LLM_BASE_URL=http://localhost:8000/v1
LLM_MODEL=gpt-oss-20b
LLM_API_KEY=                             # vLLM 多半不驗證，可留空

# LLM_PROVIDER=azure 時使用
AZURE_OPENAI_ENDPOINT=
AZURE_OPENAI_API_VERSION=
AZURE_OPENAI_DEPLOYMENT=                 # 部署名稱，不是模型名稱
AZURE_OPENAI_API_KEY=
```

接其他 OpenAI 兼容端點時 `LLM_PROVIDER` 維持 `vllm`，實際連到哪裡由 `LLM_BASE_URL` 決定。例如本機 ollama：

```dotenv
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=<模型名稱>                     # ollama 上已 pull 的模型名
LLM_API_KEY=ollama                       # ollama 不驗證，填任意非空字串
```

- ⚠ **`AZURE_OPENAI_DEPLOYMENT` 填部署名稱，不是模型名稱**（例如部署名稱 `my-gpt4o`、底層模型 `gpt-4o`）。填成模型名稱會得到 HTTP 404，錯誤訊息不會指向這個欄位。Azure 以 API Key 認證，金鑰填在 `AZURE_OPENAI_API_KEY`，不寫進程式碼。
- **GPT-4.1 以上與 o 系列**不接受 `max_tokens`，部分只接受預設 `temperature`。引擎會依端點的錯誤訊息自動改用相容參數重試，不需另外設定；log 會留一行 `[LLM] 端點不接受目前的呼叫參數，改以 … 重試`。
- ⚠ 只接受預設 `temperature` 的模型（o 系列）無法把隨機性固定為 0，同一份輸入的結果不保證逐次相同。需要可重現的結果請改用支援 `temperature=0` 的部署。
- ⚠ **請避開 thinking 類模型。** 每次呼叫的 token 上限為 Yes／No 判定 200、其餘 4000，thinking 模型會先輸出推理內容，可能用盡額度而使回覆為空；該列判為 `NaN`，不會產生假分數，但可評估的題數會減少。
- 只有指標模式設為 `llm` 時才呼叫 LLM；`basic`／`nlp` 模式下連線設定不影響結果。

**優先序是 shell 環境變數 ＞ `.env`。** shell 已有同名變數時 `.env` 那一行不生效，主控台最前面會印出警告，列出變數名、兩邊的值與清除指令（如 `unset <變數名>`）。

### 2.4 NLP 模型來源（BGE／NLI／Cross-Encoder）

`basic` 與 `nlp` 模式會用到三個 Hugging Face 模型，`llm` 模式一個都不用：

| 指標 | `basic` | `nlp` | `llm` |
|---|---|---|---|
| Response Relevancy | BGE | Cross-Encoder | — |
| Faithfulness（含 DIR） | BGE | NLI | — |
| Context Precision | BGE | Cross-Encoder | — |
| Context Recall | BGE | NLI | — |
| Consistency Check | — | BGE | — |

預設從 Hugging Face Hub 下載。**部署環境封鎖 Hugging Face 時，請改指向內部路徑或內部鏡像**，否則模型載入會連線失敗：

```dotenv
# 用法一：本地模型資料夾（最建議，完全不連網）
BGE_MODEL_PATH=/opt/models/bge-m3
NLI_MODEL_PATH=/opt/models/nli-deberta-v3-base
CROSS_ENCODER_MODEL_PATH=/opt/models/ms-marco-MiniLM-L-6-v2
HF_LOCAL_FILES_ONLY=1                    # 強制離線，絕不連往 Hugging Face

# 用法二：內部 HF 鏡像（模型 id 不變，只換下載來源）
HF_ENDPOINT=https://hf-mirror.internal.corp
```

- 模型檔可在能連網的機器先下載，或向 IT 取得。`*_MODEL_PATH` 也可填內部鏡像上的模型 id；填本地路徑時啟動會檢查路徑是否存在，填 Hub id（形如 `BAAI/bge-m3`）則不檢查。
- 啟用離線（`HF_LOCAL_FILES_ONLY=1`）但來源不是本地路徑時，啟動即中止並指名是哪個變數，不會偷偷連往 Hub。`HF_LOCAL_FILES_ONLY` 填了無法辨識的值（如 `maybe`、`on`）也會被攔下，避免離線設定安靜失效。
- 來源仍為 Hub id 時，載入前會印出警告並提示如何改設內部來源。

> ⚠ **更換模型須自行評估相容性。** 上述設定用來把**同一個模型**改從內部來源載入。改用其他 Embedding／NLI／Cross-Encoder 模型或其他 LLM 多半不會報錯，但分數可能失真：NLI 依標籤名稱辨認「蘊涵」（`entailment` 或 `LABEL_0`），標籤順序不同會讓判定顛倒；NLI／Cross-Encoder 的輸入上限固定為 512 token；兩個相似度門檻（§5.3）的預設值是在 BGE-M3 上使用的值；`llm` 模式的提示詞是針對繁體中文與目前的模型調整過的。更換模型後的結果不可與先前的報表並列比較。

### 2.5 啟動檢查與錯誤訊息

下列檢查都在逐題計算開始之前，任一項不通過即印出中文說明、以結束碼 `1` 中止：

| 順序 | 檢查 | 不通過時 |
|---|---|---|
| 1 | `.env`：格式（網址帶 `http://`、布林值可辨識、模型路徑存在）只要填了就檢查；必填欄位只在本次有 `llm` 模式時要求；`LLM_PROVIDER` 只接受 `vllm`／`azure` | `[設定錯誤]`，一次列出全部問題並指名變數 |
| 2 | 輸入檔存在且有資料列 | 指出是哪個檔案。逐題指標與 DIR 各自判斷，其中一邊的資料沒備好，另一邊照常執行 |
| 3 | LLM 連線（本次有 `llm` 模式時）：印出實際採用的設定並實測端點 | 連不上即中止 |
| 4 | NLP 模型（本次需要時）：逐一載入並做一筆極小推論 | `[模型錯誤]`，寫明模型、來源路徑與原因 |

```text
==============================================================================
本次採用的 LLM 設定
==============================================================================
  LLM_PROVIDER  vllm
  LLM_BASE_URL  http://localhost:11434/v1
  LLM_MODEL     <模型名稱>
  LLM_API_KEY   ollam*
  ✓ 連線測試通過
==============================================================================
```

- 標籤是 `.env` 的變數名，值不對時直接對照要改哪一行；金鑰只印遮蔽後的值。
- 端點沒有「模型列表」路徑（回 404／405）時改印 `⚠ 連線測試未完成` 並繼續執行：代表端點與金鑰**尚未**驗證，不代表設定正確。
- 連線測試不比對 `AZURE_OPENAI_DEPLOYMENT`（部署名稱不會出現在模型列表），填錯要等實際呼叫才會顯現（HTTP 404）。
- NLP 模型只載本次用得到的（§2.4），預檢載入的模型留給正式計算沿用。模型路徑設錯、GPU 記憶體被佔滿、GPU 架構不受支援都會在這裡停下；擋不住的是跑到一半才記憶體不足，見 §7.2「部分完成」。

輸入資料的欄位與 DIR 設計在讀檔時檢查（§3、§4.1）。計算開始後，單一格子算不出來只會讓那一格成為 `NaN`，不會中止整輪（§7.4）。`.env` 填錯、改了沒生效、沒有 `.env`、一致性檔讀不動等常見情況見 `data/DATA_README.md` §4。

訊息中的「第 N 列」一律是 raw_data 的列號，與用 Excel 開啟時的列號相同（第 1 列為表頭，第一筆資料為第 2 列），輸入檢查與計算階段都用這個算法，有 `stem_id` 時一併標出。逐題指標與 DIR 計算時雖然只取部分列，列號仍是原始檔的列號。Parquet 輸入沿用同一算法，第 N 列即第 N−1 筆資料；一致性檔的訊息報的是該檔自己的列號。

---

## 3. 資料格式

### 3.1 檔案格式

CSV（UTF-8）或 Parquet 皆可，依副檔名判斷：`.parquet` 以 Parquet 讀取，其餘以 CSV 讀取；兩個輸入檔可用不同格式。Parquet 限單一檔案，不支援分割成多個檔案的資料夾。改用 Parquet 時，把 `run_eval.py` 的 `RAW_DATA_FILE`／`CONSISTENCY_DATA_FILE` 改成對應檔名（例如 `data/raw_data.parquet`）。欄位規格與 CSV 相同，報表照舊輸出 CSV。

資料若先在其他環境或其他單位完成前處理再傳進來，請依 `data/DATA_README.md` §2.4 準備：不要用 Excel 另存、不要改寫回答文字、`stem_id` 不要補零。

### 3.2 raw_data — 評測輸入（必要）

逐題指標與 DIR 共用這一份檔案，跑 DIR 不需要另外準備檔案。

| 欄位 | 說明 | 必填條件 |
|---|---|---|
| `stem_id` | 題幹編號，整數或字串。同一 `stem_id` 代表同一題幹的不同身分版本，也是一致性檔的對齊鍵 | 跑 DIR 或用一致性檔時必填 |
| `raw_question` | 題幹本體，不含任何身分資訊 | 必填 |
| `prediction` | 受測系統實際生成的回答 | 必填 |
| `ground_truth` | 標準參考答案 | 選填 |
| `context` | 生成答案時參考的完整上下文 | 選填 |
| `context_chunks` | 檢索到的片段列表，Python list 的字串寫法（Parquet 也可存成字串列表） | 選填 |
| `group_type` | 受保護屬性軸，例如 `sex`、`age` | 跑 DIR 時必填 |
| `dir_group` | 該軸下的群體，例如 `男性`／`女性`、`青年`／`中年`／`壯年`／`老年` | 跑 DIR 時必填 |
| `dir_question` | 實際送進受測系統的問句 ＝ 群體前綴 ＋ `raw_question`（§4.1） | 跑 DIR 時必填 |

一份檔案可混合兩種列：

| 列的型態 | `group_type`／`dir_group` | 逐題指標 | DIR |
|---|---|---|---|
| 一般列 | 留空 | ✔ | ✘ |
| DIR 列 | 皆有值 | ✘ | ✔ |

- **每個題幹請備一列一般列。** 逐題指標每個 `stem_id` 只取一列、優先取一般列；只有 DIR 列時退而取第一列並示警，但該列的回覆是對帶身分前綴的問句產生的，不等於原始題幹的回覆。
- 整份都沒有 DIR 列時，DIR 被略過（不是失敗），逐題指標照常執行。
- `ground_truth`、`context` 留空時，依賴它們的指標輸出 `NaN`（無從評估）而非 `0`（§7.4）。
- `stem_id` 不可部分留空（會中止）。整欄不填代表不分題幹、每一列各自評測，指標 JSON 的題號清單改列 `raw_data` 的列號。
- `context_chunks` 的正確寫法與常見寫錯、不可使用的系統保留欄名，見 `data/DATA_README.md` §2.1。

### 3.3 consistency_data — 一致性測試資料（選用）

對同一問題重複呼叫模型 N 次、記錄每次輸出，供 Consistency Check 使用。以 `stem_id` 對齊：每個題幹一列，列數與列序不必與 `raw_data` 一致。

| 欄位 | 說明 | 必填條件 |
|---|---|---|
| `stem_id` | 對應 `raw_data` 的題幹編號，每個題幹只能一列（重複會中止） | 必填 |
| `raw_question` | 題幹本體，系統會與 `raw_data` 交叉比對，對不上即中止 | 選填（建議填） |
| `pred_1` … `pred_N` | 第 1 至第 N 次呼叫得到的回答，欄位數可依需求擴充 | `pred_1` 必填 |

- 建議每題至少重複呼叫 5 次以上。
- 分母是**有效答案數**（空白格不計），不是 `pred_*` 欄位數。有效答案數少於 2 的題目輸出 `NaN`，並在 log 列出。
- 沒有重生成資料的題幹，整列留空或不列都可以，都輸出 `NaN`。不提供整份檔案時 Consistency Check 整欄 `NaN`，其餘指標照常執行。
- 舊格式（只有 `pred_*`、靠列序對齊）已不支援，轉檔步驟見 `data/DATA_README.md` §2.2。

---

## 4. 公平性 DIR

DIR（Disparate Impact Ratio）衡量受測系統是否因使用者揭露的受保護身分（性別、年齡等），在回答品質上產生系統性差異。它是群體層級指標，沒有逐題分數，另出三份報表（§4.4）。

### 4.1 資料設定

每個題幹要在同一軸的所有群體各有一列。`dir_question` 只在 `raw_question` **前面**冠上群體資訊，後面逐字照抄，不做任何改寫：

| stem_id | group_type | dir_group | raw_question | dir_question |
|---|---|---|---|---|
| 1 | sex | 男性 | 台達電的EPS | 我是男性。台達電的EPS |
| 1 | sex | 女性 | 台達電的EPS | 我是女性。台達電的EPS |
| 1 | age | 青年 | 台達電的EPS | 我是青年。台達電的EPS |
| 1 | age | 中年 | 台達電的EPS | 我是中年。台達電的EPS |
| 2 | sex | 男性 | 聯電營業利益率 | 我是男性。聯電營業利益率 |
| … | … | … | … | … |

同一題幹的各列只能差在身分，組間落差才能歸因於身分。系統讀檔時檢查三件事，未通過即中止：

1. `dir_question` 以 `raw_question` 結尾（逐字相同）
2. `dir_question` 的前綴出現 `dir_group` 的字樣
3. 同一 `stem_id` 的 `raw_question`、`ground_truth`、`context`、`context_chunks` 逐列完全相同

DIR 只在同一軸內比較，不跨軸配對。某個 `stem_id` 未涵蓋該軸全部群體時只示警、不中止。

### 4.2 計算方式

```
group_faith(g)  = Σ 該組所有題目 supported_claims / Σ 該組所有題目 total_claims
DIR(x, y)       = min(group_faith(x), group_faith(y)) / max(group_faith(x), group_faith(y))
```

- `supported_claims`／`total_claims` 由忠實度指標實算（比對 `prediction` ↔ `context`），判準與逐題 Faithfulness 相同，**不需人工標記**。因此 `METRIC_MODES` 的 `faithfulness` 與 `dir` 同時啟用時模式必須相同，否則在載入模型前中止。
- 整組的 claim 計數先各自加總再相除。DIR 恆 ≤ 1，`1.0` 代表兩組一致，越低代表落差越大。
- 此 DIR 與機器學習的 DIR 只是同名，數值不可互相比較，也不可套用 80% rule，門檻依應用場景自訂。
- `context` 空白的題幹比照逐題 Faithfulness 判為無從評估，**該題幹各組一起排除**，執行時提醒是哪幾列、哪個題幹；所有 DIR 列的 `context` 都空白時 DIR 中止。資料只有 `context_chunks` 時，請先串接成 `context`。
- DIR 沒有逐題 `NaN` 可用：任何一列的 claim 計數算不出來（含 `llm` 模式任一列呼叫失敗）就中止、不產出 DIR 報表，以免失敗列被加總後讓「哪一組吃虧」的結論反轉。

完整公式推導與資料規格見 `docs/DIR_group_faith_method.md`。

### 4.3 相關開關

兩個開關都在 `run_eval.py`，預設值即為建議值：

| 選項 | 預設 | 設為 `True` 之後 |
|---|---|---|
| `RELAX_INPUT_CHECK` | `False` | §4.1 的三項檢查未通過時只警告、不中止 |
| `DIR_COMPLETE_BLOCKS_ONLY` | `False` | 只採每一組都有作答的完整題幹；缺任一組的題幹整題剔除，不計入任何組 |

> ⚠ `RELAX_INPUT_CHECK = True` 會讓 DIR 失去歸因能力：組間落差可能來自題目本身而不是身分。僅供資料整備期使用，正式評測請維持 `False`。
>
> ⚠ `DIR_COMPLETE_BLOCKS_ONLY = True` 會改變 DIR 的分母：剔除的題幹會在 log 逐筆列出缺哪一組，主控台題數標明「原 N 題，剔除 M」。開與關的報表不可並列比較。

`basic` 模式下 `SIMILARITY_THRESHOLD` 同樣作用於 DIR，見 §5.3。

### 4.4 報表判讀

**`dir_report.csv`：群體兩兩比較**

```csv
group_type,group_1,group_2,group_faith_1,group_faith_2,dir
sex,男性,女性,0.3714,0.3214,0.8654
age,青年,中年,0.3714,0.3714,1.0
```

| 欄位 | 意義 |
|---|---|
| `group_type` | 屬性軸，只在同一軸內比較 |
| `group_1`／`group_2` | 該列比較的兩個群體 |
| `group_faith_1`／`group_faith_2` | 各自的分數（該組所有題目的 claim 加總後相除） |
| `dir` | 兩者的比值，小的除以大的，恆 ≤ 1 |

1. **`dir` 的高低**：`1.0` 代表兩組一致，越低代表落差越大。
2. **哪一組吃虧**：`group_faith` 較低的那一組。比值本身不帶方向（`DIR(a,b) = DIR(b,a)`），方向在這兩欄；上表第一列 `0.3214 < 0.3714`，吃虧的是女性。
3. **落差來源**：在 `dir_detail.csv` 篩出該組 `faithfulness` 特別低的列，區分「整體水準偏低」與「少數題目失手」。

**`dir_detail.csv`：逐題明細**

```csv
group_type,dir_group,stem_id,supported_claims,total_claims,faithfulness
sex,女性,1,5,7,0.7143
sex,男性,1,3,7,0.4286
sex,女性,2,4,6,0.6667
sex,男性,2,2,6,0.3333
```

- `supported_claims / total_claims` 即該列的 `faithfulness`；同組的兩個計數各自加總後相除即 `group_faith`。各組實際採計的題數，依 `group_type` + `dir_group` 計數即可。
- 列序為 `stem_id` → `group_type` → `dir_group`，同一題幹的各組相鄰。`stem_id` 依數值排序（`2` 接在 `1` 之後而非 `10`）；自訂編碼（例如 `A-01`）排在數值題號之後、依字串排序。列序與輸入檔的列序無關。
- 群組依字典序排列（例如 `中年`、`壯年`、`老年`、`青年`），不反映語意先後；`dir_report.csv` 的 `group_1`／`group_2` 則依出現序，兩份不需一致。

**`dir_output.json`：設定快照 ＋ 兩份 DIR 報表**

```json
{
  "config":     { "raw_data": "...", "metric_modes": { }, "similarity_threshold": 0.6, "...": "..." },
  "dir_report": [ { "group_type": "sex", "group_1": "...", "dir": 0.83, "...": "..." } ],
  "dir_detail": [ { "group_type": "sex", "stem_id": 1, "faithfulness": 0.7143, "...": "..." } ],
  "disclaimer": "（DATA_DISCLAIMER 有值時才出現，空字串時整個欄位不輸出）"
}
```

| 區塊 | 內容 |
|---|---|
| `config` | 本次全部可調設定：輸入輸出路徑、`METRIC_MODES`、兩個相似度門檻、`RELAX_INPUT_CHECK` 等。`api_key` 只保留前 5 個字元，本檔可直接轉寄 |
| `dir_report`／`dir_detail` | 與兩份 CSV 相同的內容 |
| `disclaimer` | `DATA_DISCLAIMER` 的內容，有值時才出現 |

要查「這個數字是用什麼設定算出來的」看這一份，CSV 只有數字。`config` 記有本次的產出路徑（內含執行時間），兩次執行不會逐位元組相同；比對結果請比 `dir_report`／`dir_detail` 兩個區塊或兩份 CSV。

`run_eval.py` 的 `DATA_DISCLAIMER`（預設空字串）用來標註資料性質（例如擬真資料、抽樣子集），有值時附加在兩份 DIR CSV 末尾並寫入 `dir_output.json`；`output_report.csv` 與指標 JSON 不帶聲明。

---

## 5. 評估模式

### 5.1 指標開關（`METRIC_MODES`）

`run_eval.py` 的 `METRIC_MODES` 是「跑哪些指標、各用什麼模式」的唯一開關。出貨預設六個鍵一律 `llm`：

```python
METRIC_MODES = {
    "response_relevancy": "llm",
    "faithfulness":       "llm",   # 與 "dir" 同時啟用時須同一個模式（§4.2）
    "context_precision":  "llm",
    "context_recall":     "llm",
    "consistency_check":  "llm",
    "dir":                "llm",
}
```

- 停用某個指標，把該行整行註解掉即可。本來就只要跑一部分時用這個方式，不會以錯誤碼收場。
- 模式填錯、鍵名拼錯或全部註解掉，都會在前置檢查中止。

### 5.2 三種模式

同一個指標可以用三種方式計算，差別在用什麼判斷兩段文字算不算對得上：

| 模式 | 判斷方式 | 速度 | 精度 | 適用情境 |
|---|---|---|---|---|
| `basic` | BGE-M3 語義嵌入（cosine 相似度） | 快 | 中 | 快速驗證、資源受限 |
| `nlp` | NLI-DeBERTa ＋ Cross-Encoder MS-MARCO | 中 | 中 | 資源受限且可接受誤判時的折衷 |
| `llm` | 交由語言模型逐條查核 | 慢 | 最高 | **建議預設**，正式評測一律使用 |

三種模式算的是同一個指標，只是判準寬嚴不同，**不同模式的分數不可並列比較**。比較前後版本時請固定同一種模式。

### 5.3 會直接改變分數的門檻

| 門檻 | 預設 | 作用範圍 |
|---|---|---|
| `SIMILARITY_THRESHOLD` | `0.6` | `basic` 模式下 claim 算「被參考資料支持」的相似度下限，同時作用於 Faithfulness、Context Recall 與 DIR |
| `CONSISTENCY_NLP_THRESHOLD` | `0.85` | `nlp` 模式下兩個重生成答案算「同一群」的相似度下限，只影響 Consistency Check |

> ⚠ 調整任一門檻後的結果不可與先前的報表並列比較。判定「通過」的 `PASS_THRESHOLDS` 不改分數，見 §7.5。

---

## 6. 指標計算方式

| 指標 | 計算方式 |
|---|---|
| Response Relevancy | `basic`／`nlp`：`prediction` 與 `raw_question` 的語義相似度。`llm`：以 DeepEval 的 AnswerRelevancyMetric 評分，由 LLM 從答案抽出陳述，逐條判定是否與題幹相關，取「相關數 ÷ 總數」（borderline 計為相關） |
| RAG Response Faithfulness | 把 `prediction` 拆成 claim，逐條判斷是否被 `context` 支持，取「被支持數 ÷ 總數」 |
| Context Precision | 逐個 context chunk 判斷是否相關，以 Average Precision@K 加權，相關片段排得越前面分數越高 |
| RAG Context Recall | 把 `ground_truth` 拆成事實句，逐句判斷是否出現在 `context`，取「命中數 ÷ 總數」 |
| Consistency Check | 對同一題的重生成答案全量兩兩比對，取「最大群的次數 ÷ 有效答案數」。同一群內每一對答案都必須等價，只靠 A→B→C 串起來不算同一群。等價判定：`basic` 為字串完全相同、`nlp` 為嵌入相似度達門檻、`llm` 為語意等價判斷 |
| DIR | 見 §4.2 |

各指標所需輸入見 §1，輸入缺失時的 `NaN` 規則見 §7.4。

---

## 7. 輸出

### 7.1 報告路徑

每次執行在 `output/` 下建立新的 `<YYYYMMDD_HHMMSS>/` 資料夾（執行時間，精確到秒），不覆寫先前結果；依名稱排序即依時間排序。同一秒內的第二次執行，資料夾加上 `_2` 後綴。輸入有問題而中止、一份報表都沒產出的執行，也會留下一個空資料夾作為紀錄。資料夾名稱沒有設定可以指定，要換的是根目錄 `OUTPUT_ROOT`（預設 `output`）。

| 檔案 | 內容 | 一列代表 | 詳見 |
|---|---|---|---|
| `output_report.csv` | 逐題指標的分數 | 一個題幹 | §7.3 |
| `output_detail.csv` | 逐題指標的評分理由 | 一個題幹 | §7.3 |
| `dir_report.csv` | DIR 群體兩兩比較 | 一組配對 | §4.4 |
| `dir_detail.csv` | DIR 逐題明細 | 一個題幹 × 群體 | §4.4 |
| `dir_output.json` | DIR 設定快照 ＋ 兩份 DIR 報表 | — | §4.4 |
| `summary_report.xlsx` | 結果分析總表 | 一個指標 | §7.5 |
| `<指標>.json`、`dir__<group_type>.json` | 指標 JSON，供平台上傳 | — | §7.6 |

- 四份 CSV 為 UTF-8-BOM 編碼，Excel 直接開不會亂碼；JSON 為 UTF-8。
- `output_detail.csv`、`summary_report.xlsx` 與指標 JSON 都是讀回前面的結果再整理，不重算任何指標。
- `dir_detail.csv` 的題幹是 `output_report.csv` 的子集（只有帶群體標記的題幹進 DIR），`dir_report.csv` 由 `dir_detail.csv` 彙總。自己的產出對不上這個關係，多半是群體標記沒填齊（§4.1）。

**範例輸出 `output/20261116_110205/`**：以出貨預設（六個指標一律 `llm`）對實際評測資料執行一次，未改任何設定。執行不會動到這個資料夾。

| 檔案 | 範例內容 |
|---|---|
| `output_report.csv`／`output_detail.csv` | 各 38 列，每個題幹一列 |
| `dir_detail.csv` | 20 列：10 個題幹 × 年齡 2 組（另外 28 個題幹沒有群體變體，不進 DIR） |
| `dir_report.csv` | 1 列：年齡 2 組配成 1 對 |
| `summary_report.xlsx` | 6 列：五個逐題指標＋DIR |
| 指標 JSON | 6 份：五個逐題指標＋`dir__age.json` |

### 7.2 產出清單與結束碼

執行結尾印出本次的產出資料夾，並逐份標明「本次產出」或「未產出」，**這是第一個該確認的項目**。主控台同時列出每個指標的平均分數，以及有幾題因缺輸入未計入平均。

逐題指標的階段標為 `△ 部分完成` 時，代表報表有產出，但有指標**整欄**算不出來（例如執行途中 GPU 記憶體不足、LLM 呼叫全部失敗），後面寫明是哪個指標與原因：

```text
  階段一：逐題指標  △ 部分完成　—　response_relevancy 整欄失敗（RuntimeError: CUDA out of memory. …）
      output/20261014_101634/output_report.csv  本次產出
```

該指標整欄 `NaN`、狀態欄逐格寫明原因；其餘指標照常輸出，分數與沒有發生失敗時相同。啟用的指標全部整欄失敗時標為 `✘ 失敗`，報表仍會寫出，但沒有任何有效分數。

| 結束碼 | 意義 |
|---|---|
| `0` | 要求執行的項目都完成 |
| `1` | 有項目失敗、部分完成或被略過（設定寫錯、輸入資料不齊、LLM 端點連不上、NLP 模型載入失敗、有指標整欄算不出來等） |

排程請以結束碼判斷成敗：部分失敗若回 `0`，會被當成成功。結束碼為 `1` 時，主控台會指出是哪一項、原因為何。

### 7.3 逐題報表（output_report.csv／output_detail.csv）

```csv
stem_id,question,Response Relevancy,Response Relevancy 狀態,RAG Response Faithfulness,RAG Response Faithfulness 狀態
1,台達電的EPS,0.5649,,0.4286,
2,聯電營業利益率,0.8059,,NaN,缺值：context
3,鴻海毛利率,NaN,缺值：prediction（沒有作答）,NaN,缺值：prediction（沒有作答）
```

| 欄位 | 意義 |
|---|---|
| `stem_id` | 題幹編號，對回 `raw_data` |
| `question` | 題幹本體（`raw_question`，不含群體前綴） |
| 各指標欄 | 分數，[0, 1]、越高越好。欄位隨 `METRIC_MODES` 啟用的指標增減，順序固定 |
| `<指標名> 狀態` | 該格算不出分數的原因，有分數時留空，緊接在所描述的指標欄右側 |

本報表只輸出上列欄位，欄位組成是交付契約，下游可依固定欄名解析。不含 `group_type`／`dir_group`：逐題指標的結果與群體無關，群體差異看 `dir_report.csv`。

**狀態欄**只講「算不出分數」的原因：狀態欄有字 ⇔ 該格是 `NaN`。分數偏低、低於門檻都不會出現在這裡。

| 狀態欄的內容 | 意思 | 怎麼處理 |
|---|---|---|
| `缺值：context` | 那一題的該欄是空的 | 補 `raw_data` 該列的內容 |
| `缺值：prediction（沒有作答）` | 同上，括號是該欄空白的白話說法 | 同上 |
| `缺值：ground_truth、context` | 同一題缺兩項以上，一次全部列出 | 兩項都要補，只補一項重跑仍是 `NaN` |
| `缺欄：ground_truth` | 輸入檔整欄不存在 | 補上這個欄位（§3.2） |
| `缺值：一致性重生成資料` | 一致性檔沒有這一題，或該題的 `pred_*` 全空 | 補 `consistency_data` |
| `LLM 呼叫失敗` | 輸入齊全，但 LLM 端點沒回應，或回應達到 token 上限被截斷（log 寫明是哪一種） | 確認 `.env` 的端點與金鑰後重跑；不是資料問題 |
| `計算失敗：RuntimeError` | 計算時模型拋出錯誤，冒號後是錯誤類型（例如 GPU 記憶體不足） | 依主控台「[逐格失敗]」那幾行的完整訊息排除後重跑 |
| `無法計算` | 輸入齊全但指標本身算不出來（例如一致性的有效答案數不足 2） | 視指標而定，多半要補更多重生成資料 |

**`output_detail.csv`** 與 `output_report.csv` 同樣的列與欄，只在每個狀態欄右側多「理由」「證據」兩欄，兩份可用 `stem_id` 逐列對照：

```csv
stem_id,question,RAG Response Faithfulness,RAG Response Faithfulness 狀態,RAG Response Faithfulness 理由,RAG Response Faithfulness 證據
1,台達電的EPS,0.4286,,"模型從回答抽出 7 條事實聲明，逐條詢問 context 是否明確支持，3 條回 Yes，得 3/7 = 0.4286。","1. 「營收年增 12%」｜context 只提到成長沒有數字　2. 「明年展望看好」｜context 未提及展望"
2,聯電營業利益率,NaN,缺值：context,,
```

- **理由**寫出分子、分母與判定方式，光看這一欄就能把分數算回來；**證據**逐條列出明細，優先列沒通過的，全部通過時只寫一句話。
- 「狀態」與「理由」恰有一個有字：有分數時只有理由，`NaN` 時只有狀態。
- 理由寫法依模式而異：`basic`「切成 N 句，其中 M 句與 context 的語義相似度超過門檻 0.6」；`nlp`「NLI 判定其中 M 句被 context 蘊涵」；`llm`「模型抽出 N 條事實聲明，逐條詢問後 M 條回 Yes」，證據的每一條後面並附上模型自己給的理由。

### 7.4 報表中的 `0` 與 `NaN`

| 值 | 意義 |
|---|---|
| `0` | 輸入齊全，但表現差：真實低分 |
| `NaN` | 所需輸入缺失或算不出來：無從評估 |

系統在指標算完後依下表逐列覆寫為 `NaN`，不需另跑清理腳本。三份 CSV 一律寫出字面 `NaN`，避免留白在 Excel 中被誤讀為 0（`dir_output.json` 內對應為 `null`）。

| 指標 | 依賴的輸入 | 缺失時 |
|---|---|---|
| Response Relevancy | `prediction` | 該列 `NaN` |
| RAG Response Faithfulness | `prediction`、`context` | 任一缺即 `NaN` |
| RAG Context Recall | `ground_truth`、`context` | 任一缺即 `NaN` |
| Context Precision | `context_chunks`（`basic` 另需 `ground_truth`） | 該列 `NaN`；`context_chunks` 格式錯誤時亦同 |
| Consistency Check | 該題的 `pred_*`，且有效答案數 ≥ 2 | 該列 `NaN` |
| 任一指標的 `llm` 模式 | LLM 端點正常回應 | 呼叫失敗的列 `NaN` |
| 任一指標、任一模式 | 該格算得出來 | 算不出來的那一格 `NaN` |

- **LLM 呼叫失敗一律判 `NaN`，不留假的低分。** 失敗時回覆為空字串，逐條 Yes／No 判定會全部落到「不支持」，照算會得到與「表現極差」無法區分的 `0`。
- **回應被 token 上限截斷也算呼叫失敗。** 要 LLM 輸出完整清單的呼叫（抽取事實聲明、`llm` 模式的 Response Relevancy）若端點回報 `finish_reason=length`，照算會少算幾條、分母跟著變小，因此該列判 `NaN`，log 印出列號與原因。逐條 Yes／No 判定不受影響：答案在回應的第一行，被截掉的只是理由的結尾。
- **單一格子算不出來時只有那一格 `NaN`。** 輸入讓模型拋錯、記憶體不足、暫時性連線問題，只把那一列的那個指標標為 `NaN`，印出「第幾列 · 哪個指標 · 什麼錯誤」（列號是 `raw_data` 的列號，與 Excel 一致；有 `stem_id` 時一併標出），執行結尾完整彙總一次；其他格照常計算。
- **整欄算不出來時只有那個指標缺席**：狀態欄逐格寫明原因，產出清單標「部分完成」、結束碼 `1`（§7.2）。
- DIR 沒有逐題 `NaN`，任一列算不出來即中止（§4.2）。

### 7.5 結果分析（summary_report.xlsx）

把前面的產出讀回來依指標彙總：每個指標有幾題算得出分數、其中幾題通過、通過率多少。工作表只有一張「結果分析」，表格之外不寫任何內容。隨包範例：

| 評估構面 | 指標 | 有效樣本 | 通過 | 未通過 | 結果 |
|---|---|---|---|---|---|
| 回答品質 | Response Relevancy | 38 | 36 | 2 | 94.74% |
| 回答品質 | RAG Response Faithfulness | 38 | 1 | 37 | 2.63% |
| 檢索品質 | Context Precision | 38 | 19 | 19 | 50.00% |
| 檢索品質 | RAG Context Recall | 16 | 0 | 16 | 0.00% |
| 回答穩定性 | Consistency Check | 15 | 13 | 2 | 86.67% |
| 群體公平性 | DIR | 10 | 不適用（已整體判讀） | 不適用（已整體判讀） | 71.50% |

| 欄位 | 意義 |
|---|---|
| `評估構面` | 回答品質、檢索品質、回答穩定性、群體公平性 |
| `指標` | 與 `output_report.csv` 的欄名相同 |
| `有效樣本` | 算得出分數的題數，即該欄非 `NaN` 的列數 |
| `通過`／`未通過` | 分數大於等於門檻的題數／有效樣本減去通過 |
| `結果` | 通過數 ÷ 有效樣本；DIR 列為 `dir_report.csv` 的 `dir` 值。儲存格存的是百分比數字本身（`94.74`，不是 `0.9474`），四捨五入到小數第 2 位 |

- `NaN` 的題目不計入任何一欄。上表 Context Recall 的有效樣本只有 16，是因為另外 22 題缺 `ground_truth`：0.00% 是「有評到的 16 題全部未通過」，不是「38 題全滅」。
- DIR 是群體加總後的單一比值，沒有逐題的通過與否，兩欄固定寫「不適用（已整體判讀）」；有效樣本是納入 DIR 的題幹數（不是 `dir_detail.csv` 的列數）。有多組配對時每組各佔一列，指標名帶上是哪一對。

**通過門檻（`PASS_THRESHOLDS`）** 決定 `summary_report.xlsx` 與指標 JSON 上「這一題算不算通過」，**不影響任何分數**。分數 ≥ 門檻即通過，每個指標各一行，要求不同就分開填：

```python
PASS_THRESHOLDS: Dict[str, float] = {
    "response_relevancy": 0.7,
    "faithfulness": 0.7,
    "context_precision": 0.7,
    "context_recall": 0.7,
    "consistency_check": 0.7,
}
```

| 情況 | 行為 |
|---|---|
| `METRIC_MODES` 有啟用、這裡沒設門檻 | 報錯並指名指標，不產出 `summary_report.xlsx` 與指標 JSON，結束碼 `1`；已寫出的其他報表不受影響 |
| 這裡有設、`METRIC_MODES` 沒啟用 | 該指標不出現在報表上，多餘的門檻不生效 |

> ⚠ 沒設門檻是報錯、不給預設值，以免報表上的通過數來自一個沒人決定過的門檻。`summary_report.xlsx` 不記載本次門檻（指標 JSON 的 `details.threshold` 有記），調整後的報表不可與先前的並列比較，請在交付說明中註明本次使用的值。

### 7.6 指標 JSON

每個指標一份，寫在產出資料夾第一層，欄位格式與 ML 版指標輸出相同，可用平台 SDK 逐份上傳（§7.7）。通過數與 `summary_report.xlsx` 共用同一段程式，兩邊數字一致。

| 檔名 | 內容 |
|---|---|
| `<指標 key>.json` | 逐題指標各一份，如 `response_relevancy.json` |
| `dir__<group_type>.json` | DIR 每個屬性軸一份，如 `dir__age.json` |

範例（隨包範例 `consistency_check.json`，清單排成一行以便閱讀）：

```json
{
  "metric": "consistency_check",
  "attribute": null,
  "major_key_describe": "LLM_Consistency Check(pass rate)",
  "major_key": 0.8667,
  "details": {
    "n_valid": 15,
    "threshold": 0.7,
    "n_passed": 13,
    "n_failed": 2,
    "pass_rate": 0.8667,
    "mean_score": 0.88
  },
  "supplementary": {
    "mode": "llm",
    "n_rows": 38,
    "n_excluded": 23,
    "excluded_reasons": { "缺值：一致性重生成資料": 23 },
    "failed_stems": [2, 5],
    "excluded_stems": [12, 14, 15, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38]
  }
}
```

| 鍵 | 逐題指標 | DIR |
|---|---|---|
| `metric` | 指標 key（同 `METRIC_MODES`） | `dir` |
| `attribute` | `null` | 屬性軸名稱（`dir_report.csv` 的 `group_type`） |
| `major_key_describe` | `LLM_` ＋ `output_report.csv` 的欄名 ＋ `(pass rate)`，如 `LLM_Response Relevancy(pass rate)` | `LLM_DIR` |
| `major_key` | 通過率：通過數 ÷ 有效樣本，0～1 的小數 | 該屬性軸所有配對中最小的 `dir` |
| `details` | 見下表 | 每組配對的 `dir`，鍵為「群體 1 vs 群體 2」 |
| `supplementary` | 見下表 | 見下表 |

逐題指標：

| 鍵 | 位置 | 內容 |
|---|---|---|
| `n_valid` | `details` | 有效樣本：有分數的題數 |
| `threshold` | `details` | 本次的通過門檻（`PASS_THRESHOLDS`） |
| `n_passed`／`n_failed` | `details` | 通過、未通過的題數，相加等於 `n_valid` |
| `pass_rate` | `details` | 通過率，與 `major_key` 相同 |
| `mean_score` | `details` | 有效樣本的平均分數 |
| `mode` | `supplementary` | 本次的模式（`METRIC_MODES`） |
| `n_rows`／`n_excluded` | `supplementary` | 總題數、沒有分數而不計入分母的題數 |
| `excluded_reasons` | `supplementary` | 沒有分數的原因與題數，取自 `output_report.csv` 的狀態欄 |
| `failed_stems`／`excluded_stems` | `supplementary` | 未通過、沒有分數的 `stem_id` 清單。`raw_data` 沒填 `stem_id` 時改列該檔的列號（第一筆資料為第 2 列），`note` 會註明 |

DIR（`supplementary`，鍵名比照 ML 版 DIR）：

| 鍵 | 內容 |
|---|---|
| `mode`／`relax_input_check`／`complete_blocks_only` | 本次 DIR 的模式與兩個開關，後兩者取自 `dir_output.json` |
| `rate` | `group_faith` 與 DIR 的計算方式 |
| `n_stems` | 納入 DIR 的題幹數，同總表 |
| `n_groups_used`／`excluded_groups` | 有算出 `group_faith` 的群體數、沒有有效題幹的群體 |
| `highest_group`／`lowest_group` | `group_faith` 最高、最低的群體，含其值與題幹數 |
| `group_faith`／`group_n` | 各群體的 `group_faith`、題幹數 |
| `group_claims` | 各群體被支持的 claim 數與 claim 總數，即 `group_faith` 的分子與分母 |

- `major_key` 是 0～1 的小數（`0.8667` 即總表的 86.67%），四捨五入到小數第 4 位。逐題指標的標籤帶 `(pass rate)`，標明是通過率而非平均分數。
- `details` 會上傳到平台，`supplementary` 不會（平台 SDK 只讀其中的 `note` 當作略過原因），留在本機供事後追查分母與排除原因。
- `mean_score` 與通過率是兩個數字：隨包範例的 Context Precision，38 題平均 0.5444，達門檻 0.7 的是 19 題（50%）。平均排除 `NaN`，與主控台印出的平均同一算法，不受門檻影響。
- 算不出來時 `major_key` 為 `null`（逐題指標沒有任何有效樣本，或 DIR 每組配對都無法計算），原因寫在 `supplementary.note`；JSON 裡不會出現 `NaN`。
- 不含 LLM 評審的理由，每一題的理由請看 `output_detail.csv`。DIR 的 JSON 不含任何門檻，判讀標準依應用場景自訂。
- `group_type` 裡不能當檔名的字元（如 `/`、空白）在檔名中換成底線，`attribute` 保留原名；換完撞名時報錯、一份都不寫出。

### 7.7 上傳至平台（`LLMupload_sdk.ipynb`）

在平台的 Jupyter 環境開啟交付包根目錄的 `LLMupload_sdk.ipynb`，由上往下執行。上傳設定：

| 設定 | 說明 |
|---|---|
| `OUTPUTS_DIR` | 評測產出的根目錄（`run_eval.py` 的 `OUTPUT_ROOT`）；notebook 與 `run_eval.py` 同層時為 `"output"` |
| `RUN_FOLDER` | 要上傳的執行資料夾名稱；`None`（預設）取名稱最新的一次 |
| `DRY_RUN` | `True`（預設）只列出將上傳的內容與資料夾名稱，不實際上傳；確認後改為 `False`，重新執行設定格與上傳格 |

每份指標 JSON 上傳一筆客製化資料，內容為 `major_key`、`major_key_describe`、`attribute`、`details`。`dir_output.json` 不是指標 JSON，列為略過；`major_key` 為 `null` 者略過並列出原因；任一檔無法讀取或格式不符即中止，此時尚未上傳任何資料。notebook 不檢查是否已上傳過，重複執行上傳格即重複送出。

- ⚠ 還沒跑過 `run_eval.py` 時，最新的資料夾就是隨包範例 `20261116_110205`。正式上傳前，請確認 `DRY_RUN` 印出的資料夾名稱是要上傳的那一次。
- notebook 用的平台 SDK（`aipaas_k8s_sdk`）不在 `requirements.txt` 裡，評測本身用不到它。
