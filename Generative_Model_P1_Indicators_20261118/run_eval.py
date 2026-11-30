"""
run_eval.py — RAG 評測系統的唯一入口與設定檔

【需求來源】README §0 快速開始
【功能】提供評測系統的所有可調設定，並以單一指令執行兩個階段
【輸入】data/raw_data.csv、data/consistency_data.csv
【輸出】output/<執行時間>/ 底下的 output_report.csv、dir_report.csv、
        dir_detail.csv、dir_output.json、summary_report.xlsx，
        以及每個指標一份的指標 JSON（<指標 key>.json、dir__<group_type>.json）
【約束】本檔只放設定與入口；流程控制、格式驗證與指標公式一律不寫在此
【約束】模型相關設定（LLM 後端、連線資訊、金鑰、NLP 模型來源）一律不寫在本檔，
        改由同目錄的 .env 匯入。本檔只留「評測要怎麼做」的設定
【維護警告】新增設定項時須同步加入 SETTINGS，否則不會傳進執行流程

    python run_eval.py          唯一的執行方式（沒有命令列參數）

設定分成兩處，界線是「換環境要不要改」：

    .env         換部署環境就要改的：LLM 後端與連線資訊、API 金鑰、
                 NLP 模型來源路徑。範本見 .env.example
    本檔         換評測目的才要改的：跑哪些指標、各指標用什麼模式、
                 檔案路徑、資料聲明

要停掉某個指標，把 METRIC_MODES 裡的那一行註解掉即可。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

from generative_model_eval import (
    EvalSettings,
    MetricError,
    load_env_config,
    new_run_dir,
    run_pipeline,
)
from generative_model_eval.metric_json import write_metric_jsons
from generative_model_eval.summary_report import write_summary_report

# ═══════════════════════════════════════════════════════════════════════════
# 檔案路徑
# ═══════════════════════════════════════════════════════════════════════════

# 【需求來源】README §0 快速開始的資料夾結構
# 【約束】輸入放 data/、產出放 output/；產出資料夾由執行期自動建立
# 【用法】兩個輸入檔可用 CSV 或 Parquet，依副檔名判斷，兩份可以不同格式。
#         例如改用 Parquet：RAW_DATA_FILE = "data/raw_data.parquet"
RAW_DATA_FILE = "data/raw_data.csv"
CONSISTENCY_DATA_FILE = "data/consistency_data.csv"

# ─────────────────────────────────────────────────────────────────────────
# OUTPUT_ROOT / OUTPUT_DIR — 產出位置
#
# 【需求來源】2026-08-11 回饋：產出改寫進以時間戳命名的資料夾，時間戳需細緻到秒
# 【功能】每次執行各自寫進 output/<YYYYMMDD_HHMMSS>/，歷次結果全部保留
# 【約束】OUTPUT_DIR 在本檔載入時就決定，整次執行共用同一個值——
#         若改成每份報表各算一次，執行跨過整秒時三份報表會散在兩個資料夾
# 【約束】要改的是 OUTPUT_ROOT。把 OUTPUT_DIR 直接寫死成固定字串，
#         就退回舊行為（重跑覆寫前次結果），這正是本次要移除的
# ─────────────────────────────────────────────────────────────────────────
OUTPUT_ROOT = "output"
OUTPUT_DIR = new_run_dir(OUTPUT_ROOT)
OUTPUT_FILE = f"{OUTPUT_DIR}/output_report.csv"
# 【需求來源】2026-09-14 客戶要求：報表要看得出「這個分數是怎麼算出來的」
# 【功能】逐題的評分理由明細。欄位 ＝ output_report.csv 的每一欄，
#         再於每個指標的狀態欄右側補「理由」「證據」兩欄
# 【約束】理由一律產出，沒有開關可關——措辭與截斷長度都是內部常數
#         （見 generative_model_eval/detail_report.py），不在本檔調整
DETAIL_FILE = f"{OUTPUT_DIR}/output_detail.csv"
DIR_GROUP_REPORT = f"{OUTPUT_DIR}/dir_report.csv"
DIR_FAITH_REPORT = f"{OUTPUT_DIR}/dir_detail.csv"
DIR_JSON_REPORT = f"{OUTPUT_DIR}/dir_output.json"
SUMMARY_REPORT = f"{OUTPUT_DIR}/summary_report.xlsx"


# ═══════════════════════════════════════════════════════════════════════════
# 評估模式
# ═══════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────
# METRIC_MODES — 要監控哪些指標，以及各自的計算模式
#
# 【需求來源】README §5 評估模式（指標開關、三種評估模式、各指標支援的模式）
# 【開關方式】把整行註解掉 ＝ 該指標本次不執行
#             逐題指標被註解 → output_report.csv 不會有該欄
#             "dir" 被註解     → 整個公平性 DIR 階段不執行
# 【可填值】basic（規則與語義相似度）／nlp（NLI 與 Cross-Encoder）／llm（逐條查核）
# 【約束】填入不合法的模式會在前置檢查階段中止
# 【約束】名稱拼錯會直接報錯，不會被當成「已停用」默默略過
# 【約束】全部註解掉會直接報錯中止——空報表卻以成功收場無從察覺
# 【約束】"dir" 為群組層級指標，另出 dir_report.csv / dir_detail.csv，
#         不佔 output_report.csv 的欄位；正式評測請設為 llm
#         （模式差異對結論的影響見 docs/DIR_group_faith_method.md §3、§7）
#
# ─────────────────────────────────────────────────────────────────────────
# 【約束】"faithfulness" 與 "dir" 兩者只要同時啟用，模式就必須【完全相同】，
#         不同會在前置檢查直接中止（載入任何模型之前）。
#
#         兩者用的是同一個公式（supported_claims / total_claims）與同一批
#         claim 計數：逐題 Faithfulness 是每一列各自的比值，DIR 是把同一批
#         計數依群體加總後相除。模式不同會讓同一列算出兩種計數，
#         output_report.csv 與 dir_detail.csv 的數字從此無從對照，
#         而兩份報表格式完全正常、看不出有問題。
#
#         要換模式請【兩行一起改】：
#             正式評測      兩者皆 "llm"
#             不想連 LLM    兩者皆 "nlp"（或 "basic"，但見上方 §3、§7 的警語）
#
# 【約束】輸入檔若自帶 supported_claims / total_claims 兩欄且每一列都有值，
#         兩個階段一律直接採用該計數（不載模型、不連 LLM），此時上面兩行的
#         模式不生效。來源會印在主控台，也會寫進 dir_output.json 的 faith_source
# ─────────────────────────────────────────────────────────────────────────
# 【需求來源】2026-08-31 會議結論：所有指標的推薦模式一律為 llm
# 【成本】全 llm 是逐條查核，呼叫數遠高於 nlp。客戶資料實測：
#         38 題幹 ＋ DIR 20 列約 900 次 LLM 呼叫，本機 14B 模型約 20 分鐘。
#         改用付費 API 前請先估算費用
METRIC_MODES: Dict[str, str] = {
    "response_relevancy": "llm",
    "faithfulness": "llm",
    "context_precision": "llm",
    "context_recall": "llm",
    "consistency_check": "llm",
    "dir": "llm",
}


# ═══════════════════════════════════════════════════════════════════════════
# 執行選項
# ═══════════════════════════════════════════════════════════════════════════

# 【需求來源】README §4.1 DIR 的資料設定
# 【功能】反事實設計檢查未通過時只警告不中止
# 【約束】設為 True 時群體間的落差將無法歸因於身分，僅供資料整備期使用
RELAX_INPUT_CHECK = False

# 【需求來源】README §4.1 DIR 的資料設定
# 【功能】DIR 只採「每組都有」的完整成對題幹
DIR_COMPLETE_BLOCKS_ONLY = False


# ═══════════════════════════════════════════════════════════════════════════
# 相似度門檻
#
# 【約束】兩者直接改變分數。調整後與先前產出的報表不可並列比較，
#         請在報表交付說明中註明本次使用的值。
# ═══════════════════════════════════════════════════════════════════════════

# 【功能】basic 模式下，claim 與 context 的相似度達此值即視為「被支持」
# 【影響範圍】RAG Response Faithfulness、RAG Context Recall、公平性 DIR
SIMILARITY_THRESHOLD = 0.6

# 【功能】nlp 模式下，兩個重生成答案的相似度達此值即視為「同一群」
# 【影響範圍】Consistency Check（僅 nlp 模式；basic 模式為字串完全相同）
CONSISTENCY_NLP_THRESHOLD = 0.85


# ═══════════════════════════════════════════════════════════════════════════
# 結果分析報告的通過門檻
# ═══════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────
# PASS_THRESHOLDS — 每個逐題指標「這一題算通過」的分數下限
#
# 【需求來源】2026-09-09 回饋：多產一份結果分析報告，門檻可自訂
# 【功能】只用於 summary_report.xlsx 的通過／未通過計數，以及指標 JSON 的
#         major_key（通過率）：分數 >= 門檻即通過
# 【約束】不影響任何指標的計算，也不改 output_report.csv 的任何一格。
#         要改分數本身請調上面的 SIMILARITY_THRESHOLD，不是這裡
# 【約束】分數為 NaN（缺輸入、LLM 失敗）的題目不計入有效樣本，
#         既不算通過也不算未通過
# 【約束】METRIC_MODES 有啟用、這裡卻沒設門檻的指標會直接報錯中止。
#         給一個預設值的話，報表上的通過數會來自一個沒人決定過的門檻
# 【約束】門檻直接決定報表上的通過率，而報表本身不會記載用了什麼門檻。
#         調整後與先前產出的報表不可並列比較，請在報表交付說明中註明本次使用的值
# 【約束】DIR 不在此表：它是群體加總後的單一比值，沒有逐題的通過與否，
#         報表上該兩欄固定標示「不適用（已整體判讀）」
# ─────────────────────────────────────────────────────────────────────────
PASS_THRESHOLDS: Dict[str, float] = {
    "response_relevancy": 0.7,
    "faithfulness": 0.7,
    "context_precision": 0.7,
    "context_recall": 0.7,
    "consistency_check": 0.7,
}


# ═══════════════════════════════════════════════════════════════════════════
# 模型與 LLM 來源 — 全部來自 .env，本檔不放任何值
#
# 【需求來源】2026-08-07 回饋：MODEL_CONFIG / LLM_CONFIG / LLM_PROVIDER
#             連同 API 金鑰一律移至 .env，並以扁平變數表示
# 【功能】讀 .env → 組出 llm_provider / llm_config / model_config 並逐項驗證
# 【約束】本檔不得再出現 os.getenv("...")。變數名稱的唯一事實來源是
#         generative_model_eval/env_config.py 的對照表；兩處各寫一份，
#         改名時只會改到其中一處
# 【約束】require_llm 由 METRIC_MODES 推導：README §2.3 明載 basic / nlp 模式下
#         LLM 設定不影響結果，此時不應因為 .env 沒填而讓整個流程失敗
# 【約束】驗證在此就做完，早於 run_pipeline 的前置檢查——.env 寫錯屬於
#         「連設定都還沒組好」，應該是最早失敗的一關
#
# .env 的變數清單與說明見 .env.example 與 README §2.3。
# ═══════════════════════════════════════════════════════════════════════════

# 【約束】.env 有問題時印出乾淨訊息並以 exit code 1 收場，不可讓例外直接往上拋。
#         未攔截的 MetricError 會印出一整段 traceback，把「哪個變數填錯」
#         這句關鍵訊息埋在最後一行——第一眼看到的會是程式壞了
try:
    ENV = load_env_config(
        Path(__file__).parent,
        require_llm=any(mode == "llm" for mode in METRIC_MODES.values()),
    )
except MetricError as exc:
    print(f"\n[設定錯誤] {exc}\n", file=sys.stderr)
    raise SystemExit(1) from None

LLM_PROVIDER: str = ENV.llm_provider
LLM_CONFIG: Dict[str, Any] = ENV.llm_config
MODEL_CONFIG: Dict[str, Any] = ENV.model_config


# ═══════════════════════════════════════════════════════════════════════════
# 資料來源聲明
# ═══════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────
# DATA_DISCLAIMER — 附加在每一份 DIR 報表末尾的聲明列
#
# 【功能】標註本次資料的性質，供報表單獨轉寄時識別
# 【約束】預設為空，即不加註任何聲明；正式評測資料不需填寫
# 【適用情境】擬真／捏造的測試資料、抽樣子集、環境驗證用的範例資料
# 【維護警告】不可改為預設有值——正式評測會產出自我否定的報表
# ─────────────────────────────────────────────────────────────────────────
DATA_DISCLAIMER = ""


# ═══════════════════════════════════════════════════════════════════════════
# 入口
# ═══════════════════════════════════════════════════════════════════════════

# 【約束】上方所有設定都必須列於此，未列入者不會傳進執行流程
SETTINGS = EvalSettings(
    raw_data=RAW_DATA_FILE,
    consistency_data=CONSISTENCY_DATA_FILE,
    output_dir=OUTPUT_DIR,
    output=OUTPUT_FILE,
    detail=DETAIL_FILE,
    dir_group_report=DIR_GROUP_REPORT,
    dir_faith_report=DIR_FAITH_REPORT,
    dir_json_report=DIR_JSON_REPORT,
    metric_modes=METRIC_MODES,
    model_config=MODEL_CONFIG,
    llm_provider=LLM_PROVIDER,
    llm_config=LLM_CONFIG,
    relax_input_check=RELAX_INPUT_CHECK,
    complete_blocks_only=DIR_COMPLETE_BLOCKS_ONLY,
    disclaimer=DATA_DISCLAIMER,
    similarity_threshold=SIMILARITY_THRESHOLD,
    consistency_nlp_threshold=CONSISTENCY_NLP_THRESHOLD,
)


def main() -> int:
    """
    【功能】依 METRIC_MODES 啟用的指標執行兩個階段
    【輸出】exit code：0 = 啟用的階段全部完成；1 = 設定錯誤、有階段失敗，
            或因資料不齊被略過
    【約束】不接受命令列參數——所有設定的唯一來源是本檔的常數
    【約束】傳入參數時直接報錯而非默默忽略：舊版的 --only / --metrics
            已移除，默默忽略會讓使用者以為設定生效了
    """
    if len(sys.argv) > 1:
        print(
            f"\n[參數錯誤] run_eval.py 不接受命令列參數（收到 {sys.argv[1:]}）。\n"
            "本系統只有一種執行方式：python run_eval.py\n"
            "要調整跑哪些指標、各指標的模式、檔案路徑或 LLM 位址，"
            "請直接修改 run_eval.py 的常數；\n"
            "不需要的指標把 METRIC_MODES 裡那一行註解掉即可。\n",
            file=sys.stderr,
        )
        return 1
    code = run_pipeline(SETTINGS)

    # ─────────────────────────────────────────────────────────────────────
    # 結果分析報告與指標 JSON
    #
    # 【約束】排在 run_pipeline【之後】而非併入它的階段迴圈：兩者只是把
    #         已寫出的報表讀回來再統計一次，不重算任何指標，也不該在評測
    #         階段失敗時跟著失敗
    # 【約束】評測階段失敗時仍照樣產出——跑完的那部分結果正是失敗後最需要看的
    # 【約束】exit code 不因產出成功而由 1 變 0：階段失敗的事實不會因為
    #         多了一份統計就消失
    # ─────────────────────────────────────────────────────────────────────
    try:
        write_summary_report(OUTPUT_DIR, PASS_THRESHOLDS, SUMMARY_REPORT)
        write_metric_jsons(OUTPUT_DIR, PASS_THRESHOLDS, METRIC_MODES)
    except MetricError as exc:
        print(f"\n[設定錯誤] {exc}\n", file=sys.stderr)
        return 1
    return code


if __name__ == "__main__":
    raise SystemExit(main())
