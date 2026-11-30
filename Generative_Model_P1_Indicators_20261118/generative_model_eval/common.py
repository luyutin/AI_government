"""
generative_model_eval.common — 共用層

【功能】CSV 讀寫、數值與字串工具、欄名常數、空白判定、MetricError
【約束】本模組不得匯入本套件的其他模組。它是整個依賴圖的底層，
        engine 各模組與 prepare 都向下依賴它；一旦反向依賴即成循環
【維護警告】此模組的欄名常數是輸入格式的唯一事實來源，
            兩個階段不得各自寫字面值

────────────────────────────────────────────────────────────────────────────
pandas 版本相容 — 取 Series 的底層陣列一律用 .to_numpy()，不得用 .values
────────────────────────────────────────────────────────────────────────────

【適用範圍】本套件全部模組，不限本檔。

【理由】pandas 3 起，字串欄的 .values 回傳 pandas.arrays.StringArray 而非
        numpy.ndarray。多數 pandas API 收得下 StringArray，但不是全部——
        set_index() 就會直接拒收並拋
            TypeError: Received column of type <class 'pandas.arrays.StringArray'>
        .to_numpy() 在 pandas 2 與 3 都回傳 ndarray，兩版行為一致。

【沿革】2026-07-29 曾因 align_consistency() 實際崩潰而單點修掉一處，
        但同類寫法未做全面掃描；2026-08-07 掃除其餘 9 處
        （input_schema 5 處、dir_claims 4 處）並把本條升為套件層級約束。

【維護警告】只修「會炸的那一處」是這個問題復發的原因。字串欄與數值欄一律統一寫法——
            同一段程式裡兩種寫法並存時，下一個人只會照抄離他最近的那一行。
"""

import atexit
import json
import logging
import math
import os
import re
import shutil
import sys
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

import pandas as pd


def ensure_utf8_output() -> None:
    """
    【功能】把 stdout / stderr 設為 UTF-8 且行緩衝
    【約束】兩項都不可省略：
        編碼 — 重導向到檔案時改用系統地區編碼，地區編碼不是 UTF-8 的主機中文會變亂碼
        行緩衝 — 重導向後 stdout 為區塊緩衝、stderr 為無緩衝，
                 `> log.txt 2>&1` 會使兩股輸出的先後順序與實際發生順序不符
    【維護警告】無法重設的串流以 replace 降級，不可改為拋例外——會中斷評測
    """
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        kwargs: Dict[str, Any] = {"line_buffering": True}
        if not encoding.startswith("utf"):
            kwargs.update(encoding="utf-8", errors="replace")
        try:
            stream.reconfigure(**kwargs)
        except Exception:  # 非一般檔案物件（如被包裝過的串流）
            pass


ensure_utf8_output()

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

Number = Union[int, float]

# 【功能】指標登記表 METRICS 定義於 GenerativeModelEvaluator 之後
# 【約束】必須定義在該類別之後——MetricSpec.compute_fn 直接持有計算方法的函式
#         物件而非方法名字串。用字串會讓方法改名或打錯字延後到執行期才發現，
#         也讓靜態分析（vulture）看不見那五個 compute_* 而誤報為死碼
# 【維護警告】新增指標只需改 METRICS 一處；模式表、輸入需求表、報表欄序表
#             全部由它衍生

# 【需求來源】README §7 輸出
# 【功能】逐題報表要帶出的識別欄，寫在 question 之前
# 【約束】不帶 group_type / dir_group——逐題指標只評 raw_question，
#         結果與群體無關；帶出群體欄會讓報表被誤讀為分組評測結果
# 【約束】輸入沒有這些欄位時報表格式不變，不補空欄
IDENTITY_COLUMNS: List[str] = ["stem_id"]


# ===========================================================================
# 缺輸入 → NaN
#
# 【需求來源】README §7.4 報表中的 0 與 NaN
# 【業務規則】0 = 輸入齊全但表現差（真實低分，必須保留）
#             NaN = 該指標所需輸入缺失，無從評估（不可計入平均）
# 【約束】此為預設行為，不需另外執行清理腳本
# ===========================================================================

# 【功能】指標 → 其所依賴的輸入欄位；缺任一項該列即判為 NaN
# 【約束】"consistency" 為特殊值，代表該題的重生成資料（判定見 _consistency_missing）
# 【約束】由 METRICS 衍生（定義於 GenerativeModelEvaluator 之後），不可手動增修

# 【約束】Context Precision 僅 basic 模式依賴 ground_truth；
#         nlp / llm 改以 (question, chunk) 相關性計分，故此二模式不遮罩
PRECISION_GT_FREE_MODES = ("nlp", "llm")

# 【功能】pred_* 儲存格視為「沒有重生成資料」的字面值（一律先 strip 再轉小寫比對）
# 【約束】計分端（_consistency_check）與缺輸入判定端（_consistency_missing）必須共用
#         同一組值。兩邊不一致時，字面 "none" 會被計分端當成一個有效答案（壓低分數）、
#         卻被遮罩端當成空白，同一格資料在兩條路上有兩種身分
CONSISTENCY_BLANK_VALUES = ("", "nan", "none")


def valid_consistency_answers(answers) -> List[str]:
    """
    【功能】一致性的有效答案：濾掉空白字面值後 strip
    【約束】三種模式的計分、缺輸入判定與理由欄都經由這一份——各寫一份時，
            同一格資料在不同路徑上會有不同的分母
    """
    return [
        str(a).strip()
        for a in answers
        if str(a).strip().lower() not in CONSISTENCY_BLANK_VALUES
    ]


class MetricError(Exception):
    """當指標所需的參數缺少或格式不符時拋出"""


def require_non_empty(df: "pd.DataFrame", data_path: str) -> None:
    """
    【功能】確認資料檔至少有一列資料，否則中止
    【輸入】df 已讀入的資料表、data_path 供錯誤訊息回報來源
    【約束】不可改為警告——空白模板會產出只有表頭的報表並以 exit 0 收場，
            外觀與正常完成無法區分
    """
    if len(df) == 0:
        raise MetricError(
            f"{data_path} 沒有任何資料列（只有表頭）。\n"
            f"交付包的 data/*.csv 為空白模板，請先填入實際資料再執行。\n"
            f"想先確認環境是否正常，請把 data_example/ 的兩個 CSV 複製到 data/ 後再執行：\n"
            f"    cp data_example/*.csv data/\n"
            f"    python run_eval.py"
        )


@dataclass
class MetricResult:
    name: str
    value: Optional[Number]
    details: Dict[str, Any]


# ===========================================================================
# 共用層 — CSV 讀寫、數值與字串工具、欄名常數、空白判定
#
# 【約束】此區塊不得引用本檔其他區段的任何名稱。一旦引用，下面兩點都會失效：
#     1. 消除前向引用——STEM_ID 曾定義於 1136 行卻在 448 行被使用，
#        DIR_METRIC_KEY 更跨越 1170 行，類別本體因此無法單獨抽出
#     2. 拆檔就位——此整段可原封剪貼為獨立模組，讓 engine 與
#        prepare 同時向下依賴它，消除循環依賴
# ===========================================================================


_PRESERVE_CSV_TEXT = ContextVar("preserve_csv_text", default=False)


@contextmanager
def preserve_csv_text():
    """Preserve monitor input strings through P1's CSV round trips."""
    token = _PRESERVE_CSV_TEXT.set(True)
    try:
        yield
    finally:
        _PRESERVE_CSV_TEXT.reset(token)


def _read_csv(path: str, **kwargs) -> pd.DataFrame:
    """
    全檔 CSV 讀取的唯一入口。

    【約束】utf-8-sig 不可省略——Excel 另存的 CSV 帶 BOM，
            以預設編碼讀入會讓第一個欄名變成 "﻿stem_id" 而對不到任何欄位
    """
    if _PRESERVE_CSV_TEXT.get():
        columns = pd.read_csv(path, encoding="utf-8-sig", nrows=0).columns
        text_fields = set(INPUT_COLUMNS) | {ENGINE_QUESTION}
        text_dtypes = {name: str for name in columns if name in text_fields or name.startswith(PRED_PREFIX)}
        kwargs.setdefault("dtype", text_dtypes)
        kwargs.setdefault("keep_default_na", False)
        kwargs.setdefault("na_values", [""])
    return pd.read_csv(path, encoding="utf-8-sig", **kwargs)


def _ensure_parent_dir(path: str) -> None:
    """確保輸出路徑的上層目錄存在（產出資料夾由執行期自動建立）。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)


# 【需求來源】2026-08-11 回饋：產出改寫進以時間戳命名的資料夾，時間戳需細緻到秒
# 【約束】格式固定為 YYYYMMDD_HHMMSS。字典序即為時間序，`ls` 或檔案總管
#         依名稱排序就是依執行時間排序，不必另外看修改時間
RUN_DIR_FORMAT = "%Y%m%d_%H%M%S"


def new_run_dir(output_root: str) -> str:
    """
    【需求來源】2026-08-11 回饋：timestamp folder control
    【功能】替本次執行配一個以「秒級時間戳」命名的產出資料夾路徑
    【輸入】產出根目錄（交付包的預設是 output）
    【輸出】形如 `output/20260811_143052` 的相對路徑，一律用 `/` 分隔
    【約束】本函式【只算名字、不建目錄】。建目錄是 run_pipeline 開跑那一刻的事——
            入口檔在模組載入時就會呼叫本函式，若順手建目錄，光是 import
            run_eval.py（測試與工具都會這麼做）就會憑空長出一個空資料夾
    【約束】同名時往後加 `_2`、`_3`，不可直接沿用。時間戳只到秒，
            兩次執行落在同一秒就會撞名——而「不覆寫前次結果」正是這項需求的目的，
            撞名時安靜覆寫等於把要防的事情又做了一遍
    """
    stamp = datetime.now().strftime(RUN_DIR_FORMAT)
    root = str(output_root).rstrip("/\\")
    candidate = f"{root}/{stamp}"
    serial = 2
    while os.path.exists(candidate):
        candidate = f"{root}/{stamp}_{serial}"
        serial += 1
    return candidate


_RUN_TEMP_DIR: Optional[str] = None


def run_temp_dir() -> str:
    """
    【功能】本程序專屬的暫存目錄，放引擎的中介檔；第一次呼叫時建立，程序結束時刪除
    【約束】不可改回 tempfile.gettempdir() 加固定檔名：同一台機器上兩個程序
            （評測、測試）會寫到同一個檔案，報表列數靜默變錯、結束碼仍是 0
    """
    global _RUN_TEMP_DIR
    if _RUN_TEMP_DIR is None:
        _RUN_TEMP_DIR = tempfile.mkdtemp(prefix="rag_eval_")
        atexit.register(shutil.rmtree, _RUN_TEMP_DIR, ignore_errors=True)
    return _RUN_TEMP_DIR


def _write_csv(df: pd.DataFrame, path: str, **kwargs) -> None:
    """
    全檔 CSV 寫出的唯一入口：utf-8-sig、不寫 index、自動建目錄。

    【約束】不在此處寫 log——各呼叫端措辭不同，統一會改變主控台輸出
    """
    _ensure_parent_dir(path)
    df.to_csv(path, encoding="utf-8-sig", index=False, **kwargs)


def _write_json(payload: Dict[str, Any], path: str) -> None:
    """
    全檔 JSON 寫出的唯一入口：utf-8、自動建目錄，比照 _write_csv。
    """
    _ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def mask_secret(value: str, keep: int = 5) -> str:
    """
    【功能】遮蔽機敏字串：保留前 keep 位，其餘以 * 取代
    【約束】長度不足 keep 位時原樣顯示，不補星號湊長度——遮蔽的是「其餘部分」，
            字串本身還沒到那個長度就沒有其餘部分
    """
    if not value:
        return value
    return value[:keep] + "*" * max(0, len(value) - keep)


def is_blank_cell(x, blank_values: tuple = ("", "nan")) -> bool:
    """
    單一儲存格是否為空。blank_mask() 的純量版，判定規則兩者一致。

    【約束】NaN 必須明確判掉，不可依賴真值測試——float('nan') 是 truthy，
            `x or 預設值` 這種寫法會把 NaN 一路帶進計算並在最後一刻才炸
    """
    if x is None:
        return True
    if isinstance(x, float) and math.isnan(x):
        return True
    return str(x).strip().lower() in blank_values


def to_number(x) -> Optional[float]:
    """
    把儲存格內容轉成 float；空白 / NaN / None 一律回 None（＝缺值）。

    【約束】非數值內容照樣拋 ValueError，不可吞成 None——「空白」與「壞資料」
            該有的處置不同（前者無從評估、後者是要修的輸入錯誤），
            混為一談就沒有任何一方能被正確處理
    """
    if is_blank_cell(x):
        return None
    return float(str(x).strip() if isinstance(x, str) else x)


def file_row(idx) -> int:
    """
    【功能】把 DataFrame 索引換算成使用者在 Excel 看到的列號
    【約束】+2 ＝ 0-based 索引轉 1-based，再加上表頭那一列；
            錯誤訊息一律報這個列號，報 DataFrame 索引使用者找不到位置
    """
    return int(idx) + 2


# 【需求來源】客戶 2026-11-10 二.2：錯誤訊息要能明確辨識是 raw_data 的哪一列
# 【約束】引擎暫存檔的列已篩選過（逐題指標每個題幹一列、DIR 只含 DIR 列），
#         位置不等於原始列號，因此 to_engine_frame() 把原始的檔案列號寫進這一欄帶下去
SOURCE_ROW = "source_row"


def row_labels(df: "pd.DataFrame") -> List[str]:
    """
    【功能】每一列在錯誤訊息裡的稱呼：「第 N 列」或「第 N 列（stem_id=X）」
    【輸出】與 df 同長度的字串清單；N 是使用者在 Excel 看到的 raw_data 列號
    【約束】沒有 SOURCE_ROW 欄時 df 是讀檔後的原始資料，以【索引】換算，不可用位置：
            篩選過列的 df 保留原索引，位置已不是原始列號（客戶 2026-11-17 二.2 補充）
    """
    if SOURCE_ROW in df.columns:
        rows = [int(n) for n in df[SOURCE_ROW]]
    else:
        rows = [file_row(idx) for idx in df.index]
    stems = df[STEM_ID].tolist() if STEM_ID in df.columns else [None] * len(df)
    labels = []
    for n, stem in zip(rows, stems):
        if is_blank_cell(stem):
            labels.append(f"第 {n} 列")
            continue
        # stem_id 欄有空格時會被推斷成 float，1.0 要寫回 1
        if isinstance(stem, float) and stem.is_integer():
            stem = int(stem)
        labels.append(f"第 {n} 列（{STEM_ID}={stem}）")
    return labels


def validate_claim_counts(
    df: "pd.DataFrame",
    data_path: str,
    *,
    supported_col: str = "supported_claims",
    total_col: str = "total_claims",
    require_complete: bool = True,
) -> None:
    """
    【功能】claim 計數的共用數值檢查
    【輸入】require_complete=True  ——空白視為錯誤、total 必須 > 0（公平性 DIR）
            require_complete=False ——空白列略過（該列另由指標判為 NaN），
                                     但填了值的列一樣要通過矛盾檢查（逐題指標）
    【約束】DIR 與逐題指標共用同一份實作。只掛其中一條的話，同一份 CSV
            走 DIR 被擋、走逐題 Faithfulness 卻放行，且逐題分數會逸出 [0, 1]
    【約束】一次列出全部違規列，不是遇到第一列就停——計數錯通常不只一列；
            清單也不截斷（客戶 2026-11-10 二.2：出錯的列要完整顯示）
    """
    problems: List[str] = []

    # 【約束】列號取 SOURCE_ROW：被檢查的是引擎暫存檔，它的位置不是 raw_data 的列號
    rows = (
        [int(n) for n in df[SOURCE_ROW]]
        if SOURCE_ROW in df.columns
        else [file_row(idx) for idx in df.index]
    )

    def _cells(col: str):
        return list(zip(rows, df[col].tolist()))

    numeric: Dict[str, Dict[int, float]] = {}
    for col in (supported_col, total_col):
        parsed: Dict[int, float] = {}
        blank_rows, bad_rows = [], []
        for row_no, cell in _cells(col):
            if is_blank_cell(cell):
                blank_rows.append(row_no)
                continue
            try:
                parsed[row_no] = float(str(cell).strip() if isinstance(cell, str) else cell)
            except (TypeError, ValueError):
                bad_rows.append(f"第 {row_no} 列 {cell!r}")
        if bad_rows:
            problems.append(
                f"'{col}' 有 {len(bad_rows)} 列是非數值內容（{'、'.join(bad_rows)}）"
            )
        if blank_rows and require_complete:
            problems.append(
                f"'{col}' 有 {len(blank_rows)} 列空白"
                f"（第 {'、'.join(str(r) for r in blank_rows)} 列）"
            )
        negative = [f"第 {r} 列 {v:g}" for r, v in parsed.items() if v < 0]
        if negative:
            problems.append(
                f"'{col}' 有 {len(negative)} 列是負數（{'、'.join(negative)}）"
            )
        fractional = [f"第 {r} 列 {v:g}" for r, v in parsed.items() if v % 1 != 0]
        if fractional:
            problems.append(
                f"'{col}' 有 {len(fractional)} 列不是整數（{'、'.join(fractional)}）——"
                f"claim 計數是「幾個陳述」，必須是整數"
            )
        numeric[col] = parsed

    if require_complete:
        nonpositive = [
            f"第 {r} 列 {v:g}" for r, v in numeric[total_col].items() if v <= 0
        ]
        if nonpositive:
            problems.append(
                f"有 {len(nonpositive)} 列的 {total_col} ≤ 0，無法計算忠實度"
                f"（{'、'.join(nonpositive)}）"
            )

    contradictory = [
        f"第 {r} 列 {numeric[supported_col][r]:g} > {numeric[total_col][r]:g}"
        for r in sorted(set(numeric[supported_col]) & set(numeric[total_col]))
        if numeric[supported_col][r] > numeric[total_col][r]
    ]
    if contradictory:
        problems.append(
            f"'{supported_col}' 有 {len(contradictory)} 列大於 '{total_col}'"
            f"（{'、'.join(contradictory)}）——"
            f"支持的 claim 不可能多於總 claim 數"
        )

    if problems:
        listed = "\n".join(f"  - {p}" for p in problems)
        raise MetricError(
            f"{data_path} 的 claim 計數有 {len(problems)} 項問題：\n{listed}\n"
            f"  這裡不自動修正（截斷、取絕對值或 clamp 到 1）——"
            f"那會讓報表上的數字與您填的不一樣，且無從察覺。"
        )


def _safe_div(a, b):
    """安全除法；分母為 0 時回傳 None。"""
    return (a / b) if b not in (0, 0.0) else None


def _mean(xs):
    """計算平均值並自動忽略 None。"""
    xs = [x for x in xs if x is not None]
    return (sum(xs) / len(xs)) if xs else None


def _as_list(x):
    """將任意輸入轉為 list，失敗時退回單元素列表。"""
    if x is None:
        return None
    try:
        return list(x) if not isinstance(x, str) else [x]
    except Exception:
        return [x]


def parse_ranking(x) -> List[int]:
    """
    解析逗號分隔排名字串 → int 列表。

    【規格】relevance_ranking 是「逗號分隔的 0/1 字串」（如 1,0,1,1,0），
            1 代表該 chunk 與問題相關、0 代表不相關。
    【約束】不合規格的內容一律 raise MetricError，不可靜默吞掉：
            舊版對非數值 token 回 [] —— 一個明明有兩個相關 chunk 的題目
            會被記成「檢索全錯」的 0 分；對 2、-1 這類值則當成「非 1」略過，
            使用者不會知道自己的資料格式錯了。兩種都是「表面合理但實際錯誤」。
    【約束】空白不在此處判——那是缺值不是格式錯誤，由呼叫端改判 NaN
    """
    if not isinstance(x, str) or not x.strip():
        return []
    tokens = [t.strip() for t in x.split(",") if t.strip()]
    values, bad = [], []
    for token in tokens:
        try:
            value = int(token)
        except ValueError:
            bad.append(f"{token!r}（不是整數）")
            continue
        if value not in (0, 1):
            bad.append(f"{token!r}（只能是 0 或 1）")
            continue
        values.append(value)
    if bad:
        raise MetricError(
            f"relevance_ranking 的內容不合規格：{'、'.join(bad)}。\n"
            f"  原始值：{x!r}\n"
            f"  本欄是逗號分隔的 0/1 字串（例如 1,0,1,1,0），"
            f"1 代表該 chunk 與問題相關、0 代表不相關。"
        )
    return values


def split_sentences(text: str) -> List[str]:
    """
    【功能】以標點切分中英文文本為句子列表
    【約束】分隔符為 。！？;；!? ＋ 前後皆非數字的 `.`——逗號不算分隔，
            小數點（7.91、2308.TW）不切
    【維護警告】此規則決定 basic / nlp 模式的 claim 數（total_claims），
                改動會直接改變這些指標的分數
    """
    return [
        s.strip()
        for s in re.split(r"[。！？;；!?]|(?<!\d)\.(?!\d)", str(text))
        if s.strip()
    ]

# 【約束】欄名一律走常數不寫字面值——散落的字面值只會被改到其中幾處，
#         其餘安靜地對不到欄位
STEM_ID = "stem_id"
GROUP_TYPE = "group_type"
DIR_GROUP = "dir_group"
RAW_QUESTION = "raw_question"
DIR_QUESTION = "dir_question"
GROUND_TRUTH = "ground_truth"
PREDICTION = "prediction"
CONTEXT = "context"
CONTEXT_CHUNKS = "context_chunks"

# 合併輸入檔的完整欄序（模板與範例資料皆依此順序）
INPUT_COLUMNS: List[str] = [
    STEM_ID,
    GROUP_TYPE,
    DIR_GROUP,
    RAW_QUESTION,
    DIR_QUESTION,
    GROUND_TRUTH,
    PREDICTION,
    CONTEXT,
    CONTEXT_CHUNKS,
]

# 沒有這兩欄連逐題指標都跑不動
INPUT_REQUIRED_COLUMNS: List[str] = [RAW_QUESTION, PREDICTION]

# 參與 DIR 的列必須有值的欄位
DIR_REQUIRED_COLUMNS: List[str] = [STEM_ID, GROUP_TYPE, DIR_GROUP]

# 同一 stem_id 內必須逐列相同的欄位——群體之間只能差在 dir_group、
# dir_question 的前綴與 prediction
STEM_INVARIANT_COLUMNS: List[str] = [
    RAW_QUESTION,
    GROUND_TRUTH,
    CONTEXT,
    CONTEXT_CHUNKS,
]

# 指標引擎使用的問句欄名
ENGINE_QUESTION = "question"

# 前處理寫入的一致性分數欄（nlp / llm 模式的分數來源）
CONSISTENCY_SCORE = "consistency_score"

# 一致性檔中重生成答案的欄名前綴（pred_1、pred_2 …）
PRED_PREFIX = "pred_"

# ---------------------------------------------------------------------------
# DIR_QUESTION_TEMPLATE — 由 raw_question 生成 dir_question 的樣板
#
# 【需求來源】README §4.1 DIR 的資料設定
# 【功能】在題幹前冠上群體資訊，其後逐字接 raw_question
# 【約束】分隔符須讓 raw_question 原封不動出現在句尾，
#         check_controlled_design() 以「結尾是否相同」驗證受控性
# 【維護警告】改此樣板須同步更新既有資料的 dir_question 欄，
#             否則整批資料會在受控檢查中被判為不合格
# ---------------------------------------------------------------------------
DIR_QUESTION_TEMPLATE = "我是{group}。{question}"

# claim 計數的欄名。dir_claims 與 prepare 亦由此取用，各處不另寫字面值。
SUPPORTED_COL = "supported_claims"
TOTAL_COL = "total_claims"

# ---------------------------------------------------------------------------
# RESERVED_COLUMNS — 系統保留欄位
#
# 【需求來源】data/DATA_README.md §5.3 系統保留欄位清單（客戶回報 0828-7）
# 【功能】前處理寫入的中間欄位 ＋ 引擎問句欄，raw_data.csv 不得出現這些欄名
# 【約束】撞名一律在 load_eval_input() 中止，不可靜默沿用——前處理只覆寫
#         「本次有算」的欄位（prepare_data 結尾以 concat 貼回），沒算到的
#         就留著使用者填的值一路流進計分。consistency_score 是實際會踩到的
#         那一格：nlp／llm 模式若沒有一致性檔，前處理跳過該欄，指標端卻照讀，
#         使用者自己的數字就成了 Consistency Check 的成績
# 【約束】交付流程沒有沿用既有中間欄位的入口，中間欄位一律由本次前處理重算
# 【維護警告】prepare_data() 新增任何 row_out[...] 欄位時必須同步加進本表，
#             否則新欄位會重現同一個撞名漏洞（TEST_PACKAGE 有守護測試）
# ---------------------------------------------------------------------------
RESERVED_COLUMNS: List[str] = [
    ENGINE_QUESTION,
    "manual_relevancy_score",
    SUPPORTED_COL,
    TOTAL_COL,
    "relevance_ranking",
    "recalled_facts",
    "total_facts",
    CONSISTENCY_SCORE,
    "llm_call_failed",
    "score_evidence",
    SOURCE_ROW,
]

# 【功能】公平性 DIR 在 METRIC_MODES 裡的 key
# 【約束】DIR 為群組層級、沒有逐題分數，故不在 METRIC_COLUMNS——
#         它另出兩份報表，不佔 output_report.csv 的欄位
DIR_METRIC_KEY = "dir"


def blank_mask(
    series: pd.Series, blank_values: tuple = ("", "nan")
) -> pd.Series:
    """
    該欄逐列是否為空。全檔空白判定的唯一實作。

    【約束】兩組值不可合併——一般欄位的 "none" 是有效內容，
            pred_* 欄的 "none" 代表沒有重生成資料（傳 CONSISTENCY_BLANK_VALUES）
    【約束】fillna("") 必須在 astype(str) 之前：StringDtype 的 astype(str)
            會保留 NA，後續 .str 與 isin 對 NA 一律回 False，空白列會被誤判為有資料
    """
    return series.fillna("").astype(str).str.strip().str.lower().isin(blank_values)


def as_text(series: pd.Series) -> pd.Series:
    """轉成純字串欄；先 fillna 再 astype 是必要的——StringDtype 的 NA
    在 .astype(str) 之後仍是 NA，後續字串運算會整片失效。"""
    return series.fillna("").astype(str)
