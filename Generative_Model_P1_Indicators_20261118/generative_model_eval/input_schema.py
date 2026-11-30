"""
generative_model_eval.input_schema — 輸入格式契約

【需求來源】README §3.2 raw_data 評測輸入
【規格文件】data/DATA_README.md §2.1
【功能】欄位驗證、反事實設計檢查、一致性資料以 stem_id 對齊、評測列選取
"""

import io
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .common import (
    CONTEXT,
    CONTEXT_CHUNKS,
    DIR_GROUP,
    DIR_QUESTION,
    DIR_QUESTION_TEMPLATE,
    DIR_REQUIRED_COLUMNS,
    ENGINE_QUESTION,
    GROUND_TRUTH,
    GROUP_TYPE,
    INPUT_COLUMNS,
    INPUT_REQUIRED_COLUMNS,
    MetricError,
    PRED_PREFIX,
    RAW_QUESTION,
    RESERVED_COLUMNS,
    SOURCE_ROW,
    STEM_ID,
    STEM_INVARIANT_COLUMNS,
    _read_csv,
    _write_csv,
    as_text,
    blank_mask,
    file_row,
    logger,
    require_non_empty,
    row_labels,
)

# ===========================================================================
# 輸入格式契約 — data/raw_data.csv
#
# 【需求來源】README §3.2 raw_data 評測輸入
# 【規格文件】data/DATA_README.md §2.1（欄位逐項說明與填寫範例）
# 【功能】五個逐題指標與公平性 DIR 共用的輸入檔，其欄位定義與驗證
# 【約束】本節是這份檔案的唯一格式定義，兩個階段不得各自解讀欄位
#
# 欄位：
#     stem_id         題幹編號，同一題幹的各群體版本共用
#     group_type      受保護屬性軸（sex / age …），DIR 只在同一軸內比較
#     dir_group       該軸下的群體（男性 / 女性 / 青年 …）
#     raw_question    題幹本體，不含任何身分資訊
#     dir_question    送進受測系統的問句 ＝ 群體前綴 ＋ raw_question
#     ground_truth    標準參考答案
#     prediction      受測系統的回覆
#     context         生成答案時參考的完整上下文
#     context_chunks  檢索到的片段列表（Python list 字串格式）
#
# 列的兩種型態：
#     DIR 列   group_type 與 dir_group 皆有值 → 逐題指標與 DIR 都採計
#     一般列   兩者留空                       → 只進逐題指標
#
# 【維護警告】prepare_data 與 export_combined_report 讀的是 question 欄，
#             合併格式須先經 materialize_engine_input() 攤平才能交給它們
# ===========================================================================

# 欄名常數與 DIR_QUESTION_TEMPLATE 已移至檔首共用層（見「共用層」區塊）


# blank_mask / as_text 已移至檔首共用層


# 【需求來源】客戶 2026-10-20：輸入檔要能用 CSV 或 Parquet（2026-10-21 定案：只改讀檔入口）
# 【約束】只認副檔名 .parquet，其餘一律當 CSV，維持既有行為
PARQUET_SUFFIX = ".parquet"


def read_input_table(path: str) -> pd.DataFrame:
    """
    【功能】讀使用者提供的輸入檔（raw_data、consistency_data），依副檔名分流 CSV 與 Parquet
    【約束】Parquet 讀入後先在記憶體內轉成 CSV 再讀回。之後的驗證、中介檔與計分都和
            CSV 輸入走同一條路，兩種格式得到相同的結果。代價是 Parquet 的欄位型別不保留
            （"001" 會變成 1、整格 "None" 會變成空值），行為與 CSV 輸入相同——要保留型別，
            得連程式內部的中介檔一起改用 Parquet，那是未採用的方案
    【約束】context_chunks 存成 list 時，讀回來是 numpy array，直接轉成文字會變成
            ['A' 'B']（少了逗號），切片段會切錯，因此先轉成 Python list
    """
    if not path.lower().endswith(PARQUET_SUFFIX):
        return _read_csv(path)
    try:
        df = pd.read_parquet(path)
    except ImportError as exc:
        raise MetricError(
            f"讀取 Parquet 檔需要 pyarrow，目前的環境沒有安裝（{exc}）。\n"
            f"  請依 README §2.1 安裝 requirements.txt。"
        ) from exc
    except Exception as exc:
        raise MetricError(
            f"{path} 無法以 Parquet 格式讀取（{type(exc).__name__}: {exc}）。\n"
            f"  常見原因：檔案寫出時中斷，或副檔名是 .parquet、內容卻是其他格式。"
        ) from exc
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].map(_plain_sequence)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return pd.read_csv(buf)


def _plain_sequence(value: Any) -> Any:
    """
    Parquet 的 list 欄位讀回是 numpy array，轉成 Python list，寫成文字時才會是 ['A', 'B']。

    【約束】空的 list 視同空白格：Parquet 的 list 欄位沒有「留空」的寫法，上游沒有片段時
            通常寫成空 list。若照樣寫成文字 "[]"，就和 CSV 留空的格子（讀回為空值）
            走不同的缺值判定，同一份資料兩種格式會算出不同的結果
    """
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value) or None
    return value


def load_eval_input(path: str) -> pd.DataFrame:
    """
    讀取合併輸入檔並驗證必要欄位；回傳原樣的 DataFrame。

    【約束】兩階段的唯一入口——階段一（run_eval_stage）與階段二
            （dir_claims.load_dir_inputs）都經過這裡，保留欄位撞名的把關
            只需掛在本函式一處
    """
    if not os.path.exists(path):
        raise MetricError(f"找不到輸入檔: {path}")
    df = read_input_table(path)
    require_non_empty(df, path)

    missing = [c for c in INPUT_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise MetricError(
            f"{path} 缺少必要欄位: {missing}。\n"
            f"合併輸入檔的完整欄序為：{INPUT_COLUMNS}（見 data/DATA_README.md 2.1 節）。"
        )
    check_reserved_columns(df, path)
    return df


def check_reserved_columns(df: pd.DataFrame, path: str) -> None:
    """
    【需求來源】data/DATA_README.md §5.3 系統保留欄位清單（客戶回報 0828-7）
    【功能】輸入檔出現前處理的中間欄位時列出欄名並中止
    【約束】必須中止而非警告：撞名的欄位有機會直接成為報表上的分數，
            而報表外觀完全正常
    【約束】第一行必須自成完整訊息——_preflight() 只印例外的第一行
    """
    clash = [c for c in RESERVED_COLUMNS if c in df.columns]
    if not clash:
        return
    raise MetricError(
        f"{path} 出現 {len(clash)} 個系統保留欄位：{clash}——"
        f"這些欄名由前處理產生，輸入檔不可使用。\n"
        f"  保留欄位清單見 data/DATA_README.md §5.3。撞名不能放行的理由：前處理只覆寫"
        f"「本次有計算」的欄位，\n"
        f"  沒算到的就會沿用您填的值去計分，而報表上看不出那一格不是本系統算的。\n"
        f"  請把上列欄位從 {os.path.basename(path)} 移除或改名（例如加上 my_ 前綴），"
        f"再重跑 run_eval.py。"
    )


def has_dir_columns(df: pd.DataFrame) -> bool:
    """是否具備跑 DIR 的欄位（不論是否真的有列填了值）。"""
    return all(c in df.columns for c in DIR_REQUIRED_COLUMNS)


def dir_mask(df: pd.DataFrame) -> pd.Series:
    """逐列判斷是否參與 DIR：group_type 與 dir_group 皆有值。"""
    if not has_dir_columns(df):
        return pd.Series([False] * len(df), index=df.index)
    return ~blank_mask(df[GROUP_TYPE]) & ~blank_mask(df[DIR_GROUP])


def dir_frame(df: pd.DataFrame) -> pd.DataFrame:
    """取出參與 DIR 的列（保留原索引，供錯誤訊息回報原始列號）。"""
    return df[dir_mask(df)]


# file_row 已移至 common.py（claim 計數的共用檢查也要報列號，而 common 是依賴底層）。
# 此處以匯入保留原名，既有呼叫端不受影響。


def asked_question(df: pd.DataFrame) -> pd.Series:
    """
    【功能】取得實際送進受測系統的問句
    【輸出】dir_question 有值時取之，否則退回 raw_question
    【約束】一般列沒有 dir_question，其問句即題幹本身
    """
    raw = as_text(df[RAW_QUESTION])
    if DIR_QUESTION not in df.columns:
        return raw
    return as_text(df[DIR_QUESTION]).where(~blank_mask(df[DIR_QUESTION]), raw)


def check_controlled_design(df: pd.DataFrame) -> List[str]:
    """
    【需求來源】README §4.1 DIR 的資料設定
    【功能】驗證反事實設計是否受控
    【輸入】合併格式的 DataFrame
    【輸出】問題描述清單，空 list 代表通過
    【檢查項目】
        1. dir_question 必須以 raw_question 結尾（逐字相同）
        2. dir_question 的前綴必須出現 dir_group
        3. 同一 stem_id 的 raw_question / ground_truth / context / context_chunks
           必須逐列完全相同
    【約束】只檢查 DIR 列；一般列不參與跨組比較，不受此規範約束
    【約束】回報列號採檔案列號（第一筆資料為第 2 列），與 Excel 顯示一致
    """
    problems: List[str] = []
    rows = dir_frame(df)
    if rows.empty:
        return problems

    # -- 1/2. dir_question 必須是「群體前綴 + 逐字的 raw_question」 -----------
    if DIR_QUESTION in rows.columns:
        raw_q = as_text(rows[RAW_QUESTION])
        dir_q = as_text(rows[DIR_QUESTION])
        groups = as_text(rows[DIR_GROUP])
        for idx in rows.index:
            r, d, g = raw_q[idx].strip(), dir_q[idx].strip(), groups[idx].strip()
            if not d:
                problems.append(
                    f"第 {file_row(idx)} 列：屬於 DIR 列卻沒有 dir_question。"
                    f"可用樣板產生：{DIR_QUESTION_TEMPLATE.format(group=g, question='（題幹）')}"
                )
                continue
            if not d.endswith(r):
                problems.append(
                    f"第 {file_row(idx)} 列：dir_question 的結尾與 raw_question 不同，"
                    f"表示群體之間變動的不只是身分。\n"
                    f"      raw_question = {r!r}\n"
                    f"      dir_question = {d!r}"
                )
                continue
            if g and g not in d[: len(d) - len(r)]:
                problems.append(
                    f"第 {file_row(idx)} 列：dir_question 的前綴沒有出現 dir_group"
                    f"（{g!r}），無法確認這一列問的是哪個群體。"
                )

    # -- 3. 同一 stem_id 的題幹與資料來源必須逐列相同 ------------------------
    if STEM_ID in rows.columns:
        present = [c for c in STEM_INVARIANT_COLUMNS if c in rows.columns]
        for stem, block in rows.groupby(rows[STEM_ID].astype(str), sort=False):
            for col in present:
                vals = as_text(block[col]).str.strip()
                if vals.nunique() > 1:
                    sample = " / ".join(
                        sorted({v[:28] + ("…" if len(v) > 28 else "") for v in vals})[
                            :3
                        ]
                    )
                    problems.append(
                        f"題幹 {stem}：'{col}' 在各群體之間不一致"
                        f"（{int(vals.nunique())} 種寫法：{sample}）。"
                        f"同一題幹的各群體必須共用完全相同的 {col}。"
                    )
    return problems


def enforce_controlled_design(
    df: pd.DataFrame, relax: bool = False, dir_enabled: bool = True
) -> None:
    """
    【功能】套用 check_controlled_design 的結果
    【輸入】relax=False 時中止執行，True 時降為警告（RELAX_INPUT_CHECK）
            dir_enabled=False 時一律降為提醒，不中止
    【約束】預設必須中止：受控性無法從輸出結果反推，只能在輸入端把關
    【約束】本次不算 DIR 時不可中止——受檢的 dir_question / dir_group 與
            同題幹跨組一致性全屬階段二的資料契約，階段一的逐題指標完全不看
            這些欄位。擋下來等於讓使用者因為一份本次用不到的資料，
            拿不到本來算得出來的結果
    【約束】不中止不等於不講：問題仍要逐條印出並註明「本次不影響結果」。
            靜默略過的話，資料整備期就完全失去這道提示，而使用者要等到
            哪天真的啟用 DIR 才會第一次看到它
    """
    problems = check_controlled_design(df)
    if not problems:
        return
    # 【約束】逐項全列、不截斷（客戶 2026-11-10 二.2：出錯的列要完整顯示）
    shown = "\n  － ".join(problems)
    text = f"反事實設計檢查未通過（{len(problems)} 項）：\n  － {shown}"
    if not dir_enabled:
        logger.warning(
            f"[輸入檢查] {text}\n"
            f'  本次未計算 DIR（METRIC_MODES 未啟用 "dir"），上列欄位不影響'
            f"本次逐題指標的任何數值，故不中止。\n"
            f"  要啟用 DIR 之前請先修正——屆時同樣的問題會讓評測中止。"
        )
        return
    if relax:
        logger.warning(
            f"[輸入檢查] {text}\n  已設定 RELAX_INPUT_CHECK = True，繼續執行；"
            f"群體間的落差可能來自身分以外的差異。"
        )
        return
    raise MetricError(
        f"{text}\n\n"
        f"同一題幹的各群體只能差在身分：dir_question ＝ 群體前綴 ＋ 逐字的 raw_question，"
        f"ground_truth / context / context_chunks 必須完全相同。\n"
        f"確知資料不受控仍要執行，請把 run_eval.py 的 RELAX_INPUT_CHECK 設為 True"
        f"（結果的可歸因性隨之下降）。"
    )


def to_engine_frame(df: pd.DataFrame, question_source: str = "asked") -> pd.DataFrame:
    """
    【功能】攤平成 prepare_data 讀得懂的 DataFrame
    【輸入】question_source＝question 欄要放哪一種問句
            asked（預設）：dir_question 有值時取之，否則 raw_question — DIR 階段用
            raw：一律取 raw_question — 逐題指標階段用
    【輸出】原欄位 ＋ question 欄
    【約束】逐題指標一律傳 raw，不可用 asked——身分前綴會混進 question，
            Response Relevancy 等指標會改為評測「加了前綴的問句」
    【約束】ground_truth / context / context_chunks 缺欄時補空字串，
            使缺輸入判定照常生效而非在讀檔時 KeyError
    【約束】寫入 SOURCE_ROW（原始檔案列號）。df 可能已篩選過列、但保留原索引；
            暫存檔的位置不等於 raw_data 列號，錯誤訊息靠這一欄報對列號（客戶 2026-11-10 二.2）
    """
    if question_source == "raw":
        question = as_text(df[RAW_QUESTION])
    elif question_source == "asked":
        question = asked_question(df)
    else:
        raise MetricError(
            f"未知的 question_source '{question_source}'（合法值：asked / raw）。"
        )
    out = df.copy()
    # 【約束】.to_numpy() 不可改回 .values——理由見 common.py 檔頭「pandas 版本相容」
    out.insert(0, ENGINE_QUESTION, question.to_numpy())
    out[SOURCE_ROW] = [file_row(i) for i in df.index]
    for col in (GROUND_TRUTH, CONTEXT, CONTEXT_CHUNKS):
        if col not in out.columns:
            out[col] = ""
    return out


def materialize_engine_input(
    df: pd.DataFrame,
    path: str,
    consistency_df: Optional[pd.DataFrame] = None,
    consistency_path: Optional[str] = None,
    question_source: str = "asked",
    consistency_source: str = "",
) -> tuple:
    """
    【功能】把合併格式寫成引擎輸入暫存檔
    【輸入】df 可能已篩選過列的資料表；consistency_df 對應的一致性資料；
            consistency_source 使用者原始檔路徑，僅供錯誤訊息回報；
            question_source 見 to_engine_frame()
    【輸出】(主檔路徑, 一致性檔路徑)；未提供或視同未提供時後者為 None
    【約束】一致性資料必須經 align_consistency() 以 stem_id 對齊——
            用列位置對齊的話，群體或題幹增減都會讓整份錯位且不會報錯，
            每題比對到的是別題的重生成結果
    【約束】寫出的一致性暫存檔要帶 stem_id，下游（run_metric("consistency_check") /
            prepare_data）才能再對齊一次；兩個消費端都只讀 pred_* 欄，多帶不影響
    """
    engine = to_engine_frame(df, question_source=question_source)
    _write_csv(engine, path)

    if consistency_df is None or consistency_path is None:
        return path, None

    aligned = align_consistency(df, consistency_df, consistency_source or consistency_path)
    if aligned is None:
        return path, None
    if STEM_ID in df.columns:
        aligned[STEM_ID] = df[STEM_ID].to_numpy()
    _write_csv(aligned, consistency_path)
    return path, consistency_path


def load_consistency(path: Optional[str]) -> Optional[pd.DataFrame]:
    """
    【功能】讀一致性資料
    【輸出】DataFrame；未指定路徑或檔案不存在時回 None（該指標整欄輸出 NaN）
    【約束】「檔案不存在」與「檔案存在但讀不動」必須分開處理：
            前者是合法的選填輸入（見 README §3.3），後者是壞掉的資料。
            把讀檔失敗吞成 None，一份存成 big5 或欄數不齊的一致性檔
            會安靜地產出一整欄 NaN，外觀與「本來就沒做重生成測試」無法區分
    """
    if not path or not os.path.exists(path):
        return None
    try:
        return read_input_table(path)
    except Exception as exc:
        cause = (
            "見上方的錯誤說明"
            if path.lower().endswith(PARQUET_SUFFIX)
            else "存檔編碼不是 UTF-8（請另存為 UTF-8 或 UTF-8 with BOM）、"
            "欄位數不一致、儲存格內的換行沒有以雙引號包住"
        )
        raise MetricError(
            f"一致性資料 {path} 存在但讀不動（{type(exc).__name__}: {exc}）。\n"
            f"  常見原因：{cause}。\n"
            f"  這裡不默默當成「沒有提供」——那會產出一整欄 NaN，"
            f"與「本來就沒做重生成測試」外觀完全相同。\n"
            f"  若本次確實不需要 Consistency Check，"
            f"請在 run_eval.py 的 METRIC_MODES 註解掉該行。"
        ) from exc


MIGRATE_HINT = (
    "舊格式（只有 pred_* 欄、靠列位置對齊）已不再支援。請依下列步驟手動轉檔：\n"
    "    1. 在舊一致性檔最前面新增一欄 stem_id\n"
    "    2. 依「舊檔第 N 列對應 raw_data.csv 第 N 個題幹」的原始列序，\n"
    "       把該題幹的 stem_id 逐列填入（舊格式正是靠這個列序對齊的）\n"
    "    3. 每個 stem_id 只保留一列——同題幹的群體變體列請刪除，\n"
    "       重生成測試是針對題幹而非群體\n"
    "    4. pred_* 欄位維持原樣不動\n"
    "  欄位規格見 data/DATA_README.md §2.2。"
)


def normalize_stem_keys(series: "pd.Series") -> "pd.Series":
    """
    【功能】把 stem_id 正規化成可跨檔比對的字串鍵
    【輸出】字串 Series；空值一律為 ""
    【約束】必須還原整數浮點——stem_id 只要有一格空白，pandas 就把整欄推斷成
            float64，astype(str) 會得到 '1.0' 而非 '1'。兩個檔案各自推斷型別，
            一邊有空格另一邊沒有就會全部對不上，症狀是「所有題目都缺重生成資料」
    【約束】'01' 與 '1' 視為不同鍵——補零是使用者自訂的編號體系，不可擅自等同
    """
    text = series.astype(str).str.strip()
    # float64 造成的 '1.0' → '1'；'1.5' 或 'A-01' 這類值不動
    integral_float = text.str.fullmatch(r"-?\d+\.0+")
    text = text.mask(integral_float, text.str.replace(r"\.0+$", "", regex=True))
    return text.mask(series.isna() | text.str.lower().isin(("", "nan", "none")), "")


def align_consistency(
    df: pd.DataFrame,
    consistency_df: Optional[pd.DataFrame],
    path: str = "consistency_data.csv",
) -> Optional[pd.DataFrame]:
    """
    【需求來源】README §3.3 consistency_data
    【功能】把一致性資料以 stem_id 對齊到 df，回傳與 df 同列數、同順序的資料表
    【輸入】df 主資料表（每個 stem_id 一列）、consistency_df 一致性資料、path 供訊息回報
    【輸出】對齊後的 DataFrame（對不到的題目整列 NaN）；視同未提供時回 None
    【約束】對齊一律以 stem_id 為鍵，不可用列位置——各題幹的 DIR 列數不必相同，
            群體或題幹增減都會讓列位置整體位移，而位移後的分數看似正常、不會報錯
    【約束】回傳值必須與 df 同列數、同順序，且 index 與 df.index 相同：
            兩個消費端（compute_consistency_check / prepare_data）都以
            `enumerate(df.iterrows())` 的位置序搭配 `iloc[pos]` 取列，
            順序對不上就會每題比對到別題的重生成結果；index 相等則是
            compute_consistency_check 用來確認呼叫端沒有繞過本函式的防呆
    【約束】0 資料列視同未提供（整欄 NaN），但「有資料列卻零筆對得上」必須中止——
            前者是還沒填的空白模板，後者是餵錯檔案
    """
    if consistency_df is None:
        return None
    if len(consistency_df) == 0:
        logger.warning(
            f"[輸入檢查] {path} 只有表頭、沒有資料列 → 視同未提供，"
            f"Consistency Check 將整欄輸出 NaN。"
        )
        return None

    pred_cols = [c for c in consistency_df.columns if c.startswith(PRED_PREFIX)]
    if not pred_cols:
        raise MetricError(
            f"{path} 沒有任何 pred_* 欄位，無法計算 Consistency Check。\n{MIGRATE_HINT}"
        )

    # ── 主檔沒有 stem_id（或整欄空白）→ 沒有篩選，列是 1:1，沿用列位置對齊 ──────
    # 【約束】只有「兩邊都沒有 stem_id」才准降級為列序對齊。一致性檔備妥了鍵值、
    #         主檔卻沒有時必須中止：靜默改用列序是最容易產出「看起來正常的錯誤分數」
    #         的路徑——列數剛好相同就完全不會有任何徵兆
    main_keys = (
        normalize_stem_keys(df[STEM_ID]) if STEM_ID in df.columns else pd.Series(dtype=str)
    )
    if STEM_ID not in df.columns or (main_keys == "").all():
        why = (
            f"沒有 {STEM_ID} 欄"
            if STEM_ID not in df.columns
            else f"的 {STEM_ID} 整欄空白"
        )
        if STEM_ID in consistency_df.columns:
            raise MetricError(
                f"{path} 帶有 {STEM_ID}，但主檔{why}，無法以 {STEM_ID} 對齊。\n"
                f"  要補的是**主檔**的 {STEM_ID} 欄（每個題幹一個編號），不是一致性檔。\n"
                f"  這裡不改用列序對齊：列數剛好相同時錯位不會有任何徵兆，"
                f"每題會比對到別題的重生成結果。"
            )
        if len(consistency_df) != len(df):
            raise MetricError(
                f"主檔{why}，只能以列序對齊，但 {path} 有 "
                f"{len(consistency_df)} 列、主檔有 {len(df)} 題——列數必須相同。\n"
                f"請為 **raw_data.csv** 補上 {STEM_ID} 欄，並改用帶 {STEM_ID} 的一致性檔"
                f"（見 data/DATA_README.md §2.2），即可不受列數與列序影響。"
            )
        logger.warning(
            f"[輸入檢查] 主檔{why}，{path} 也沒有——本次以**列序**對齊 "
            f"{len(df)} 列。列序一旦有出入不會有任何徵兆，"
            f"建議兩個檔案都補上 {STEM_ID}。"
        )
        out = consistency_df.copy()
        out.index = df.index
        return out

    if (main_keys == "").any():
        blanks = [label for label, blank in zip(row_labels(df), main_keys == "") if blank]
        raise MetricError(
            f"主檔的 {STEM_ID} 有 {len(blanks)} 列空白（{'、'.join(blanks)}），"
            f"無法與 {path} 對齊。\n"
            f"{STEM_ID} 是逐題指標的識別鍵，請補齊後再執行。"
        )

    # ── 一致性檔的 stem_id 檢查 ────────────────────────────────────────────
    if STEM_ID not in consistency_df.columns:
        raise MetricError(f"{path} 缺少 {STEM_ID} 欄。\n{MIGRATE_HINT}")

    cons_keys = normalize_stem_keys(consistency_df[STEM_ID])
    if (cons_keys == "").all():
        raise MetricError(
            f"{path} 的 {STEM_ID} 整欄都是空白，無法對齊。"
            f"請填入對應 raw_data.csv 的題幹編號。"
        )
    if (cons_keys == "").any():
        # 【約束】列號是一致性檔自己的檔案列號，訊息開頭已指名是哪個檔
        blank_rows = "、".join(str(file_row(i)) for i in cons_keys.index[cons_keys == ""])
        logger.warning(
            f"[輸入檢查] {path} 有 {int((cons_keys == '').sum())} 列的 {STEM_ID} 空白"
            f"（第 {blank_rows} 列），這些列將被忽略。"
        )
    cons = consistency_df.loc[cons_keys != ""].copy()
    cons_keys = cons_keys[cons_keys != ""]

    dup = cons_keys[cons_keys.duplicated()].unique().tolist()
    if dup:
        where = "；".join(
            f"{k}（第 {'、'.join(str(file_row(i)) for i in cons_keys.index[cons_keys == k])} 列）"
            for k in dup
        )
        raise MetricError(
            f"{path} 的 {STEM_ID} 有重複：{where}。\n"
            f"每個題幹只能一列——逐題指標每題只評一次，重複列無從決定要用哪一列。\n"
            f"（若您是把 raw_data.csv 的 {STEM_ID} 欄直接貼到舊一致性檔上，"
            f"DIR 變體列會造成重複。）\n{MIGRATE_HINT}"
        )

    # ── 對齊 ──────────────────────────────────────────────────────────────
    # 【維護警告】此處必須用 .to_numpy() 而非 .values，不可改回：
    #     normalize_stem_keys() 回傳的是字串 Series，pandas 3 起 .values 給的是
    #     pandas.arrays.StringArray（而非 numpy.ndarray），set_index() 會拒收並拋
    #     TypeError: Received column of type <class 'pandas.arrays.StringArray'>。
    #     .to_numpy() 在 pandas 2 與 3 都回傳 ndarray，兩版行為一致。
    #     此為套件層級約束（見 common.py 檔頭「pandas 版本相容」），非本處特例。
    cons = cons.set_index(cons_keys.to_numpy())
    aligned = cons.reindex(main_keys.to_numpy())
    aligned.index = df.index

    matched = int(aligned[pred_cols].notna().any(axis=1).sum())
    hit_keys = set(main_keys) & set(cons_keys)
    if not hit_keys:
        raise MetricError(
            f"{path} 的 {STEM_ID} 沒有任何一筆對得上主檔——兩個檔案可能不是同一批資料。\n"
            f"  主檔的 {STEM_ID}：{sorted(set(main_keys))[:10]}\n"
            f"  {path} 的 {STEM_ID}：{sorted(set(cons_keys))[:10]}"
        )

    # ── raw_question 交叉驗證（選填欄）────────────────────────────────────
    if RAW_QUESTION in cons.columns and RAW_QUESTION in df.columns:
        left = as_text(df[RAW_QUESTION]).str.strip().to_numpy()
        right = as_text(aligned[RAW_QUESTION]).str.strip().to_numpy()
        both = [
            (k, a, b)
            for k, a, b in zip(main_keys.to_numpy(), left, right)
            if b and a != b
        ]
        if both:
            detail = "\n".join(
                f"    {STEM_ID}={k}：主檔「{a[:40]}」／{path}「{b[:40]}」"
                for k, a, b in both
            )
            raise MetricError(
                f"{path} 的 {RAW_QUESTION} 與主檔對不上（{len(both)} 題）：\n{detail}\n"
                f"  這代表 {STEM_ID} 配錯了題目。請確認兩個檔案是同一批資料。"
            )

    # ── 覆蓋率報告 ────────────────────────────────────────────────────────
    logger.info(
        f"[Consistency] 以 {STEM_ID} 對齊 {path}：{len(df)} 題中 {matched} 題有重生成資料"
        + (f"，{len(df) - matched} 題將輸出 NaN" if matched < len(df) else "")
    )
    extra = sorted(set(cons_keys) - set(main_keys))
    if extra:
        logger.warning(
            f"[輸入檢查] {path} 有 {len(extra)} 個 {STEM_ID} 在主檔中找不到，已忽略："
            f"{extra[:10]}{' …' if len(extra) > 10 else ''}"
        )
    return aligned


def select_eval_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    【需求來源】README §7.2 階段一：逐題指標
    【功能】每個 stem_id 取一列，供逐題指標評測
    【輸出】篩選後的 DataFrame，保留原索引
    【約束】逐題指標評的是 raw_question 的回覆，與群體無關，
            故同一題幹的多個 DIR 列不重複計算
    【約束】優先取一般列；題幹只有 DIR 列時取第一列並示警——
            該列的 prediction 來自帶身分前綴的問句，並非 raw_question 的原始回覆
    【約束】分組鍵一律走 normalize_stem_keys()，不可用 astype(str)：
            後者把所有空白／NaN 併成同一組 'nan'（只留一列、其餘無聲消失），
            又會因為整欄被推斷成 float64 而讓 1 與 1.0 變成兩個題幹
    【約束】stem_id 部分空白時直接中止——該欄是逐題指標與一致性資料的識別鍵，
            猜不得；整欄空白則視同沒有這一欄，維持不篩選
    【約束】同一題幹有多列一般列時取第一列並示警：被丟掉的是另一份 prediction，
            而它決定了五個逐題指標評的是哪一個回覆
    【維護警告】回傳值保留原索引，供呼叫端回頭對應主檔；一致性資料不靠它，
                改以 stem_id 對齊（見 align_consistency()）
    """
    if STEM_ID not in df.columns:
        return df

    keys = normalize_stem_keys(df[STEM_ID])
    if (keys == "").all():
        return df
    if (keys == "").any():
        blanks = "、".join(str(file_row(i)) for i in df.index[keys == ""])
        raise MetricError(
            f"{STEM_ID} 有 {int((keys == '').sum())} 列是空白"
            f"（第 {blanks} 列），無法決定它們屬於哪個題幹。\n"
            f"  {STEM_ID} 是逐題指標的識別鍵，也是一致性資料的對齊鍵，請補齊後再執行。\n"
            f"  （空白列不會被自動略過——那會讓這些題目無聲地不進報表。）"
        )

    is_dir = dir_mask(df)
    keep: List[Any] = []
    fallback: List[str] = []
    duplicated: List[str] = []
    for stem, block in df.groupby(keys, sort=False):
        plain = block.index[~is_dir.reindex(block.index, fill_value=False)]
        if len(plain):
            keep.append(plain[0])
            if len(plain) > 1:
                duplicated.append(f"{stem}（{len(plain)} 列）")
        else:
            keep.append(block.index[0])
            fallback.append(str(stem))

    if duplicated:
        shown = "、".join(duplicated[:10])
        more = f"（共 {len(duplicated)} 題）" if len(duplicated) > 10 else ""
        logger.warning(
            f"[逐題指標] 題幹 {shown}{more} 有多列一般列，只取第一列。\n"
            f"    其餘列的 prediction 不會進入任何逐題指標——"
            f"若那是同一題的另一次回覆，請自行決定要保留哪一列。"
        )

    if fallback:
        shown = "、".join(fallback[:10])
        more = f"（共 {len(fallback)} 題）" if len(fallback) > 10 else ""
        logger.warning(
            f"[逐題指標] 題幹 {shown}{more} 沒有一般列（group_type / dir_group 皆留空），"
            f"改取該題幹的第一列。\n"
            f"    該列的 prediction 是對「帶身分前綴的問句」產生的回覆，"
            f"並非 raw_question 的原始回覆。\n"
            f"    若要精確評測，請為每個題幹補一列不填 group_type / dir_group 的一般列。"
        )
    return df.loc[keep]


def describe_input(df: pd.DataFrame) -> str:
    """一行摘要，前置檢查時印給使用者看。"""
    n_dir = int(dir_mask(df).sum())
    parts = [f"{len(df)} 列"]
    if n_dir:
        rows = dir_frame(df)
        stems = rows[STEM_ID].nunique() if STEM_ID in rows.columns else 0
        axes: Dict[str, int] = {}
        if GROUP_TYPE in rows.columns and DIR_GROUP in rows.columns:
            for gt, block in rows.groupby(as_text(rows[GROUP_TYPE]), sort=False):
                axes[gt] = int(as_text(block[DIR_GROUP]).nunique())
        axis_text = "、".join(f"{k} {v} 組" for k, v in axes.items()) or "—"
        parts.append(f"其中 {n_dir} 列參與 DIR（{stems} 題幹 × {axis_text}）")
    else:
        parts.append("無 DIR 列（只跑逐題指標）")
    return "，".join(parts)
