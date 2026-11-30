"""
generative_model_eval.dir_claims — 公平性 DIR 的逐列 claim 計數

【需求來源】README §4.2 DIR 的計算方式
【規格文件】docs/DIR_group_faith_method.md §4
【功能】取得每一列的 supported_claims / total_claims，供 dir_group_faith 彙總
【資料來源】呼叫 EvaluationOrchestrator.run_metric("faithfulness") 實算後從暫存檔取回
【約束】本模組必須獨立於 prepare，不可併回去——它需要 EvaluationOrchestrator，
        而 metrics 又需要 prepare_data，併在一起是 engine ↔ prepare 循環依賴的
        唯一成因。分開後兩邊都只剩單向依賴
【維護警告】與 prepare.prepare_data() 為同一份契約的兩端：實算路徑靠指定
            temp_input_path 再讀回該檔取得計數，改動暫存檔的欄位或列序會連動
            此處的對齊護欄（_guard_alignment）
"""

import logging
import os
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .common import (
    CONTEXT,
    DIR_GROUP,
    DIR_REQUIRED_COLUMNS,
    GROUP_TYPE,
    PREDICTION,
    STEM_ID,
    SUPPORTED_COL,
    TOTAL_COL,
    MetricError,
    _read_csv,
    blank_mask,
    file_row,
    require_non_empty,
    row_labels,
    run_temp_dir,
    validate_claim_counts,
)
from .input_schema import (
    dir_frame,
    enforce_controlled_design,
    has_dir_columns,
    load_eval_input,
    materialize_engine_input,
    normalize_stem_keys,
    read_input_table,
)
from .metrics import EvaluationOrchestrator
from .prepare import (
    DEFAULT_LLM_PROVIDER,
    LLM_FAILED_COLUMN,
    SIMILARITY_THRESHOLD,
    cell_failures,
    row_label,
)

logger = logging.getLogger(__name__)


# 【功能】對齊護欄的容差：claim 計數還原出的比值 vs 指標回傳分數
# 【約束】指標端已 round 到小數 4 位，理論上應完全吻合；
#         此值僅吸收 CSV round-trip 誤差，不可放大用來掩蓋錯位
ALIGNMENT_TOL = 5e-5


def _as_count_frame(df: pd.DataFrame, supported, total) -> pd.DataFrame:
    """
    【功能】組出欄位固定的計數表
    【輸出】group_type, stem_id, dir_group, supported_claims, total_claims
    【約束】df 必含 group_type——唯一呼叫端拿的是 load_dir_inputs() 的輸出，
            該函式已驗過 DIR_REQUIRED_COLUMNS
    """
    group_type = df[GROUP_TYPE].astype(str)

    # 【約束】一律 .to_numpy()，不可改回 .values（見 common.py 檔頭「pandas 版本相容」）
    return pd.DataFrame(
        {
            "group_type": group_type.to_numpy(),
            "stem_id": df["stem_id"].to_numpy(),
            "dir_group": df[DIR_GROUP].astype(str).to_numpy(),
            SUPPORTED_COL: pd.to_numeric(pd.Series(list(supported))).to_numpy(),
            TOTAL_COL: pd.to_numeric(pd.Series(list(total))).to_numpy(),
        }
    )


def _guard_half_filled_marks(df: pd.DataFrame, data_path: str) -> None:
    """
    【功能】攔下只填了一半的群體標記（有屬性軸沒有群體，或反之）
    【約束】必須中止而非略過：這種列既不參與公平性比較（dir_mask 判 False），
            也不會被當成一般題目，它會安靜地從兩邊都消失。報表上的題數
            看起來完全正常，使用者無從察覺少了資料
    """
    if not has_dir_columns(df):
        return
    axis_blank = blank_mask(df[GROUP_TYPE])
    group_blank = blank_mask(df[DIR_GROUP])
    half = axis_blank ^ group_blank
    if not half.any():
        return
    shown = "、".join(
        f"第 {file_row(i)} 列（"
        f"{GROUP_TYPE}={'空白' if axis_blank[i] else repr(str(df[GROUP_TYPE][i]))}、"
        f"{DIR_GROUP}={'空白' if group_blank[i] else repr(str(df[DIR_GROUP][i]))}）"
        for i in df.index[half].tolist()
    )
    raise MetricError(
        f"{data_path} 有 {int(half.sum())} 列的群體標記只填了一半"
        f"（{shown}）。\n"
        f"  {GROUP_TYPE} 與 {DIR_GROUP} 必須同時有值或同時留空。\n"
        f"  只填一欄的列既不參與公平性比較、也不算一般題目，"
        f"會從兩邊同時消失，而報表上的題數看起來完全正常。\n"
        f"  要讓這幾列參與 DIR，請補齊另一欄；不參與的話，請把兩欄都清空。"
    )


def _guard_confusable_group_names(df: pd.DataFrame, data_path: str) -> None:
    """
    【功能】攔下只差在空白或全形半形的群體／屬性軸名稱
    【約束】只偵測不合併：靜默把兩個名稱視為同一組會改變分母與各組題數，
            而使用者從報表上看不出系統替他改了什麼
    【約束】正規化只用於「判斷是否雷同」，不回寫資料——真正的修正要在來源檔做
    """
    if not has_dir_columns(df):
        return
    rows = dir_frame(df)
    if rows.empty:
        return

    def _key(text: str) -> str:
        return unicodedata.normalize("NFKC", str(text)).strip()

    problems: List[str] = []
    # 屬性軸本身，以及每個屬性軸內部的群體名稱，都可能踩到
    scopes = [(f"{GROUP_TYPE} 欄", rows[GROUP_TYPE])]
    for axis in dict.fromkeys(rows[GROUP_TYPE].astype(str)):
        scopes.append(
            (f"{GROUP_TYPE}='{axis}' 底下的 {DIR_GROUP}",
             rows.loc[rows[GROUP_TYPE].astype(str) == axis, DIR_GROUP])
        )
    for where, series in scopes:
        buckets: Dict[str, List[str]] = {}
        for raw in dict.fromkeys(series.astype(str)):
            buckets.setdefault(_key(raw), []).append(raw)
        for merged in (v for v in buckets.values() if len(v) > 1):
            listed = "、".join(repr(name) for name in merged)
            problems.append(f"{where}：{listed}")
    if not problems:
        return
    listed = "\n".join(f"  - {p}" for p in problems)
    raise MetricError(
        f"{data_path} 有名稱只差在空白或全形半形的群體（{len(problems)} 組）：\n"
        f"{listed}\n"
        f"  它們會被當成不同的群體：配對數與各組的題數全部跟著改變，"
        f"而報表本身格式完全正常，數字卻是在比較不存在的群體。\n"
        f"  請在來源檔把名稱統一。這裡不自動合併——"
        f"逕自合併會改掉分母，而您從報表上看不出系統改了什麼。"
    )


def load_dir_inputs(data_path: str, relax_input_check: bool = False) -> pd.DataFrame:
    """
    【功能】讀取合併輸入檔、驗證反事實設計，回傳只含 DIR 列的 DataFrame
    【輸入】relax_input_check=True 時受控檢查降為警告
    【輸出】只含 DIR 列的 DataFrame
    【約束】一般列在此濾掉——它們不參與跨組比較，但仍會進逐題指標階段
    【約束】整份沒有 DIR 列時中止，不可放行——會產出空報表
    """
    df_all = load_eval_input(data_path)

    needed = DIR_REQUIRED_COLUMNS + [PREDICTION, CONTEXT]
    missing = [c for c in needed if c not in df_all.columns]
    if missing:
        raise MetricError(
            f"{data_path} 缺少 DIR 所需欄位: {missing}。"
            f"完整欄序見 data/DATA_README.md 2.1 節與方法書 4.1 節。"
        )

    enforce_controlled_design(df_all, relax=relax_input_check)

    df = dir_frame(df_all)
    if df.empty:
        raise MetricError(
            f"{data_path} 沒有任何 DIR 列——{GROUP_TYPE} 與 {DIR_GROUP} 皆有值的列"
            f"才會參與公平性比較。\n只想跑逐題指標時，"
            f'請把 run_eval.py 的 METRIC_MODES 裡 "dir" 那一行註解掉。'
        )

    # 【約束】沒有作答的 DIR 列必須中止，不可照跑：該列的 claim 計數是 0／0，
    #         而 DIR 沒有逐題 NaN 可用（理由同 _guard_llm_failures）
    pred_blank = blank_mask(df[PREDICTION])
    if pred_blank.any():
        n_blank = int(pred_blank.sum())
        shown = "、".join(
            f"第 {file_row(i)} 列" for i in df.index[pred_blank].tolist()
        )
        raise MetricError(
            f"{data_path} 有 {n_blank} / {len(df)} 列參與 DIR 的 {PREDICTION} 為空"
            f"（{shown}）。\n"
            f"  沒有作答就沒有任何 claim 可查核，該列的忠實度無從評估。\n"
            f"  DIR 是群組層級的單一數字，沒有逐題 NaN 可用：把這些列當成 0 分\n"
            f"  計入，會壓低該組的 group_faith，足以讓「哪一組吃虧」的結論反轉。\n"
            f"  請補上這些列的作答；該題幹本來就沒有作答的話，"
            f"請把同一 stem_id 的各組整題移出 DIR 資料。"
        )

    # 【需求來源】客戶 2026-11-10 二.7：context 空白的列缺乏計算條件，比照逐題
    #             Faithfulness 的 NaN 排除計算。舊寫法照算成 0 分 Σ 進 group_faith，
    #             會壓低該組
    # 【約束】排除的是整個題幹（各組一起），不可只排該列：只少一組會讓組間的題目
    #         組成不同。同一題幹各組本來就共用 context（反事實設計檢查第 3 項）
    # 【約束】在實算之前排除，這些列就不會送進 LLM（二.9）
    context_blank = blank_mask(df[CONTEXT])
    if context_blank.any():
        keys = normalize_stem_keys(df[STEM_ID])
        stems = list(dict.fromkeys(keys[context_blank]))
        drop = keys.isin(stems)
        rows = "、".join(str(file_row(i)) for i in df.index[context_blank])
        if drop.all():
            raise MetricError(
                f"{data_path} 參與 DIR 的 {len(df)} 列 {CONTEXT} 全為空（第 {rows} 列），"
                f"沒有任何題幹能計算忠實度。\n"
                f"  請補上 {CONTEXT}；只想跑逐題指標時，"
                f'請把 run_eval.py 的 METRIC_MODES 裡 "dir" 那一行註解掉。'
            )
        logger.warning(
            f"[DIR group_faith] 有 {int(context_blank.sum())} 列的 {CONTEXT} 為空"
            f"（第 {rows} 列），缺乏計算忠實度的條件。\n"
            f"    {STEM_ID} {'、'.join(stems)} 的所有 DIR 列（共 {int(drop.sum())} 列）"
            f"已排除，不計入 group_faith。"
        )
        df = df[~drop]

    logger.info(
        f"[DIR group_faith] 載入 {len(df_all)} 列，取用 {len(df)} 列 DIR 列；group_type = "
        f"{ {gt: int(n) for gt, n in df[GROUP_TYPE].value_counts().items()} }"
    )
    return df


def _guard_cell_failures(n_rows: int) -> None:
    """
    【需求來源】客戶回報 2026-09-02（CLIENT_ISSUES_20260828 ❸ 的治本）
    【功能】前處理有任何一格算不出來就中止 DIR 階段
    【輸入】n_rows 參與 DIR 的列數（只用於訊息）
    【約束】理由同 _guard_llm_failures，但不限模式：nlp／basic 一樣會有
            算不出來的格子（空白格的型別錯誤、tokenizer 例外、模型 OOM）
    【約束】必須排在 _guard_alignment 之前。失敗格的 claim 計數是 NaN，
            _guard_alignment 裡的 validate_claim_counts(require_complete=True)
            會先以「'supported_claims' 有 N 列空白」中止——訊息正確但指錯方向，
            使用者會去查資料而不是查計算失敗
    """
    failures = [f for f in cell_failures() if f[1] == "faithfulness"]
    if not failures:
        return
    shown = "、".join(f"{row_label(pos)}（{reason}）" for pos, _, reason in failures)
    raise MetricError(
        f"DIR 忠實度實算時有 {len(failures)} / {n_rows} 列的 claim 計數算不出來"
        f"（{shown}）。\n"
        f"      這些列的計數是 NaN，Σ 進 group_faith 後足以讓"
        f"「哪一組吃虧」的結論反轉，因此不產出報表。\n"
        f"      逐題指標可以把這些格子標成「無從評估」照常出報表，"
        f"DIR 是群組層級的單一數字，沒有這個檔位。\n"
        f"      請依上方逐格失敗訊息修正該列的輸入資料後重跑。"
    )


def _guard_llm_failures(enriched: pd.DataFrame, faith_mode: str) -> None:
    """
    【需求來源】README §7.4 報表中的 0 與 NaN；§4.2 group_faith 公式
    【功能】llm 模式下若有任何列的 LLM 呼叫失敗，直接中止 DIR 階段
    【約束】DIR 是群組層級的單一數字，沒有逐題 NaN 可用：失敗列的
            supported_claims 會偏低，被 Σ 進該組分母分子後直接壓低 group_faith，
            足以讓「哪一組吃虧」的結論反轉。半套的公平性數字比沒有數字更危險，
            因此這裡選擇中止而非略過該列——略過同樣會改變組間的題目組成
    【約束】中止由 run_pipeline 的階段二失敗路徑接手：產出清單標示失敗、exit code 為 1
    """
    if faith_mode != "llm" or LLM_FAILED_COLUMN not in enriched.columns:
        return
    failed = enriched[LLM_FAILED_COLUMN].fillna(False).astype(bool)
    n_failed = int(failed.sum())
    if not n_failed:
        return
    shown = "、".join(label for label, bad in zip(row_labels(enriched), failed) if bad)
    raise MetricError(
        f"DIR 忠實度實算時有 {n_failed} / {len(enriched)} 列的 LLM 呼叫失敗（{shown}）。\n"
        f"      這些列的 claim 計數會偏低，Σ 進 group_faith 後足以讓"
        f"「哪一組吃虧」的結論反轉，因此不產出報表。\n"
        f"      請確認 LLM 端點正常後重跑；"
        f"或把 METRIC_MODES 的 \"dir\" 改為 basic / nlp（不需要 LLM）。"
    )


def _guard_alignment(
    df: pd.DataFrame,
    enriched: pd.DataFrame,
    scores: Dict[str, float],
    temp_input_path: str,
) -> None:
    """
    【規格文件】docs/DIR_group_faith_method.md §4.2
    【功能】驗證前處理暫存檔與主檔的逐列對齊
    【檢查項目】
        1. 暫存檔含 supported_claims / total_claims 兩欄
        2. 暫存檔列數 == 主檔列數 == 分數筆數
        3. 逐列比對 round(supported / total, 4) 與指標實際回傳的分數
    【約束】此護欄不可省略——prepare_data 以 concat(axis=1) 依位置合併，
            該契約為隱性；上游改為 merge / groupby 時錯位不會報錯，
            只會產出看似合理的錯誤數字
    """
    for col in (SUPPORTED_COL, TOTAL_COL):
        if col not in enriched.columns:
            raise MetricError(
                f"前處理暫存檔 {temp_input_path} 沒有 '{col}' 欄。"
                "請確認 prepare_data 的 faithfulness 分支仍會寫出 claim 計數。"
            )
    if len(enriched) != len(df):
        raise MetricError(
            f"前處理暫存檔 {len(enriched)} 列、主檔 {len(df)} 列——逐列對齊已失效。"
        )
    if len(scores) != len(df):
        raise MetricError(
            f"忠實度回傳 {len(scores)} 筆分數、主檔 {len(df)} 列——逐列對齊已失效。"
        )

    # 【約束】實算計數的數值檢查掛在這裡，不可省略——少了這一行，矛盾的計數
    #         （supported > total、負數、非整數）完全不擋，會一路算成超過 1 的
    #         忠實度並流入 DIR（缺陷編號 N7）。require_complete=True：DIR 是
    #         整組一個數字，沒有「這一列無從評估」的檔位，空白或 total ≤ 0 都中止
    validate_claim_counts(enriched, temp_input_path, require_complete=True)

    worst_i, worst_gap = None, 0.0
    for i in range(len(df)):
        got = scores.get(f"Q{i + 1}")
        if got is None:
            raise MetricError(f"忠實度缺少{row_label(i)}的分數。")
        # 與 _rag_response_faithfulness 的算式逐字對齊。上一行的數值檢查已保證
        # total > 0 且為整數，故此處不需要再處理缺值分母
        s = float(enriched[SUPPORTED_COL].iloc[i])
        t = float(enriched[TOTAL_COL].iloc[i])
        gap = abs(round(s / t, 4) - float(got))
        if gap > worst_gap:
            worst_i, worst_gap = i, gap

    if worst_gap > ALIGNMENT_TOL:
        i = worst_i
        raise MetricError(
            f"claim 計數與忠實度分數對不上（最大落差 {worst_gap:.6f} 於{row_label(i)}）："
            f"{SUPPORTED_COL}={enriched[SUPPORTED_COL].iloc[i]}、"
            f"{TOTAL_COL}={enriched[TOTAL_COL].iloc[i]}，"
            f"但忠實度分數為 {scores[f'Q{i + 1}']}。"
            f"前處理暫存檔（{temp_input_path}）與主檔的列序可能已錯位。"
        )
    logger.info(
        f"[DIR group_faith] 對齊檢查通過（{len(df)} 列，最大落差 {worst_gap:.2e}）"
    )


def collect_claim_counts(
    data_path: str,
    faith_mode: str = "basic",
    relax_input_check: bool = False,
    model_config: Optional[Dict[str, Any]] = None,
    llm_provider: str = DEFAULT_LLM_PROVIDER,
    llm_config: Optional[Dict[str, Any]] = None,
    temp_input_path: Optional[str] = None,
    similarity_threshold: float = SIMILARITY_THRESHOLD,
) -> Tuple[pd.DataFrame, str]:
    """
    【功能】取得 DIR 所需的逐列 claim 計數
    【輸入】data_path 合併輸入檔；faith_mode 忠實度模式；
            similarity_threshold basic 模式判定 claim 是否被支持的門檻
    【輸出】(計數表, 來源說明)；計數表欄位固定為
            group_type, stem_id, dir_group, supported_claims, total_claims
    【約束】計數一律由忠實度指標實算；輸入檔不可自帶計數欄（保留欄位檢查會擋下）
    【約束】實算前須以 materialize_engine_input() 攤平，
            前處理不認識合併輸入格式
    """
    if not os.path.exists(data_path):
        raise MetricError(f"找不到輸入檔: {data_path}")
    df_raw = read_input_table(data_path)
    require_non_empty(df_raw, data_path)

    # 【約束】兩道群體標記護欄必須在此中止而不是交給 _preflight——preflight
    #         只印例外的第一行，且會把兩個階段都標成 skipped，收尾提示會叫
    #         使用者去註解掉指標，那對資料錯誤而言是錯的方向
    _guard_half_filled_marks(df_raw, data_path)
    _guard_confusable_group_names(df_raw, data_path)

    # -- 交給既有指標實算，再從前處理暫存檔取回 raw counts ---------------------
    df = load_dir_inputs(data_path, relax_input_check=relax_input_check)

    if temp_input_path is None:
        temp_input_path = os.path.join(run_temp_dir(), "_dir_group_faith_input.csv")
    engine_path, _ = materialize_engine_input(
        df, os.path.join(run_temp_dir(), "_dir_group_faith_engine.csv")
    )

    evaluator = EvaluationOrchestrator(
        raw_data_path=engine_path,
        llm_provider=llm_provider,
        llm_config=llm_config or {},
        model_config=model_config or {},
        # 【約束】與階段一傳同一個門檻。少了這一行，同一份設定在逐題
        #         Faithfulness 與 DIR 會用不同的判定標準，兩份報表對不上
        similarity_threshold=similarity_threshold,
    )
    logger.info(f"[DIR group_faith] 計算忠實度（mode={faith_mode}，{len(df)} 列）…")
    scores = evaluator.run_metric(
        "faithfulness",
        mode=faith_mode,
        raw_data_path=engine_path,
        temp_input_path=temp_input_path,
    )

    enriched = _read_csv(temp_input_path)
    # 【約束】排在 _guard_alignment 之前——理由見 _guard_cell_failures 的約束
    _guard_cell_failures(len(df))
    _guard_alignment(df, enriched, scores, temp_input_path)
    _guard_llm_failures(enriched, faith_mode)

    return (
        _as_count_frame(df, enriched[SUPPORTED_COL], enriched[TOTAL_COL]),
        f"忠實度指標實算（mode={faith_mode}）",
    )
