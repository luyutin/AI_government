"""
generative_model_eval.metrics — 五個逐題指標的計算與報表

【需求來源】README §5.2 三種模式
【功能】指標登記表 METRICS、五個逐題指標的數學、單指標執行與合併報表
【約束】不放任何需使用者調整的設定；設定一律置於 run_eval.py
"""

import json
import os
from collections import Counter
from dataclasses import dataclass

import numpy as np
from typing import Any, Dict, List, Optional
import pandas as pd

from .common import (
    CONSISTENCY_BLANK_VALUES,
    CONSISTENCY_SCORE,
    ENGINE_QUESTION,
    IDENTITY_COLUMNS,
    MetricError,
    MetricResult,
    PRECISION_GT_FREE_MODES,
    PRED_PREFIX,
    STEM_ID,
    SUPPORTED_COL,
    TOTAL_COL,
    _as_list,
    _mean,
    _read_csv,
    _safe_div,
    _write_csv,
    blank_mask,
    ensure_utf8_output,
    row_labels,
    is_blank_cell,
    logger,
    parse_ranking,
    require_non_empty,
    run_temp_dir,
    to_number,
    valid_consistency_answers,
    validate_claim_counts,
)
from .input_schema import align_consistency, load_consistency
from .prepare import (
    CONSISTENCY_NLP_THRESHOLD,
    LLM_FAILED_COLUMN,
    SCORE_EVIDENCE_COLUMN,
    SIMILARITY_THRESHOLD,
    cell_failures,
    prepare_data,
    whole_column_failures,
)

# ===========================================================================
# GenerativeModelEvaluator
# ===========================================================================


class GenerativeModelEvaluator:

    # -----------------------------------------------------------------------
    # Private static methods — 指標計算核心
    # -----------------------------------------------------------------------

    @staticmethod
    def _response_relevancy(score: Any) -> MetricResult:
        """
        【功能】prediction 與 question 的相關程度
        【輸入】manual_relevancy_score（由前處理寫入）
        【輸出】[0, 1]，越高越好
        """
        return MetricResult("Response Relevancy", float(score or 0.0), {})

    @staticmethod
    def _ratio_metric(
        name: str, numerator: Any, denominator: Any, num_key: str
    ) -> MetricResult:
        """
        「命中數 / 總數」形式的指標共用實作（Faithfulness 與 Context Recall）。

        【需求來源】README §7.4 報表中的 0 與 NaN
        【約束】分母缺值或為 0 一律回 NaN（無從評估），不可代入 1——代 1 的話
                空白分母會得到看似真實的 0 分，分母為 0 時分數會逸出 [0, 1]
        【約束】分子缺值而分母有值時視為 0（有 total 卻沒填 supported ＝ 零命中），
                與分母缺值不同——後者連分母是多少都不知道，無從評估
        【約束】此處不判 supported > total。那是矛盾輸入，由
                validate_claim_counts() 在計算之前整批攔下並列出所有違規列
        """
        d = to_number(denominator)
        if d is None or d == 0:
            return MetricResult(
                name,
                float("nan"),
                {num_key: numerator, "total": denominator},
            )
        n = to_number(numerator) or 0.0
        return MetricResult(name, _safe_div(n, d), {num_key: n, "total": d})

    @staticmethod
    def _rag_response_faithfulness(supported: Any, total: Any) -> MetricResult:
        """
        【功能】prediction 有多少比例的陳述被 context 支持（越高代表幻覺越少）
        【輸入】supported_claims、total_claims（由前處理寫入）
        【輸出】[0, 1]，越高越好
        【公式】supported_claims / total_claims
        【維護警告】此兩欄同時是公平性 DIR 的計算來源，改動會連動 DIR 結果
        """
        return GenerativeModelEvaluator._ratio_metric(
            "RAG Response Faithfulness", supported, total, "supported"
        )

    @staticmethod
    def _context_precision(relevance_ranking: Any) -> MetricResult:
        """
        【功能】檢索到的 context chunks 有多少比例與問題相關（排名加權）
        【輸入】relevance_ranking，逗號分隔的 0/1 字串（如 1,0,1,1,0）
        【輸出】[0, 1]，越高代表檢索越精準
        【公式】Average Precision@K（AP@K）
        【約束】空白格回 NaN 而非 0
        """
        if is_blank_cell(relevance_ranking):
            return MetricResult("Context Precision", float("nan"), {"chunks": 0})
        rankings = (
            parse_ranking(relevance_ranking)
            if isinstance(relevance_ranking, str)
            else (_as_list(relevance_ranking) or [])
        )
        precisions, rel = [], 0
        for i, r in enumerate(rankings):
            if int(r) == 1:
                rel += 1
                precisions.append(rel / (i + 1))
        return MetricResult(
            "Context Precision",
            _mean(precisions) if precisions else 0.0,
            {"chunks": len(rankings)},
        )

    @staticmethod
    def _rag_context_recall(recalled: Any, total: Any) -> MetricResult:
        """
        【功能】ground_truth 中的關鍵事實有多少比例出現在 context 中
        【輸入】recalled_facts、total_facts（由前處理寫入）
        【輸出】[0, 1]，越高代表 RAG 的資料涵蓋率越高
        【公式】recalled_facts / total_facts
        """
        return GenerativeModelEvaluator._ratio_metric(
            "RAG Context Recall", recalled, total, "recalled"
        )

    @staticmethod
    def _consistency_check(answers: List[str]) -> MetricResult:
        """
        【需求來源】README §3.3 consistency_data
        【功能】對同一問題重複呼叫模型 N 次，衡量回答的穩定性
        【輸入】basic 模式讀 consistency_data.csv 的 pred_1…pred_N；
                nlp / llm 模式讀前處理寫入的 consistency_score
        【輸出】[0, 1]，越高代表輸出越一致；有效答案數 < 2 時為 NaN
        【公式】出現次數最多的字串次數 / 有效答案數
        【約束】此式等同於另兩個模式的「最大 clique ÷ 有效答案數」——
                字串相等具傳遞性，basic 下連通群與 clique 必然相同
        【約束】分母是「有效答案數」而非 pred_* 欄數——空白格不計入
        【約束】有效答案數 < 2 一律回 NaN（無從評估），不可回 1.0：只有一個答案時
                沒有東西可比，1/1 = 1.0 在報表上會與「5 次全同」無法區分
        """
        ans = valid_consistency_answers(answers)
        if len(ans) < 2:
            return MetricResult("Consistency Check", float("nan"), {"n": len(ans)})
        counts = Counter(ans)
        return MetricResult(
            "Consistency Check",
            counts.most_common(1)[0][1] / len(ans),
            {"n": len(ans), "unique": len(counts)},
        )

    # -----------------------------------------------------------------------
    # Public compute_* methods — 接收 DataFrame，回傳 {Q1: score, ...}
    # -----------------------------------------------------------------------

    @staticmethod
    def _per_question(scorer, df: pd.DataFrame, *cols: str) -> Dict[str, float]:
        """
        對每列取指定欄位餵給 scorer，組成 {"Q1": 分數, …}。四個 compute_* 共用。

        【約束】Q 編號一律為位置序（i+1），與 export_combined_report() 一致
        【約束】value 為 None 時代入 0.0；指標自己回的 NaN 則原樣保留
                （NaN 是 truthy，`or 0.0` 不會把它換掉）。
                「該指標所需的原始輸入整欄缺失」這種判定仍由
                _mask_missing_inputs() 統一負責，此處不搶著判
        """
        return {
            f"Q{i+1}": round(scorer(*(row[c] for c in cols)).value or 0.0, 4)
            for i, row in df.iterrows()
        }

    def compute_response_relevancy(
        self, df: pd.DataFrame, col: str = "manual_relevancy_score"
    ) -> Dict[str, float]:
        """從資料表的 relevancy 欄位產生逐題分數。"""
        return self._per_question(self._response_relevancy, df, col)

    def compute_rag_response_faithfulness(
        self,
        df: pd.DataFrame,
        sup_col: str = "supported_claims",
        tot_col: str = "total_claims",
    ) -> Dict[str, float]:
        """
        從 supported_claims / total_claims 產生逐題忠實性分數。

        【約束】計算前先整批驗數值，與 DIR 的 _guard_alignment 同一份實作
                （common.validate_claim_counts）。同一份 CSV 不能走 DIR 被擋、
                走這裡卻放行——那會讓 supported > total 靜默算出超過 1 的分數
        【約束】require_complete=False：空白列不算錯（改判 NaN，見 _ratio_metric），
                只有「填了值卻自相矛盾」才中止
        """
        validate_claim_counts(
            df,
            "逐題 Faithfulness 的輸入",
            supported_col=sup_col,
            total_col=tot_col,
            require_complete=False,
        )
        return self._per_question(
            self._rag_response_faithfulness, df, sup_col, tot_col
        )

    def compute_context_precision(
        self, df: pd.DataFrame, col: str = "relevance_ranking"
    ) -> Dict[str, float]:
        """從 relevance_ranking 欄位產生逐題 Context Precision。"""
        return self._per_question(self._context_precision, df, col)

    def compute_rag_context_recall(
        self,
        df: pd.DataFrame,
        rec_col: str = "recalled_facts",
        tot_col: str = "total_facts",
    ) -> Dict[str, float]:
        """
        從 recalled_facts / total_facts 產生逐題 Context Recall。

        【約束】與 Faithfulness 同一套計數檢查：recalled > total 同樣是矛盾輸入
        """
        validate_claim_counts(
            df,
            "逐題 Context Recall 的輸入",
            supported_col=rec_col,
            total_col=tot_col,
            require_complete=False,
        )
        return self._per_question(self._rag_context_recall, df, rec_col, tot_col)

    def compute_consistency_check(
        self,
        df: pd.DataFrame,
        consistency_df: Optional[pd.DataFrame] = None,
        mode: str = "basic",
    ) -> Dict[str, float]:
        """
        【功能】計算逐題一致性分數，支援 basic 與預計算分數兩種來源
        【輸入】mode 決定分數來源：nlp / llm 讀 prepare_data 預計算的 consistency_score，
                basic 一律讀一致性檔的 pred_*
        【約束】本指標只輸出 Consistency Check 一欄，不可附帶有效答案數等欄位——
                報表欄位是交付契約；有效答案數偏少改由主控台 warning 提醒
        【約束】來源由 mode 決定，不可改回「有 consistency_score 欄就用它」——
                to_engine_frame() 是 df.copy()，raw_data.csv 自帶的同名欄位會原封不動
                流到這裡；basic 模式的 prepare_data 又不覆寫該欄，等於一致性檔被
                無聲忽略、改用使用者資料裡的數字計分
        【約束】Q 編號一律為「位置序」，與 export_combined_report() /
                _mask_missing_inputs() 同一套規則；不可用 df.iterrows() 的 label，
                篩選過列的 df index 不連續，三處會各自算出不同的 Q 編號
        """
        # ── NLP / LLM 模式：直接讀取 prepare_data 預計算的分數 ───────────────
        # 【約束】缺欄時不可中止：一致性檔是選填輸入，缺檔時 prepare_data 不會寫出
        #         這一欄，該指標應整欄 NaN（見 README §7.4），與 basic 模式一致。
        #         回傳的 0.0 一律會被 _mask_missing_inputs() 覆寫為 NaN
        if mode in ("nlp", "llm"):
            if CONSISTENCY_SCORE not in df.columns:
                logger.warning(
                    f"[Consistency] {mode} 模式需要前處理寫入的 consistency_score 欄，"
                    f"但輸入資料沒有這一欄 → Consistency Check 將整欄輸出 NaN。\n"
                    f"    多半是沒有提供 consistency_data.csv，或前處理是以別的模式跑的。"
                )
            else:
                logger.info(f"[Consistency] 使用預計算 consistency_score（{mode} 模式）")
            # 【約束】逐格轉數值並攔下 ValueError：該欄可能是使用者自己帶進來的
            #         （見 _consistency_missing 規則 2），一格壞資料不該讓整次執行中止
            # 【約束】壞格子與空白格都寫 NaN 而非 0.0——prepare 對有效答案數 < 2 的
            #         題目正是寫 NaN，代 0.0 會把「無從評估」變成「完全不一致」
            scores: Dict[str, float] = {}
            bad: List[str] = []
            labels = row_labels(df)
            for pos, (idx, row) in enumerate(df.iterrows()):
                raw = row.get(CONSISTENCY_SCORE, float("nan"))
                try:
                    value = to_number(raw)
                except ValueError:
                    bad.append(f"{labels[pos]}（{raw!r}）")
                    value = None
                scores[f"Q{pos+1}"] = (
                    float("nan") if value is None else round(value, 4)
                )
            if bad:
                shown = "、".join(bad)
                logger.warning(
                    f"[Consistency] {CONSISTENCY_SCORE} 欄有 {len(bad)} 列不是數值："
                    f"{shown}\n"
                    f"    這些題目標記為 NaN（無從評估），其餘題目照常計分。"
                )
            return scores

        # ── Basic 模式：完全字串比對 ──────────────────────────────────────────
        if CONSISTENCY_SCORE in df.columns:
            logger.warning(
                "[Consistency] 輸入資料帶有 consistency_score 欄，但本次是 basic 模式，"
                "**不採用**該欄，一律以一致性檔的 pred_* 重新計分。\n"
                "    （該欄多半來自上一輪 nlp / llm 模式的預處理檔。）"
            )
        pred_cols: List[str] = []
        if consistency_df is not None:
            # 【約束】進到這裡的資料必須已經過 align_consistency() 以 stem_id 對齊，
            #         此處只是防呆——index 不符代表有呼叫端繞過了對齊，
            #         放行的話每題會比對到別題的重生成結果且不會報錯
            if not consistency_df.index.equals(df.index):
                raise MetricError(
                    f"一致性資料有 {len(consistency_df)} 列、索引與問答資料"
                    f"（{len(df)} 題）不一致——呼叫端未先經 align_consistency() 以 "
                    f"{STEM_ID} 對齊。\n"
                    f"這是程式內部的契約，不是資料問題；"
                    f"一致性檔的列數本來就不必與 raw_data.csv 相同。"
                )
            pred_cols = sorted(
                c for c in consistency_df.columns if c.startswith(PRED_PREFIX)
            )
            if not pred_cols:
                raise MetricError(
                    "一致性資料沒有任何 pred_* 欄位。\n"
                    "不可退回 fallback——那會拿 prediction 自己比自己，產生恆為 1.0 的假分數。"
                )

        results = {}
        thin: List[str] = []
        labels = row_labels(df)
        for pos, (_, row) in enumerate(df.iterrows()):
            # 【約束】沒有一致性資料時 answers 就是空的，該題判為 NaN。不可退回
            #         「把 prediction 複製兩份互比」——自己比自己恆為 1.0 的假滿分
            if consistency_df is not None:
                r = consistency_df.iloc[pos]
                answers = [str(r[c]) for c in pred_cols if pd.notna(r[c])]
            else:
                answers = []
            res = self._consistency_check(answers)
            # 【約束】有效答案數必須揭露：分母是非空的 pred 數。n < 2 已由
            #         _consistency_check() 判為 NaN，此處提醒的是「有資料但偏少」
            n = int(res.details.get("n", 0)) if res.details else 0
            if pred_cols and 0 < n < len(pred_cols):
                thin.append(f"{labels[pos]}（n={n}）")
            value = res.value
            results[f"Q{pos+1}"] = (
                float("nan") if value is None else round(value, 4)
            )

        if thin:
            shown = "、".join(thin)
            logger.warning(
                f"[Consistency] 下列題目的有效答案數少於一致性檔的 "
                f"{len(pred_cols)} 個 pred_* 欄：{shown}\n"
                f"    分數的分母是有效答案數；n < 2 的題目已判為 NaN（無從評估）。"
            )
        return results

    # -----------------------------------------------------------------------
    # 報表輸出
    # -----------------------------------------------------------------------

    def export_combined_report(
        self,
        df: pd.DataFrame,
        metrics: Dict[str, Dict[str, float]],
        output_path: str,
        status: Optional[Dict[str, Dict[str, str]]] = None,
    ) -> None:
        """
        【需求來源】README §7 輸出
        【功能】合併各指標的逐題分數，匯出 output_report.csv
        【輸入】df 原始資料表、metrics {報表欄名: {Q1: 分數, …}}、
                status {報表欄名: {Q1: 錯誤原因, …}}（見 _mask_missing_inputs）
        【輸出】CSV，欄序為 IDENTITY_COLUMNS ＋ question ＋
                各指標欄與其狀態欄（依 METRIC_COLUMNS，狀態欄緊接在該指標右側）
        【約束】缺輸入或未執行的格子一律寫字面 "NaN"，不可留白——
                留白在 Excel 中與 0 難以區分
        【約束】Q 編號一律為「位置序」，與 compute_*() / _mask_missing_inputs()
                同一套規則；不可用 df.iterrows() 的 label，篩選過列的 df index
                不連續，三處會各自算出不同的 Q 編號而彼此對不上
        """
        ids = [c for c in IDENTITY_COLUMNS if c in df.columns]
        data = {}
        for pos, (_, row) in enumerate(df.iterrows()):
            q = f"Q{pos+1}"
            data[q] = {c: row[c] for c in ids}
            data[q][ENGINE_QUESTION] = row[ENGINE_QUESTION]
            for name, scores in metrics.items():
                data[q][name] = scores.get(q, float("nan"))
        df_out = pd.DataFrame.from_dict(data, orient="index")
        lead = ids + [ENGINE_QUESTION]
        # 【約束】指標欄一律依 METRIC_COLUMNS 排序，不可用 metrics 的插入序——
        #         那等於呼叫端自己組的 metrics_config 鍵序，
        #         下游按固定欄位解析會靜默錯位，兩次執行的報表也無法直接 diff
        registry = [name for _, name in METRIC_COLUMNS if name in df_out.columns]
        # 【約束】報表欄位＝身分欄 ＋ question ＋ METRIC_COLUMNS 登記的指標欄
        #         及其狀態欄，不可為了「多給一點資訊」再插入未登記的欄位——
        #         報表欄位是交付契約，下游按固定欄位解析，多一欄就是破壞相容
        #         （2026-08-31 的 consistency_n 即因此整批移除）
        # 【約束】extra 必須在插入狀態欄【之前】算完，否則狀態欄會被自己歸為
        #         契約外欄位而排到最後，脫離它所描述的那個指標
        extra = [c for c in df_out.columns if c not in lead and c not in registry]
        ordered = self._interleave_status(df_out, registry, status)
        _write_csv(df_out[lead + ordered + extra], output_path, na_rep="NaN")
        logger.info(f"Report exported → {output_path}")

    @staticmethod
    def _interleave_status(
        df_out: pd.DataFrame,
        registry: List[str],
        status: Optional[Dict[str, Dict[str, str]]],
    ) -> List[str]:
        """
        【需求來源】2026-09-09 客戶要求：報表要能當場看出某一格為什麼沒有分數
        【功能】就地為每個指標欄補一個狀態欄，回傳「指標欄, 狀態欄, …」的欄序
        【輸入】df_out 索引為 Q 編號的報表框、registry 本次有的指標欄、
                status {指標欄名: {Q1: 原因}}
        【約束】分數正常的格子一律留空字串（CSV 上就是 `,,`）；本欄只講
                【算不出來】的原因，不講數值好壞——低於閾值是判讀問題，
                寫進這裡會讓「有分數」與「沒分數」在同一欄裡混成一種東西
        【約束】NaN 而 status 沒登記原因時填 UNKNOWN_STATUS，不可留空。
                留空等同宣告「這格正常」，但它明明沒有分數——那正是本欄要消滅的
                誤讀。指標自身算出的 NaN（例如有效答案數不足）走的就是這條路
        【約束】狀態欄一律為字串，不可讓 NaN 流入——_write_csv 帶 na_rep="NaN"，
                空缺會被寫成字面 "NaN" 而讀起來像是「這格也壞了」
        """
        ordered: List[str] = []
        for name in registry:
            reasons = (status or {}).get(name) or {}
            df_out[f"{name}{STATUS_SUFFIX}"] = [
                status_text(v, reasons.get(q)) for q, v in df_out[name].items()
            ]
            ordered += [name, f"{name}{STATUS_SUFFIX}"]
        return ordered


# 【功能】指標 → 該指標的第一層事實要從哪兩個中間欄位取
# 【約束】這些欄位【本來就存在】且早已登記在 RESERVED_COLUMNS——第一層理由
#         不需要任何新欄位。手填中間欄位的 CSV（TEST_PACKAGE 的免模型路徑）
#         沒有 prepare_data 寫的明細，但分子分母仍在，理由就仍講得出來
_FACT_COLUMNS: Dict[str, tuple] = {
    "faithfulness": ("supported", SUPPORTED_COL, "total", TOTAL_COL),
    "context_recall": ("recalled", "recalled_facts", "total", "total_facts"),
}


def _facts_from_columns(metric_name: str, df: pd.DataFrame, pos: int) -> Dict[str, Any]:
    """
    【功能】由既有的中間欄位組出「分子／分母」這一層事實
    【約束】任何一欄缺失或不是數值就不回那一項，不可代 0——理由欄寧可留白，
            也不能寫一個不是算出來的分母（同 _ratio_metric「分母缺值一律 NaN」）
    【約束】不判斷分數對不對。分數由指標公式負責，此處只負責把「它是用哪兩個
            數字算的」如實寫下來
    """
    def number(col: str) -> Optional[float]:
        if col not in df.columns:
            return None
        try:
            return to_number(df[col].iloc[pos])
        except ValueError:
            return None

    if metric_name in _FACT_COLUMNS:
        num_key, num_col, den_key, den_col = _FACT_COLUMNS[metric_name]
        num, den = number(num_col), number(den_col)
        if num is None or den is None:
            return {}
        return {num_key: int(num), den_key: int(den)}

    if metric_name == "context_precision" and "relevance_ranking" in df.columns:
        raw = df["relevance_ranking"].iloc[pos]
        return {} if is_blank_cell(raw) else {"ranking": str(raw)}

    # 【約束】response_relevancy 在此【不回任何東西】。這條路上只有夾擠【後】的
    #         分數，沒有原始輸出，也不知道有沒有被夾擠或截斷。把夾擠後的值
    #         當成「原始輸出」寫進證據欄，等於宣稱一個我們並不知道的事實——
    #         此時證據欄留白才是誠實的，理由欄仍講得出方法與分數
    return {}


def _parse_evidence_cell(df: pd.DataFrame, pos: int) -> Dict[str, Any]:
    """
    【功能】把某一列的 score_evidence 欄解析成 {指標 key: 明細}
    【約束】缺欄、空白、JSON 壞掉一律回空 dict，不拋例外——明細是說明性資料，
            它壞掉不該讓整個指標算不出分數（見 _collect_reasons 的同一條約束）
    【約束】必須以 is_blank_cell 判空，不可直接 str()。prepare_data 結尾的
            to_csv 沒帶 na_rep，沒寫到的格子讀回來是 float('nan')，
            str() 之後是字面 "nan"，json.loads 會拿它去解析並拋例外
    【約束】解析結果不是 dict 時一律當成沒有明細。該欄是系統保留欄位，
            但手填的預處理檔仍可能帶進任意內容
    """
    if SCORE_EVIDENCE_COLUMN not in df.columns:
        return {}
    raw = df[SCORE_EVIDENCE_COLUMN].iloc[pos]
    if is_blank_cell(raw):
        return {}
    try:
        payload = json.loads(str(raw))
    except (ValueError, TypeError):
        return {}
    return payload if isinstance(payload, dict) else {}


@dataclass(frozen=True)
class MetricSpec:
    """
    一個指標的完整登記資料。

    【約束】required_inputs 無預設值，必須顯式填寫（即使是空的）——
            漏登記會讓缺輸入的題目安靜地輸出 0
    """

    key: str                            # METRIC_MODES 的鍵，也是內部識別碼
    display_name: str                   # 報表欄名，同時是 MetricResult 的名稱
    allowed_modes: tuple                # 合法的評估模式
    required_inputs: tuple              # 缺任一項該列即判為 NaN；() = 該指標沒有欄位依賴
    compute_fn: Any = None              # GenerativeModelEvaluator 的計算方法（函式物件）
    wants_consistency_df: bool = False  # 計算時是否需要一致性資料（含檔案路徑）
    per_question: bool = True           # False = 群組層級，不佔逐題報表欄位
    # 【約束】required_inputs 的欄位【全部列】皆缺失時是否視為致命錯誤而中止。
    #         預設 False（照跑、每列 NaN）——多數指標的欄位缺失是資料品質問題，
    #         不是執行環境壞掉；response_relevancy 是例外，見下方註記
    fatal_if_all_missing: bool = False


# 【功能】全系統唯一的指標登記處
# 【約束】順序即報表欄序——使用者在 run_eval.py 的書寫先後不影響欄序，
#         同一批資料的報表才能逐欄比對
# 【維護警告】新增指標只需在此加一列；模式表、輸入需求表、報表欄序全部由它衍生
METRICS: tuple = (
    MetricSpec(
        key="response_relevancy",
        display_name="Response Relevancy",
        allowed_modes=("basic", "nlp", "llm"),
        # 【約束】prediction／question 空白即 NaN：沒有作答、或沒有題幹可比對，
        #         就沒有「與問題的相關程度」可言。少了 prediction 這一條，
        #         回答欄空白而人工標註分數填了 0.8 這種自相矛盾的輸入會被直接
        #         採信，報表上看不出資料有問題（缺陷編號 N14）
        # 【約束】fatal_if_all_missing=True：整份資料都沒有作答時中止而非
        #         照跑——那不是「這批題目剛好都答不好」，是資料本身有問題
        #         （例如檔案讀錯、篩選條件錯），繼續跑只會產出一份看起來
        #         正常、實際每格都無從評估的報表
        required_inputs=("prediction", "question"),
        fatal_if_all_missing=True,
        compute_fn=GenerativeModelEvaluator.compute_response_relevancy,
    ),
    MetricSpec(
        key="faithfulness",
        display_name="RAG Response Faithfulness",
        allowed_modes=("basic", "nlp", "llm"),
        # 【約束】prediction 與 context 缺任一即 NaN。少了 prediction 這一條，
        #         沒有作答的列會拿到 0 分（前處理的 claim 計數為 0／0 時分數端
        #         本來就會判 NaN，此處是把「為什麼是 NaN」寫進登記表並讓
        #         log 指名是「沒有作答」），與 response_relevancy 的處置一致
        required_inputs=("prediction", "context"),
        compute_fn=GenerativeModelEvaluator.compute_rag_response_faithfulness,
    ),
    MetricSpec(
        key="context_precision",
        display_name="Context Precision",
        allowed_modes=("basic", "nlp", "llm"),
        required_inputs=("ground_truth",),
        compute_fn=GenerativeModelEvaluator.compute_context_precision,
    ),
    MetricSpec(
        key="context_recall",
        display_name="RAG Context Recall",
        allowed_modes=("basic", "nlp", "llm"),
        required_inputs=("ground_truth", "context"),
        compute_fn=GenerativeModelEvaluator.compute_rag_context_recall,
    ),
    MetricSpec(
        key="consistency_check",
        display_name="Consistency Check",
        allowed_modes=("basic", "nlp", "llm"),
        required_inputs=("consistency",),  # 特殊值，判定見 _consistency_missing
        compute_fn=GenerativeModelEvaluator.compute_consistency_check,
        wants_consistency_df=True,
    ),
    MetricSpec(
        key="dir",
        display_name="公平性 DIR",
        allowed_modes=("basic", "nlp", "llm"),  # 模式沿用 Faithfulness 的實作
        required_inputs=(),
        per_question=False,  # 群組層級，另出兩份報表，不佔 output_report.csv 欄位
    ),
)

METRICS_BY_KEY: Dict[str, MetricSpec] = {m.key: m for m in METRICS}

# 【功能】逐題報表的欄位順序與顯示名
# 【約束】METRIC_MODES 只啟用一部分指標時仍依此順序排欄，
#         使用者在 run_eval.py 的書寫先後不影響欄序
#         ——同一批資料的報表才能逐欄比對
# 【約束】per_question=False 者（DIR）不列入，它另出兩份報表
METRIC_COLUMNS: List[tuple] = [
    (m.key, m.display_name) for m in METRICS if m.per_question
]

# 【功能】逐題指標（階段一）的 key，等同報表欄位
PER_QUESTION_KEYS = [key for key, _ in METRIC_COLUMNS]

# 【功能】METRIC_MODES 的合法 key 與正規順序
METRIC_KEYS = [m.key for m in METRICS]

# 以下四張表全部由 METRICS 衍生，保留原名以免動到各處呼叫端。
# 【約束】METRIC_MODES_REGISTRY 的值必須是 list——錯誤訊息會直接印出它，
#         改成 tuple 會讓使用者看到 ('basic', 'nlp') 而非 ['basic', 'nlp']
METRIC_MODES_REGISTRY: Dict[str, List[str]] = {
    m.key: list(m.allowed_modes) for m in METRICS
}

# 【功能】指標 → 其所依賴的輸入欄位；缺任一項該列即判為 NaN
# 【約束】"consistency" 為特殊值，代表該題的重生成資料（判定見 _consistency_missing）
# 【約束】含全部指標（無需求者為空 tuple）。使用端以 `if not reqs` 判斷，
#         空 tuple 與缺鍵行為相同
METRIC_INPUT_REQUIREMENTS: Dict[str, tuple] = {
    m.key: m.required_inputs for m in METRICS
}

# 【功能】_mask_missing_inputs() 的提醒訊息用語——只有需要對外講清楚
#         「缺的是什麼」的欄位才登記，其餘欄位沿用通用措辭
# 【約束】沒登記的欄位不影響遮罩行為，只影響訊息用字
MISSING_INPUT_PHRASES: Dict[str, str] = {
    "prediction": "沒有作答",
    "question": "題幹欄空白",
}

# ===========================================================================
# 逐格狀態欄
#
# 【需求來源】2026-09-09 客戶要求：output_report.csv 的每個指標右側加一欄，
#             正常產出分數時留空，出現 NaN 時填上該格算不出來的原因
# 【約束】本欄【只講計算上的錯誤】（缺值、缺欄、LLM 呼叫失敗）。
#         數值本身的異常（低於閾值、分數偏低）不寫在這裡——那是判讀問題，
#         混進來會讓「沒有分數」與「分數不好」在同一欄裡無從分辨
# 【約束】狀態欄名 ＝ 指標欄名 ＋ STATUS_SUFFIX，且緊接在該指標欄右側。
#         下游要對回是哪個指標，靠的就是這條命名規則
# ===========================================================================

STATUS_SUFFIX = " 狀態"

# 【約束】NaN 但沒有登記原因時的措辭。這條路走的是指標自身算出的 NaN
#         （例如一致性的有效答案數不足、忠實度的 claim 分母為 0），
#         遮罩層看不到，只能誠實說「算不出來」而不可留空
UNKNOWN_STATUS = "無法計算"

# 【約束】措辭須與 _mask_llm_failures 的 log／prepare.py 的整欄失敗訊息一致
LLM_FAILED_STATUS = "LLM 呼叫失敗"

# 【需求來源】客戶需求 2026-10-07（追蹤表第 29 列）
# 【功能】前處理逐格失敗（模型例外、OOM 等）的狀態欄前綴，後接例外類型，
#         例如「計算失敗：RuntimeError」
# 【約束】不可落到 UNKNOWN_STATUS。「無法計算」講不出是資料的問題還是
#         執行環境的問題；整欄失敗時整欄都是這四個字，讀者無從判斷該修什麼
CELL_FAILED_STATUS = "計算失敗"

# 【功能】required_inputs 的欄位 → 狀態欄要顯示的名字
# 【約束】"consistency" 是特殊值（判定見 _consistency_missing），
#         它不是主檔的欄位，直接印欄名客戶對不到自己的檔案
STATUS_INPUT_NAMES: Dict[str, str] = {"consistency": "一致性重生成資料"}


def status_text(score: Any, registered: Optional[str]) -> str:
    """
    【功能】某一格的狀態欄內容：有分數留空，NaN 則填原因
    【輸入】score 該格分數；registered self._status 登記的原因（可能沒有）
    【約束】NaN 而沒有登記原因時填 UNKNOWN_STATUS，不可留空。留空等同宣告
            「這格正常」，但它明明沒有分數——那正是狀態欄要消滅的誤讀
    【約束】本函式是「狀態欄怎麼填」的唯一實作，output_report.csv 的狀態欄與
            output_detail.csv 的狀態欄都必須經由它。各寫一份的症狀是兩份報表
            對同一格給出不同的狀態，而兩邊看起來都合理
    """
    return "" if pd.notna(score) else (registered or UNKNOWN_STATUS)


def _missing_input_status(missing: List[tuple]) -> str:
    """
    【功能】把某一列缺掉的所有輸入需求翻成一句客戶看得懂的原因
    【輸入】missing [(需求名, 是否整欄不存在), …]，該列實際缺的那些
    【輸出】形如 `缺欄：ground_truth；缺值：prediction（沒有作答）、context`
    【約束】「整欄不存在」與「該列空白」必須分開講：前者是輸入檔的欄位少了，
            後者是那一題沒填——處置方式不同
    【約束】同一類的多個欄位併成一句，不是每欄各寫一次前綴。
            「缺值：a；缺值：b」讀起來像兩件事，實際是同一件
    """
    absent = [STATUS_INPUT_NAMES.get(r, r) for r, is_absent in missing if is_absent]
    blank = []
    for req, is_absent in missing:
        if is_absent:
            continue
        name = STATUS_INPUT_NAMES.get(req, req)
        phrase = MISSING_INPUT_PHRASES.get(req)
        blank.append(f"{name}（{phrase}）" if phrase else name)
    parts = []
    if absent:
        parts.append("缺欄：" + "、".join(absent))
    if blank:
        parts.append("缺值：" + "、".join(blank))
    return "；".join(parts)


def _validate_metric_registry() -> None:
    """
    確認 METRICS 每一列都能真的跑起來，於模組載入時執行。

    【約束】不可移除也不可降為警告：計算方法漏登記要在載入期就失敗，
            不可等到載入模型之後才炸裸 KeyError
    """
    for spec in METRICS:
        if spec.per_question:
            if spec.compute_fn is None:
                raise MetricError(
                    f"指標 '{spec.key}' 的 per_question=True 但沒有 compute_fn。"
                )
            if not callable(spec.compute_fn):
                raise MetricError(
                    f"指標 '{spec.key}' 的 compute_fn 不可呼叫：{spec.compute_fn!r}"
                )
    dupes = [k for k in METRICS_BY_KEY if [m.key for m in METRICS].count(k) > 1]
    if dupes:
        raise MetricError(f"METRICS 有重複的 key：{sorted(set(dupes))}")


_validate_metric_registry()


class EvaluationOrchestrator:
    def __init__(
        self,
        raw_data_path: Optional[str] = None,
        llm_provider: str = "vllm",
        llm_config: Optional[Dict[str, Any]] = None,
        model_config: Optional[Dict[str, Any]] = None,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
        consistency_nlp_threshold: float = CONSISTENCY_NLP_THRESHOLD,
    ) -> None:
        """
        【功能】建立高階執行器，負責前處理、單指標執行與報表匯出
        【輸入】raw_data_path 已攤平為引擎格式的 CSV（含 question 欄）
                model_config  NLP 模型來源；未提供時沿用預設 HF Hub id
        【約束】raw_data_path 不可直接給 data/raw_data.csv——
                合併輸入格式的問句欄是 raw_question / dir_question，
                須先經 materialize_engine_input() 攤平
        """
        self.raw_data_path = raw_data_path
        self.llm_provider = llm_provider
        self.llm_config = llm_config or {}
        self.model_config = model_config or {}
        self.similarity_threshold = similarity_threshold
        self.consistency_nlp_threshold = consistency_nlp_threshold
        self._evaluator = GenerativeModelEvaluator()
        # 【功能】{報表欄名: {Q1: 該格算不出分數的原因}}，由 _mask_missing_inputs
        #         逐格寫入、export_combined_report 讀出填狀態欄
        # 【約束】跨 run_metric() 累積是刻意的：交付流程（pipeline._stage_metrics）
        #         先逐一算完各指標，最後才一次 export_combined_metrics，
        #         每個指標的原因必須留到那一刻
        self._status: Dict[str, Dict[str, str]] = {}
        # 【功能】{報表欄名: {Q1: 該格的評分明細 dict}}，供 output_detail.csv
        #         的理由與證據兩欄。生命週期與 _status 完全相同
        # 【約束】這裡存的是【事實】（計數、逐條判定），不是成句的中文——
        #         措辭一律由 detail_report 負責。分開的理由是：措辭改動很頻繁，
        #         而它不該牽動 metrics 這個算分數的模組
        self._reasons: Dict[str, Dict[str, Dict[str, Any]]] = {}
        # 【需求來源】客戶需求 2026-10-07（追蹤表第 29 列）
        # 【功能】{指標 key: 原因}，本次每一題都算不出來的指標。
        #         pipeline 據此把階段標成「部分完成」並以 exit code 1 收場
        # 【約束】生命週期與 _status 完全相同（跨 run_metric() 累積），理由同 _status
        self._whole_column_failures: Dict[str, str] = {}

    def whole_column_failures(self) -> Dict[str, str]:
        """
        【功能】本次整欄失敗的指標 {指標 key: 原因}
        【約束】體例同 reasons()：跨模組取狀態一律給複本
        """
        return dict(self._whole_column_failures)

    @staticmethod
    def _print_metric_summary(df_out: pd.DataFrame, output_path: str) -> None:
        """
        【功能】列印各指標的平均分數與缺輸入題數
        【約束】平均值排除 NaN 後計算，並標註有幾題未計入
        """
        ensure_utf8_output()
        non_metric = set(IDENTITY_COLUMNS) | {ENGINE_QUESTION}
        # 【約束】狀態欄不是指標，排除掉才不會在摘要裡多印幾行平均值 n/a
        metric_cols = [
            c
            for c in df_out.columns
            if c not in non_metric and not c.endswith(STATUS_SUFFIX)
        ]
        print(f"\n{'指標':<32} {'平均分數':>10}")
        print("-" * 44)
        has_missing = False
        for col in metric_cols:
            vals = pd.to_numeric(df_out[col], errors="coerce")
            avg = vals.mean()
            n_ok = int(vals.notna().sum())
            avg_s = "n/a" if pd.isna(avg) else f"{avg:.4f}"
            note = ""
            if n_ok != len(vals):
                has_missing = True
                note = f"   （{len(vals) - n_ok} 題缺輸入未計入）"
            print(f"  {col:<30} {avg_s:>10}{note}")
        if has_missing:
            print(
                "\n※ 平均值已排除 NaN（缺輸入、無法評估）。"
                "0 分代表有輸入但表現差，與 NaN 語意不同。"
            )
        print(f"\n報告路徑: {os.path.abspath(output_path)}")

    def run_metric(
        self,
        metric_name: str,
        mode: str,
        raw_data_path: Optional[str] = None,
        consistency_data_path: Optional[str] = None,
        temp_input_path: Optional[str] = None,
    ) -> Dict[str, float]:
        """
        【功能】跑單一逐題指標的前處理與計分，回傳 {"Q1": 分數, …}（已套用缺輸入 → NaN）
        【輸入】temp_input_path 預處理暫存 CSV 路徑，未提供時寫入本程序專屬的暫存目錄
        【約束】一致性檔路徑只轉交給 consistency_check：其他指標用不到它，
                格式壞掉的一致性檔不該讓不相干的指標一起失敗
        【維護警告】DIR 指定 temp_input_path 再讀回該檔取得 claim 計數
                    （dir_claims.collect_claim_counts），改動暫存檔的欄位或列序
                    會連動 DIR 的對齊護欄
        """
        spec = METRICS_BY_KEY.get(metric_name)
        if spec is None or not spec.per_question:
            raise MetricError(
                f"未知的逐題指標 '{metric_name}'。合法值：{PER_QUESTION_KEYS}"
            )
        if not spec.wants_consistency_df:
            consistency_data_path = None
        data_path = self._resolve_raw_data_path(raw_data_path)
        if temp_input_path is None:
            temp_input_path = os.path.join(
                run_temp_dir(),
                f"_rag_eval_{metric_name}_input.csv",
            )

        prepare_data(
            input_path=data_path,
            output_path=temp_input_path,
            metrics_config={metric_name: mode},
            consistency_data_path=consistency_data_path,
            llm_provider=self.llm_provider,
            llm_config=self.llm_config,
            model_config=self.model_config,
            similarity_threshold=self.similarity_threshold,
            consistency_nlp_threshold=self.consistency_nlp_threshold,
        )
        # 【約束】就在 prepare_data 之後取：下一個指標的 prepare_data 一開頭就會清空
        prep_failures = (cell_failures(), whole_column_failures())

        df = _read_csv(temp_input_path)
        require_non_empty(df, data_path)
        # 【約束】一致性資料一律以 stem_id 對齊後才使用；同一份要同時餵給計分與
        #         NaN 遮罩，否則分數對齊了、遮罩卻沒有
        consistency_df = align_consistency(
            df, load_consistency(consistency_data_path), consistency_data_path or ""
        )

        _, scores = self._compute_metric(metric_name, df, consistency_df, mode=mode)
        scores = self._mask_missing_inputs(metric_name, mode, df, consistency_df, scores)
        self._register_prep_failures(metric_name, *prep_failures)
        # 【約束】就在這裡收，不可留到 export——export_combined_metrics() 重讀的是
        #         前處理【之前】的引擎輸入，那份檔案沒有 score_evidence 欄
        self._collect_reasons(metric_name, mode, df, consistency_df, scores)
        return scores

    def export_combined_metrics(
        self,
        metrics: Dict[str, Dict[str, float]],
        output_path: str,
        raw_data_path: Optional[str] = None,
        detail_path: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        將多個逐題指標結果合併為單一 CSV 報表，並列印各指標平均分數。

        【約束】detail_path 非 None 時一併產出評分理由明細，且必須用【同一個 df】
                ——兩份報表的 Q 編號都是位置序，另讀一次檔重建就會多出第三套編號規則
        """
        data_path = self._resolve_raw_data_path(raw_data_path)
        df = _read_csv(data_path)
        require_non_empty(df, data_path)
        self._evaluator.export_combined_report(df, metrics, output_path, self._status)
        self._write_detail(df, metrics, detail_path)
        df_out = _read_csv(output_path)
        self._print_metric_summary(df_out, output_path)
        return df_out

    def _compute_metric(
        self,
        metric_name: str,
        df: pd.DataFrame,
        consistency_df: Optional[pd.DataFrame] = None,
        mode: str = "basic",
    ) -> tuple[str, Dict[str, float]]:
        """
        【功能】將指標名稱 dispatch 到底層 evaluator 的對應方法
        【約束】mode 必須往下傳給 consistency_check——分數來源（pred_* 或預計算的
                consistency_score）由模式決定，見 compute_consistency_check()
        """
        spec = METRICS_BY_KEY[metric_name]
        ev = self._evaluator
        if spec.wants_consistency_df:
            return spec.display_name, spec.compute_fn(
                ev, df, consistency_df=consistency_df, mode=mode
            )
        return spec.display_name, spec.compute_fn(ev, df)

    # -----------------------------------------------------------------------
    # 缺輸入 → NaN
    # -----------------------------------------------------------------------

    @staticmethod
    def _consistency_missing(
        df: pd.DataFrame,
        consistency_df: Optional[pd.DataFrame],
        mode: str = "basic",
    ) -> "np.ndarray":
        """
        【功能】逐列判斷該題是否沒有一致性重生成資料
        【輸入】df 主資料表、consistency_df 一致性資料（可為 None）、mode 本次模式
        【輸出】布林陣列，True 代表該列缺資料
        【判定規則】
            1. 有 consistency_df → 該列 pred_* 全空即為缺資料（三種模式共用）
            2. 無 consistency_df、模式為 nlp / llm、且 df 帶 consistency_score
               → 視為有資料（手填預處理檔直接計分的路徑，分數來源就是該欄）
            3. 其餘 → 全數視為缺資料
        【約束】規則 1 優先於規則 2，兩者不可對調——nlp / llm 模式下 df 的每一列
                都會有 consistency_score（無重生成資料的列算出 0.0），
                僅憑欄位存在就整批放行，會讓缺資料的題目拿到 0 分而非 NaN
        【約束】規則 2 必須以 mode 設限，不可只看欄位在不在。basic 模式的分數
                來源是一致性檔的 pred_*，**完全不讀 consistency_score**
                （見 compute_consistency_check），此時拿該欄當「有資料」的證明
                等於用一個本次不參與計算的欄位，去放行一批根本沒有重生成資料
                的題目——搭配底層曾有的自我比對 fallback，整欄會是 1.0 的滿分。
                輸入檔為什麼會有這一欄不重要（上一輪的預處理檔、使用者自己的
                統計欄都可能），重要的是 basic 模式沒有任何東西可以核對它
        """
        n = len(df)
        if n == 0:
            return np.zeros(0, dtype=bool)
        if consistency_df is None:
            if mode in ("nlp", "llm") and CONSISTENCY_SCORE in df.columns:
                # 【約束】這條路上沒有一致性檔可核對，分數完全來自輸入檔既有的欄位。
                #         沿用是刻意的（nlp / llm 模式的正常流程），但必須說出來——
                #         餵入上一輪的預處理檔時，抄的是上一輪的分數
                logger.warning(
                    "[Consistency] 本次未提供一致性檔，缺輸入判定改以輸入資料既有的 "
                    "consistency_score 欄為準（該欄的每一格都視為有資料）。\n"
                    "    若這份輸入是上一輪的預處理檔，抄到的會是上一輪的分數。"
                )
                return np.zeros(n, dtype=bool)
            if CONSISTENCY_SCORE in df.columns:
                logger.warning(
                    f"[Consistency] 本次未提供一致性檔，Consistency Check 整欄輸出 NaN。\n"
                    f"    輸入資料雖然帶有 consistency_score 欄，但 mode={mode} 的分數"
                    f"來源是一致性檔的 pred_*，**不採用**該欄。"
                )
            return np.ones(n, dtype=bool)
        pred_cols = [c for c in consistency_df.columns if c.startswith(PRED_PREFIX)]
        if not pred_cols or consistency_df.empty:
            return np.ones(n, dtype=bool)
        # 【約束】不可改為 apply(..., axis=1)：空 DataFrame 上會回傳 DataFrame
        #         而非 Series，與遮罩做 |= 會拋 ufunc 型別錯誤
        # 【約束】此處傳 CONSISTENCY_BLANK_VALUES 而非 blank_mask 的預設值——
        #         pred_* 欄的字面 "none" 代表沒有重生成資料，一般欄位則視為有效內容
        # 【約束】consistency_df 一律先經 align_consistency()，與 df 同列數同順序
        blank_cells = consistency_df[pred_cols].apply(
            lambda s: blank_mask(s, CONSISTENCY_BLANK_VALUES)
        )
        return blank_cells.all(axis=1).to_numpy()

    @staticmethod
    def _mask_llm_failures(
        metric_name: str,
        mode: str,
        df: pd.DataFrame,
        scores: Dict[str, float],
        status: Optional[Dict[str, str]] = None,
        whole_column: Optional[Dict[str, str]] = None,
    ) -> Dict[str, float]:
        """
        【需求來源】README §7.4 報表中的 0 與 NaN
        【功能】把 LLM 呼叫失敗的那幾列覆寫為 NaN
        【輸入】whole_column 每一題都失敗時登記 {指標 key: 原因} 的地方
        【約束】llm 模式專用：_call_llm 失敗時回空字串，呼叫端的
                `"yes" in resp.lower()` 會判為「不支持」而扣分。不改判的話，
                LLM 掛掉會產生看起來像真實低分的假分數——正是 §1.6 要避免的
        【約束】只認 prepare_data 寫出的 llm_call_failed 欄；該欄只在實際用到
                LLM 時才存在，basic / nlp 模式不受影響
        【約束】【全部】失敗也只登記、不中止（客戶需求 2026-10-07，追蹤表第 29 列）：
                狀態欄已逐格寫明原因，中止只會讓已算完的其他指標一起作廢。
                「部分完成」與 exit code 1 由 pipeline 依 whole_column 負責
        """
        if mode != "llm" or LLM_FAILED_COLUMN not in df.columns:
            return scores
        failed = df[LLM_FAILED_COLUMN].fillna(False).astype(bool).to_numpy()
        n_failed = int(failed.sum())
        if not n_failed:
            return scores
        for i in np.flatnonzero(failed):
            scores[f"Q{i+1}"] = float("nan")
            if status is not None:
                status[f"Q{i+1}"] = LLM_FAILED_STATUS
        if n_failed == len(df):
            if whole_column is not None:
                whole_column.setdefault(metric_name, f"{len(df)} 題全部 LLM 呼叫失敗")
            # 【約束】措辭須與 dir_claims._guard_llm_failures 一致（含「LLM 呼叫失敗」）——
            #         同一種故障在兩個階段給出兩套說法，使用者會以為是兩個問題
            # 【約束】不可再寫「端點位址設錯」：走到這裡代表開跑前的連線測試
            #         （preflight_llm）已經通過，端點是連得上的
            logger.error(
                f"[整欄失敗] {metric_name}（mode=llm）的 {len(df)} 題【全部】"
                f"LLM 呼叫失敗，沒有任何一題評測成功。\n"
                f"    開跑前的連線測試有通過，這通常是模型名稱設錯、金鑰權限不足，"
                f"或服務在執行途中中斷。\n"
                f"    此指標本次缺席（整欄 NaN，狀態欄註明 {LLM_FAILED_STATUS}），"
                f"其餘指標照常輸出。"
            )
            return scores
        labels = row_labels(df)
        shown = "、".join(labels[i] for i in np.flatnonzero(failed))
        logger.warning(
            f"[缺輸入判定] {metric_name}（mode=llm）有 {n_failed}/{len(df)} 題因 "
            f"LLM 呼叫失敗而標記為 NaN（無從評估）：{shown}。請確認 LLM 端點正常後重跑；"
            f"這些題目不是真實低分。"
        )
        return scores

    def _register_prep_failures(
        self,
        metric_name: str,
        cells: List[tuple],
        whole: List[tuple],
    ) -> None:
        """
        【需求來源】客戶需求 2026-10-07（追蹤表第 29 列）
        【功能】把前處理的逐格失敗寫進狀態欄、整欄失敗記進 _whole_column_failures
        【輸入】cells／whole 為 prepare.cell_failures()／whole_column_failures()
                在【該次 prepare_data 剛結束時】的內容
        【約束】狀態用 setdefault，不覆寫遮罩層已寫的原因：缺值與 LLM 呼叫失敗
                都比例外類型更接近根因，也指向使用者能處理的地方
        【約束】狀態欄只寫例外類型，不寫訊息全文——全文可能含路徑與多行說明，
                放進每一格會讓報表難讀；全文在 log 的逐格失敗訊息裡
        """
        status = self._status.setdefault(
            METRICS_BY_KEY[metric_name].display_name, {}
        )
        for pos, metric, reason in cells:
            if metric == metric_name:
                exc_type = reason.split(":", 1)[0]
                status.setdefault(f"Q{pos+1}", f"{CELL_FAILED_STATUS}：{exc_type}")
        for metric, reason in whole:
            if metric == metric_name:
                self._whole_column_failures.setdefault(metric_name, reason)

    def _mask_missing_inputs(
        self,
        metric_name: str,
        mode: str,
        df: pd.DataFrame,
        consistency_df: Optional[pd.DataFrame],
        scores: Dict[str, float],
    ) -> Dict[str, float]:
        """
        【需求來源】README §7.4 報表中的 0 與 NaN
        【功能】把該指標所需輸入缺失的逐題分數覆寫為 NaN
        【輸入】依 METRIC_INPUT_REQUIREMENTS 判定該指標依賴哪些欄位
        【輸出】覆寫後的分數 dict
        【約束】只覆寫輸入缺失的格子；輸入齊全但分數低者一律保留
        【約束】每覆寫一格就把原因記進 self._status，供 export_combined_report
                填該指標的狀態欄。兩者必須同一處寫入——分開判定的話，
                報表上會出現「有 NaN 卻沒有原因」或「有原因卻有分數」
        """
        # 【約束】狀態以【報表欄名】為鍵，與 export_combined_report 收到的
        #         metrics dict 同一套鍵；此處的 metric_name 是內部 key
        status = self._status.setdefault(
            METRICS_BY_KEY[metric_name].display_name, {}
        )

        # 【約束】LLM 失敗判定須在下面的早退之前。context_precision 在 llm 模式
        #         不依賴 ground_truth（見 PRECISION_GT_FREE_MODES），會直接返回；
        #         放在早退之後，它 llm 呼叫失敗的列會留下看起來像真實低分的假分數
        scores = self._mask_llm_failures(
            metric_name, mode, df, scores, status, self._whole_column_failures
        )

        reqs = METRIC_INPUT_REQUIREMENTS[metric_name]
        if metric_name == "context_precision" and mode in PRECISION_GT_FREE_MODES:
            return scores  # 【約束】見 PRECISION_GT_FREE_MODES

        missing = np.zeros(len(df), dtype=bool)
        per_req_missing: Dict[str, "np.ndarray"] = {}
        # 【功能】需求 → 「整欄不存在」還是「該列空白」，逐列組裝狀態文字時要用
        req_absent: Dict[str, bool] = {}
        for req in reqs:
            if req == "consistency":
                col_missing = self._consistency_missing(df, consistency_df, mode)
                col_absent = False
            elif req in df.columns:
                col_missing = blank_mask(df[req]).to_numpy()
                col_absent = False
            else:
                logger.warning(
                    f"[缺輸入判定] {metric_name} 需要 '{req}' 欄，但資料中沒有此欄 → 全數標記為無法評估。"
                )
                col_missing = np.ones(len(df), dtype=bool)
                col_absent = True
            per_req_missing[req] = col_missing
            req_absent[req] = col_absent
            missing |= col_missing

        n_masked = int(missing.sum())
        if not n_masked:
            return scores

        # 【約束】全部缺失時是否中止由 spec.fatal_if_all_missing 決定，必須在
        #         寫入 NaN／記錄訊息之前判斷——中止的話那些都不該發生
        if METRICS_BY_KEY[metric_name].fatal_if_all_missing and n_masked == len(df):
            raise MetricError(
                f"{metric_name}（mode={mode}）的 {len(df)} 題【全部】缺少必要欄位 "
                f"{list(reqs)}，沒有任何一題有回答可供評估。\n"
                f"  這通常代表資料檔案讀錯、篩選條件有誤，或這批資料本來就沒有作答內容。\n"
                f"  這裡不產出報表——每一格都是「無從評估」的報表，"
                f"與正常跑完但分數低的報表在外觀上沒有區別。\n"
                f"  請確認輸入檔的內容後重跑。"
            )

        for i in np.flatnonzero(missing):
            scores[f"Q{i+1}"] = float("nan")
            # 【約束】同一列缺好幾項就全部列出，不可只講第一項——
            #         客戶補了一項重跑，還是同一個 NaN，等於白跑一輪
            # 【約束】不覆寫 _mask_llm_failures 已寫的原因：那一列的輸入其實齊全，
            #         壞的是 LLM 端點，講成「缺值」會把人指向錯的地方
            status.setdefault(
                f"Q{i+1}",
                _missing_input_status(
                    [
                        (req, req_absent[req])
                        for req, col_missing in per_req_missing.items()
                        if col_missing[i]
                    ]
                ),
            )
        for req, col_missing in per_req_missing.items():
            n_req = int(col_missing.sum())
            if not n_req:
                continue
            phrase = MISSING_INPUT_PHRASES.get(req)
            detail = f"（{phrase}）" if phrase else ""
            logger.info(
                f"[缺輸入判定] {metric_name}（mode={mode}）有 {n_req}/{len(df)} 題缺少 "
                f"'{req}' 欄{detail}，標記為 NaN（非 0 分，代表無法評估）。"
            )
        return scores

    def _write_detail(
        self,
        df: pd.DataFrame,
        metrics: Dict[str, Dict[str, float]],
        detail_path: Optional[str],
    ) -> None:
        """
        【功能】產出 output_detail.csv（評分理由明細）
        【約束】失敗只出 warning，不可讓呼叫端連帶失敗。此時 output_report.csv
                已經寫好了，讓一份【說明性】報表的失敗把整個階段標成 failed
                並不划算——理由同 summary_report 被刻意排在 run_pipeline 之外
                （run_eval.py 的「結果分析報告」註解區塊）
        【約束】延後匯入 detail_report：該模組要用 METRIC_COLUMNS / STATUS_SUFFIX，
                模組層匯入會與本檔形成循環。體例同本檔各處的函式內 import
        """
        if not detail_path:
            return
        try:
            from .detail_report import write_detail_report

            write_detail_report(
                df, metrics, self._status, self.reasons(), detail_path
            )
        except Exception as exc:  # noqa: BLE001 —— 見上方【約束】
            logger.warning(
                f"[評分理由] output_detail.csv 產出失敗"
                f"（{type(exc).__name__}: {exc}）。\n"
                f"    分數報表 output_report.csv 不受影響，已正常寫出。"
            )

    def reasons(self) -> Dict[str, Dict[str, Dict[str, Any]]]:
        """
        【功能】本次執行累積的評分明細，供 detail_report 產出 output_detail.csv
        【輸出】{報表欄名: {Q1: 明細 dict}}，回傳複本避免呼叫端改到內部狀態
        【約束】體例同 prepare.cell_failures()：跨模組取狀態一律給複本
        """
        return {name: dict(per_q) for name, per_q in self._reasons.items()}

    def _collect_reasons(
        self,
        metric_name: str,
        mode: str,
        df: pd.DataFrame,
        consistency_df: Optional[pd.DataFrame],
        scores: Dict[str, float],
    ) -> None:
        """
        【需求來源】2026-09-14 客戶要求：報表要看得出分數是怎麼算出來的
        【功能】把該指標這一輪的判定明細收進 self._reasons
        【輸入】df 已含中間欄位的資料表（前處理暫存檔或預處理 CSV）
        【約束】必須在【讀回暫存檔的當下】呼叫。export_combined_metrics() 重讀的是
                前處理【之前】的引擎輸入（見 _resolve_raw_data_path），
                那份檔案裡沒有任何中間欄位，到那時才撈就什麼都撈不到
        【約束】Q 編號一律為位置序，與 compute_*() / export_combined_report()
                同一套規則
        【約束】任何解析失敗一律靜默降級為「沒有明細」，不可拋例外——
                明細是說明性資料，它壞掉不該讓整個指標算不出分數
        【約束】不在此處組中文句子。措辭是呈現層的事，由 detail_report 負責
        """
        spec = METRICS_BY_KEY[metric_name]
        per_q = self._reasons.setdefault(spec.display_name, {})

        for pos in range(len(df)):
            q = f"Q{pos+1}"
            facts: Dict[str, Any] = {
                "key": metric_name,
                "mode": mode,
                "score": scores.get(q, float("nan")),
            }
            # 【約束】三層依序疊上去，後者覆蓋前者：
            #         ① 既有中間欄位（分子分母）——不依賴 prepare_data 有沒有跑過
            #         ② 一致性資料（只有 consistency 需要）
            #         ③ score_evidence 的逐條明細（prepare_data 跑過才有）
            #         少了 ①，手填的預處理檔就完全拿不到理由
            facts.update(_facts_from_columns(metric_name, df, pos))
            if metric_name == "consistency_check":
                facts.update(self._basic_consistency_facts(consistency_df, pos))
            payload = _parse_evidence_cell(df, pos).get(metric_name)
            if payload:
                facts.update(payload)
            per_q[q] = facts

    @staticmethod
    def _basic_consistency_facts(
        consistency_df: Optional[pd.DataFrame], pos: int
    ) -> Dict[str, Any]:
        """
        【功能】basic 模式一致性的明細：有效答案數與相異答案數
        【約束】有效答案的判定沿用 common.valid_consistency_answers()，不可另寫一份——
                那會讓報表的分母與理由句裡的數字各自算出不同的值
        """
        if consistency_df is None or pos >= len(consistency_df):
            return {}
        pred_cols = sorted(
            c for c in consistency_df.columns if c.startswith(PRED_PREFIX)
        )
        if not pred_cols:
            return {}
        row = consistency_df.iloc[pos]
        answers = [str(row[c]) for c in pred_cols if pd.notna(row[c])]
        valid = valid_consistency_answers(answers)
        return {"n_valid": len(valid), "n_unique": len(set(valid)), "items": []}

    def _resolve_raw_data_path(self, raw_data_path: Optional[str] = None) -> str:
        """解析本次執行要使用的 raw_data.csv 路徑。"""
        data_path = raw_data_path or self.raw_data_path
        if not data_path:
            raise ValueError("需要提供 raw_data_path，請在初始化或 run_* 呼叫時傳入。")
        return data_path
