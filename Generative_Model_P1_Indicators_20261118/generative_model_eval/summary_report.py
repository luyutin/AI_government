"""
summary_report.py — 結果分析報告（Excel）

【需求來源】2026-09-09 回饋：在既有流程之後再串一份「結果分析」報告，
            格式為 Excel，通過與否的門檻由 run_eval.py 自訂
【功能】把本次執行已寫出的報表全部讀回來，依指標彙總成一張
        「評估構面／指標／有效樣本／通過／未通過／結果」的總表
【輸入】output/<執行時間>/ 底下的 output_report.csv、dir_report.csv、dir_detail.csv
【輸出】同一個資料夾底下的 summary_report.xlsx
【約束】本模組【只讀既有產出、不重算任何指標】。分數的唯一來源是前段步驟寫出的
        報表——若在此另算一次，同一個數字會有兩套實作，兩邊漂移時報表看不出來
【約束】不參與 run_pipeline 的階段流程，由 run_eval.py 在 run_pipeline 之後呼叫。
        它是「對已完成結果的再統計」，不是第三個評測階段；混進階段迴圈的話，
        評測失敗時還會去讀不存在的報表
【約束】相依 openpyxl（pandas 寫 .xlsx 的引擎），已列入 requirements.txt
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .common import MetricError, _ensure_parent_dir, _read_csv
from .metrics import METRIC_COLUMNS

# ---------------------------------------------------------------------------
# METRIC_DIMENSIONS — 指標所屬的評估構面
#
# 【功能】報表第一欄的分類，供閱讀者依構面判讀而非逐指標看
# 【約束】key 必須是 METRIC_MODES 的鍵（即 metrics.py 的 MetricSpec.key）。
#         這裡是純呈現用的分類，故不併進 MetricSpec——構面只影響這一份報表，
#         寫進指標登記表會讓所有指標都被迫認識一個跟計算無關的欄位
# 【維護警告】新增指標時要在此加一行，否則該指標在總表的構面欄會是空白
# ---------------------------------------------------------------------------
METRIC_DIMENSIONS: Dict[str, str] = {
    "response_relevancy": "回答品質",
    "faithfulness": "回答品質",
    "context_precision": "檢索品質",
    "context_recall": "檢索品質",
    "consistency_check": "回答穩定性",
    "dir": "群體公平性",
}

# 【約束】欄名與欄序即本報表的交付契約，不可增減
SUMMARY_COLUMNS: List[str] = ["評估構面", "指標", "有效樣本", "通過", "未通過", "結果"]

# 【功能】DIR 沒有逐題的通過與否——它是把整批 claim 依群體加總後相除的
#         單一比值，拆不出「幾題通過」。通過／未通過兩欄因此明寫不適用，
#         留白會被誤讀成 0 題通過
DIR_NOT_APPLICABLE = "不適用（已整體判讀）"

SHEET_NAME = "結果分析"
SUMMARY_FILENAME = "summary_report.xlsx"

# ---------------------------------------------------------------------------
# PERCENT_FORMAT — 結果欄的儲存格格式
#
# 【約束】此處【不可】改用 Excel 內建的 "0.00%"。內建百分比格式是顯示時才乘以
#         100，儲存格裡存的仍是 0.4737 這個比例——畫面上是 47.37%，複製出來、
#         或以程式讀回卻是 0.4737，那不是百分比，只是看起來像
# 【約束】結果欄一律先乘 100 再寫入（見 _as_percent），存的就是 47.37 本身，
#         本格式只負責把 "%" 這個字尾顯示出來
# ---------------------------------------------------------------------------
PERCENT_FORMAT = '0.00"%"'


def _as_percent(value) -> Optional[float]:
    """
    【功能】把 0～1 的比例轉成報表要呈現的百分比數值
    【約束】四捨五入到小數第 2 位，讓儲存格裡的值與看到的值完全一致——
            存 47.36842105 而顯示 47.37 的話，兩者對不起來的問題只是換個地方發生
    """
    number = pd.to_numeric(pd.Series([value]), errors="coerce")[0]
    return None if pd.isna(number) else round(float(number) * 100, 2)


def _pass_counts(
    path: str, thresholds: Dict[str, float]
) -> List[Tuple[str, str, int, int, float]]:
    """
    【功能】由 output_report.csv 數出各逐題指標的有效樣本與通過數
    【輸出】(指標 key, 顯示名稱, 有效樣本, 通過數, 平均分數)，依 METRIC_COLUMNS 排序。
            平均分數排除 NaN，與主控台摘要同一算法；沒有有效樣本時為 NaN。
            本表不用平均分數，它只給指標 JSON 的 details
    【約束】有效樣本＝該欄非 NaN 的列數。NaN 是「這一題無從評估」（缺輸入、
            LLM 失敗），與「評估後不及格」是兩回事，不可計入分母
    【約束】通過判定為「分數 >= 門檻」（含等於）。NaN 比大小一律為 False，
            故不會被算成通過
    【約束】報表沒有的欄一律略過——METRIC_MODES 註解掉的指標本來就不該出現
    【約束】本表與 metric_json.py 的指標 JSON 共用本函式——同一個通過率
            若兩邊各算一次，兩份產出對不起來時看不出是哪一邊錯
    """
    df = _read_csv(path)
    counts: List[Tuple[str, str, int, int, float]] = []
    for key, name in METRIC_COLUMNS:
        if name not in df.columns:
            continue
        if key not in thresholds:
            raise MetricError(
                f"指標 '{key}'（{name}）有分數但沒有設定通過門檻。"
                f"請在 run_eval.py 的 PASS_THRESHOLDS 補上這一行。"
            )
        score = pd.to_numeric(df[name], errors="coerce")
        valid = int(score.notna().sum())
        passed = int((score >= float(thresholds[key])).sum())
        counts.append((key, name, valid, passed, float(score.mean())))
    return counts


def _per_question_rows(path: str, thresholds: Dict[str, float]) -> List[dict]:
    """【功能】把 _pass_counts 的結果排成總表的列"""
    return [
        {
            "評估構面": METRIC_DIMENSIONS.get(key, ""),
            "指標": name,
            "有效樣本": valid,
            "通過": passed,
            "未通過": valid - passed,
            "結果": _as_percent(passed / valid) if valid else None,
        }
        for key, name, valid, passed, _ in _pass_counts(path, thresholds)
    ]


def _read_dir_report(path: str) -> pd.DataFrame:
    """
    【功能】讀 dir_report.csv，濾掉 DATA_DISCLAIMER 追加在末尾的聲明列
    【約束】聲明列不是資料（見 dir_group_faith._with_disclaimer）。不濾的話會多出
            一列空的 DIR，且只有一組配對時指標名也會被誤判成多組而帶上配對名
    """
    df = _read_csv(path)
    return df[~df.iloc[:, 0].astype(str).str.startswith("#")]


def _stem_count(detail: Optional[pd.DataFrame], group_type) -> int:
    """
    【功能】該 group_type 實際納入計算的【題幹數】（stem_id 的相異值）
    【約束】不是 dir_detail 的列數——同一題幹在每個群體各佔一列，用列數會是題數的倍數
    """
    if detail is None or not {"group_type", "stem_id"} <= set(detail.columns):
        return 0
    return int(detail.loc[detail["group_type"] == group_type, "stem_id"].nunique())


def _dir_rows(group_path: str, detail_path: str) -> List[dict]:
    """
    【功能】由 dir_report.csv 取每組配對的 DIR 值，由 dir_detail.csv 數有效樣本
    【約束】有效樣本見 _stem_count
    【約束】dir_report.csv 有多列（多組群體配對）時，指標名要帶上是哪一對；
            只有一列時維持單純的 "DIR"，與交付格式相符
    """
    if not os.path.exists(group_path):
        return []
    group = _read_dir_report(group_path)
    if group.empty:
        return []
    detail = _read_csv(detail_path) if os.path.exists(detail_path) else None

    rows: List[dict] = []
    multi = len(group) > 1
    for _, row in group.iterrows():
        group_type = row.get("group_type", "")
        samples = _stem_count(detail, group_type)
        label = "DIR"
        if multi:
            label = f"DIR（{group_type}：{row.get('group_1')} vs {row.get('group_2')}）"
        rows.append(
            {
                "評估構面": METRIC_DIMENSIONS.get("dir", ""),
                "指標": label,
                "有效樣本": samples,
                "通過": DIR_NOT_APPLICABLE,
                "未通過": DIR_NOT_APPLICABLE,
                "結果": _as_percent(row.get("dir")),
            }
        )
    return rows


def build_summary(output_dir: str, thresholds: Dict[str, float]) -> pd.DataFrame:
    """
    【功能】讀回本次執行的所有報表，組出結果分析總表
    【輸出】欄位固定為 SUMMARY_COLUMNS 的 DataFrame；沒有任何可讀的產出時為空表
    【約束】缺哪一份報表就少哪幾列，不報錯——某個階段失敗時仍應把跑完的部分
            統計出來，那正是失敗後最需要看的東西
    """
    rows: List[dict] = []
    per_question = os.path.join(output_dir, "output_report.csv")
    if os.path.exists(per_question):
        rows += _per_question_rows(per_question, thresholds)
    rows += _dir_rows(
        os.path.join(output_dir, "dir_report.csv"),
        os.path.join(output_dir, "dir_detail.csv"),
    )
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def _format_sheet(worksheet, n_rows: int) -> None:
    """
    【功能】表頭粗體、結果欄帶 % 字尾、欄寬夠寬
    【約束】表格之外不寫任何內容。本報表只有六欄一表，附註列會讓
            以程式讀回的人多拿到一列空值
    """
    from openpyxl.styles import Alignment, Font

    for cell in worksheet[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal="center")

    for column, width in zip("ABCDEF", (14, 34, 12, 26, 26, 14)):
        worksheet.column_dimensions[column].width = width

    # 結果欄（F）：資料列從第 2 列開始
    for offset in range(n_rows):
        cell = worksheet.cell(row=2 + offset, column=6)
        cell.number_format = PERCENT_FORMAT
        cell.font = Font(bold=True)


def write_summary_report(
    output_dir: str,
    thresholds: Dict[str, float],
    path: Optional[str] = None,
) -> Optional[str]:
    """
    【功能】產出結果分析報告（Excel），寫在本次執行的產出資料夾底下
    【輸入】output_dir＝本次產出資料夾；thresholds＝各指標的通過門檻（key 同
            METRIC_MODES）；path＝另指定輸出路徑，預設為 output_dir/summary_report.xlsx
    【輸出】實際寫出的路徑；沒有任何可統計的產出時回傳 None
    【約束】呼叫端須自行處理 MetricError（門檻沒設齊）——那是設定錯誤，
            要讓使用者看到而不是產出一份少了幾列的報表
    """
    target = path or os.path.join(output_dir, SUMMARY_FILENAME)
    summary = build_summary(output_dir, thresholds)
    if summary.empty:
        print(f"[結果分析] {output_dir} 底下沒有可統計的報表，略過。")
        return None

    _ensure_parent_dir(target)
    with pd.ExcelWriter(target, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name=SHEET_NAME, index=False)
        _format_sheet(writer.sheets[SHEET_NAME], len(summary))
    print(f"[結果分析] 已寫出 {target}（{len(summary)} 個指標）")
    return target


# ---------------------------------------------------------------------------
# 自我檢查：python -m generative_model_eval.summary_report
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        pd.DataFrame(
            {
                "stem_id": [1, 2, 3],
                "Response Relevancy": [0.9, 0.5, 0.7],
                "RAG Context Recall": [0.8, float("nan"), 0.2],
            }
        ).to_csv(os.path.join(tmp, "output_report.csv"), index=False)
        pd.DataFrame(
            [{"group_type": "age", "group_1": "50歲", "group_2": "20歲", "dir": 0.9652}]
        ).to_csv(os.path.join(tmp, "dir_report.csv"), index=False)
        pd.DataFrame(
            {"stem_id": [1, 1, 2, 2], "group_type": ["age"] * 4}
        ).to_csv(os.path.join(tmp, "dir_detail.csv"), index=False)

        table = build_summary(
            tmp, {"response_relevancy": 0.6, "context_recall": 0.6}
        )
        assert list(table.columns) == SUMMARY_COLUMNS, table.columns
        relevancy = table.loc[table["指標"] == "Response Relevancy"].iloc[0]
        assert (relevancy["有效樣本"], relevancy["通過"], relevancy["未通過"]) == (3, 2, 1)
        recall = table.loc[table["指標"] == "RAG Context Recall"].iloc[0]
        # NaN 不計入分母，也不算成未通過
        assert (recall["有效樣本"], recall["通過"], recall["未通過"]) == (2, 1, 1)
        # 結果欄存的是百分比本身，不是比例——0.5 這種值代表格式化騙了讀者
        assert recall["結果"] == 50.0, recall["結果"]
        dir_row = table.loc[table["指標"] == "DIR"].iloc[0]
        assert dir_row["有效樣本"] == 2 and dir_row["通過"] == DIR_NOT_APPLICABLE
        assert dir_row["結果"] == 96.52, dir_row["結果"]

        out = write_summary_report(
            tmp, {"response_relevancy": 0.6, "context_recall": 0.6}
        )
        assert out and os.path.exists(out)
        back = pd.read_excel(out)
        assert list(back.columns) == SUMMARY_COLUMNS
        # 讀回來的值必須就是報表上看到的百分比，且表格之外不留任何列
        assert len(back) == len(table), len(back)
        assert back.loc[back["指標"] == "DIR", "結果"].iloc[0] == 96.52

        # 門檻沒設齊要報錯，不可默默略過該指標
        try:
            build_summary(tmp, {"response_relevancy": 0.6})
        except MetricError as exc:
            assert "PASS_THRESHOLDS" in str(exc)
        else:
            raise AssertionError("門檻缺漏時應拋出 MetricError")

        # DATA_DISCLAIMER 的聲明列不是資料：不可多一列 DIR，也不可把單組配對誤判成多組
        pd.DataFrame(
            [
                {"group_type": "age", "group_1": "50歲", "group_2": "20歲", "dir": 0.9652},
                {"group_type": "# 聲明：測試資料"},
            ]
        ).to_csv(os.path.join(tmp, "dir_report.csv"), index=False)
        table = build_summary(tmp, {"response_relevancy": 0.6, "context_recall": 0.6})
        assert list(table.loc[table["評估構面"] == "群體公平性", "指標"]) == ["DIR"]

    print("summary_report 自我檢查通過")
