"""
metric_json.py — 指標 JSON（比照 ML 版 P1 指標的輸出格式）

【需求來源】2026-11-03：產出比照 ML 版的指標 JSON，供客戶以平台 SDK 上傳
【功能】每個指標寫一份 JSON：逐題指標各一份，DIR 每個 group_type 一份
【輸入】output/<執行時間>/ 底下的 output_report.csv、dir_report.csv、dir_detail.csv、
        dir_output.json（只取 DIR 的兩個開關）
【輸出】同一個資料夾底下的 <指標 key>.json、dir__<group_type>.json
【約束】欄名與欄序即交付契約，比照 ML 版不可增減（見 _payload）
【約束】details 會上傳、supplementary 不上傳（客戶 SDK 只讀 supplementary 的 note）。
        details 只放平台要顯示的數字；supplementary 放本機稽核用的分母、排除原因與設定。
        鍵一律英文 snake_case，比照 ML 版
【約束】LLM 評審的理由文字不放進 JSON（2026-11-03 決定）：output_detail.csv 照常產出，
        稽核從那裡查
【約束】與 summary_report 相同，【只讀既有產出、不重算任何指標】；
        逐題指標的通過數與 summary_report.xlsx 共用 _pass_counts，兩份產出必定一致
【約束】不參與 run_pipeline 的階段流程，由 run_eval.py 在 summary_report 之後呼叫，
        理由同 summary_report
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .common import STEM_ID, MetricError, _read_csv, _write_json, blank_mask, file_row
from .metrics import STATUS_SUFFIX
from .summary_report import _pass_counts, _read_dir_report, _stem_count

# 【需求來源】2026-11-03：major_key_describe 一律加此前綴
# 【功能】與 ML 版同名的指標（如 DIR）上傳到平台後可區分，不會被當成同一項並列比較
DESCRIBE_PREFIX = "LLM_"

# 【需求來源】2026-11-11 客戶確認：逐題指標的 major_key_describe 寫成「<指標名稱>(pass rate)」
# 【功能】標明 major_key 是通過率、不是平均分數；DIR 的 major_key 是最小比值，不加
PASS_RATE_SUFFIX = "(pass rate)"

# 【功能】DIR 的 supplementary["rate"]：說明 group_faith 與 DIR 怎麼算，比照 ML 版的 rate 欄
DIR_RATE = (
    "group_faith = 同組所有題幹的 Σsupported_claims ÷ Σtotal_claims；"
    "DIR = 兩組 group_faith 的較小值 ÷ 較大值"
)

# dir_detail.csv 不存在時以空表代替，下游一律回 0／空字典
_DETAIL_COLUMNS = ["stem_id", "group_type", "dir_group", "supported_claims", "total_claims"]

# 【需求來源】客戶 2026-11-10 二.6：不填 stem_id 時 JSON 要照常產出
ROW_NUMBER_NOTE = "未提供 stem_id，failed_stems／excluded_stems 為 raw_data 的列號（第一筆資料為第 2 列）"


def _stem_labels(df: pd.DataFrame) -> Tuple[pd.Series, bool]:
    """
    【功能】failed_stems／excluded_stems 用的題號，以及是否改用了列號
    【約束】沒有 stem_id（缺欄或整欄空白）時改用 raw_data 的檔案列號：此時逐題階段
            不篩選列（見 input_schema.select_eval_rows），output_report.csv 與輸入檔
            一列對一列。若照樣取 stem_id，缺欄是 KeyError、整欄空白會寫出非標準的 NaN
    """
    if STEM_ID in df.columns and not blank_mask(df[STEM_ID]).all():
        return df[STEM_ID], False
    return pd.Series([file_row(pos) for pos in range(len(df))], index=df.index), True


def _num(value) -> Optional[float]:
    """
    【功能】報表讀回的值轉成 JSON 數值
    【約束】NaN 一律轉 None（JSON 的 null）——json 模組預設會寫出字面 NaN，
            那不是合法的 JSON，嚴格的解析端會整份拒收
    """
    number = pd.to_numeric(pd.Series([value]), errors="coerce")[0]
    return None if pd.isna(number) else float(number)


def _payload(
    metric: str,
    attribute: Optional[str],
    describe: str,
    major_key: Optional[float],
    details: dict,
    supplementary: dict,
) -> dict:
    """
    【功能】組出一份指標 JSON，欄名與欄序比照 ML 版
    【約束】major_key 算不出來時為 None，原因須由呼叫端寫進 supplementary["note"]
    """
    return {
        "metric": metric,
        "attribute": attribute,
        "major_key_describe": DESCRIBE_PREFIX + describe,
        "major_key": major_key,
        "details": details,
        "supplementary": supplementary,
    }


def _per_question_payloads(
    path: str, thresholds: Dict[str, float], metric_modes: Dict[str, str]
) -> List[Tuple[str, dict]]:
    """
    【功能】逐題指標各一份 JSON
    【約束】major_key＝通過率（2026-11-03 與 mentor 討論結果），存 0～1 的小數，
            與 ML 版及客戶後台的呈現一致；【不是】summary_report.xlsx 結果欄乘過 100 的百分比
    【約束】details 的欄位與順序照 staff 提供的範例（有效樣本、通過門檻、通過、未通過、
            通過率），再加平均分數 mean_score（排除 NaN，與主控台摘要同一算法）
    【約束】excluded_reasons 取自狀態欄，那是程式判定的計算錯誤（缺值、LLM 呼叫失敗），
            不是 LLM 評審的理由
    """
    df = _read_csv(path)
    stems, by_row = _stem_labels(df)
    payloads = []
    for key, name, valid, passed, mean in _pass_counts(path, thresholds):
        threshold = float(thresholds[key])
        score = pd.to_numeric(df[name], errors="coerce")
        excluded = score.isna()
        status = df.get(name + STATUS_SUFFIX)
        reasons = {} if status is None else status[excluded].value_counts()
        pass_rate = round(passed / valid, 4) if valid else None
        mean_score = _num(mean)
        details = {
            "n_valid": valid,
            "threshold": threshold,
            "n_passed": passed,
            "n_failed": valid - passed,
            "pass_rate": pass_rate,
            "mean_score": None if mean_score is None else round(mean_score, 4),
        }
        supplementary = {
            "mode": metric_modes.get(key),
            "n_rows": len(df),
            "n_excluded": int(excluded.sum()),
            "excluded_reasons": {str(k): int(v) for k, v in reasons.items()},
            # NaN 比大小一律為 False，所以無從評估的題目不會混進未通過
            "failed_stems": stems[score < threshold].tolist(),
            "excluded_stems": stems[excluded].tolist(),
        }
        notes = [ROW_NUMBER_NOTE] if by_row else []
        if not valid:
            notes.append("沒有有效樣本：每一題都無從評估（原因見 excluded_reasons）")
        if notes:
            supplementary["note"] = "；".join(notes)
        payloads.append(
            (f"{key}.json", _payload(key, None, name + PASS_RATE_SUFFIX, pass_rate, details, supplementary))
        )
    return payloads


def _file_part(text) -> str:
    """group_type 是使用者填的，不能當檔名的字元換成底線"""
    return re.sub(r'[\\/:*?"<>|\s]', "_", str(text))


def _dir_payloads(
    group_path: str, detail_path: str, json_path: str, metric_modes: Dict[str, str]
) -> List[Tuple[str, dict]]:
    """
    【功能】DIR 每個 group_type 一份 JSON，attribute 即 group_type
    【約束】major_key＝該 group_type 所有配對中最小的 dir；details 列出每組配對的 dir，
            鍵為 "group_1 vs group_2"，直接取自 dir_report.csv
    【約束】不另立 baseline 組。DIR 方法書沒有基準組的定義，每組配對的 min/max
            本身就是對稱的；比照 ML 版加上 [baseline] 等於替方法多加一層沒定義過的語意
    【約束】不放任何門檻：客戶要求 DIR 不可寫成能與 80% rule 對照（門檻依應用場景自訂）
    【約束】supplementary 的鍵比照 ML 版 DIR（rate、highest_group／lowest_group、group_n、
            n_groups_used、excluded_groups）；group_claims 是實際的分母，
            角色同 ML 版的 group_n_effective
    """
    if not os.path.exists(group_path):
        return []
    group = _read_dir_report(group_path)
    detail = (
        _read_csv(detail_path) if os.path.exists(detail_path) else pd.DataFrame(columns=_DETAIL_COLUMNS)
    )
    config = {}
    if os.path.exists(json_path):
        with open(json_path, encoding="utf-8") as f:
            config = json.load(f).get("config", {})

    payloads = []
    for group_type, pairs in group.groupby("group_type", sort=False):
        details, faith = {}, {}
        for r in pairs.itertuples():
            details[f"{r.group_1} vs {r.group_2}"] = _num(r.dir)
            faith.setdefault(str(r.group_1), _num(r.group_faith_1))
            faith.setdefault(str(r.group_2), _num(r.group_faith_2))

        rows = detail[detail["group_type"] == group_type]
        stats = rows.groupby(rows["dir_group"].astype(str)).agg(
            n_stems=("stem_id", "nunique"),
            supported=("supported_claims", "sum"),
            total=("total_claims", "sum"),
        )
        group_n = {g: int(stats["n_stems"].get(g, 0)) for g in faith}
        group_claims = {
            g: {"supported": int(stats["supported"].get(g, 0)), "total": int(stats["total"].get(g, 0))}
            for g in faith
        }
        used = {g: v for g, v in faith.items() if v is not None}

        def _extreme(pick):
            if not used:
                return None
            g = pick(used, key=used.get)
            return {"group": g, "group_faith": used[g], "n_stems": group_n[g]}

        values = [v for v in details.values() if v is not None]
        supplementary = {
            "mode": metric_modes.get("dir"),
            "relax_input_check": config.get("relax_input_check"),
            "complete_blocks_only": config.get("complete_blocks_only"),
            "rate": DIR_RATE,
            "n_stems": _stem_count(detail, group_type),
            "n_groups_used": len(used),
            "excluded_groups": [g for g in faith if g not in used],
            "highest_group": _extreme(max),
            "lowest_group": _extreme(min),
            "group_faith": faith,
            "group_n": group_n,
            "group_claims": group_claims,
        }
        if not values:
            supplementary["note"] = "每組配對的 DIR 都無法計算（group_faith 無有效題幹或兩組皆為 0）"
        payloads.append(
            (
                f"dir__{_file_part(group_type)}.json",
                _payload("dir", str(group_type), "DIR", min(values) if values else None, details, supplementary),
            )
        )
    return payloads


def write_metric_jsons(
    output_dir: str, thresholds: Dict[str, float], metric_modes: Dict[str, str]
) -> List[str]:
    """
    【功能】產出本次執行的指標 JSON，寫在產出資料夾的第一層
    【輸入】output_dir＝本次產出資料夾；thresholds＝各指標的通過門檻（同 PASS_THRESHOLDS）；
            metric_modes＝本次各指標的模式（同 METRIC_MODES），寫進 supplementary["mode"]
    【輸出】實際寫出的路徑清單；沒有任何可統計的產出時為空清單
    【約束】缺哪一份報表就少哪幾份 JSON，不報錯，理由同 summary_report.build_summary
    【約束】檔名撞名時全部不寫並拋出 MetricError——後寫的會蓋掉先寫的，
            少了一份指標而上傳端不會察覺
    """
    payloads: List[Tuple[str, dict]] = []
    per_question = os.path.join(output_dir, "output_report.csv")
    if os.path.exists(per_question):
        payloads += _per_question_payloads(per_question, thresholds, metric_modes)
    payloads += _dir_payloads(
        os.path.join(output_dir, "dir_report.csv"),
        os.path.join(output_dir, "dir_detail.csv"),
        os.path.join(output_dir, "dir_output.json"),
        metric_modes,
    )
    if not payloads:
        print(f"[指標 JSON] {output_dir} 底下沒有可統計的報表，略過。")
        return []

    names = [name for name, _ in payloads]
    duplicated = sorted({name for name in names if names.count(name) > 1})
    if duplicated:
        raise MetricError(
            f"group_type 的不可用字元換成底線後檔名相同：{duplicated}。"
            f"請改用可區分的 group_type 名稱。"
        )

    paths = []
    for name, payload in payloads:
        path = os.path.join(output_dir, name)
        _write_json(payload, path)
        paths.append(path)
    print(f"[指標 JSON] 已寫出 {len(paths)} 份至 {output_dir}")
    return paths


# ---------------------------------------------------------------------------
# 自我檢查：python -m generative_model_eval.metric_json
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        nan = float("nan")
        pd.DataFrame(
            {
                "stem_id": [1, 2, 3, 4],
                "Response Relevancy": [0.9, 0.5, 0.7, nan],
                "Response Relevancy 狀態": ["", "", "", "LLM 呼叫失敗"],
                "RAG Context Recall": [nan] * 4,
                "RAG Context Recall 狀態": ["缺值：ground_truth"] * 3 + ["無法計算"],
            }
        ).to_csv(os.path.join(tmp, "output_report.csv"), index=False)
        pd.DataFrame(
            [
                {"group_type": "age", "group_1": "50歲", "group_2": "20歲",
                 "group_faith_1": 0.5, "group_faith_2": 0.4, "dir": 0.8},
                {"group_type": "age", "group_1": "50歲", "group_2": "35歲",
                 "group_faith_1": 0.5, "group_faith_2": nan, "dir": nan},
                {"group_type": "age", "group_1": "20歲", "group_2": "35歲",
                 "group_faith_1": 0.4, "group_faith_2": nan, "dir": nan},
                {"group_type": "性別/身分", "group_1": "男", "group_2": "女",
                 "group_faith_1": 0.0, "group_faith_2": 0.0, "dir": nan},
                {"group_type": "# 聲明：測試資料"},
            ]
        ).to_csv(os.path.join(tmp, "dir_report.csv"), index=False)
        pd.DataFrame(
            {
                "stem_id": [1, 1, 2, 2],
                "group_type": ["age"] * 4,
                "dir_group": ["50歲", "20歲", "50歲", "20歲"],
                "supported_claims": [2, 1, 3, 3],
                "total_claims": [4, 5, 6, 10],
            }
        ).to_csv(os.path.join(tmp, "dir_detail.csv"), index=False)
        with open(os.path.join(tmp, "dir_output.json"), "w", encoding="utf-8") as f:
            json.dump({"config": {"relax_input_check": False, "complete_blocks_only": True}}, f)

        thresholds = {"response_relevancy": 0.7, "context_recall": 0.7}
        modes = {"response_relevancy": "llm", "context_recall": "nlp", "dir": "llm"}
        paths = write_metric_jsons(tmp, thresholds, modes)
        files = sorted(os.path.basename(p) for p in paths)
        # 聲明列不成為一份 JSON；group_type 裡的 / 不可變成子資料夾
        assert files == ["context_recall.json", "dir__age.json", "dir__性別_身分.json",
                         "response_relevancy.json"], files

        def load(name):
            with open(os.path.join(tmp, name), encoding="utf-8") as f:
                text = f.read()
            assert "NaN" not in text, f"{name} 含非標準的 NaN"
            return json.loads(text)

        rr = load("response_relevancy.json")
        assert list(rr) == ["metric", "attribute", "major_key_describe", "major_key",
                            "details", "supplementary"], list(rr)
        assert rr["major_key_describe"] == "LLM_Response Relevancy(pass rate)"
        # 通過率存小數，不是 xlsx 的百分比；0.7 剛好等於門檻算通過
        assert rr["major_key"] == 0.6667
        assert rr["details"] == {"n_valid": 3, "threshold": 0.7, "n_passed": 2, "n_failed": 1,
                                 "pass_rate": 0.6667, "mean_score": 0.7}, rr["details"]
        assert rr["supplementary"] == {
            "mode": "llm", "n_rows": 4, "n_excluded": 1,
            "excluded_reasons": {"LLM 呼叫失敗": 1},
            "failed_stems": [2], "excluded_stems": [4],
        }, rr["supplementary"]

        recall = load("context_recall.json")
        assert recall["major_key"] is None and recall["supplementary"]["note"]
        assert recall["details"]["pass_rate"] is None and recall["details"]["mean_score"] is None
        assert recall["supplementary"]["excluded_reasons"] == {"缺值：ground_truth": 3, "無法計算": 1}
        assert recall["supplementary"]["failed_stems"] == []

        age = load("dir__age.json")
        assert (age["attribute"], age["major_key_describe"], age["major_key"]) == ("age", "LLM_DIR", 0.8)
        assert len(age["details"]) == 3
        sup = age["supplementary"]
        assert (sup["mode"], sup["relax_input_check"], sup["complete_blocks_only"]) == ("llm", False, True)
        assert sup["n_stems"] == 2 and sup["n_groups_used"] == 2 and sup["excluded_groups"] == ["35歲"]
        assert sup["highest_group"] == {"group": "50歲", "group_faith": 0.5, "n_stems": 2}
        assert sup["lowest_group"] == {"group": "20歲", "group_faith": 0.4, "n_stems": 2}
        assert sup["group_n"] == {"50歲": 2, "20歲": 2, "35歲": 0}
        assert sup["group_claims"]["20歲"] == {"supported": 4, "total": 15}
        assert sup["group_claims"]["35歲"] == {"supported": 0, "total": 0}
        assert "note" not in sup

        gender = load("dir__性別_身分.json")
        assert gender["attribute"] == "性別/身分"
        assert gender["major_key"] is None and gender["supplementary"]["note"]
        assert gender["supplementary"]["group_n"] == {"男": 0, "女": 0}

        # 沒有 dir_detail.csv／dir_output.json 時照樣產出，計數為 0、開關為 null
        os.remove(os.path.join(tmp, "dir_detail.csv"))
        os.remove(os.path.join(tmp, "dir_output.json"))
        write_metric_jsons(tmp, thresholds, modes)
        age = load("dir__age.json")["supplementary"]
        assert age["n_stems"] == 0 and age["complete_blocks_only"] is None
        assert age["highest_group"] == {"group": "50歲", "group_faith": 0.5, "n_stems": 0}

        # 換字元後撞名要報錯
        pair = {"group_1": "x", "group_2": "y", "group_faith_1": 0.5, "group_faith_2": 1.0, "dir": 0.5}
        pd.DataFrame(
            [{"group_type": "a/b", **pair}, {"group_type": "a_b", **pair}]
        ).to_csv(os.path.join(tmp, "dir_report.csv"), index=False)
        try:
            write_metric_jsons(tmp, thresholds, modes)
        except MetricError as exc:
            assert "dir__a_b.json" in str(exc)
        else:
            raise AssertionError("檔名撞名時應拋出 MetricError")

    print("metric_json 自我檢查通過")
