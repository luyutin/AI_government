"""
generative_model_eval.pipeline — 執行流程

【需求來源】README §7.2 產出清單與結束碼
【功能】前置檢查 → 階段一（逐題指標）→ 階段二（DIR）→ 產出清單
【約束】前置檢查須在載入任何模型之前完成——兩階段都要載模型，
        一輪可能數十分鐘，不可跑完階段一才發現階段二的資料是空的
【約束】單一階段資料不齊時另一階段仍照跑，並於產出清單標明未產出
【約束】本檔不得引入任何需使用者調整的設定，設定一律經 EvalSettings 傳入
【設計紀錄】已移除機制的沿革見 _INTERNAL_DOCS_20260810/PIPELINE_DESIGN_NOTES_20261020.md
"""

import os
import sys
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import pandas as pd

from .common import (
    DIR_GROUP,
    DIR_METRIC_KEY,
    GROUP_TYPE,
    MetricError,
    PRED_PREFIX,
    STEM_ID,
    ensure_utf8_output,
    mask_secret,
    run_temp_dir,
)
from .dir_group_faith import run_dir_group_faith
from .env_config import preflight_llm, preflight_nlp
from .input_schema import (
    MIGRATE_HINT,
    describe_input,
    dir_mask,
    enforce_controlled_design,
    load_consistency,
    load_eval_input,
    materialize_engine_input,
    read_input_table,
    select_eval_rows,
)
from .metrics import (
    METRIC_COLUMNS,
    METRIC_KEYS,
    METRIC_MODES_REGISTRY,
    PER_QUESTION_KEYS,
    EvaluationOrchestrator,
)
from .prepare import (
    CONSISTENCY_NLP_THRESHOLD,
    SIMILARITY_THRESHOLD,
    validate_llm_config,
    validate_llm_provider,
)

STAGE_TITLES = {
    # 【約束】不寫死指標個數——METRIC_MODES 可註解掉任意幾個，實際跑幾個由執行時印出
    "eval": "階段一：逐題指標",
    "dir": "階段二：公平性 DIR（group_faith）",
}


@dataclass
class EvalSettings:
    """
    【功能】run_eval.py 裡所有可調設定的容器，一次帶進執行流程
    【約束】系統沒有命令列介面，所有設定的唯一來源是 run_eval.py 的常數
    【維護警告】新增欄位時須同步更新 run_eval.py 的 SETTINGS，
                否則該設定不會生效
    """

    raw_data: str
    consistency_data: str
    # 【需求來源】2026-08-11 回饋：產出改寫進以時間戳命名的資料夾
    # 【約束】下面三個報表路徑都應落在這個資料夾底下。本欄位不參與路徑組合，
    #         它是「本次執行的產出位置」這件事的單一出處，供開跑時建目錄、
    #         產出清單標示位置之用——由路徑反推 dirname 在三份報表被
    #         分別指到不同位置時會得到錯的答案
    output_dir: str
    output: str
    dir_group_report: str
    dir_faith_report: str
    metric_modes: Dict[str, str]
    model_config: Dict[str, Any]
    llm_provider: str
    llm_config: Dict[str, Any]
    relax_input_check: bool = False
    complete_blocks_only: bool = False
    disclaimer: str = ""
    # 【需求來源】Tim-1：config、dir_report、dir_detail 整併成單一 JSON
    dir_json_report: Optional[str] = None
    # 【需求來源】2026-09-14 客戶要求：報表要看得出分數是怎麼算出來的
    # 【功能】評分理由明細（output_detail.csv）的輸出路徑；None＝不產出
    detail: Optional[str] = None
    # 【功能】basic 模式下 claim 被視為「被 context 支持」的相似度下限
    # 【功能】nlp 模式下重生成答案被視為「同一群」的相似度下限
    # 【約束】兩者直接決定分數，必須能從 run_eval.py 設定（README「設定的唯一來源」）
    similarity_threshold: float = SIMILARITY_THRESHOLD
    consistency_nlp_threshold: float = CONSISTENCY_NLP_THRESHOLD

    def __post_init__(self) -> None:
        """
        【功能】建構當下就驗設定，把錯誤擋在載入任何模型之前
        【約束】一次列出全部問題而非遇到第一個就中止（體例同 env_config.validate）
        """
        problems: List[str] = []

        for field_name in ("similarity_threshold", "consistency_nlp_threshold"):
            value = getattr(self, field_name)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                problems.append(f"{field_name} 必須是數值，目前是 {value!r}")
            elif not 0.0 <= float(value) <= 1.0:
                problems.append(
                    f"{field_name} 必須落在 0 與 1 之間（含），目前是 {value!r}"
                )

        if problems:
            listed = "\n".join(f"  - {p}" for p in problems)
            raise MetricError(
                f"run_eval.py 的設定有 {len(problems)} 項問題：\n{listed}"
            )


class StageOutcome:
    """
    【功能】單一階段的執行結果，供產出清單彙整
    【狀態值】ok / partial / failed / skipped / not-requested
    【約束】partial＝報表有產出，但有指標整欄失敗（該欄全為 NaN）。
            它與 failed 一樣以 exit code 1 收場——MLOps 排程只看結束碼，
            回 0 會把部分失敗當成成功
    """

    def __init__(self, name: str, outputs) -> None:
        self.name = name
        self.title = STAGE_TITLES[name]
        self.outputs: List[str] = list(outputs)
        self.status = "pending"  # ok / partial / failed / skipped / not-requested
        self.detail = ""

    @property
    def mark(self) -> str:
        return {
            "ok": "✔ 完成",
            "partial": "△ 部分完成",
            "failed": "✘ 失敗",
            "skipped": "✘ 略過",
            "not-requested": "－ 未要求執行",
        }.get(self.status, self.status)


# ---------------------------------------------------------------------------
# 前置檢查與參數解析
# ---------------------------------------------------------------------------


def _check_input(path: str, required: bool = True, kind: str = "") -> tuple:
    """
    【功能】檢查單一輸入檔是否可用
    【輸入】kind＝"consistency" 時額外驗證一致性檔的欄位規格
    【輸出】(可用, 說明字串)
    【約束】欄位層級的驗證仍由各階段負責；此處只多驗一致性檔的兩個欄位，
            為的是讓「舊格式」這種必定失敗的輸入在載入模型前就被攔下——
            只驗列數的話，89 列的舊格式檔在這裡印得跟正常檔一模一樣
    【約束】一致性檔「只有表頭」視同未提供而非失敗，見下方分支
    """
    if not os.path.exists(path):
        return False, ("找不到檔案" if required else "找不到檔案（選填）")
    try:
        df = read_input_table(path)
    except pd.errors.EmptyDataError:
        return False, "檔案完全空白（連表頭都沒有）"
    except Exception as exc:  # 編碼壞掉、欄位數不一致、Parquet 檔損壞等
        return False, f"無法讀取（{type(exc).__name__}: {exc}）"
    # 【約束】一致性檔 0 列＝視同未提供（同 input_schema.align_consistency()），
    #         且必須排在下面的通用 0 列判定之前。交付包的一致性檔出貨就是空白模板，
    #         判為失敗會讓「不做重生成測試」這個最常見的情境整個階段一被略過
    #         （README §3.3：未提供時只有 Consistency Check 該欄為 NaN）。
    #         raw_data.csv 的 0 列仍然致命
    if kind == "consistency" and len(df) == 0:
        return True, "只有表頭、沒有資料列 → 視同未提供，Consistency Check 該欄將為 NaN"
    if len(df) == 0:
        return False, "只有表頭、沒有資料列"
    if kind == "consistency":
        if not [c for c in df.columns if c.startswith(PRED_PREFIX)]:
            return False, f"{len(df)} 列，但沒有任何 pred_* 欄位"
        if STEM_ID not in df.columns:
            return False, f"{len(df)} 列，但缺少 {STEM_ID} 欄（舊格式）"
    return True, f"{len(df)} 列"


def resolve_enabled_metrics(metric_modes: Dict[str, str]) -> List[str]:
    """
    【需求來源】README §5.1：註解掉 METRIC_MODES 的一行即停用該指標
    【功能】由 METRIC_MODES 的「鍵」決定本次要跑哪些指標
    【輸入】run_eval.py 的 METRIC_MODES
    【輸出】依 METRIC_KEYS 正規順序排好的指標 key
    【約束】鍵拼錯時直接報錯並列出合法值，不做模糊比對也不忽略——
            被忽略的鍵等同安靜地停用一個指標，使用者無從察覺
    【約束】整張表為空（全部註解掉）視為設定錯誤而非「什麼都不用跑」，
            否則誤刪整段會產出一份空報表卻以成功收場
    """
    unknown = [key for key in metric_modes if key not in METRIC_KEYS]
    if unknown:
        raise MetricError(
            f"METRIC_MODES 有未知指標 {unknown}。\n合法名稱：{METRIC_KEYS}\n"
            f"（請檢查 run_eval.py 的 METRIC_MODES 是否拼錯）"
        )
    selected = [key for key in METRIC_KEYS if key in metric_modes]
    if not selected:
        raise MetricError(
            "METRIC_MODES 沒有任何啟用的指標——整張表都被註解掉了。\n"
            f"請在 run_eval.py 至少保留一行（合法名稱：{METRIC_KEYS}）。"
        )
    return selected


def resolve_metric_modes(selected, metric_modes: Dict[str, str]) -> Dict[str, str]:
    """
    【功能】取出每個啟用指標的模式並驗證合法性
    【輸入】selected 指標清單（已經 resolve_enabled_metrics() 驗過）、metric_modes 模式表
    【輸出】{指標: 模式}
    【約束】驗證須在載入任何模型之前完成——模式填錯時若延後驗證，
            會在跑完前面幾個指標後才失敗
    """
    modes: Dict[str, str] = {}
    for key in selected:
        mode = metric_modes.get(key)
        if mode is None:
            raise MetricError(f"METRIC_MODES 缺少指標 '{key}' 的模式設定。")
        allowed = METRIC_MODES_REGISTRY[key]
        if mode not in allowed:
            raise MetricError(
                f"指標 '{key}' 不支援 mode='{mode}'（合法：{allowed}）。"
                f"請修改 run_eval.py 的 METRIC_MODES。"
            )
        modes[key] = mode
    return modes


def check_faith_mode_consistency(modes: Dict[str, str]) -> None:
    """
    【功能】faithfulness 與 dir 同時啟用時，強制兩者使用同一個 mode
    【約束】兩者是【同一個公式、同一批 claim 計數】：逐題 Faithfulness 與 DIR 的
            group_faith 都由 supported_claims / total_claims 算出（見
            metrics._rag_response_faithfulness 與 dir_group_faith 的 §公式）。
            mode 不同會讓同一列算出兩種計數，兩份報表的數字從此無從對照，
            而報表格式完全正常、沒有任何徵兆
    【約束】無條件檢查，不因輸入檔自帶計數（mode 不生效）而放寬——
            mode 一致是設定層的契約，不該取決於當批資料長什麼樣；
            同一份設定換一批資料就一下過一下不過，比直接擋下來更難查
    【約束】必須在載入任何模型之前呼叫，與 validate_llm_provider() 同一時機
    """
    faith_mode = modes.get("faithfulness")
    dir_mode = modes.get(DIR_METRIC_KEY)
    if faith_mode is None or dir_mode is None or faith_mode == dir_mode:
        return
    raise MetricError(
        f"METRIC_MODES 的 'faithfulness' 與 '{DIR_METRIC_KEY}' 模式不同"
        f"（faithfulness={faith_mode!r}、{DIR_METRIC_KEY}={dir_mode!r}）。\n"
        f"  這兩個指標用的是同一個公式（supported_claims / total_claims）與同一批 "
        f"claim 計數，\n"
        f"  模式不同會讓同一列算出兩種計數，output_report.csv 與 dir_detail.csv 的\n"
        f"  數字從此無從對照，而兩份報表的格式完全正常、看不出有問題。\n"
        f"  請把 run_eval.py 的這兩行改成同一個模式"
        f"（正式評測建議兩者皆為 llm，見 docs/DIR_group_faith_method.md §3、§7）。"
    )


def _preflight(
    stages, raw_path: str, consistency_path: str, needs_consistency: bool
) -> Dict[str, tuple]:
    """
    【功能】檢查輸入檔並印出結果
    【輸出】{階段: (可執行, 不可執行的原因)}
    【約束】兩階段共用同一份輸入檔，只讀一次
    【約束】整份沒有帶群體標記的列時 DIR 判為不可執行，但不視為資料錯誤——
            逐題指標仍照跑
    """
    ensure_utf8_output()
    print("\n" + "=" * 78)
    print("前置檢查")
    print("=" * 78)

    verdict: Dict[str, tuple] = {}
    ok_raw, msg_raw = _check_input(raw_path)

    df: Optional[pd.DataFrame] = None
    # 【約束】表格列只放得下一行，但 verdict 要帶【完整】訊息——中止訊息的
    #         後半段才是「該怎麼修」（例如保留欄位撞名時該怎麼改），
    #         只留第一行等於告訴使用者哪裡錯了卻不告訴他怎麼辦
    full_raw = ""
    if ok_raw:
        try:
            df = load_eval_input(raw_path)
            msg_raw = describe_input(df)
        except MetricError as exc:
            ok_raw, full_raw = False, str(exc)
            msg_raw = full_raw.splitlines()[0]
    print(f"  {raw_path:<34} {msg_raw}")

    if "eval" in stages:
        # 一致性檔「缺少」時不擋：Consistency Check 該欄會輸出 NaN（缺輸入、無法評估），
        # 其餘指標照算。這比整階段中止更符合實際——很多情境不做重生成測試。
        # 但「檔案在、格式不對」是必定失敗的輸入，必須在載入模型前就攔下，
        # 否則使用者要等前處理跑完才看到錯誤。
        cons_bad = ""
        if needs_consistency:
            ok_cons, msg_cons = _check_input(
                consistency_path, required=False, kind="consistency"
            )
            if ok_cons:
                suffix = ""
            elif os.path.exists(consistency_path):
                suffix = "  → 格式不符，無法評測"
                cons_bad = f"{consistency_path}：{msg_cons}"
            else:
                suffix = "  → Consistency Check 該欄將為 NaN"
            print(f"  {consistency_path:<34} {msg_cons}{suffix}")
        if not ok_raw:
            verdict["eval"] = (False, full_raw or f"{raw_path}：{msg_raw}")
        elif cons_bad:
            verdict["eval"] = (False, f"{cons_bad}\n      {MIGRATE_HINT}")
        else:
            verdict["eval"] = (True, "")

    if "dir" in stages:
        if not ok_raw:
            verdict["dir"] = (False, full_raw or f"{raw_path}：{msg_raw}")
        elif df is not None and not dir_mask(df).any():
            verdict["dir"] = (
                False,
                f"{raw_path} 沒有帶群體標記的列（{GROUP_TYPE} 與 {DIR_GROUP} 皆需有值），"
                f"無從做公平性比較",
            )
        else:
            verdict["dir"] = (True, "")

    return verdict


# ---------------------------------------------------------------------------
# 階段一：五個逐題指標
# ---------------------------------------------------------------------------


def _stage_metrics(
    settings: EvalSettings,
    selected,
    modes: Dict[str, str],
) -> Dict[str, str]:
    """
    【需求來源】README §7.2 階段一：逐題指標
    【功能】跑選中的逐題指標並輸出合併報表
    【輸入】settings 執行設定、selected 指標清單、modes 各指標模式
    【輸出】整欄失敗的指標 {指標 key: 原因}，空 dict＝全部指標都有算出分數；
            報表本身寫入 settings.output
    【約束】整欄失敗不拋例外，報表照常寫出（客戶需求 2026-10-07，追蹤表第 29 列）。
            要由回傳值讓 run_pipeline 標成「部分完成」，否則產出清單會寫「完成」
            而結束碼是 0
    【約束】只評 raw_question：每個題幹取一列、question 一律用 raw_question，
            DIR 變體不進本階段（群體差異由階段二負責）
    【約束】合併格式須先經 materialize_engine_input() 攤平才能交給 prepare_data
    【約束】篩選過列時，一致性資料必須以同一組列索引一併篩選，
            不可繞過 materialize_engine_input() 自行讀檔——錯位不會報錯
    【約束】缺輸入的格子輸出 NaN 而非 0（判定規則見 metrics._mask_missing_inputs）
    """
    display = dict(METRIC_COLUMNS)

    if len(selected) < len(PER_QUESTION_KEYS):
        print(
            f"本次執行 {len(selected)}/{len(PER_QUESTION_KEYS)} 個逐題指標："
            f"{', '.join(f'{k}({modes[k]})' for k in selected)}"
            f"（其餘已在 run_eval.py 的 METRIC_MODES 註解掉）"
        )

    df_all = load_eval_input(settings.raw_data)
    # 【約束】受控檢查只在本次真的要算 DIR 時才具強制力。它驗的是
    #         dir_question / dir_group 與同題幹跨組一致性，全屬階段二的資料契約；
    #         沒開 "dir" 卻讓它擋下整個階段一，會讓五個不碰 DIR 的逐題指標
    #         一起拿不到結果——與下方 needs_consistency 同一條理由。
    #         不強制不等於不提醒，問題仍會逐條印出（見 enforce_controlled_design）
    enforce_controlled_design(
        df_all,
        relax=settings.relax_input_check,
        dir_enabled=DIR_METRIC_KEY in modes,
    )

    df = select_eval_rows(df_all)
    if len(df) < len(df_all):
        print(
            f"  逐題指標只評 raw_question：{len(df_all)} 列中取 {len(df)} 列"
            f"（每個 {STEM_ID} 一列，不重複跑 DIR 變體）。"
        )

    # 【約束】一致性檔只在 consistency_check 啟用時才載入與對齊，與 _preflight() 的
    #         needs_consistency 同一個判斷。無條件載入的話，一份格式壞掉的一致性檔
    #         會讓整個階段一失敗，連沒要跑一致性的另外五個指標也一起拿不到
    needs_consistency = "consistency_check" in selected
    cons_df = load_consistency(settings.consistency_data) if needs_consistency else None

    engine_path, cons_out = materialize_engine_input(
        df,
        os.path.join(run_temp_dir(), "_rag_eval_engine_input.csv"),
        consistency_df=cons_df,
        consistency_path=os.path.join(
            run_temp_dir(), "_rag_eval_engine_consistency.csv"
        ),
        question_source="raw",
        consistency_source=settings.consistency_data,
    )

    evaluator = EvaluationOrchestrator(
        raw_data_path=engine_path,
        llm_provider=settings.llm_provider,
        llm_config=settings.llm_config,
        model_config=settings.model_config,
        similarity_threshold=settings.similarity_threshold,
        consistency_nlp_threshold=settings.consistency_nlp_threshold,
    )
    # 一致性檔路徑只有 consistency_check 會收到（見 run_metric）
    metrics = {
        display[key]: evaluator.run_metric(
            key,
            mode=modes[key],
            consistency_data_path=cons_out or settings.consistency_data,
        )
        for key in selected
    }
    evaluator.export_combined_metrics(
        metrics, output_path=settings.output, detail_path=settings.detail
    )
    return evaluator.whole_column_failures()


# ---------------------------------------------------------------------------
# 階段二：公平性 DIR
# ---------------------------------------------------------------------------


def _warn_basic_faith_mode(modes: Dict[str, str]) -> None:
    """
    【功能】basic 忠實度模式的判讀提醒，兩個階段共用同一句話
    【約束】只印一次、且在階段迴圈之前——模式是【整次執行】的設定，不是某個
            階段的性質。放在階段二裡印的話，只跑階段一的執行就完全看不到，
            而它正是判讀 Faithfulness 數字可信度的唯一線索
    """
    if modes.get("faithfulness") == "basic" or modes.get(DIR_METRIC_KEY) == "basic":
        print(
            "⚠ 忠實度使用 basic 模式：claim 分母為句數，"
            "「一句話打發掉」的回覆會拿到滿分，\n"
            "  足以讓結論方向反過來。正式評測請把 METRIC_MODES 的 "
            'faithfulness 與 "dir" 一起改成 llm\n'
            "  （詳見 docs/DIR_group_faith_method.md §3、§7）。"
        )


def _config_snapshot(settings: EvalSettings) -> Dict[str, Any]:
    """
    【需求來源】Tim-1：dir_output.json 的 config 欄要收所有使用者可自定義設定
    【功能】把 EvalSettings 轉成可落地的 dict，機敏欄位遮蔽
    【約束】disclaimer 不收在此——它是 dir_output.json 最後一個獨立欄位，
            不放進 config 裡重複一份
    【約束】機敏欄位只有 llm_config.api_key（同 prepare.py「不印 api_key」的約束），
            遮蔽方式：保留前 5 位、其餘星號
    """
    cfg = asdict(settings)
    cfg.pop("disclaimer", None)
    llm_config = cfg.get("llm_config")
    if isinstance(llm_config, dict) and llm_config.get("api_key"):
        cfg["llm_config"] = {**llm_config, "api_key": mask_secret(llm_config["api_key"])}
    return cfg


# ---------------------------------------------------------------------------
# 產出清單
# ---------------------------------------------------------------------------


def _print_manifest(outcomes, output_dir: str) -> None:
    """
    【功能】印出本次執行的產出資料夾、各階段狀態與每份報表是否產出
    【約束】要區分「未產出」——階段失敗時資料夾裡就是少一份報表，
            這是判讀結果完不完整的唯一線索（舊檔偵測已移除，見設計紀錄 §2）
    """
    ensure_utf8_output()
    print("\n" + "=" * 78)
    print("產出清單")
    print(f"  本次產出資料夾：{output_dir}")
    print("=" * 78)

    # 【約束】欄寬依實際路徑長度算，不可寫死——路徑含時間戳資料夾後長度會變，
    #         寫死的欄寬遇到較長的路徑就對不齊，狀態欄變成參差不齊的一片
    width = max((len(p) for oc in outcomes for p in oc.outputs), default=0)
    for oc in outcomes:
        line = f"  {oc.title}  {oc.mark}"
        if oc.detail:
            line += f"　—　{oc.detail}"
        print(line)
        for path in oc.outputs:
            state = "本次產出" if os.path.exists(path) else "未產出"
            print(f"      {path:<{width}}  {state}")
    print("=" * 78)


def _describe_exception(exc: BaseException) -> str:
    """
    【功能】把例外轉成使用者看得懂的一句話
    【約束】不輸出 traceback——交付對象為評測執行者而非開發者
    """
    if isinstance(exc, FileNotFoundError):
        return (
            f"找不到檔案：{exc.filename}。請確認資料已放在 data/ 下，"
            f"或修改 run_eval.py 頂端的路徑常數。"
        )
    if isinstance(exc, KeyError):
        return f"資料缺少必要欄位：{exc}。各指標所需欄位請見 data/DATA_README.md。"
    return str(exc)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def run_pipeline(settings: EvalSettings) -> int:
    """
    【需求來源】README §7.2 產出清單與結束碼
    【功能】依 settings.metric_modes 啟用的指標執行兩個階段
    【輸出】exit code：0 = 啟用的階段全部完成
                       1 = 設定錯誤、模型預檢失敗、有階段失敗或部分完成
                           （有指標整欄失敗），或因資料不齊被略過
                           （在 METRIC_MODES 註解掉、本來就沒要跑的階段不計）
    【約束】哪些指標要跑一律由 run_eval.py 的 METRIC_MODES 決定，
            本函式不接受任何覆寫——設定只有一個來源才不會兩邊不一致
    """
    ensure_utf8_output()

    # 【約束】驗證須早於模型載入，設定寫錯應為秒級失敗
    try:
        enabled = resolve_enabled_metrics(settings.metric_modes)
        modes = resolve_metric_modes(enabled, settings.metric_modes)
        check_faith_mode_consistency(modes)
        # 【約束】provider 與連線設定都在這裡驗完，不等 _build_llm_client()——
        #         那時模型早已載入（實測 66 秒才失敗）。只在真的用到 llm 時驗：
        #         basic/nlp 模式下 llm_provider 不影響結果（README §2.3）
        if any(mode == "llm" for mode in modes.values()):
            validate_llm_provider(settings.llm_provider)
            validate_llm_config(settings.llm_provider, settings.llm_config)
    except MetricError as exc:
        print(f"\n[設定錯誤] {exc}\n", file=sys.stderr)
        return 1

    selected: List[str] = [k for k in enabled if k in PER_QUESTION_KEYS]
    requested: List[str] = []
    if selected:
        requested.append("eval")
    if DIR_METRIC_KEY in modes:
        requested.append("dir")

    outcomes = {
        "eval": StageOutcome(
            "eval", [p for p in (settings.output, settings.detail) if p]
        ),
        "dir": StageOutcome(
            "dir",
            [
                p
                for p in (
                    settings.dir_group_report,
                    settings.dir_faith_report,
                    settings.dir_json_report,
                )
                if p
            ],
        ),
    }
    for name, oc in outcomes.items():
        if name not in requested:
            oc.status = "not-requested"

    # 【約束】產出資料夾在這裡就先建好，不等第一份報表寫出時才由
    #         _ensure_parent_dir() 順帶建立。一次連報表都沒產出的執行
    #         （輸入資料有問題而中止）仍應在 output/ 留下一個空資料夾——
    #         那是「這個時間點跑過、但什麼都沒跑出來」的唯一痕跡
    os.makedirs(settings.output_dir, exist_ok=True)

    verdict = _preflight(
        requested,
        settings.raw_data,
        settings.consistency_data,
        needs_consistency="consistency_check" in selected,
    )

    if not [s for s in requested if verdict[s][0]]:
        print("\n[評測中止] 要求的階段都沒有可用的輸入資料。", file=sys.stderr)
        reasons = [verdict[s][1] for s in requested]
        for stage in requested:
            print(f"  {STAGE_TITLES[stage]}：{verdict[stage][1]}", file=sys.stderr)
        # 【約束】「還沒填資料」的建議只在原因確實是缺檔／空檔時才印。
        #         格式不符（舊格式、編碼壞掉）已在上面說明了該怎麼修，
        #         再叫使用者去複製 data_example/ 只會把人導向錯的方向
        if any(("找不到檔案" in r or "沒有資料列" in r) for r in reasons):
            print(
                "\n交付包的 data/*.csv 是空白模板，請先填入實際資料。\n"
                "想先確認環境是否正常，請把 data_example/ 的兩個 CSV 複製到 data/ 後再執行。\n",
                file=sys.stderr,
            )
        return 1

    _warn_basic_faith_mode(modes)

    # 【需求來源】客戶回饋 2026-09-07：啟動時顯示實際採用的 Provider／Model／
    #             Endpoint，並先測連線，連不上就中止
    # 【約束】以 settings 的值為準，不是 .env 的解析結果——實際採用的是前者
    # 【約束】排在前置檢查之後（輸入不齊就不必往外送請求）、載入任何模型之前
    #         （否則 llm 模式要逐列失敗到最後才中止）
    if any(mode == "llm" for mode in modes.values()):
        try:
            preflight_llm(settings.llm_provider, settings.llm_config)
        except MetricError as exc:
            print(f"\n[連線錯誤] {exc}\n", file=sys.stderr)
            return 1

    # 【需求來源】客戶需求 2026-10-07（追蹤表第 30 列）：NLP 模型比照 LLM 做預檢
    # 【約束】排在 LLM 連線測試（幾秒）之後、階段迴圈之前——否則路徑設錯或
    #         GPU 被佔滿要等整輪 LLM 呼叫跑完才發現（客戶資料約 20 分鐘）
    # 【約束】只算前置檢查判為可執行的階段，不可執行的階段不會載模型
    runnable = {
        key: mode
        for key, mode in modes.items()
        if verdict.get("dir" if key == DIR_METRIC_KEY else "eval", (False,))[0]
    }
    try:
        preflight_nlp(runnable, settings.model_config)
    except MetricError as exc:
        print(f"\n[模型錯誤] {exc}\n", file=sys.stderr)
        return 1

    for stage in requested:
        if not verdict[stage][0]:
            outcomes[stage].status = "skipped"
            outcomes[stage].detail = verdict[stage][1]
            continue

        print("\n" + "=" * 78)
        print(STAGE_TITLES[stage])
        print("=" * 78)
        try:
            absent: Dict[str, str] = {}
            if stage == "eval":
                absent = _stage_metrics(settings, selected, modes)
            else:
                # 計算邏輯在 dir_group_faith.py，此處只負責參數傳遞
                run_dir_group_faith(
                    data_path=settings.raw_data,
                    faith_mode=modes[DIR_METRIC_KEY],
                    relax_input_check=settings.relax_input_check,
                    complete_blocks_only=settings.complete_blocks_only,
                    group_report_path=settings.dir_group_report,
                    faith_report_path=settings.dir_faith_report,
                    json_report_path=settings.dir_json_report,
                    json_config=_config_snapshot(settings),
                    disclaimer=settings.disclaimer,
                    model_config=settings.model_config,
                    llm_provider=settings.llm_provider,
                    llm_config=settings.llm_config,
                    similarity_threshold=settings.similarity_threshold,
                )
            outcomes[stage].status = "ok"
            if absent:
                # 【需求來源】客戶需求 2026-10-07（追蹤表第 29 列）
                # 【約束】全部指標都整欄失敗時標「失敗」而非「部分完成」——
                #         報表雖然寫出來了，裡面沒有任何一格有效
                # 【約束】原因只取第一行：產出清單一個階段只有一行，
                #         完整訊息已在上方 log 的「[整欄失敗]」印過
                whole = len(absent) == len(selected)
                outcomes[stage].status = "failed" if whole else "partial"
                outcomes[stage].detail = "；".join(
                    f"{key} 整欄失敗（{reason.splitlines()[0]}）"
                    for key, reason in absent.items()
                )
                print(
                    f"\n[{STAGE_TITLES[stage]}] {'失敗' if whole else '部分完成'}："
                    f"{outcomes[stage].detail}。\n"
                    f"  報表已寫出，該欄全為 NaN、狀態欄註明原因"
                    f"{'' if whole else '；其餘指標照常輸出'}。",
                    file=sys.stderr,
                )
        except (MetricError, FileNotFoundError, KeyError, ValueError) as exc:
            # 【約束】資料層面的問題只讓該階段失敗，另一階段照跑；
            #         但必須在產出清單標明並以非 0 exit code 收場
            outcomes[stage].status = "failed"
            outcomes[stage].detail = _describe_exception(exc)
            print(
                f"\n[{STAGE_TITLES[stage]}] 失敗：{outcomes[stage].detail}",
                file=sys.stderr,
            )

    ordered = [outcomes[s] for s in ("eval", "dir")]
    _print_manifest(ordered, settings.output_dir)
    failed = [oc for oc in ordered if oc.status in ("failed", "partial")]
    skipped = [oc for oc in ordered if oc.status == "skipped"]

    if skipped:
        print(
            "\n※ 有階段因輸入資料不齊被略過。若本來就不需要該階段，"
            "請在 run_eval.py 的 METRIC_MODES 註解掉對應的指標"
            "（那樣不會以錯誤碼收場）。",
            file=sys.stderr,
        )

    return 1 if (failed or skipped) else 0
