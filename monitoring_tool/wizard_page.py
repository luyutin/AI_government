from decimal import Decimal
from fractions import Fraction

import streamlit as st

from .contracts import INDICATORS, TRANSPORTS, ContractError, build_config, percent_to_ratio, validate_config
from .evaluation import format_percent, run_threshold_pilot
from .records import records_fingerprint, validate_records
from .ui_widgets import (
    GUIDE_CONFIG_KEY, GUIDE_SOURCE, REPORT_SOURCE_KEY, config_downloads, record_demo_downloads, record_uploads, template_download,
)
from .wizard import (
    DATA_OPTIONS, GUIDANCE, MODE_LABELS, RESOURCES, SCENARIOS, TARGET_SAMPLE_COUNT,
    mode_explanation, recommend_mode, required_data, required_resource,
)


PILOTS_KEY = "wizard-pilot-results"
SCORE_LABEL = "人工判斷"
JUDGMENTS = ("未標註", "可接受", "不可接受")


def _choose_goals() -> tuple[list[str], set[str]]:
    st.subheader("確認使用情境")
    scenario = st.selectbox("你的 AI 在做什麼？", tuple(SCENARIOS), index=None, key="wizard-scenario")
    if scenario is None:
        return [], set()
    goals = st.multiselect(
        "你想監測哪些問題？", tuple(GUIDANCE), default=SCENARIOS[scenario],
        format_func=lambda key: GUIDANCE[key].question, key=f"wizard-goals-{scenario}",
        help="可調整上方情境帶入的建議問題。",
    )
    if not goals:
        st.info("請至少選一個需要監測的問題。")
        return [], set()
    available = st.multiselect(
        "專案已能提供哪些資料？", tuple(DATA_OPTIONS),
        format_func=DATA_OPTIONS.get, key="wizard-data",
        help="請勾選能從系統紀錄或測試資料取得的內容。",
    )
    return [key for key in GUIDANCE if key in goals], set(available)


def _choose_modes(goals: list[str], available: set[str]) -> tuple[dict[str, str], set[str]]:
    st.subheader("選擇怎麼評分")
    resources = set(st.multiselect(
        "部署環境已準備好哪些評分資源？", tuple(RESOURCES), format_func=RESOURCES.get,
        key="wizard-resources", help="不確定時可先留空，依精靈列出的項目向工具部署方確認。",
    ))
    modes = {}
    ready = set()
    for key in goals:
        if key in modes:
            continue
        group = ("faithfulness", "dir") if key == "faithfulness" and "dir" in goals else (key,)
        suggested = recommend_mode(group, available, resources)
        if len(group) == 2:
            label = "回答忠實度與 DIR 共用的評分方式"
        else:
            label = f"{GUIDANCE[key].name}的評分方式"
        with st.container(border=True):
            chosen = st.selectbox(
                label, ("suggested", *MODE_LABELS), key=f"wizard-mode-{'-'.join(group)}",
                format_func=lambda mode, default=suggested: (
                    f"建議使用 {MODE_LABELS[default]}" if mode == "suggested" else MODE_LABELS[mode]
                ),
            )
            mode = suggested if chosen == "suggested" else chosen
            if len(group) == 2:
                st.caption("DIR 使用各群體的忠實度來比較，因此沿用同一種評分方式。")
            for metric in group:
                modes[metric] = mode
                guide = GUIDANCE[metric]
                st.markdown(f"**{guide.name}** · {INDICATORS[metric].label}")
                st.write(guide.explanation)
                st.caption(mode_explanation(metric, mode))
                missing = [DATA_OPTIONS[item] for item in required_data(metric, mode) if item not in available]
                resource = required_resource(metric, mode)
                if missing:
                    st.write("**待準備的資料** " + "、".join(missing))
                if resource and resource not in resources:
                    st.write(f"**待確認的評分資源** {RESOURCES[resource]}")
                elif not missing:
                    ready.add(metric)
                    st.caption("依目前勾選的資料與資源，可進行試算。" if metric != "dir" else "已勾選 DIR 所需的資料與資源。")
    return modes, ready


def _threshold_pilots(goals: list[str], modes: dict[str, str], ready: set[str], transport: str) -> dict:
    metrics = [key for key in goals if key != "dir"]
    if not metrics:
        return {}
    results = st.session_state.setdefault(PILOTS_KEY, {})
    with st.expander("用少量樣本試算逐題門檻（選填）"):
        st.write("選一項指標，上傳一小批具代表性的 LLM 使用紀錄。可在下方將試算分數和人工判斷一起參考。")
        candidates = [key for key in metrics if key in ready]
        if candidates:
            metric = st.selectbox("要試算哪一項指標？", candidates, format_func=lambda key: GUIDANCE[key].name, key="wizard-pilot-metric")
            mode = modes[metric]
            # P1 computes the same raw scores regardless of the pass threshold.
            config = build_config("threshold-pilot", "threshold-pilot", 1, transport, {
                metric: {"mode": mode, "threshold": 0, "target": {"operator": ">=", "value": 0}},
            })
            prefix = f"wizard-pilot-{metric}-{mode}-{transport}"
            template_download(config, key=f"{prefix}-template", label="下載這項指標的試算範本")
            uploads = record_uploads(config, prefix=prefix, title="試算用紀錄")
            if uploads:
                if mode == "llm":
                    st.caption("執行試算時，所需紀錄會送到工具設定的評分用 LLM 端點。")
                signature = records_fingerprint(config, uploads)
                if results.get(metric, {}).get("signature") != signature:
                    results.pop(metric, None)
                if st.button("執行 P1 試算", key=f"{prefix}-run"):
                    results.pop(metric, None)
                    validation = validate_records(config, uploads)
                    scores, message = [], ""
                    if validation.runnable:
                        try:
                            with st.spinner("正在計算逐題分數…", show_time=True):
                                scores, message = run_threshold_pilot(config, validation)
                        except OSError:
                            message = "試算程序無法啟動，請檢查執行環境。"
                    results[metric] = {
                        "signature": signature, "mode": mode, "transport": transport, "sources": "、".join(uploads),
                        "scores": scores, "message": message, "issues": validation.issues,
                    }
                result = results.get(metric, {})
                if issues := result.get("issues"):
                    st.dataframe([
                        {"類別": issue.level, "資料表": issue.table, "列": issue.row, "說明": issue.message}
                        for issue in issues
                    ], hide_index=True, width="stretch")
                if result.get("message"):
                    st.warning(result["message"])
                if result and not result["scores"]:
                    st.info("請依上方的試算訊息確認資料或評分環境。")
        else:
            st.info("請先在上方確認至少一項逐題指標所需的資料及評分資源。")
    return {
        key: result for key, result in results.items()
        if key in metrics and result["mode"] == modes[key] and result["transport"] == transport and result["scores"]
    }


def _preview_threshold(pilot: dict, threshold: float | None) -> None:
    scores = pilot["scores"]
    st.caption(f"試算來源 {pilot['sources']} · {MODE_LABELS[pilot['mode']]}")
    rows = [
        {
            "題次": index, "題幹編號": row.stem_id, "原始問題": row.question,
            "P1 分數": format_percent(Fraction(row.score), places=4) if row.score is not None else "—",
            "排除原因": row.reason if row.score is None else "", SCORE_LABEL: JUDGMENTS[0],
        }
        for index, row in enumerate(scores, start=1)
    ]
    judgments = st.data_editor(
        rows, key=f"wizard-judgments-{pilot['signature']}", hide_index=True, width="stretch",
        disabled=[column for column in rows[0] if column != SCORE_LABEL],
        column_config={SCORE_LABEL: st.column_config.SelectboxColumn(options=JUDGMENTS)},
    )
    if threshold is None:
        return
    boundary = Decimal(str(threshold))
    passed = failed = excluded = conflicting = 0
    evaluated = []
    for row, review in zip(scores, judgments):
        if row.score is None:
            outcome = "無法評估"
            excluded += 1
        elif row.score >= boundary:
            outcome = "通過"
            passed += 1
            conflicting += review[SCORE_LABEL] == JUDGMENTS[2]
        else:
            outcome = "未通過"
            failed += 1
            conflicting += review[SCORE_LABEL] == JUDGMENTS[1]
        evaluated.append({"題次": review["題次"], "門檻判定": outcome, SCORE_LABEL: review[SCORE_LABEL]})
    total = passed + failed
    rate = f" · 有效題通過率 {format_percent(Fraction(passed, total))}" if total else ""
    st.write(f"通過 {passed} 題 · 未通過 {failed} 題 · 無法評估 {excluded} 題{rate}")
    if conflicting:
        st.info(f"有 {conflicting} 題的門檻判定與人工判斷不同，可調整門檻後再比對。")
    st.dataframe(evaluated, hide_index=True, width="stretch")


def _choose_targets(goals: list[str], modes: dict[str, str], ready: set[str], transport: str) -> dict:
    st.subheader("設定通過標準")
    st.caption("依使用情境與樣本品質確認標準。同一個分數在不同評分模式下可能代表不同結果。")
    pilots = _threshold_pilots(goals, modes, ready, transport)
    use_counts = True
    if any(key != "dir" for key in goals):
        method = st.radio("整體目標怎麼填？", ("依可接受的未通過題數換算", "直接填百分比"), horizontal=True, key="wizard-target-method")
        use_counts = method == "依可接受的未通過題數換算"
    metrics = {}
    for key in goals:
        with st.container(border=True):
            st.markdown(f"**{GUIDANCE[key].name}**")
            entry = {"mode": modes[key]}
            if key != "dir":
                passing = st.number_input(
                    "一題至少要幾分才算通過？（%）", min_value=0.0, max_value=100.0,
                    value=None, step=0.1, format="%.3f", key=f"wizard-threshold-{key}-{modes[key]}",
                    help="可先用少量樣本試算，再根據人工判斷確認門檻。",
                )
                if passing is not None:
                    entry["threshold"] = percent_to_ratio(passing)
                if key in pilots:
                    with st.expander("比對試算分數與這個門檻", expanded=True):
                        _preview_threshold(pilots[key], entry.get("threshold"))
            if key != "dir" and use_counts:
                allowed = st.number_input(
                    f"每 {TARGET_SAMPLE_COUNT} 題有效樣本，最多接受幾題未通過？", min_value=0,
                    max_value=TARGET_SAMPLE_COUNT, value=None, step=1, key=f"wizard-tolerance-{key}",
                    help="例如每 20 題最多接受 2 題未通過，整體目標會換算成至少 90% 通過。",
                )
                target = (TARGET_SAMPLE_COUNT - allowed) / TARGET_SAMPLE_COUNT if allowed is not None else None
                if target is not None:
                    st.caption(f"整體目標為有效題通過率至少 {format_percent(target, places=0)}。")
            else:
                label = "群體忠實度比值至少要達到幾％？" if key == "dir" else "整批題目至少要有幾％通過？"
                percent = st.number_input(
                    label, min_value=0.0, max_value=100.0, value=None, step=0.1, format="%.3f",
                    key=f"wizard-target-{key}",
                    help="DIR 越接近 100%，表示兩組的忠實度差距越小。" if key == "dir" else "通過率的分母為有有效分數的題目。",
                )
                target = percent_to_ratio(percent) if percent is not None else None
            if target is not None:
                entry["target"] = {"operator": ">=", "value": target}
            metrics[key] = entry
    return metrics


def _apply_to_report(config: dict) -> None:
    st.session_state[GUIDE_CONFIG_KEY] = config
    st.session_state[REPORT_SOURCE_KEY] = GUIDE_SOURCE


def show_wizard() -> None:
    st.header("監測設定精靈")
    st.write("從業務問題選出指標，用試算或已訂定的標準準備監測設定。")
    goals, available = _choose_goals()
    if not goals:
        return
    modes, ready = _choose_modes(goals, available)
    transport = st.selectbox(
        "紀錄提供者會用哪種檔案交付？", TRANSPORTS, format_func=str.upper, key="wizard-transport",
        help="人工填寫或第一次操作可使用 Excel（XLSX）。",
    )
    metrics = _choose_targets(goals, modes, ready, transport)

    st.subheader("產生監測設定檔")
    project_id = st.text_input("AI 專案識別碼", placeholder="例如 news-summary", max_chars=100, key="wizard-project-id")
    with st.expander("設定檔識別碼與版本"):
        config_id = st.text_input("設定檔識別碼", placeholder="預設由專案識別碼產生", max_chars=120, key="wizard-config-id")
        revision = st.number_input("設定版本", min_value=1, step=1, value=1, key="wizard-revision")
    if not project_id.strip() or any(
        "target" not in entry or (key != "dir" and "threshold" not in entry) for key, entry in metrics.items()
    ):
        st.info("填齊各指標的通過標準及專案識別碼後，即可下載設定檔、空白範本與 LLM 使用紀錄 demo。")
        return
    try:
        config = validate_config(build_config(
            project_id, config_id.strip() or f"{project_id.strip()}-monitoring", revision, transport, metrics,
        ))
    except ContractError as exc:
        st.error(str(exc))
        return
    if any(key not in ready for key in goals):
        st.info("可先下載範本備妥紀錄。上方列出的資料與評分資源準備完成後，即可開始評估。")
    config_downloads(config, prefix="wizard-download")
    record_demo_downloads(config, prefix="wizard")
    st.button("套用到附件九產製", type="primary", on_click=_apply_to_report, args=(config,), key="wizard-apply")
    if st.session_state.get(GUIDE_CONFIG_KEY) == config:
        st.success("已套用。切換到「附件九產製」即可匯入 LLM 使用紀錄。")
