from datetime import datetime
from zoneinfo import ZoneInfo

import streamlit as st

from monitoring_tool.contracts import (
    INDICATORS, MODES, TRANSPORTS, ContractError, build_config, load_config, percent_to_ratio,
    record_fields, validate_config,
)
from monitoring_tool.evaluation import BatchResult, format_percent, run_evaluation
from monitoring_tool.records import Validation, records_fingerprint, validate_records
from monitoring_tool.report import ReportFields, build_report
from monitoring_tool.ui_widgets import (
    GUIDE_CONFIG_KEY, GUIDE_SOURCE, REPORT_SOURCE_KEY, config_downloads, record_demo_downloads, record_uploads,
)
from monitoring_tool.wizard_page import show_wizard


WORD_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
MODE_NAMES = {"llm": "LLM 查核", "nlp": "NLP 模型", "basic": "Basic"}
OPINION = "評估意見"


def _configuration() -> dict | None:
    st.header("監測設定檔")
    identifiers = st.columns(3)
    project_id = identifiers[0].text_input("AI 專案識別碼", placeholder="news-summary")
    config_id = identifiers[1].text_input("設定檔識別碼", placeholder="news-summary-monitoring")
    revision = identifiers[2].number_input("設定版本", min_value=1, value=1, step=1)
    transport = st.selectbox("LLM 使用紀錄載體", TRANSPORTS, format_func=lambda kind: kind.upper())
    enabled = st.multiselect("監測指標", tuple(INDICATORS), format_func=lambda key: INDICATORS[key].label)
    if not enabled:
        return None

    st.caption("門檻用於判定單題是否通過。整體目標用於判定附件九的實際數值是否達標。")
    metrics = {}
    for key in enabled:
        left, mode_col, threshold_col, target_col = st.columns([2, 1, 1, 1], vertical_alignment="center")
        label = INDICATORS[key].label
        left.markdown(f"**{label}**")
        mode = mode_col.selectbox(
            f"{label} 評估模式", MODES, index=MODES.index("llm"), format_func=MODE_NAMES.get,
            key=f"mode-{key}", label_visibility="collapsed",
        )
        entry = {"mode": mode}
        if key != "dir":
            threshold = threshold_col.number_input(
                "逐題門檻（%）", 0.0, 100.0, value=None, step=0.1, format="%.3f",
                placeholder="輸入數值", key=f"threshold-{key}",
            )
            if threshold is not None:
                entry["threshold"] = percent_to_ratio(threshold)
        target = target_col.number_input(
            "整體目標 ≥（%）", 0.0, 100.0, value=None, step=0.1, format="%.3f",
            placeholder="輸入數值", key=f"target-{key}",
        )
        if target is not None:
            entry["target"] = {"operator": ">=", "value": percent_to_ratio(target)}
        metrics[key] = entry

    config = build_config(project_id, config_id, revision, transport, metrics)
    with st.expander("LLM 使用紀錄欄位", expanded=True):
        for table, columns in record_fields(config).items():
            st.markdown(f"**{table}**")
            st.code(", ".join(columns), language=None)
        if "consistency_check" in metrics:
            st.caption("一致性範本含五次回答欄，每題至少兩筆有效回答才能計分。")
    if not (config_id.strip() and project_id.strip()) or any(
        "target" not in entry or (key != "dir" and "threshold" not in entry) for key, entry in metrics.items()
    ):
        st.info("填齊識別碼、逐題門檻及整體目標後，即可下載設定與範本。")
        return None
    try:
        validate_config(config)
    except ContractError as exc:
        st.error(str(exc))
        return None
    config_downloads(config, prefix="manual-download")
    return config


def _report_config(current: dict | None) -> dict | None:
    options = ["匯入 JSON", "使用目前設定", GUIDE_SOURCE]
    source = st.radio("監測設定來源", options, horizontal=True, key=REPORT_SOURCE_KEY)
    if source == options[1]:
        if current is None:
            st.info("請先在「監測設定」填完設定。")
        return current
    if source == GUIDE_SOURCE:
        guided = st.session_state.get(GUIDE_CONFIG_KEY)
        if guided is None:
            st.info("請先在「監測設定精靈」按「套用到附件九產製」。")
        return guided
    uploaded = st.file_uploader("監測設定檔", type=["json"], key="monitor-config")
    if not uploaded:
        return None
    try:
        return load_config(uploaded.getvalue())
    except ContractError as exc:
        st.error(str(exc))
        return None


def _validation_status(validation: Validation) -> None:
    if validation.coverage:
        st.dataframe([
            {"監測指標": INDICATORS[key].label, "有必要輸入的題幹": count, "總題幹": total}
            for key, (count, total) in validation.coverage.items()
        ], hide_index=True, width="stretch")
    if not validation.issues:
        st.success("使用紀錄驗證通過。")
        return
    errors = sum(issue.level == "錯誤" for issue in validation.issues)
    warnings = len(validation.issues) - errors
    with st.expander(f"匯入檢查 · {errors} 項錯誤、{warnings} 項提醒", expanded=bool(errors)):
        st.dataframe([
            {"類別": issue.level, "資料表": issue.table, "列": issue.row, "說明": issue.message}
            for issue in validation.issues
        ], hide_index=True, width="stretch")


def _results(batch: BatchResult) -> tuple[str, ...]:
    st.subheader("監測結果")
    available = sum(row.actual is not None for row in batch.rows)
    if batch.complete:
        st.success(f"評估完成，共 {len(batch.rows)} 筆監測結果。")
    elif available:
        st.warning(batch.engine_message or "有部分指標或群體配對無法評估。")
    else:
        st.error(batch.engine_message or "本次沒有可用的監測結果。")
    if batch.evaluator:
        st.caption(f"評估模型 {batch.evaluator} · 批次 {batch.batch_id}")
    data = []
    for row in batch.rows:
        target, actual = row.values()
        data.append({
            "監測指標": row.title,
            "模式": row.mode,
            "逐題門檻": format_percent(row.threshold) if row.threshold is not None else "—",
            "目標數值": target,
            "實際數值": actual,
            "是否達標": row.outcome,
            OPINION: "",
        })
    if batch.complete:
        edited = st.data_editor(
            data, key=f"observations-{batch.batch_id}", hide_index=True, width="stretch",
            disabled=[column for column in data[0] if column != OPINION],
            column_config={OPINION: st.column_config.TextColumn(help="填寫每項指標的評估意見。")},
        )
    else:
        st.dataframe([{key: value for key, value in record.items() if key != OPINION} for record in data],
                     hide_index=True, width="stretch")
        edited = data
    with st.expander("有效樣本及排除原因", expanded=not batch.complete):
        for row in batch.rows:
            st.markdown(f"**{row.title}**")
            if row.valid is not None:
                st.write(f"有效 {row.valid} 題 · 通過 {row.passed} 題 · 未通過 {row.valid - row.passed} 題 · 排除 {row.excluded or 0} 題")
            if row.groups:
                st.write(" · ".join(f"{group} {count} 題" for group, count in zip(row.groups, row.group_samples)))
            for reason, count in row.reasons.items():
                st.write(f"{reason}（{count} 題）")
            if row.note:
                st.write(row.note)
    return tuple(record[OPINION] or "" for record in edited)


def _attachment(batch: BatchResult, uploads: dict[str, bytes], opinions: tuple[str, ...]) -> None:
    st.subheader("附件九填表")
    if not batch.complete:
        st.info("部分完成的批次可在上方預覽。所有監測結果可評估後，可下載正式附件九。")
        return
    today = datetime.now(ZoneInfo("Asia/Taipei")).date()
    prefix = f"form-{batch.batch_id}"
    left, right = st.columns(2)
    name = left.text_input("人工智慧名稱", key=f"{prefix}-name")
    department = right.text_input("需求單位", key=f"{prefix}-department")
    description = st.text_area("人工智慧說明", key=f"{prefix}-description")
    source = left.text_input("資料來源", value="、".join(uploads), key=f"{prefix}-source")
    frequency = right.text_input("頻率", placeholder="例如每月", key=f"{prefix}-frequency")
    report_date = left.date_input("填表日期", value=today, key=f"{prefix}-report-date")
    monitor_date = right.date_input("監測日期", value=today, key=f"{prefix}-monitor-date")
    period = st.date_input("監測期間", value=(today, today), key=f"{prefix}-period")
    overview = left.text_area("監測結果概述", key=f"{prefix}-overview")
    goals = right.text_area("目標達成情況", key=f"{prefix}-goals")
    risks = left.text_area("識別之風險", key=f"{prefix}-risks")
    remarks = right.text_area("備註", key=f"{prefix}-remarks")
    if len(period) != 2:
        st.info("請確認監測期間的起訖日。")
        return
    fields = ReportFields(
        name, description, department, report_date, source, monitor_date, frequency, *period,
        overview, goals, risks, remarks, opinions,
    )
    if not fields.is_ready:
        st.info("填寫人工智慧名稱、說明、需求單位、資料來源及頻率後，即可下載。")
        return
    try:
        report = build_report(batch, fields)
    except (OSError, ValueError) as exc:
        st.error(f"附件九無法產製。{exc}")
        return
    st.download_button("下載附件九 Word", report, "S01_附件九、人工智慧監測統計表.docx", WORD_TYPE, on_click="ignore")


def _monitoring(current: dict | None) -> None:
    st.header("匯入紀錄並產製附件九")
    config = _report_config(current)
    if not config:
        st.session_state.pop("monitor-run", None)
        return
    config_ref = f"{config['project_id']} · {config['config_id']} v{config['revision']}"
    st.caption(config_ref)
    with st.expander("本次監測的指標與欄位"):
        st.write("、".join(INDICATORS[key].label for key in config["metrics"]))
        for table, columns in record_fields(config).items():
            st.markdown(f"**{table}**")
            st.code(", ".join(columns), language=None)
    record_demo_downloads(config, prefix="monitor")
    uploads = record_uploads(config, prefix="monitor")
    key = records_fingerprint(config, uploads)
    state = st.session_state.get("monitor-run", {})
    if state.get("key") != key:
        state = {"key": key}
        st.session_state["monitor-run"] = state
    if not uploads:
        return
    if st.button("驗證使用紀錄", type="primary" if "validation" not in state else "secondary"):
        with st.spinner("正在檢查紀錄與欄位…"):
            state["validation"] = validate_records(config, uploads)
            state.pop("batch", None)
    validation = state.get("validation")
    if validation is None:
        return
    _validation_status(validation)
    if validation.runnable and st.button("重新執行評估" if "batch" in state else "執行評估", type="primary"):
        state.pop("batch", None)
        try:
            with st.spinner("P1 正在評估本批次。所需時間取決於資料量與評估模式。", show_time=True):
                state["batch"] = run_evaluation(config, validation)
        except (OSError, ContractError) as exc:
            st.error(f"評估未能啟動。{type(exc).__name__}")
    batch = state.get("batch")
    if batch:
        _attachment(batch, uploads, _results(batch))


def main() -> None:
    st.set_page_config(page_title="AI 監測統計工具", layout="wide")
    st.title("AI 監測統計工具")
    report, wizard, setup = st.tabs(["附件九產製", "監測設定精靈", "監測設定"])
    with setup:
        current = _configuration()
    with report:
        _monitoring(current)
    with wizard:
        show_wizard()


if __name__ == "__main__":
    main()
