import streamlit as st

from .contracts import ContractError, json_text, record_fields
from .records import make_demo, make_template


EXCEL_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
GUIDE_SOURCE = "使用精靈設定"
REPORT_SOURCE_KEY = "monitor-source"
GUIDE_CONFIG_KEY = "monitor-applied-guide-config"


def template_download(config: dict, *, key: str, label: str) -> None:
    filename, content = make_template(config)
    mime = EXCEL_TYPE if filename.endswith(".xlsx") else "application/zip"
    st.download_button(label, content, filename, mime, key=key, on_click="ignore")


def config_downloads(config: dict, *, prefix: str) -> None:
    json_col, template_col = st.columns(2)
    json_col.download_button(
        "下載監測設定檔", json_text(config), "monitoring.json", "application/json",
        key=f"{prefix}-json", on_click="ignore",
    )
    with template_col:
        template_download(config, key=f"{prefix}-template", label="下載使用紀錄空白範本")


def record_demo_downloads(config: dict, *, prefix: str) -> None:
    try:
        files = make_demo(config)
    except (OSError, ContractError):
        st.info("目前無法取得 LLM 使用紀錄 demo。")
        return
    st.caption("範例已依目前設定填好資料，下載後可直接上傳驗證。")
    transport = config["record_contract"]["transport"]
    mime = {"xlsx": EXCEL_TYPE, "csv": "text/csv", "parquet": "application/octet-stream"}[transport]
    for col, (filename, data) in zip(st.columns(len(files)), files.items()):
        label = "下載 LLM 使用紀錄 demo"
        if transport != "xlsx":
            label += f" · {filename}"
        col.download_button(label, data, filename, mime, key=f"{prefix}-demo-{filename}", on_click="ignore")


def record_uploads(config: dict, *, prefix: str, title: str = "LLM 使用紀錄") -> dict[str, bytes]:
    transport = config["record_contract"]["transport"]
    tables = record_fields(config)
    if transport == "xlsx":
        names = "、".join(tables)
        book = st.file_uploader(f"{title}（.xlsx，工作表 {names}）", type=["xlsx"], key=f"{prefix}-xlsx")
        return {book.name: book.getvalue()} if book else {}
    uploads = {}
    for table in tables:
        name = f"{table}.{transport}"
        file = st.file_uploader(f"{title} · {name}", type=[transport], key=f"{prefix}-{name}")
        if file:
            uploads[file.name] = file.getvalue()
    return uploads
