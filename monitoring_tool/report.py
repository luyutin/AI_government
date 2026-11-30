from copy import deepcopy
from dataclasses import dataclass
from datetime import date
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.oxml import serialize_part_xml
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import RGBColor

from .contracts import INDICATOR_SET, INDICATORS, ROOT
from .evaluation import BatchResult


TEMPLATE = ROOT / "docs" / "S01_附件九、人工智慧監測統計表.docx"


@dataclass(frozen=True)
class ReportFields:
    name: str
    description: str
    department: str
    report_date: date
    source: str
    monitor_date: date
    frequency: str
    period_start: date
    period_end: date
    overview: str = ""
    goals: str = ""
    risks: str = ""
    remarks: str = ""
    opinions: tuple[str, ...] = ()

    @property
    def is_ready(self) -> bool:
        return all(text.strip() for text in (
            self.name, self.description, self.department, self.source, self.frequency,
        )) and self.period_start <= self.period_end


def date_label(value: date) -> str:
    return f"{value.year} 年 {value.month:02d} 月 {value.day:02d} 日"


def _fill_cell(cell, value: str) -> None:
    paragraph, *other = cell.paragraphs
    for extra in other:
        cell._tc.remove(extra._p)
    # The empty template cells define slot typography in their paragraph-mark properties.
    properties = paragraph._p.pPr
    old_run = next(iter(paragraph.runs), None)
    run_props = old_run._r.rPr if old_run is not None else None
    if run_props is None and properties is not None:
        run_props = properties.find(qn("w:rPr"))
    paragraph.clear()
    if value:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        run = paragraph.add_run(value)
        if run_props is not None:
            run._r.insert(0, deepcopy(run_props))
        run.font.name = "Times New Roman"
        run.font.color.rgb = RGBColor(0, 0, 0)


def _required_slots(document):
    if len(document.tables) != 5:
        raise ValueError("附件九範本的表格結構與目前的填表規格不符。")
    basic, monitoring, analysis, signing, decision = document.tables
    expected = ("人工智慧名稱", "序號", "監測結果概述", "處級主管", "覆核層級")
    observed = tuple(table.cell(0, 0).text for table in (basic, monitoring, analysis, signing, decision))
    if observed != expected or len(monitoring.columns) != 10:
        raise ValueError("附件九範本的欄位與目前的填表規格不符。")
    return basic, monitoring, analysis


def build_report(batch: BatchResult, fields: ReportFields, template: Path = TEMPLATE) -> bytes:
    if not batch.complete:
        raise ValueError("本批次尚未完成所有指標，僅可預覽。")
    if not fields.is_ready:
        raise ValueError("請填寫附件九的基本資訊、資料來源、日期及頻率。")

    source = template.read_bytes()
    document = Document(BytesIO(source))
    basic, monitoring, analysis = _required_slots(document)
    _fill_cell(basic.cell(0, 1), fields.name)
    _fill_cell(basic.cell(2, 1), fields.department)
    _fill_cell(basic.cell(1, 2), fields.description)
    date_paragraph = next(p for p in document.paragraphs if p.text.startswith("人工智慧基本資訊"))
    date_run = next(i for i, run in enumerate(date_paragraph.runs) if "填表日期" in run.text)
    date_paragraph.runs[date_run].text = f"填表日期：{date_label(fields.report_date)}"
    for run in date_paragraph.runs[date_run + 1:]:
        date_paragraph._p.remove(run._r)

    for paragraph in document.paragraphs:
        if paragraph.text.startswith(("監測情形", "監測結果分析", "簽核", "覆核/核決")):
            paragraph.paragraph_format.keep_with_next = True
    header = monitoring.rows[0]._tr.get_or_add_trPr()
    if header.find(qn("w:tblHeader")) is None:
        header.append(OxmlElement("w:tblHeader"))
    sample = deepcopy(monitoring.rows[1]._tr)
    sample.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    for element in sample.iter():
        for attr in ("paraId", "textId"):
            element.attrib.pop(qn(f"w14:{attr}"), None)
    for row in list(monitoring.rows)[1:]:
        monitoring._tbl.remove(row._tr)
    for index, result in enumerate(batch.rows, start=1):
        monitoring._tbl.append(deepcopy(sample))
        row = monitoring.rows[-1]
        target, actual = result.values()
        opinion = fields.opinions[index - 1] if index <= len(fields.opinions) else ""
        values = (
            str(index), INDICATORS[result.metric].category, result.title, fields.source,
            fields.monitor_date.isoformat(), fields.frequency, target.replace("≥ ", "≥\u00a0"), actual, result.outcome, opinion,
        )
        for cell, value in zip(row.cells, values):
            _fill_cell(cell, value)

    config = batch.config
    release = INDICATOR_SET.rsplit("_", 1)[1]
    audit = [
        f"監測期間 {fields.period_start.isoformat()} 至 {fields.period_end.isoformat()}",
        f"設定 {config['config_id']} v{config['revision']} · 生成式 P1 {release}",
        f"批次 {batch.batch_id}",
    ]
    if batch.evaluator:
        audit.append(f"評估模型 {batch.evaluator}")
    remarks = "\n".join(line for line in (fields.remarks, *audit) if line)
    analysis.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    analysis.rows[1]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    for cell, value in zip(analysis.rows[1].cells, (fields.overview, fields.goals, fields.risks, remarks)):
        _fill_cell(cell, value)

    settings = document.settings.element
    existing = settings.find(qn("w:updateFields"))
    if existing is None:
        existing = OxmlElement("w:updateFields")
        settings.insert_element_before(existing, "w:compat", "w:docVars", "w:rsids")
    existing.set(qn("w:val"), "true")
    updated_parts = {
        "word/document.xml": document.part.blob,
        "word/settings.xml": serialize_part_xml(settings),
    }
    output = BytesIO()
    # Copy all other package parts unchanged, including the template's logo and header/footer.
    with ZipFile(BytesIO(source)) as original, ZipFile(output, "w") as updated:
        for entry in original.infolist():
            data = updated_parts.get(entry.filename)
            updated.writestr(entry, original.read(entry) if data is None else data)
    return output.getvalue()
