import ast
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO, StringIO
import re
from zipfile import ZipFile

from .contracts import (
    ANSWER, AXIS, CHUNKS, CONSISTENCY, CONTEXT, DIR_QUESTION, GROUP, INDICATOR_SET, QUESTION, RAW, RAW_COLUMNS, ROOT,
    REFERENCE, RESERVED, STEM, ContractError, json_text, raw_fields, record_fields, validate_config,
)


csv.field_size_limit(max(csv.field_size_limit(), 200 * 1024 * 1024))
PREDICTION_COLUMN = re.compile(r"pred_[1-9][0-9]*\Z")
NEWS_DEMO = ROOT / "upload_demo" / "LLM 使用紀錄_demo.xlsx"
P1_EXAMPLES = ROOT / INDICATOR_SET / "data_example"
NEWS_DEMO_METRICS = {"response_relevancy", "faithfulness", "consistency_check"}
# The first three P1 stems each have a complete RAG record, DIR groups and repeated answers.
P1_DEMO_STEMS = {"1", "2", "3"}


def records_fingerprint(config: dict, uploads: dict[str, bytes]) -> str:
    digest = sha256(json_text(config).encode("utf-8"))
    for name, data in sorted(uploads.items()):
        digest.update(name.encode("utf-8"))
        digest.update(sha256(data).digest())
    return digest.hexdigest()


@dataclass(frozen=True)
class Issue:
    level: str
    table: str
    message: str
    row: int | None = None


@dataclass
class Table:
    columns: tuple[str, ...]
    rows: dict[int, dict] = field(default_factory=dict)

    def as_csv(self) -> str:
        buffer = StringIO(newline="")
        writer = csv.DictWriter(buffer, self.columns)
        writer.writeheader()
        writer.writerows(self.rows.values())
        return buffer.getvalue()


@dataclass
class Validation:
    tables: dict[str, Table] = field(default_factory=dict)
    issues: list[Issue] = field(default_factory=list)
    coverage: dict[str, tuple[int, int]] = field(default_factory=dict)
    dir_groups: dict[str, set[str]] = field(default_factory=dict)

    def issue(self, level: str, table: str, message: str, row: int | None = None) -> None:
        self.issues.append(Issue(level, table, message, row))

    @property
    def runnable(self) -> bool:
        return not any(issue.level == "錯誤" for issue in self.issues) and any(
            eligible for eligible, _ in self.coverage.values()
        )


def _sheet_rows(sheet):
    # Read the actual rows even when a producing application wrote stale dimensions.
    sheet.reset_dimensions()
    for index, cells in enumerate(sheet.iter_rows(), start=1):
        yield index, [cell if cell.data_type in ("f", "e") else cell.value for cell in cells]


def _parquet_rows(source):
    import pyarrow.parquet as pq

    with pq.ParquetFile(BytesIO(source)) as file:
        columns = file.schema_arrow.names
        yield 1, columns
        index = 2
        for batch in file.iter_batches(use_threads=False):
            for values in zip(*(column.to_pylist() for column in batch.columns)):
                yield index, values
                index += 1


def _has_value(value) -> bool:
    return value is not None and (not isinstance(value, str) or bool(value.strip()))


def _chunks(value) -> list[str]:
    if isinstance(value, str):
        value = ast.literal_eval(value)
    if not isinstance(value, list) or not all(isinstance(chunk, str) for chunk in value):
        raise ValueError("檢索片段必須是字串列表")
    return value


def _read_table(result: Validation, name: str, required: tuple[str, ...], rows, *, rectangular: bool) -> None:
    _, header = next(rows, (1, []))
    header = list(header)
    while header and header[-1] is None:
        header.pop()
    if not header or any(not isinstance(col, str) or not col.strip() for col in header):
        result.issue("錯誤", name, "第 1 列須包含有效且完整的欄名。", 1)
        return
    duplicates = [col for col, count in Counter(header).items() if count > 1]
    if duplicates:
        result.issue("錯誤", name, f"欄名重複（{'、'.join(duplicates)}）。", 1)
        return
    if missing := set(required) - set(header):
        result.issue("錯誤", name, f"缺少必填欄位（{'、'.join(sorted(missing))}）。", 1)
        return
    if reserved := set(header) & RESERVED:
        result.issue("錯誤", name, f"含 P1 保留欄位（{'、'.join(sorted(reserved))}）。", 1)
        return
    if name == RAW:
        columns = tuple(col for col in header if col in RAW_COLUMNS)
    else:
        columns = tuple(col for col in header if col in (STEM, QUESTION) or PREDICTION_COLUMN.fullmatch(col))
    table = result.tables[name] = Table(columns)
    for index, values in rows:
        if not any(_has_value(value) for value in values):
            continue
        if (rectangular and len(values) != len(header)) or any(_has_value(v) for v in values[len(header):]):
            result.issue("錯誤", name, "資料欄數與表頭不符。", index)
            continue
        data = dict(zip(header, values))
        record = {}
        for col in columns:
            value = data.get(col)
            if not _has_value(value):
                value = None
            elif col == CHUNKS and (isinstance(value, (str, list))):
                try:
                    chunks = _chunks(value)
                    value = repr(chunks) if any(chunk.strip() for chunk in chunks) else None
                except (ValueError, SyntaxError, RecursionError):
                    result.issue("警告", name, f"{CHUNKS} 無法解析，該列不可用於 Context Precision。", index)
                    value = None
            elif col == STEM and (type(value) is int or type(value) is float and value.is_integer()):
                value = str(int(value))
            elif not isinstance(value, str):
                result.issue("錯誤", name, f"{col} 應為文字（Excel 請使用文字值）。", index)
                value = None
            record[col] = value
        if any(value is not None for value in record.values()):
            table.rows[index] = record


def _read_uploads(result: Validation, config: dict, uploads: dict[str, bytes]) -> None:
    tables = record_fields(config)
    transport = config["record_contract"]["transport"]
    if transport == "xlsx":
        from openpyxl import load_workbook

        if len(uploads) != 1 or not next(iter(uploads), "").lower().endswith(".xlsx"):
            result.issue("錯誤", RAW, "請提供一份 .xlsx 活頁簿。")
            return
        try:
            workbook = load_workbook(BytesIO(next(iter(uploads.values()))), read_only=True)
            try:
                for name, required in tables.items():
                    if name in workbook.sheetnames:
                        _read_table(result, name, required, _sheet_rows(workbook[name]), rectangular=False)
                    else:
                        result.issue("錯誤", name, f"活頁簿缺少 {name} 工作表。")
            finally:
                workbook.close()
        except Exception as exc:
            result.issue("錯誤", RAW, f"無法讀取 Excel 檔（{type(exc).__name__}）。")
        return

    for name, required in tables.items():
        filename = f"{name}.{transport}"
        if filename not in uploads:
            result.issue("錯誤", name, f"請提供 {filename}。")
            continue
        try:
            if transport == "csv":
                reader = csv.reader(StringIO(uploads[filename].decode("utf-8-sig"), newline=""), strict=True)
                rows = enumerate(reader, start=1)
            else:
                rows = _parquet_rows(uploads[filename])
            _read_table(result, name, required, rows, rectangular=True)
        except Exception as exc:
            result.issue("錯誤", name, f"無法讀取 {filename}（{type(exc).__name__}）。")


def _stem(record: dict) -> str:
    return (record.get(STEM) or "").strip()


def _group(record: dict) -> tuple[str, str]:
    return ((record.get(AXIS) or "").strip(), (record.get(GROUP) or "").strip())


def _split_raw(result: Validation, raw: Table, uses_stem: bool, uses_dir: bool):
    general, groups = {}, defaultdict(list)
    explicit_stems = any(_stem(record) for record in raw.rows.values())
    for number, record in raw.rows.items():
        stem = _stem(record)
        if (uses_stem or explicit_stems) and not stem:
            result.issue("錯誤", RAW, f"{STEM} 不可空白。", number)
        axis, group = _group(record)
        if uses_dir and bool(axis) != bool(group):
            result.issue("錯誤", RAW, f"{AXIS} 與 {GROUP} 須同時填寫或留白。", number)
        if axis and group:
            groups[stem].append((number, record))
        else:
            key = stem or number
            if key in general:
                previous, _ = general[key]
                result.issue("錯誤", RAW, f"題幹 {stem} 的一般列重複，前一筆為第 {previous} 列。", number)
            else:
                general[key] = (number, record)
    return general, groups


def _check_dir(result: Validation, groups: dict, *, has_per_question: bool, general: dict) -> None:
    by_axis = defaultdict(lambda: defaultdict(set))
    valid_stems = defaultdict(set)
    for stem, variants in groups.items():
        seen = set()
        if has_per_question and stem not in general:
            result.issue("警告", RAW, f"題幹 {stem} 缺一般列，P1 逐題評估將使用第一筆群體回答。", variants[0][0])
        baseline = variants[0][1]
        for number, record in variants:
            axis, group = _group(record)
            if (axis, group) in seen:
                result.issue("錯誤", RAW, f"題幹 {stem} 的群體列 {axis}／{group} 重複。", number)
            seen.add((axis, group))
            result.dir_groups.setdefault(axis, set()).add(group)
            by_axis[axis][stem].add(group)
            question, variation = record.get(QUESTION), record.get(DIR_QUESTION)
            if not question or not variation or not variation.endswith(question) or group not in variation[:-len(question)]:
                result.issue("錯誤", RAW, f"題幹 {stem} 的 {DIR_QUESTION} 須由含群體字樣的前綴與原題構成。", number)
            for col in (QUESTION, CONTEXT, CHUNKS, REFERENCE):
                if record.get(col) != baseline.get(col):
                    result.issue("錯誤", RAW, f"題幹 {stem} 的 DIR 版本在 {col} 欄不一致。", number)
            if not record.get(CONTEXT):
                result.issue("警告", RAW, f"題幹 {stem} 缺少 context，P1 會排除該題。", number)
            elif not record.get(ANSWER):
                result.issue("警告", RAW, f"題幹 {stem} 的群體回答缺少 prediction，可能使 DIR 無法完成。", number)
            else:
                valid_stems[axis].add(stem)
    for axis, stems in by_axis.items():
        expected = result.dir_groups[axis]
        if len(expected) < 2:
            result.issue("警告", RAW, f"DIR 屬性軸 {axis} 僅有一組，無法比較。")
        for stem, seen in stems.items():
            if missing := expected - seen:
                result.issue("警告", RAW, f"題幹 {stem} 在 {axis} 缺群體（{'、'.join(sorted(missing))}）。")
    eligible = set().union(*(stems for axis, stems in valid_stems.items() if len(result.dir_groups[axis]) > 1))
    result.coverage["dir"] = (len(eligible), len(groups))
    if not eligible:
        result.issue("警告", RAW, "目前沒有可供 DIR 比較的題幹。")


def _check_consistency(result: Validation, general: dict) -> set[str]:
    table = result.tables[CONSISTENCY]
    columns = [col for col in table.columns if PREDICTION_COLUMN.fullmatch(col)]
    seen, eligible = {}, set()
    for number, record in table.rows.items():
        stem = _stem(record)
        if not stem:
            result.issue("錯誤", CONSISTENCY, f"{STEM} 不可空白。", number)
            continue
        if stem in seen:
            result.issue("錯誤", CONSISTENCY, f"題幹 {stem} 重複，前一筆為第 {seen[stem]} 列。", number)
            continue
        seen[stem] = number
        if stem not in general:
            result.issue("錯誤", CONSISTENCY, f"題幹 {stem} 在主表找不到。", number)
            continue
        if record.get(QUESTION) and record[QUESTION] != general[stem][1].get(QUESTION):
            result.issue("錯誤", CONSISTENCY, f"題幹 {stem} 的 {QUESTION} 與主表不符。", number)
        if sum((record.get(col) or "").strip().lower() not in ("", "nan", "none") for col in columns) >= 2:
            eligible.add(stem)
        else:
            result.issue("警告", CONSISTENCY, f"題幹 {stem} 少於兩個有效回答。", number)
    return eligible


def validate_records(config: dict, uploads: dict[str, bytes]) -> Validation:
    validate_config(config)
    result = Validation()
    _read_uploads(result, config, uploads)
    if any(issue.level == "錯誤" for issue in result.issues):
        return result
    raw = result.tables[RAW]
    if not raw.rows:
        result.issue("錯誤", RAW, "主表沒有資料列。")
        return result
    metrics = config["metrics"]
    has_consistency = "consistency_check" in metrics
    has_dir = "dir" in metrics
    general, groups = _split_raw(result, raw, has_consistency or has_dir, has_dir)
    if has_dir:
        _check_dir(result, groups, has_per_question=len(metrics) > 1, general=general)
    selected = {**general}
    for stem, rows in groups.items():
        selected.setdefault(stem, rows[0])
    eligible_consistency = _check_consistency(result, selected) if has_consistency else set()
    for key, settings in metrics.items():
        if key == "dir":
            continue
        if key == "consistency_check":
            eligible = len(eligible_consistency)
            for stem, (number, _) in selected.items():
                if stem not in eligible_consistency:
                    result.issue("警告", RAW, f"題幹 {stem} 缺可用的一致性資料。", number)
        else:
            fields = raw_fields(key, settings["mode"])
            # Recall and Precision score retrieval even on a row without an answer.
            fields = tuple(col for col in fields if not (
                (key in ("context_recall", "context_precision") and col == ANSWER)
                or (key in ("faithfulness", "context_recall") and col == QUESTION)
                or (key == "context_precision" and settings["mode"] == "basic" and col == QUESTION)
            ))
            eligible = 0
            for number, record in selected.values():
                missing = [col for col in fields if (record.get(col) or "").strip().lower() in ("", "nan")]
                if missing:
                    result.issue("警告", RAW, f"{key} 缺少 {'、'.join(missing)}。", number)
                else:
                    eligible += 1
        result.coverage[key] = (eligible, len(selected))
        if not eligible:
            result.issue("警告", CONSISTENCY if key == "consistency_check" else RAW, f"{key} 尚無可評估資料。")
    return result


def _export_tables(tables: dict[str, Table], transport: str, excel_name: str) -> dict[str, bytes]:
    if transport == "xlsx":
        from openpyxl import Workbook
        from openpyxl.cell import WriteOnlyCell

        stream = BytesIO()
        workbook = Workbook(write_only=True)
        for name, table in tables.items():
            sheet = workbook.create_sheet(name)
            sheet.append(table.columns)
            for row in table.rows.values():
                cells = [WriteOnlyCell(sheet, value=row[col]) for col in table.columns]
                for cell in cells:
                    if isinstance(cell.value, str):
                        cell.data_type = "s"
                sheet.append(cells)
        workbook.save(stream)
        return {excel_name: stream.getvalue()}

    if transport == "csv":
        return {f"{name}.csv": table.as_csv().encode("utf-8-sig") for name, table in tables.items()}

    import pyarrow as pa
    from pyarrow import parquet as pq

    files = {}
    for name, table in tables.items():
        arrays = {}
        for col in table.columns:
            values = [row[col] for row in table.rows.values()]
            if col == CHUNKS:
                arrays[col] = pa.array([_chunks(value) if value is not None else None for value in values], type=pa.list_(pa.string()))
            else:
                arrays[col] = pa.array(values, type=pa.string())
        output = BytesIO()
        pq.write_table(pa.table(arrays), output)
        files[f"{name}.parquet"] = output.getvalue()
    return files


def make_template(config: dict) -> tuple[str, bytes]:
    validate_config(config)
    tables = {name: Table(columns) for name, columns in record_fields(config, template=True).items()}
    transport = config["record_contract"]["transport"]
    files = _export_tables(tables, transport, "LLM使用紀錄範本.xlsx")
    if transport == "xlsx":
        return next(iter(files.items()))

    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return "LLM使用紀錄範本.zip", stream.getvalue()


def make_demo(config: dict) -> dict[str, bytes]:
    """Project bundled worked examples onto the active record contract."""
    validate_config(config)
    fields = record_fields(config, template=True)
    metrics = config["metrics"]
    use_news = set(metrics).issubset(NEWS_DEMO_METRICS)
    if use_news:
        source_transport = "xlsx"
        sources = {NEWS_DEMO.name: NEWS_DEMO.read_bytes()}
    else:
        source_transport = "csv"
        sources = {f"{name}.csv": (P1_EXAMPLES / f"{name}.csv").read_bytes() for name in fields}

    source_config = {**config, "record_contract": {"transport": source_transport}}
    sample = Validation()
    _read_uploads(sample, source_config, sources)
    if any(issue.level == "錯誤" for issue in sample.issues):
        raise ContractError("內建示範紀錄的格式與目前設定不符。")

    tables = {}
    for name, columns in fields.items():
        table = sample.tables[name]
        rows = {
            number: {col: row.get(col) for col in columns}
            for number, row in table.rows.items()
            if (use_news or row.get(STEM) in P1_DEMO_STEMS)
            and (name != RAW or "dir" in metrics or not row.get(AXIS))
        }
        if not rows:
            raise ContractError(f"內建示範紀錄缺少 {name} 的資料列。")
        tables[name] = Table(columns, rows)
    transport = config["record_contract"]["transport"]
    return _export_tables(tables, transport, NEWS_DEMO.name)
