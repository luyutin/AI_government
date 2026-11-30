from copy import deepcopy
import csv
from datetime import date
from fractions import Fraction
from io import BytesIO, StringIO
import itertools
import unittest
from zipfile import ZipFile

from docx import Document
from openpyxl import Workbook, load_workbook

from monitoring_tool.contracts import (
    CONSISTENCY, INDICATOR_SET, INDICATORS, MODES, RAW, ROOT, ContractError, load_config, record_fields, validate_config,
)
from monitoring_tool.evaluation import BatchResult, read_results, run_evaluation
from monitoring_tool.records import Validation, make_demo, make_template, validate_records
from monitoring_tool.report import ReportFields, TEMPLATE, build_report


EXAMPLES = ROOT / "config_examples"
P1 = ROOT / INDICATOR_SET
DEMO = ROOT / "upload_demo" / "LLM 使用紀錄_demo.xlsx"


def example(name: str) -> dict:
    return load_config((EXAMPLES / f"{name}.monitoring.json").read_bytes())


def basic_consistency(transport: str = "xlsx") -> dict:
    config = example("news-summary")
    settings = config["metrics"]["consistency_check"]
    config["metrics"] = {"consistency_check": {**settings, "mode": "basic"}}
    config["record_contract"]["transport"] = transport
    return config


class ContractTests(unittest.TestCase):
    def test_modes_and_required_column_counts(self):
        base = example("all-indicators")
        profiles = set()
        count = 0
        for modes in itertools.product((None, *MODES), repeat=len(INDICATORS)):
            active = {key: {**base["metrics"][key], "mode": mode} for key, mode in zip(INDICATORS, modes) if mode}
            if not active:
                continue
            try:
                config = validate_config({**base, "metrics": active})
            except ContractError:
                continue
            count += 1
            profiles.add(tuple(record_fields(config).items()))
        self.assertEqual(count, 2559)
        self.assertEqual(len(profiles), 22)

    def test_demo_and_template_are_aligned(self):
        config = example("news-summary")
        validated = validate_records(config, {DEMO.name: DEMO.read_bytes()})
        self.assertTrue(validated.runnable)
        self.assertTrue(all(pair == (3, 3) for pair in validated.coverage.values()))
        _, template = make_template(config)
        book = load_workbook(BytesIO(template), read_only=True)
        self.addCleanup(book.close)
        for sheet, columns in record_fields(config, template=True).items():
            self.assertEqual(next(book[sheet].values), columns)

    def test_downloadable_demo_matches_config_and_has_evaluable_data(self):
        full = example("all-indicators")
        precision = deepcopy(full)
        precision["metrics"] = {"context_precision": {**full["metrics"]["context_precision"], "mode": "basic"}}
        for config in (example("news-summary"), full, precision):
            for transport in ("xlsx", "csv", "parquet"):
                with self.subTest(config=config["metrics"].keys(), transport=transport):
                    selected = {**config, "record_contract": {"transport": transport}}
                    files = make_demo(selected)
                    expected = record_fields(selected, template=True)
                    names = ["LLM 使用紀錄_demo.xlsx"] if transport == "xlsx" else [f"{name}.{transport}" for name in expected]
                    self.assertEqual(list(files), names)
                    result = validate_records(selected, files)
                    self.assertTrue(result.runnable)
                    self.assertFalse(result.issues)
                    self.assertEqual({name: table.columns for name, table in result.tables.items()}, expected)
                    self.assertEqual(set(result.coverage), set(selected["metrics"]))
                    self.assertTrue(all(eligible == total == 3 for eligible, total in result.coverage.values()))

    def test_reports_duplicate_or_unmatched_rows_with_location(self):
        config = basic_consistency("csv")
        validated = validate_records(config, {
            "raw_data.csv": b"stem_id,raw_question,prediction\nQ1,Question,Answer\n",
            "consistency_data.csv": b"stem_id,pred_1,pred_2\nQ1,A,B\nQ1,B,A\nQ2,C,D\n",
        })
        errors = [(issue.table, issue.row) for issue in validated.issues if issue.level == "錯誤"]
        self.assertEqual(errors, [(CONSISTENCY, 3), (CONSISTENCY, 4)])
        self.assertFalse(validated.runnable)

    def test_p1_csv_parquet_and_xlsx_have_equivalent_normalized_rows(self):
        config = example("all-indicators")
        src = P1 / "data_example"
        parquet = validate_records(config, {p.name: p.read_bytes() for p in src.glob("*.parquet")})
        config = deepcopy(config)
        config["record_contract"]["transport"] = "csv"
        csv_input = validate_records(config, {p.name: p.read_bytes() for p in src.glob("*.csv")})
        self.assertTrue(parquet.runnable and csv_input.runnable)
        book, memory = Workbook(write_only=True), BytesIO()
        for key, table in csv_input.tables.items():
            sheet = book.create_sheet(key)
            for row in csv.reader(StringIO(table.as_csv())):
                sheet.append(row)
        book.save(memory)
        config["record_contract"]["transport"] = "xlsx"
        xlsx = validate_records(config, {"converted.xlsx": memory.getvalue()})
        self.assertTrue(xlsx.runnable)
        for key in (RAW, CONSISTENCY):
            signature = list(csv_input.tables[key].rows.values())
            self.assertEqual(signature, list(parquet.tables[key].rows.values()))
            self.assertEqual(signature, list(xlsx.tables[key].rows.values()))


class EvaluationAndReportTests(unittest.TestCase):
    def test_p1_basic_run_with_exact_text_and_no_scores(self):
        config = basic_consistency("csv")
        validated = validate_records(config, {
            "raw_data.csv": b"stem_id,raw_question,prediction\n001,001,answer1\n1,1,answer2\n2,2,answer3\n",
            "consistency_data.csv": b"stem_id,raw_question,pred_1,pred_2\n001,001,NA,NA\n1,1,1,001\n",
        })
        batch = run_evaluation(config, validated)
        self.assertTrue(batch.complete, batch.engine_message)
        row = batch.rows[0]
        self.assertEqual((row.actual, row.valid, row.passed, row.excluded), (Fraction(1, 2), 2, 1, 1))

    def test_p1_output_and_word_package(self):
        config = example("all-indicators")
        data = P1 / "output" / "20261116_110205"
        checked = Validation(dir_groups={"age": {"20歲", "50歲"}})
        rows = read_results(data, config, checked, engine_ok=True)
        self.assertEqual([row.actual for row in rows], [
            Fraction(36, 38), Fraction(1, 38), Fraction(19, 38), Fraction(0, 16), Fraction(13, 15), Fraction(715, 1000),
        ])
        self.assertEqual(rows[3].outcome, "未達標")
        self.assertEqual(rows[-1].group_samples, (10, 10))
        today = date(2026, 11, 27)
        fields = ReportFields("新聞查詢與摘要", "測試用專案說明", "測試單位", today, "本期使用紀錄", today, "每月", today, today)
        batch = BatchResult(config, "test-batch", rows, True)
        report = build_report(batch, fields)
        with ZipFile(TEMPLATE) as original, ZipFile(BytesIO(report)) as exported:
            self.assertEqual(original.namelist(), exported.namelist())
            for part in original.namelist():
                if part not in {"word/document.xml", "word/settings.xml"}:
                    self.assertEqual(original.read(part), exported.read(part), part)
        doc = Document(BytesIO(report))
        self.assertEqual(doc.tables[0].cell(0, 1).text, fields.name)
        self.assertEqual(len(doc.tables[1].rows), 7)
        self.assertEqual(doc.tables[1].cell(4, 7).text, "0.00%")
        self.assertEqual(doc.tables[1].cell(6, 7).text, "71.50%")
        self.assertIn("test-batch", doc.tables[2].cell(1, 3).text)
        rows[-1].actual = None
        self.assertFalse(batch.complete)
        self.assertEqual(rows[-1].outcome, "無法評估")
        with self.assertRaises(ValueError):
            build_report(batch, fields)


if __name__ == "__main__":
    unittest.main()
