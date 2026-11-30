from collections import defaultdict
from contextlib import contextmanager
import csv
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from dotenv import dotenv_values

from .contracts import INDICATORS, ROOT, ContractError, json_text, validate_config
from .records import Validation


@dataclass
class ResultRow:
    metric: str
    mode: str
    target: Fraction
    actual: Fraction | None = None
    threshold: float | None = None
    valid: int | None = None
    passed: int | None = None
    excluded: int | None = None
    reasons: dict[str, int] = field(default_factory=dict)
    note: str = ""
    axis: str = ""
    groups: tuple[str, ...] = ()
    group_samples: tuple[int, ...] = ()

    @property
    def title(self) -> str:
        name = INDICATORS[self.metric].label
        if self.axis:
            return f"DIR（{self.axis}：{'／'.join(self.groups)}）"
        return name

    @property
    def outcome(self) -> str:
        if self.actual is None:
            return "無法評估"
        return "達標" if self.actual >= self.target else "未達標"

    def values(self) -> tuple[str, str]:
        if self.actual is None:
            return f"≥ {format_percent(self.target)}", "—"
        for places in (2, 4, 6):
            target = format_percent(self.target, places)
            actual = format_percent(self.actual, places)
            if target != actual or self.target == self.actual:
                return f"≥ {target}", actual
        return f"≥ {target}", f"約 {actual}"


@dataclass
class BatchResult:
    config: dict
    batch_id: str
    rows: list[ResultRow]
    engine_ok: bool
    engine_message: str = ""
    evaluator: str = ""

    @property
    def complete(self) -> bool:
        return self.engine_ok and bool(self.rows) and all(row.actual is not None for row in self.rows)


@dataclass(frozen=True)
class PilotScore:
    stem_id: str
    question: str
    score: Decimal | None
    reason: str


def format_percent(value: Fraction | float, places: int = 2) -> str:
    fraction = Fraction(str(value)) if isinstance(value, float) else Fraction(value)
    return f"{Decimal(fraction.numerator) / Decimal(fraction.denominator):.{places}%}"


def _read_json(path: Path):
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    return None


def _dir_results(output: Path, settings: dict, expected: dict[str, set[str]], fallback: str) -> list[ResultRow]:
    data = _read_json(output / "dir_output.json") or {}
    stems = defaultdict(set)
    for detail in data.get("dir_detail", []):
        stems[(str(detail["group_type"]).strip(), str(detail["dir_group"]).strip())].add(detail["stem_id"])
    pairs = {}
    for pair in data.get("dir_report", []):
        axis = str(pair["group_type"]).strip()
        groups = tuple(sorted(str(pair[key]).strip() for key in ("group_1", "group_2")))
        pairs[axis, groups] = pair

    target = Fraction(str(settings["target"]["value"]))
    rows = []
    for axis in sorted(expected):
        names = sorted(expected[axis])
        for groups in list(combinations(names, 2)) or [tuple(names)]:
            pair = pairs.get((axis, groups))
            actual = Fraction(pair["dir"]) if pair and pair["dir"] is not None else None
            note = ""
            if actual is None:
                if len(groups) < 2:
                    note = "此屬性軸僅有一組，無法比較。"
                elif pair and pair["group_faith_1"] == 0 and pair["group_faith_2"] == 0:
                    note = "兩組忠實度皆為零，比值無定義。"
                else:
                    note = fallback or "群體配對缺有效題幹，或 DIR 評估未完成。"
            rows.append(ResultRow(
                "dir", settings["mode"], target, actual, note=note, axis=axis, groups=groups,
                group_samples=tuple(len(stems[axis, group]) for group in groups),
            ))
    return rows or [ResultRow("dir", settings["mode"], target, note=fallback or "沒有可比較的 DIR 群體。")]


def read_results(output: Path, config: dict, validation: Validation, *, engine_ok: bool, message: str = "") -> list[ResultRow]:
    rows = []
    for key in INDICATORS:
        if key not in config["metrics"]:
            continue
        settings = config["metrics"][key]
        if key == "dir":
            rows.extend(_dir_results(output, settings, validation.dir_groups, message))
            continue
        data = _read_json(output / f"{key}.json") or {}
        counts = data.get("details", {})
        supplementary = data.get("supplementary", {})
        valid = counts.get("n_valid")
        passed = counts.get("n_passed")
        actual = Fraction(passed, valid) if valid else None
        note = ""
        if actual is None:
            note = supplementary.get("note") or message or "P1 未傳回有效分數。"
            if engine_ok and data and not valid:
                note = "沒有有效樣本。"
        rows.append(ResultRow(
            key, settings["mode"], Fraction(str(settings["target"]["value"])), actual,
            threshold=settings["threshold"], valid=valid, passed=passed,
            excluded=supplementary.get("n_excluded"), reasons=supplementary.get("excluded_reasons", {}), note=note,
        ))
    return rows


def _batch_message(work: Path, code: int, status: dict) -> str:
    if not code:
        return ""
    if status.get("error"):
        return status["error"]
    with (work / "engine.log").open(encoding="utf-8", errors="replace") as log:
        for line in log:
            if "[連線錯誤]" in line:
                return "評估模型端點連線失敗，請檢查端點、部署名稱及憑證。"
            if "[模型錯誤]" in line or "ModuleNotFoundError" in line:
                return "本次需要的 P1 套件或評估模型無法載入，請檢查部署環境。"
    return "P1 評估未全部完成。請查閱各項結果與匯入檢查。"


@contextmanager
def _run_p1(config: dict, validation: Validation):
    validate_config(config)
    if not validation.runnable:
        raise ContractError("請先修正使用紀錄的錯誤，並確認至少一項指標可評估。")
    base = os.environ.get("AI_MONITOR_DATA_DIR", "").strip()
    base = base or dotenv_values(ROOT / ".env", encoding="utf-8-sig").get("AI_MONITOR_DATA_DIR")
    if base:
        base = ROOT / Path(base).expanduser()
        base.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="ai-monitor-", dir=base) as path:
        work = Path(path).resolve()
        (work / "monitoring.json").write_text(json_text(config), encoding="utf-8")
        for name, table in validation.tables.items():
            (work / f"{name}.csv").write_text(table.as_csv(), encoding="utf-8", newline="")
        env = {**os.environ, "TMPDIR": str(work), "TEMP": str(work), "TMP": str(work)}
        with (work / "engine.log").open("wb") as log:
            process = subprocess.run(
                [sys.executable, "-m", "monitoring_tool.p1_worker", str(work)],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=False,
            )
        status = _read_json(work / "status.json") or {}
        message = _batch_message(work, process.returncode, status)
        evaluator = "／".join(str(status[key]) for key in ("provider", "model") if status.get(key))
        yield work / "output", process.returncode == 0, message, evaluator


def run_evaluation(config: dict, validation: Validation) -> BatchResult:
    with _run_p1(config, validation) as (output, success, message, evaluator):
        rows = read_results(output, config, validation, engine_ok=success, message=message)
    return BatchResult(config, uuid4().hex, rows, success, message, evaluator)


def run_threshold_pilot(config: dict, validation: Validation) -> tuple[list[PilotScore], str]:
    metrics = config["metrics"]
    if len(metrics) != 1 or "dir" in metrics:
        raise ContractError("逐題門檻試算一次可選一項逐題指標。")
    label = INDICATORS[next(iter(metrics))].label
    scores = []
    with _run_p1(config, validation) as (output, _, message, _):
        report = output / "output_report.csv"
        if report.is_file():
            with report.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    score = Decimal(row.get(label) or "NaN")
                    scores.append(PilotScore(
                        row.get("stem_id", ""), row.get("question", ""),
                        score if score.is_finite() else None, row.get(f"{label} 狀態", ""),
                    ))
    return scores, message
