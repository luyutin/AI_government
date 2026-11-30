from dataclasses import dataclass
from decimal import Decimal
import json
from pathlib import Path

from jsonschema import Draft202012Validator


ROOT = Path(__file__).resolve().parent.parent
SCHEMA = json.loads(Path(__file__).with_name("monitoring.schema.json").read_text(encoding="utf-8"))
SCHEMA_VERSION = SCHEMA["properties"]["schema_version"]["const"]
INDICATOR_SET = SCHEMA["properties"]["indicator_set"]["const"]
TRANSPORTS = tuple(SCHEMA["properties"]["record_contract"]["properties"]["transport"]["enum"])
MODES = tuple(SCHEMA["$defs"]["mode"]["enum"])
RAW = "raw_data"
CONSISTENCY = "consistency_data"
STEM = "stem_id"
QUESTION = "raw_question"
ANSWER = "prediction"
CONTEXT = "context"
CHUNKS = "context_chunks"
REFERENCE = "ground_truth"
AXIS = "group_type"
GROUP = "dir_group"
DIR_QUESTION = "dir_question"
RAW_COLUMNS = (STEM, AXIS, GROUP, QUESTION, DIR_QUESTION, REFERENCE, ANSWER, CONTEXT, CHUNKS)
RESERVED = frozenset({
    "question", "manual_relevancy_score", "supported_claims", "total_claims", "relevance_ranking",
    "recalled_facts", "total_facts", "consistency_score", "llm_call_failed", "score_evidence", "source_row",
})


@dataclass(frozen=True)
class Indicator:
    label: str
    category: str
    fields: tuple[str, ...]

    def required_fields(self, mode: str) -> tuple[str, ...]:
        if self.fields == (CHUNKS,) and mode == "basic":
            return (CHUNKS, REFERENCE)
        return self.fields


INDICATORS = {
    "response_relevancy": Indicator("Response Relevancy", "系統穩健性", ()),
    "faithfulness": Indicator("RAG Response Faithfulness", "系統穩健性", (CONTEXT,)),
    "context_precision": Indicator("Context Precision", "系統穩健性", (CHUNKS,)),
    "context_recall": Indicator("RAG Context Recall", "系統穩健性", (REFERENCE, CONTEXT)),
    "consistency_check": Indicator("Consistency Check", "系統穩健性", (STEM,)),
    "dir": Indicator("Disparate Impact Ratio (DIR)", "公平性", (STEM, AXIS, GROUP, DIR_QUESTION, CONTEXT)),
}


class ContractError(ValueError):
    pass


def json_text(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def percent_to_ratio(value: float) -> float:
    return float(Decimal(str(value)) / 100)


def build_config(project_id: str, config_id: str, revision: int, transport: str, metrics: dict) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "config_id": config_id.strip(),
        "revision": revision,
        "project_id": project_id.strip(),
        "indicator_set": INDICATOR_SET,
        "record_contract": {"transport": transport},
        "metrics": metrics,
    }


def validate_config(config: dict) -> dict:
    errors = sorted(Draft202012Validator(SCHEMA).iter_errors(config), key=lambda error: list(error.path))
    if errors:
        messages = []
        for error in errors:
            location = ".".join(map(str, error.path)) or "設定檔"
            if "allOf" in error.schema_path:
                messages.append("metrics.faithfulness 與 metrics.dir 同時啟用時，評估模式必須相同。")
            else:
                messages.append(f"{location} · {error.message}")
        raise ContractError("\n".join(dict.fromkeys(messages)))
    try:
        json_text(config)
    except ValueError as exc:
        raise ContractError("門檻與目標必須是有限數值。") from exc
    return config


def load_config(data: bytes) -> dict:
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ContractError(f"設定檔含重複 JSON 鍵 {key}。")
            result[key] = value
        return result

    try:
        config = json.loads(data.decode("utf-8-sig"), object_pairs_hook=unique_keys)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ContractError("設定檔須為 UTF-8 編碼且符合 JSON 語法。") from exc
    return validate_config(config)


def raw_fields(metric: str, mode: str) -> tuple[str, ...]:
    return (QUESTION, ANSWER, *INDICATORS[metric].required_fields(mode))


def record_fields(config: dict, *, template: bool = False) -> dict[str, tuple[str, ...]]:
    metrics = config["metrics"]
    required = {field for key, setting in metrics.items() for field in raw_fields(key, setting["mode"])}
    tables = {RAW: tuple(field for field in RAW_COLUMNS if field in required)}
    if "consistency_check" in metrics:
        tables[CONSISTENCY] = (
            (STEM, QUESTION, "pred_1", "pred_2", "pred_3", "pred_4", "pred_5")
            if template else (STEM, "pred_1", "pred_2")
        )
    return tables
