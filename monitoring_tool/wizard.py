from dataclasses import dataclass

from .contracts import ANSWER, CHUNKS, CONTEXT, QUESTION, REFERENCE, raw_fields


@dataclass(frozen=True)
class Guidance:
    name: str
    question: str
    explanation: str


GUIDANCE = {
    "response_relevancy": Guidance("回答切題性", "回答有沒有切中問題？", "評估回答是否回應使用者問的事情。"),
    "faithfulness": Guidance("回答忠實度", "回答裡的說法有沒有來源支持？", "檢查回答中的陳述是否得到參考內容支持。"),
    "context_precision": Guidance("檢索排序", "搜到的有用片段有沒有排在前面？", "依實際檢索順序判斷有用片段的排序。"),
    "context_recall": Guidance("檢索涵蓋度", "搜到的內容有沒有涵蓋應回答的重點？", "以標準答案中的事實檢查參考內容是否足夠。"),
    "consistency_check": Guidance("回答一致性", "同一題多問幾次，結論是否一致？", "比較同一題在相同條件下的多次回答，每題至少兩筆有效回答。"),
    "dir": Guidance("群體公平性 DIR", "不同群體問同一題，回答品質有沒有落差？", "同題與參考內容維持一致，只改變群體條件，比較各組回答忠實度。"),
}

SCENARIOS = {
    "新聞查詢與摘要": ("response_relevancy", "faithfulness"),
    "AI 案例整理": ("response_relevancy", "faithfulness"),
    "知識庫問答": ("response_relevancy", "faithfulness", "context_precision"),
    "一般問答": ("response_relevancy",),
    "其他生成式應用": (),
}

DATA_OPTIONS = {
    "qa": "原始問題與模型實際回答",
    "context": "模型生成回答時實際使用的完整參考內容",
    "chunks": "依檢索順序保存的資料片段",
    "reference": "人工確認的標準答案",
    "repeats": "相同題目、相同條件下的多次回答",
    "group_cases": "相同題目與參考內容、只改變群體身分的對照回答",
}

_FIELD_DATA = {QUESTION: "qa", ANSWER: "qa", CONTEXT: "context", CHUNKS: "chunks", REFERENCE: "reference"}
_TEST_DATA = {"consistency_check": "repeats", "dir": "group_cases"}

RESOURCES = {
    "llm": "已核可的評分用 LLM 端點",
    "bge": "BGE-M3 語意比對模型",
    "nli": "NLI 自然語言推論模型",
    "cross_encoder": "Cross-Encoder 相關性模型",
}

_NLP_MODELS = {
    "response_relevancy": "cross_encoder",
    "context_precision": "cross_encoder",
    "faithfulness": "nli",
    "context_recall": "nli",
    "dir": "nli",
    "consistency_check": "bge",
}

MODE_LABELS = {"llm": "LLM 查核", "nlp": "NLP 模型", "basic": "Basic 基本方法"}
MODE_PRIORITY = tuple(MODE_LABELS)
TARGET_SAMPLE_COUNT = 20


def required_data(metric: str, mode: str) -> tuple[str, ...]:
    data = dict.fromkeys(_FIELD_DATA[field] for field in raw_fields(metric, mode) if field in _FIELD_DATA)
    if metric in _TEST_DATA:
        data[_TEST_DATA[metric]] = None
    return tuple(data)


def required_resource(metric: str, mode: str) -> str | None:
    if mode == "llm":
        return "llm"
    if mode == "nlp":
        return _NLP_MODELS[metric]
    return None if metric == "consistency_check" else "bge"


def recommend_mode(metrics: tuple[str, ...], data: set[str], resources: set[str]) -> str:
    available = [
        mode for mode in MODE_PRIORITY
        if all(required_resource(metric, mode) in resources | {None} for metric in metrics)
    ]
    for mode in available:
        if all(data.issuperset(required_data(metric, mode)) for metric in metrics):
            return mode
    return available[0] if available else "llm"


def mode_explanation(metric: str, mode: str) -> str:
    if metric == "consistency_check":
        return {
            "llm": "由評分用 LLM 比較多次回答的核心資訊與結論。",
            "nlp": "用 BGE-M3 比較多次回答的語意相似度。",
            "basic": "以回答文字是否相同來判定一致性，可直接在本機試算。",
        }[mode]
    if mode == "llm":
        return "由評分用 LLM 查核，P1 手冊建議作為正式評測方式。"
    if mode == "basic":
        return "使用 BGE-M3 做語意比對。"
    if _NLP_MODELS[metric] == "cross_encoder":
        return "使用 Cross-Encoder 判斷問題與回答或檢索片段的相關性。"
    return "使用 NLI 模型判斷參考內容是否支持個別陳述。"
