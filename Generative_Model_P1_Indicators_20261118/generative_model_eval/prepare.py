"""
generative_model_eval.prepare — 模型預處理

【需求來源】data/DATA_README.md §5.2 引擎模組職責、§5.3 系統保留欄位清單
【功能】依 metrics_config 呼叫 NLP / LLM 模型，計算各指標所需的中間特徵
【輸入】評測輸入 CSV（已攤平為含 question 欄的引擎格式）
【輸出】預處理 CSV，在原欄位上追加中間欄位（欄位清單見 data/DATA_README.md §5.3）
【LLM 後端】支援 vllm（OpenAI 兼容格式）與 azure（Azure OpenAI）
【設計紀錄】措辭與演算法的實測、沿革見 _INTERNAL_DOCS_20260810/PREPARE_DESIGN_NOTES_20261020.md，
            文中以「設計紀錄 §N」引用
【約束】本模組只依賴 common 與 input_schema，不得依賴 metrics——
        DIR 的逐列 claim 計數（需要 EvaluationOrchestrator）已移至 dir_claims.py，
        兩者分開後本模組與 metrics 之間才不會形成循環匯入
"""

import ast
import json
import logging
import os
import re
from collections import Counter
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

from .common import (
    DIR_METRIC_KEY,
    MetricError,
    _read_csv,
    is_blank_cell,
    row_labels,
    split_sentences,
    valid_consistency_answers,
)
from .input_schema import align_consistency, read_input_table

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

DEFAULT_LLM_PROVIDER = "vllm"

# ── LLM 後端預設設定 ──────────────────────────────────────────────────────────
# 【約束】兩個 provider 的連線參數結構不同，不可合併成同一組欄位：
#     vllm  — base_url + model。實際連到哪個服務一律由 base_url 決定，
#             因此 ollama / LM Studio / TGI 等 OpenAI 兼容端點都填 vllm
#     azure — azure_endpoint + api_version + model。Azure 的路由資訊寫在
#             端點與 API 版本裡，沒有 base_url 這個概念
# 【維護警告】azure 的四個欄位刻意留空字串而非填假值——Azure 沒有「本機慣例位址」
#             這種可用預設值，填假值只會讓使用者以為不用設定，等到執行期才 404
_DEFAULT_LLM_CONFIGS: Dict[str, Dict[str, str]] = {
    "vllm": {
        "base_url": "http://localhost:8000/v1",  # <- 填入 MLOps 平台位址
        "model": "gpt-oss-20b",
        "api_key": "vllm",  # <- 依部署設定填入
    },
    "azure": {
        "azure_endpoint": "",  # 例：https://<resource>.openai.azure.com
        "api_version": "",  # 例：2024-10-21
        "model": "",  # Azure 的「部署名稱」（deployment），不是模型名稱
        "api_key": "",
    },
}

# 【約束】合法 provider 一律由 _DEFAULT_LLM_CONFIGS 的鍵推導，不另外維護一份名單——
#         兩份名單遲早會不一致，屆時前置檢查放行的值會在 _build_llm_client 才炸
SUPPORTED_LLM_PROVIDERS: Tuple[str, ...] = tuple(_DEFAULT_LLM_CONFIGS)

# 【功能】llm_config 欄位 → .env 變數名。列出的欄位即該後端的必填欄位
# 【約束】.env 變數名的唯一事實來源，env_config 由此取用。兩邊刻意不同名：
#         欄位跟著 openai SDK 的參數走，變數名要讓使用者一眼看出屬於哪個後端
_LLM_ENV_VARS: Dict[str, Dict[str, str]] = {
    "vllm": {
        "base_url": "LLM_BASE_URL",
        "model": "LLM_MODEL",
        "api_key": "LLM_API_KEY",
    },
    "azure": {
        "azure_endpoint": "AZURE_OPENAI_ENDPOINT",
        "api_version": "AZURE_OPENAI_API_VERSION",
        "model": "AZURE_OPENAI_DEPLOYMENT",
        "api_key": "AZURE_OPENAI_API_KEY",
    },
}


def validate_llm_provider(provider: str) -> None:
    """
    【需求來源】README §2.3 LLM 後端設定；§2.5 啟動檢查
    【功能】驗證 llm_provider 合法，供前置檢查在載入任何模型之前呼叫
    【約束】本函式是 provider 合法性的唯一判準，_build_llm_client() 亦呼叫它——
            驗證只寫在建立客戶端時，會等到跑完前面的 basic/nlp 指標才失敗，
            與「錯誤都在載入任何模型之前檢查完畢」的承諾不符
    【約束】base_url 指向哪個服務不在此驗證範圍；OpenAI 兼容端點（如本機
            ollama 的 :11434/v1）沿用 vllm 這個 provider 值即可
    """
    if provider not in SUPPORTED_LLM_PROVIDERS:
        raise MetricError(
            f"不支援的 LLM provider: '{provider}'。"
            f"目前僅支援 {list(SUPPORTED_LLM_PROVIDERS)}。\n"
            f"請修改 .env 的 LLM_PROVIDER。\n"
            f"（若要接其他 OpenAI 兼容端點——本機 ollama、LM Studio 等——"
            f"LLM_PROVIDER 維持 'vllm'，改 LLM_BASE_URL 即可。）"
        )


def validate_llm_config(
    provider: str, llm_config: Optional[Dict[str, Any]] = None
) -> None:
    """
    【需求來源】README §2.3 LLM 後端設定；§2.5 啟動檢查
    【功能】驗證該 provider 的連線設定齊全，供前置檢查在載入任何模型之前呼叫
    【輸入】provider 後端名稱；llm_config 使用者設定（與預設值合併後檢查）
    【輸出】無。設定齊全就安靜返回
    【約束】與 validate_llm_provider() 同一時機呼叫。少了這一關，azure 的漏填
            要等到 AzureOpenAI() 建構時才炸，那時 basic/nlp 指標已經跑完、
            模型也載入了，與「錯誤都在載入任何模型之前檢查完畢」的承諾不符
    【約束】只驗「欄位有沒有值」，不驗值對不對——端點通不通、金鑰有沒有效
            要實際發請求才知道，那屬於執行期而非設定檢查
    【約束】錯誤訊息不得印出 api_key 的內容，只說它是空的
    """
    cfg = {**_DEFAULT_LLM_CONFIGS.get(provider, {}), **(llm_config or {})}
    env_vars = _LLM_ENV_VARS.get(provider, {})
    missing = [f for f in env_vars if not str(cfg.get(f, "") or "").strip()]
    if not missing:
        return
    hints = "\n".join(f"    {f:<16}.env 的 {env_vars[f]}" for f in missing)
    raise MetricError(
        f"LLM 後端 '{provider}' 的設定不完整，缺少：{'、'.join(missing)}。\n"
        f"請補上：\n{hints}"
    )

# 【功能】兩個相似度門檻的預設值，全套件的唯一來源
# 【約束】metrics.EvaluationOrchestrator 與 pipeline.EvalSettings 的預設值一律
#         引用此處，不可各自寫 0.6 / 0.85——三處各寫一份時，改了其中一處
#         而其餘照舊，症狀是「設定沒生效」，指不到是哪裡沒同步
SIMILARITY_THRESHOLD = 0.6
CONSISTENCY_NLP_THRESHOLD = 0.85


# ===========================================================================
# NLP 模型來源設定
#
# 【需求來源】README §2.4 NLP 模型來源（完整填寫說明在該節）
# 【功能】環境封鎖 Hugging Face Hub 時，把模型改從內部路徑或內部鏡像載入
# 【約束】解析優先序：model_config 參數 ＞ 環境變數 ＞ 內建預設值
# 【約束】完全未設定時沿用原 HF Hub id，行為與舊版一致
# ===========================================================================

# 【約束】此為內建預設值，不可移除——未設定內部來源時的向後相容依據
DEFAULT_MODEL_SOURCES: Dict[str, str] = {
    "bge": "BAAI/bge-m3",
    "nli": "cross-encoder/nli-deberta-v3-base",
    "cross_encoder": "cross-encoder/ms-marco-MiniLM-L-6-v2",
}

# 【功能】各模型來源對應的環境變數名稱，供部署時零改碼設定
_MODEL_SOURCE_ENV_VARS: Dict[str, str] = {
    "bge": "BGE_MODEL_PATH",
    "nli": "NLI_MODEL_PATH",
    "cross_encoder": "CROSS_ENCODER_MODEL_PATH",
}

_ENV_LOCAL_FILES_ONLY = "HF_LOCAL_FILES_ONLY"  # "1"/"true"/"yes" 代表啟用離線模式
_ENV_HF_ENDPOINT = "HF_ENDPOINT"  # Hugging Face 官方支援的鏡像端點變數


def _resolve_model_source(name: str, model_config: Dict[str, Any]) -> str:
    """
    【功能】解析單一 NLP 模型的來源
    【輸入】name 為 bge / nli / cross_encoder 之一；model_config 使用者設定
    【輸出】模型來源字串（HF Hub id 或本地資料夾路徑）
    【約束】優先序 model_config ＞ 環境變數 ＞ 內建預設值
    """
    # 1) 函式參數最優先
    configured = model_config.get(name)
    if configured:
        return str(configured)
    # 2) 環境變數次之
    env_val = os.environ.get(_MODEL_SOURCE_ENV_VARS[name])
    if env_val:
        return env_val
    # 3) 內建預設值（原 HF Hub id）
    return DEFAULT_MODEL_SOURCES[name]


def _resolve_local_files_only(model_config: Dict[str, Any]) -> bool:
    """
    【功能】解析是否啟用離線模式
    【約束】優先序 model_config ＞ 環境變數 ＞ 預設 False
    """
    if "local_files_only" in model_config:
        return bool(model_config["local_files_only"])
    return os.environ.get(_ENV_LOCAL_FILES_ONLY, "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _preflight_model_source(name: str, source: str) -> None:
    """
    【需求來源】README §2.4 NLP 模型來源
    【功能】模型載入前的來源檢查，避免靜默連往被封鎖的 Hugging Face Hub
    【判定規則】
        本地路徑                    → 放行
        已設內部鏡像 HF_ENDPOINT    → 放行並記錄
        已啟用離線但來源非本地路徑  → 拋出 ValueError
        其餘（會連 huggingface.co） → 發出警告並指示如何改設內部來源
    【約束】離線模式下絕不可連往 HF Hub，設定衝突時必須中止而非降級
    """
    # 本地模型資料夾／檔案：安全放行
    if os.path.exists(source):
        return

    offline = os.environ.get("HF_HUB_OFFLINE") == "1"
    endpoint = os.environ.get(_ENV_HF_ENDPOINT)
    env_hint = _MODEL_SOURCE_ENV_VARS[name]

    # 離線模式卻指向非本地來源 = 設定衝突，直接擋下（不冒險連往被封鎖的 HF Hub）
    if offline:
        raise ValueError(
            f"[{name}] 已啟用離線模式（HF_LOCAL_FILES_ONLY），但來源 '{source}' 不是本地模型資料夾。\n"
            f"    請在 .env 把 {env_hint} 設為已下載到內部的本地模型路徑，\n"
            f"    例如 '/opt/models/{name}'。系統不會嘗試連往 Hugging Face Hub。"
        )

    # 有內部鏡像：放行，走鏡像下載
    if endpoint:
        logger.info(f"[{name}] 來源 '{source}' 將透過內部鏡像 {endpoint} 取得。")
        return

    # 非本地、無鏡像、非離線 = 載入時會直接連 huggingface.co（正式環境很可能被擋）
    logger.warning(
        f"[{name}] 模型來源 '{source}' 不是本地路徑，載入時將嘗試連線 Hugging Face Hub 下載。\n"
        f"    若您的環境封鎖 Hugging Face，請在 .env 設定內部來源（見 README §2.4）：\n"
        f"    ‧ 本地資料夾（離線）：{env_hint}=/內部/模型/路徑 ＋ HF_LOCAL_FILES_ONLY=1\n"
        f"    ‧ 內部鏡像：HF_ENDPOINT=https://內部鏡像位址"
    )


# ===========================================================================
# 模型懶加載（Lazy Loading）
# 模型只在第一次使用時才載入，不會因匯入模組就佔用記憶體
# ===========================================================================


class _ModelRegistry:
    """
    【功能】按需載入 NLP 模型，避免匯入模組即佔用記憶體
    【約束】模型只在第一次使用時載入並快取
    """

    _cache: Dict[str, Any] = {}
    _config: Dict[str, Any] = {}  # 由 configure() 設定的模型來源設定

    @classmethod
    def configure(cls, model_config: Optional[Dict[str, Any]] = None) -> None:
        """
        【功能】設定 NLP 模型來源
        【輸入】model_config 可含 bge / nli / cross_encoder（來源）、
                local_files_only（離線）、hf_endpoint（內部鏡像）
        【約束】須在任何模型載入前呼叫；prepare_data 進入點已自動呼叫
        【約束】本方法為冪等，可重複呼叫以更新設定
        """
        cls._config = dict(model_config) if model_config else {}

        # ── 內部鏡像端點：於載入前設入環境變數（Hugging Face 官方支援）──────────
        endpoint = cls._config.get("hf_endpoint") or os.environ.get(_ENV_HF_ENDPOINT)
        if endpoint:
            os.environ[_ENV_HF_ENDPOINT] = str(endpoint)

        # ── 離線模式：以官方環境變數強制，跨套件版本相容性最佳 ───────────────────
        if _resolve_local_files_only(cls._config):
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            logger.info(
                "[ModelRegistry] 已啟用離線模式（HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE）"
            )

    @classmethod
    def _source(cls, name: str) -> str:
        """取得指定模型解析後的來源字串（HF Hub id 或本地路徑）。"""
        return _resolve_model_source(name, cls._config)

    # 【約束】log 字樣不可改：測試以「載入 BGE 語義模型」的出現次數確認只載一次
    _LABELS = {"bge": "BGE 語義模型", "nli": "NLI 模型", "cross_encoder": "Cross-Encoder"}

    @classmethod
    def _get(cls, name: str):
        """第一次使用時載入並快取。bge 是嵌入模型，nli／cross_encoder 是分類 pipeline。"""
        if name not in cls._cache:
            source = cls._source(name)
            _preflight_model_source(name, source)
            logger.info(f"載入 {cls._LABELS[name]} (來源: {source})...")
            if name == "bge":
                from sentence_transformers import SentenceTransformer

                cls._cache[name] = SentenceTransformer(source)
            else:
                from transformers import pipeline

                cls._cache[name] = pipeline("text-classification", model=source)
        return cls._cache[name]

    @classmethod
    def get_bge(cls):
        """BGE-M3 語義嵌入模型（basic 模式與 NLP 一致性聚類使用）"""
        return cls._get("bge")

    @classmethod
    def get_nli(cls):
        """NLI 模型（faithfulness / context_recall nlp 模式使用）"""
        return cls._get("nli")

    @classmethod
    def get_cross_encoder(cls):
        """Cross-Encoder（response_relevancy / context_precision nlp 模式使用）"""
        return cls._get("cross_encoder")


# ===========================================================================
# NLP 模型預檢
#
# 【需求來源】客戶需求 2026-10-07（追蹤表第 30 列）：preflight_llm() 會先驗
#             LLM 連線，NLP 模型卻沒有同樣的檢核
# 【問題】模型在逐列迴圈裡第一次用到才載入，錯誤會被 _cell_guard 攔成逐格失敗。
#         模型路徑錯了、或 GPU 被其他服務佔滿時，要等整輪 LLM 呼叫跑完
#         （客戶資料約 900 次、20 分鐘）才在收尾發現整欄失敗
# 【作法】開跑前依啟用的指標與模式，把要用的模型各載入一次並做一筆極小推論。
#         載入的模型留在 _ModelRegistry 快取，正式計算直接沿用，不會載兩次
# 【限制】擋不住「跑到一半才 OOM」——那由整欄失敗隔離處理（見 prepare_data 收尾）
# ===========================================================================

# 【功能】指標 × 模式 → 前處理會載入的 NLP 模型（名稱同 DEFAULT_MODEL_SOURCES）
# 【約束】必須與 prepare_data() 逐列迴圈裡的實際呼叫點一致，由 TEST_PACKAGE 的
#         test_p2_fake_doubles.py TestNlpPreflightTable 逐格比對實際載入的模型。
#         少列一格，預檢放行的設定會在迴圈裡才失敗；多列一格，用不到的模型
#         設錯也會擋下整輪
# 【約束】response_relevancy 的 llm 模式不載模型：由 DeepEval 全程問 LLM
#         （見 _deepeval_relevancy）
# 【約束】consistency_check 的 basic 模式不經前處理（分數直接由 pred_* 字串比對），
#         llm 模式全程問 LLM，兩者都不載模型
# 【約束】dir 不另列：DIR 的 claim 計數由 faithfulness 實算（見
#         dir_claims.collect_claim_counts），模型需求一律查 faithfulness 那一列
_METRIC_MODEL_NEEDS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "response_relevancy": {"basic": ("bge",), "nlp": ("cross_encoder",), "llm": ()},
    "faithfulness": {"basic": ("bge",), "nlp": ("nli",), "llm": ()},
    "context_precision": {"basic": ("bge",), "nlp": ("cross_encoder",), "llm": ()},
    "context_recall": {"basic": ("bge",), "nlp": ("nli",), "llm": ()},
    "consistency_check": {"basic": (), "nlp": ("bge",), "llm": ()},
}


def required_nlp_models(metric_modes: Dict[str, str]) -> List[str]:
    """
    【功能】本次設定會用到哪些 NLP 模型
    【輸入】metric_modes {指標: 模式}，可含 "dir"
    【輸出】模型名稱清單，依 DEFAULT_MODEL_SOURCES 的順序、不重複
    【約束】不認得的指標或模式直接略過，不在此報錯——合法性由
            pipeline.resolve_metric_modes() 在更早的時機驗過
    """
    needed: Set[str] = set()
    for metric, mode in metric_modes.items():
        key = "faithfulness" if metric == DIR_METRIC_KEY else metric
        needed.update(_METRIC_MODEL_NEEDS.get(key, {}).get(mode, ()))
    return [name for name in DEFAULT_MODEL_SOURCES if name in needed]


def check_nlp_model(name: str) -> None:
    """
    【功能】載入單一 NLP 模型並做一筆極小推論
    【輸入】name 為 bge / nli / cross_encoder；呼叫前須先 _ModelRegistry.configure()
    【約束】推論走正式計算用的同一個函式（_sem_sim／_nli_label／_ce_score），
            不另寫一條「只載入」的路：tokenizer、截斷參數、GPU 運算核心都要
            實際跑過一次才算數。只載入不推論，Blackwell 卡在 cu126 下的
            「no kernel image」要到第一次運算才會出現
    【約束】任何例外一律轉成 MetricError，由 run_pipeline 收成 exit code 1
    """
    smoke = {
        "bge": lambda: _sem_sim("預檢", "預檢"),
        "nli": lambda: _nli_label("預檢", "預檢"),
        "cross_encoder": lambda: _ce_score("預檢", "預檢"),
    }[name]
    try:
        smoke()
    except Exception as e:  # noqa: BLE001 —— 見上方【約束】
        reason = f"{type(e).__name__}: {e}"
        lowered = reason.lower()
        hint = ""
        if "out of memory" in lowered:
            hint = (
                "\n    GPU 記憶體不足，可能被其他服務（例如 LLM 服務）佔用。"
                "請確認 nvidia-smi 的記憶體使用量後重跑。"
            )
        elif "no kernel image" in lowered:
            hint = (
                "\n    這版 PyTorch 不支援這張 GPU 的架構（cu126 只支援到 Hopper 世代），"
                "見 README §2.1「GPU 與硬體需求」。"
            )
        raise MetricError(
            f"NLP 模型 {name} 預檢失敗。\n"
            f"    來源    {_ModelRegistry._source(name)}\n"
            f"    設定    {_MODEL_SOURCE_ENV_VARS[name]}（.env）\n"
            f"    錯誤    {reason}{hint}\n"
            f"  開跑前就停下來，是為了不等整輪 LLM 呼叫跑完才發現整欄算不出來。"
        ) from e


# ===========================================================================
# LLM 後端（openai SDK — vLLM 兼容端點 / Azure OpenAI）
#
# 【約束】兩種後端都由 openai 這一個套件提供：OpenAI 走兼容端點，
#         AzureOpenAI 位於 openai.lib.azure。**不需要任何額外套件**
# 【約束】兩者的 chat.completions.create() 介面完全相同，因此 _call_llm()
#         對 provider 無感——新增後端不得改動 _call_llm()，一旦要改就表示
#         抽象層漏了，應該補在本區塊而不是散進各指標
# ===========================================================================


def _build_llm_client(provider: str, user_config: Dict) -> Tuple[Any, str]:
    """
    【需求來源】README §2.3 LLM 後端設定
    【功能】依 provider 建立 LLM 客戶端
    【輸入】provider 見 SUPPORTED_LLM_PROVIDERS；user_config 覆寫預設連線設定
    【輸出】(client, model)。**azure 的 model 是部署名稱（deployment）而非模型名稱**
    【約束】provider 或設定不合法時拋出 MetricError，不做降級。正常流程不會走到
            這裡——run_pipeline() 的前置檢查已先驗證過；此處是直接呼叫本模組的保險
    【維護警告】log 不得直接索引 cfg['base_url']：azure 的設定沒有這個鍵，
                會在連線之前先 KeyError，錯誤訊息還跟真正的原因無關
    """
    validate_llm_provider(provider)
    validate_llm_config(provider, user_config)

    # 合併預設設定與使用者設定（使用者設定優先）
    cfg = {**_DEFAULT_LLM_CONFIGS.get(provider, {}), **user_config}
    model = cfg.get("model", "")

    if provider == "azure":
        from openai import AzureOpenAI

        client = AzureOpenAI(
            azure_endpoint=cfg["azure_endpoint"],
            api_version=cfg["api_version"],
            api_key=cfg["api_key"],
        )
        endpoint = cfg["azure_endpoint"]
    else:
        from openai import OpenAI

        client = OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"])
        endpoint = cfg["base_url"]

    # 【約束】換 client＝換端點與模型，先前學到的呼叫參數不再適用
    #         （_forget_learned_llm_params 定義在下方「LLM 呼叫參數」區塊）
    _forget_learned_llm_params()

    # 【約束】不印 api_key
    logger.info(f"[LLM] provider={provider} | endpoint={endpoint} | model={model}")
    return client, model


# 【功能】連線測試的逾時秒數與重試次數上限
# 【約束】不可沿用 openai 用戶端的預設值（600 秒逾時、自動重試兩次）。
#         「連不上」這件事要在十秒內講出來，沿用預設的話使用者會先盯著
#         沒有任何輸出的畫面等上十幾分鐘，而那正是本檢查要消滅的體驗
_LLM_PING_TIMEOUT = 10.0

# 【約束】404／405 代表「這個端點沒有模型列表這條路徑」，不代表連不上。
#         OpenAI 兼容端點不保證實作它——把這種情況判為失敗會擋掉正常設定，
#         比漏掉一次提醒糟糕得多
_LLM_PING_ABSENT_CODES = (404, 405)


def check_llm_connection(
    provider: str, llm_config: Optional[Dict] = None
) -> Optional[str]:
    """
    【需求來源】客戶回饋 2026-09-07：執行前應增加服務連線測試；若無法連線，
                應中止執行或明確提示驗證未完成
    【功能】以模型列表查詢確認端點連得上、金鑰可用
    【輸入】provider 與本次實際採用的連線設定
    【輸出】None＝連線正常；字串＝連線測試【未能完成】的說明（端點沒有模型列表）
    【約束】連不上時拋 MetricError 由呼叫端中止。不中止的話，llm 模式會逐列
            呼叫失敗一路跑到最後才由 _mask_llm_failures 全失敗中止——
            那時模型已載入、時間已經花掉，而報表一個數字都沒有
    【約束】用 models.list() 而非送一次聊天完成：不耗 token、不受新舊模型的
            呼叫參數差異影響（見 _adapt_llm_params），也不會混進
            _LLMFailureLog 的失敗計數而讓「有幾列真的失敗」變得不可信
    【約束】不比對 model 欄位對不對。Azure 的 model 是使用者自訂的部署名稱，
            本來就不會出現在模型列表裡，比對只會對正常的 Azure 設定誤報
    """
    client, _ = _build_llm_client(provider, llm_config or {})
    cfg = {**_DEFAULT_LLM_CONFIGS.get(provider, {}), **(llm_config or {})}
    endpoint = cfg.get("azure_endpoint") or cfg.get("base_url", "")
    try:
        client.with_options(
            timeout=_LLM_PING_TIMEOUT, max_retries=0
        ).models.list()
    except Exception as exc:  # noqa: BLE001 —— 任何失敗都要轉成看得懂的訊息
        if getattr(exc, "status_code", None) in _LLM_PING_ABSENT_CODES:
            return (
                f"{endpoint} 沒有模型列表查詢（{type(exc).__name__}），"
                f"無法在執行前確認端點與金鑰；設定對不對要等實際呼叫才知道"
            )
        raise MetricError(
            f"LLM 服務連線測試失敗，本次評測中止。\n"
            f"    後端    {provider}\n"
            f"    端點    {endpoint}\n"
            f"    錯誤    {type(exc).__name__}: {exc}\n"
            f"  本次有指標設為 llm 模式，連不上端點的話整批評測算不出任何數字，\n"
            f"  因此在載入模型之前就停下來。請確認服務已啟動、位址與金鑰正確；\n"
            f"  若本次本來就不打算連線，請把 run_eval.py 的 METRIC_MODES 改為 basic／nlp。"
        ) from None
    return None


# ---------------------------------------------------------------------------
# LLM 呼叫失敗追蹤
#
# 【需求來源】README §7.4 報表中的 0 與 NaN
# 【功能】記錄本次前處理期間哪幾列發生 LLM 呼叫失敗，供缺輸入判定改判 NaN
# 【約束】失敗不可靜默退化為低分——_call_llm 失敗時回空字串，呼叫端的
#         `"yes" in resp.lower()` 會判為「不支持」而扣分，產生看起來像
#         真實低分的假分數，與 §1.6「0＝真實低分、NaN＝無從評估」直接衝突
# 【約束】模組層單例，prepare_data() 每次執行開頭 reset()——
#         prepare_data 為單指標單執行緒呼叫，不需要考慮併發
# ---------------------------------------------------------------------------

LLM_FAILED_COLUMN = "llm_call_failed"

# ---------------------------------------------------------------------------
# SCORE_EVIDENCE_COLUMN — 評分明細（output_detail.csv 的來源）
#
# 【需求來源】2026-09-14 客戶要求：報表要看得出「這個分數是怎麼算出來的」
# 【功能】逐列一格 JSON，內容為 {指標 key: 該指標這一列的判定明細}
# 【約束】三種模式都要寫，不是只有 llm——basic 的逐句相似度、nlp 的 NLI 標籤
#         與 llm 的逐條 Yes/No 是同一件事的三種作法，證據欄的格式必須一致，
#         否則客戶換個模式就少一半資訊
# 【約束】以【指標 key】分層存放，不可攤平。prepare_data() 在交付流程是每個
#         指標各呼叫一次（各寫一份暫存檔），但一次跑多個指標的預處理檔
#         可能含全部指標、共用一份 CSV，攤平會讓五個指標互相覆寫
# 【約束】本欄【不參與任何計分】。它是純說明資料，指標公式一格都不讀它——
#         讀了就會變成「分數有兩個來源」，而其中一個還是給人看的文字
# 【約束】欄名必須是模組層字串常數，不可用 f-string 組出來。
#         TEST_PACKAGE 的 _prepared_columns() 以 AST 掃描 row_out[...] 的 key，
#         只認得字面值與模組層常數兩種寫法；f-string 會讓「新欄位必須登記進
#         RESERVED_COLUMNS」那條守護測試【假綠燈】，撞名漏洞原封重現
# ---------------------------------------------------------------------------

SCORE_EVIDENCE_COLUMN = "score_evidence"

# 【約束】逐項明細不設條數上限（2026-09-15 回饋「完全提供資訊」）。只存前 N 條會讓
#         理由句的分母與證據欄的分類加總對不起來，而讀者看不出東西被丟掉了


class _LLMFailureLog:
    """本次前處理的 LLM 呼叫失敗記錄。"""

    total: int = 0
    failed_rows: Set[int] = set()
    _current_row: Optional[int] = None

    @classmethod
    def reset(cls) -> None:
        cls.total = 0
        cls.failed_rows = set()
        cls._current_row = None

    @classmethod
    def set_row(cls, pos: Optional[int]) -> None:
        """標記目前處理到第幾列，之後的失敗都歸給這一列。"""
        cls._current_row = pos

    @classmethod
    def record(cls, reason: str) -> None:
        cls.total += 1
        where = ""
        if cls._current_row is not None:
            cls.failed_rows.add(cls._current_row)
            where = f" {row_label(cls._current_row)}"
        logger.warning(f"[LLM]{where} 呼叫失敗: {reason}")


# ---------------------------------------------------------------------------
# 逐格計算失敗（單一列 × 單一指標）
#
# 【需求來源】客戶回報 2026-09-02（＝ CLIENT_ISSUES_20260828 ❸ 的治本）：
#             nlp 模式遇到資料檔中的 NaN 會整份崩潰，要求改為標示異常列／欄位，
#             個別指標失敗以 NaN 呈現，其餘結果照常產出
# 【功能】記錄「第 N 列的哪個指標算不出來、為什麼」，供收尾彙總與 DIR 護欄查詢
# 【約束】與 _LLMFailureLog 是兩件事，不可併成一個：
#         LLM 失敗時計算【有】完成（拿空字串算出看似真實的低分），因此要靠
#         llm_call_failed 欄在指標端事後改判 NaN；逐格失敗是計算【沒有】完成，
#         當場就把該格寫成 NaN，不需要也不該再有一個中間欄位（保留欄位清單
#         是對外契約的一部分，見 input_schema.check_reserved_columns）
# 【約束】模組層單例，prepare_data() 開頭 reset——與 _LLMFailureLog 同一個
#         生命週期。DIR 階段在同一個 process 內呼叫 prepare_data，
#         回來後直接讀本清單即可（見 dir_claims._guard_cell_failures）
# ---------------------------------------------------------------------------

# 【功能】指標 → 該指標「這一格無從評估」時要寫進中間欄位的值
# 【約束】必須把該指標的中間欄位【全部】寫出來，不可改成「失敗就不寫」。
#         prepare_data() 開頭會替缺席的欄位補預設值（數值欄補 0、字串欄補 ""），
#         而末尾的 concat 只會丟掉 df_new 真的有的欄位。整欄失敗時 df_new
#         根本不會有那一欄，補進去的預設 0 就原封活到報表上——
#         manual_relevancy_score 會變成看起來完全正常的假 0 分，
#         正是 README §7.4「0＝真實低分、NaN＝無從評估」要避免的
# 【約束】relevance_ranking 寫空字串而非 NaN：該欄是逗號分隔的 0/1 字串，
#         「留空」才是 metrics._context_precision 認得的無從評估
#         （見該函式的 is_blank_cell 分支）
# 【約束】此表【不含】score_evidence。該欄是整列共用的一格 JSON，
#         以指標 key 分層；放進本表會變成 row_out.update() 整格覆寫，
#         一個指標失敗就清掉同一列其他指標的明細。失敗指標的那一層改由
#         _cell_guard() 從 evidence dict 移除（見該函式）
_METRIC_FAILURE_CELLS: Dict[str, Dict[str, Any]] = {
    "response_relevancy": {"manual_relevancy_score": float("nan")},
    "faithfulness": {"supported_claims": float("nan"), "total_claims": float("nan")},
    "context_precision": {"relevance_ranking": ""},
    "context_recall": {"recalled_facts": float("nan"), "total_facts": float("nan")},
    "consistency_check": {"consistency_score": float("nan")},
}

# 【功能】本次前處理的逐格失敗：(列位置 0-based, 指標 key, 錯誤說明)
_CELL_FAILURES: List[Tuple[int, str, str]] = []

# 【功能】本次前處理【每一列】都失敗的指標：(指標 key, 第一筆的錯誤說明)
# 【約束】生命週期與 _CELL_FAILURES 相同（prepare_data 開頭清空）
_WHOLE_COLUMN_FAILURES: List[Tuple[str, str]] = []


# 【需求來源】客戶 2026-11-10 二.2：錯誤訊息要能明確辨識是 raw_data 的哪一列
# 【功能】本次前處理每個位置在訊息裡的稱呼（第 N 列（stem_id=X）），prepare_data 開頭重建
# 【約束】_CELL_FAILURES 等記帳一律存【位置】，印出時才經 row_label() 換成原始列號。
#         位置是引擎暫存檔的列序，篩選過列之後就不是 raw_data 的列號
_ROW_LABELS: List[str] = []


def row_label(pos: int) -> str:
    """【功能】位置 → 錯誤訊息裡的列稱呼。供 DIR 階段的護欄共用"""
    if 0 <= pos < len(_ROW_LABELS):
        return _ROW_LABELS[pos]
    return f"第 {pos + 1} 筆"


def cell_failures() -> List[Tuple[int, str, str]]:
    """【功能】本次前處理的逐格失敗清單。供 DIR 階段查詢，回傳複本避免被改。"""
    return list(_CELL_FAILURES)


def whole_column_failures() -> List[Tuple[str, str]]:
    """【功能】本次前處理整欄失敗的指標。體例同 cell_failures()，回傳複本。"""
    return list(_WHOLE_COLUMN_FAILURES)


@contextmanager
def _cell_guard(
    metric: str,
    pos: int,
    row_out: Dict[str, Any],
    evidence: Optional[Dict[str, Any]] = None,
):
    """
    【功能】包住逐列迴圈裡單一指標的計算：算得出來就照舊，算不出來就把該格
            寫成 NaN、記一筆，讓其餘指標與其餘列照常跑完
    【輸入】metric 指標 key、pos 列位置（0-based）、row_out 該列的中間欄位、
            evidence 該列的評分明細（本指標失敗時要把自己那一層移除）
    【約束】失敗時必須把 evidence[metric] 移除，不可留著。計算是中途斷的，
            留下的會是【半套】明細——報表上那一格是 NaN（無從評估），
            證據欄卻列著幾條判定結果，兩者互相矛盾且看不出哪個才對
    【約束】MetricError 不攔——那是本系統自己判定「這份資料不該繼續算」的
            中止訊號（例如一致性資料未經對齊），改判成一格 NaN 會把
            整份資料的問題縮小成一題的問題
    【約束】其餘一律攔下，不可只攔 ValueError。空白格造成的型別錯誤只是其中
            一種；tokenizer 對特殊字元、模型 OOM、暫時性的網路錯誤都是同一種
            後果——一格算不出來，而舊寫法讓任何一種都報銷整輪
    【約束】記到 _CELL_FAILURES 而不是當場印完就算：收尾要一次列出全部，
            逐列印在幾百列的 log 裡看不見
    """
    try:
        yield
    except MetricError:
        raise
    except Exception as e:  # noqa: BLE001 —— 見上方【約束】
        row_out.update(_METRIC_FAILURE_CELLS[metric])
        if evidence is not None:
            evidence.pop(metric, None)
        reason = f"{type(e).__name__}: {e}"
        _CELL_FAILURES.append((pos, metric, reason))
        logger.warning(
            f"[逐格失敗] {row_label(pos)} 的 {metric} 計算失敗，"
            f"該格標記為 NaN（無從評估），其餘指標與其餘列照常計算。\n"
            f"    原因：{reason}"
        )


# ---------------------------------------------------------------------------
# LLM 呼叫參數（新舊模型的相容處理）
#
# 【需求來源】客戶回饋 2026-09-01：Azure 上使用 GPT-4.1 以上的模型時，
#             max_tokens 會被拒絕（須改用 max_completion_tokens）
# 【約束】不可依模型名稱判斷該送哪一組參數。Azure 的 model 欄位是使用者自訂的
#         「部署名稱」（例：my-gpt4o），名稱裡沒有模型與版本資訊；vllm 那條路
#         接的又是任意 OpenAI 兼容端點。唯一可靠的依據是端點自己回的 400 訊息
# 【約束】學到的組合快取起來沿用。不快取的話每一列呼叫都要先撞一次 400，
#         一輪約 900 次呼叫就是約 900 次白跑的往返
# 【約束】快取的生命週期綁在 client 上：_build_llm_client() 每建一個新 client
#         就清空（見該函式末尾）。一個 process 內若先後建立兩個 client
#         （不同 provider、或系統測試連跑多輪 pipeline），沿用前一個學到的參數
#         會讓後者硬失敗——錯配的參數無法回頭調，_adapt_llm_params 只會把參數
#         往「更新的模型」的方向調
# 【維護警告】不要改成以 client 物件為鍵的字典。openai 的 client 不保證支援
#             weakref（WeakKeyDictionary 會在建鍵時就 TypeError），改用
#             id(client) 則有物件回收後 id 被重用的問題。建 client 時清空就夠
# ---------------------------------------------------------------------------

# 【約束】max_tokens 是條列類呼叫（事實聲明抽取、DeepEval 拆陳述）的上限：清單超過上限會被截斷、
#         改判 NaN。原值 1000 在客戶資料上會碰到（2026-11-16，一題 30 條以上的聲明），改為 4000；
#         判定類呼叫另有 _VERDICT_MAX_TOKENS，不受影響
_BASE_LLM_PARAMS: Dict[str, Any] = {"temperature": 0.0, "max_tokens": 4000}

# 【功能】token 上限的兩種參數名。新舊模型各認一種，由端點的 400 訊息決定
# 【約束】兩者互斥：_adapt_llm_params 是把前者【改名】為後者，不會同時存在
_TOKEN_LIMIT_KEYS: Tuple[str, ...] = ("max_tokens", "max_completion_tokens")

# 【功能】本次 client 已驗證可用的參數組合；None＝尚未學過，用 _BASE_LLM_PARAMS
# 【約束】這裡存的是【參數名形狀】，不是某一次呼叫的數值——見 _param_shape()
_learned_llm_params: Optional[Dict[str, Any]] = None


def _forget_learned_llm_params() -> None:
    """【功能】清掉學到的參數組合。換 client＝換端點與模型，先前學到的不再適用。"""
    global _learned_llm_params
    _learned_llm_params = None


def _param_shape(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    【功能】把一組「這次成功送出的參數」還原成可快取的形狀：
            保留端點吃得下哪些【參數名】，token 上限的【數值】一律還原為預設
    【約束】快取只能記錄端點的性質，不可記錄呼叫端的選擇。判定類呼叫會傳
            較小的 max_tokens（見 _VERDICT_MAX_TOKENS），若連同數值一起快取，
            下一次 _llm_claims() 就會繼承那個小值 → claim 列表被截斷 →
            total_claims 變小 → **忠實度分數變高，而且毫無徵兆**
    【維護警告】日後新增任何 per-call 參數，都必須在此還原為預設值，
                否則會重現上述那條靜默抬分的路徑
    """
    shape = dict(params)
    for key in _TOKEN_LIMIT_KEYS:
        if key in shape:
            shape[key] = _BASE_LLM_PARAMS["max_tokens"]
    return shape


def _effective_params(max_tokens: Optional[int]) -> Dict[str, Any]:
    """
    【功能】把學到的參數形狀套上本次呼叫的 token 上限
    【約束】數值要蓋在【學到的那個鍵】上，不可固定寫 "max_tokens"——
            端點若已改用 max_completion_tokens，寫死鍵名會同時送出兩個
            token 上限參數，多數端點直接 400
    """
    params = dict(_learned_llm_params or _BASE_LLM_PARAMS)
    if max_tokens is not None:
        for key in _TOKEN_LIMIT_KEYS:
            if key in params:
                params[key] = max_tokens
    return params


def _is_unsupported_param_error(msg: str, param: str) -> bool:
    """
    【功能】判斷訊息是不是在說「不支援 param 這個參數」
    【約束】必須與「param 的值不對」區分開。`temperature must be between 0 and 2`
            是值域錯誤，把 temperature 拿掉只會把真正的錯誤吃掉，而該次呼叫
            照樣失敗——只是錯誤訊息從此指不到原因
    【約束】只比對字面，不解析 JSON。端點各家的 body 結構不同（有的把原因放
            message、有的放 code: unsupported_parameter），解析等於押注結構
    """
    return param in msg and (
        "unsupported" in msg or "not supported" in msg or "unknown" in msg
    )


def _adapt_llm_params(
    params: Dict[str, Any], error: str
) -> Optional[Dict[str, Any]]:
    """
    【功能】依端點回的錯誤訊息調整呼叫參數，供重試
    【輸入】params 這次送出去的參數；error 端點回的錯誤訊息
    【輸出】調整後的參數；訊息與參數無關（連不上、金鑰錯、404、值域錯…）時回 None
    【約束】每次調整都必須讓 params 少一個鍵或換掉一個鍵——呼叫端是重試迴圈，
            回一組沒變的參數會無限重試
    【約束】每次調整都要留 warning。參數被換掉是「本次評測是在什麼條件下跑的」
            的一部分，尤其拿掉 temperature 之後結果不再可重現，log 是唯一線索
    """
    msg = error.lower()
    out = dict(params)

    # max_tokens → max_completion_tokens（GPT-4.1 以上、o 系列）
    # 【約束】不可只認 "use max_completion_tokens instead" 這一句。同一件事各家
    #         端點的講法不同（Unsupported parameter: 'max_tokens'…／
    #         Parameter 'max_tokens' is not supported／code: unsupported_parameter），
    #         只認一句的話換個端點就學不到，症狀是整批評測全 NaN
    if "max_tokens" in out and (
        "max_completion_tokens" in msg or _is_unsupported_param_error(msg, "max_tokens")
    ):
        out["max_completion_tokens"] = out.pop("max_tokens")
        logger.warning("[LLM] 端點不接受 max_tokens，改送 max_completion_tokens 重試")
        return out

    # temperature 只接受預設值（o 系列）
    if "temperature" in out and _is_unsupported_param_error(msg, "temperature"):
        del out["temperature"]
        logger.warning(
            "[LLM] 端點不接受指定 temperature，改用模型預設值重試"
            "——本次評測的隨機性無法固定，結果不保證逐次相同"
        )
        return out

    return None


# 【功能】所有呼叫共用的預設 system message
# 【約束】要求「不要有額外說明」是為了讓條列抽取（_llm_claims）
#         乾淨可解析。判定類呼叫需要模型附一句理由，與這句直接牴觸，
#         因此【只有那些呼叫端】傳入自己的 system message（見 _VERDICT_SYSTEM）
# 【約束】此處一字不可改。它被生成型呼叫共用，改動會連帶改變
#         total_claims / total_facts——而它們都是分母
DEFAULT_LLM_SYSTEM = "你是一位專業的 RAG 評測員，請直接輸出結果，不要有額外說明。"


# 【功能】本次執行中「端點宣稱沒生成、卻有內容」的次數（收尾彙總用）
# 【約束】體例同 _VERDICT_UNPARSED：記帳而不中止。這種回應仍然是【可用的】，
#         只是可能沒寫完——比起中止整輪，讓使用者知道有幾次更有用
_TRUNCATED_RESPONSES: List[str] = []


def _claims_nothing_generated(response) -> bool:
    """
    【功能】端點是否宣稱「沒有生成任何 token」卻又回了內容
    【約束】三個訊號要同時成立才算數（見本檔上方 _TRUNCATED_RESPONSES 的說明）：
            completion_tokens 明確為 0、finish_reason 為 None。
            只憑「沒回報 usage」就判定的話，本來就不回報 usage 的端點
            會每一次都多打一次，呼叫量直接翻倍
    """
    try:
        choice = response.choices[0]
    except (AttributeError, IndexError, TypeError):
        return False
    if getattr(choice, "finish_reason", "stop") is not None:
        return False
    usage = getattr(response, "usage", None)
    if usage is None:
        return False
    return getattr(usage, "completion_tokens", None) == 0


def _call_llm(
    client,
    model: str,
    prompt: str,
    system: Optional[str] = None,
    max_tokens: Optional[int] = None,
) -> str:
    """
    【功能】統一的 LLM 呼叫入口
    【輸入】system      本次呼叫的 system message；None＝用 DEFAULT_LLM_SYSTEM
            max_tokens  本次呼叫的 token 上限；None＝用 _BASE_LLM_PARAMS 的預設
    【約束】呼叫失敗時回空字串並記入 _LLMFailureLog，不中斷整批評測；
            該列的分數會由缺輸入判定改判為 NaN，不會留下假的低分
    【約束】content 為 None 視同失敗——thinking 模型（先輸出推理過程再作答的模型）
            可能把 token 額度全用在推理上，content 回 None 或空字串
    【約束】參數不相容時就地重試（見 _adapt_llm_params），不記入 _LLMFailureLog——
            記進去的話該列會被判為 NaN，但呼叫其實還沒真的失敗
    【約束】兩個選填參數的預設值必須維持既有行為：不傳就與加上它們之前
            逐位元組送出同一份請求（有測試守著）
    【約束】存進快取的是【參數名形狀】而非本次數值（見 _param_shape）——
            per-call 的 max_tokens 流進快取會讓後續的條列抽取被截斷
    【維護警告】temperature 固定為 0，改動會讓同一份資料的評測結果不可重現
    """
    messages = [
        {"role": "system", "content": system or DEFAULT_LLM_SYSTEM},
        {"role": "user", "content": prompt},
    ]
    global _learned_llm_params

    params = _effective_params(max_tokens)
    # 【約束】重問只做一次。旗標放在迴圈外——迴圈也負責參數不相容的重試，
    #         放在裡面會在每次參數調整後被重置，變成有可能無限重問
    retried = False

    while True:
        try:
            response = client.chat.completions.create(
                model=model, messages=messages, **params
            )
        except Exception as e:
            adapted = _adapt_llm_params(params, str(e))
            if adapted is None:
                _LLMFailureLog.record(str(e))
                return ""
            params = adapted
            continue

        _learned_llm_params = _param_shape(params)
        content = response.choices[0].message.content
        if content is None or not content.strip():
            _LLMFailureLog.record(
                "回應內容為空（thinking 模型可能已把 token 額度用在推理上）"
            )
            return ""
        # 【需求來源】客戶 2026-11-10 二.5：回應被 token 上限截斷後仍照算，評測結果會失真
        # 【約束】只攔沒指定上限的呼叫（條列抽取、DeepEval）：清單被截斷會少幾條聲明、
        #         分母跟著變小，報表看不出來。判定類呼叫（_VERDICT_MAX_TOKENS）的答案
        #         在第一行，截掉的只是理由的尾巴；連答案都沒寫到時，_ask_verdict 本來就會
        #         重問並記帳。當成失敗記帳，該列由 llm_call_failed 改判 NaN
        if max_tokens is None and getattr(response.choices[0], "finish_reason", None) == "length":
            limit = next((params[k] for k in _TOKEN_LIMIT_KEYS if k in params), "?")
            _LLMFailureLog.record(
                f"回應達到 token 上限（{limit}）被截斷，內容不完整，不予採計"
            )
            return ""
        # 【約束】端點宣稱沒生成任何 token 卻回了內容時，內容多半沒寫完。重問一次：
        #         user message 尾端加【換行】換一個快取鍵——空白會被端點正規化掉，
        #         實測只有換行有效（設計紀錄 §8）。只重問一次，仍異常就記帳
        if not retried and _claims_nothing_generated(response):
            retried = True
            messages[-1] = dict(messages[-1], content=prompt + "\n")
            continue
        if retried and _claims_nothing_generated(response):
            _TRUNCATED_RESPONSES.append(content.strip()[:60])
        return content.strip()


# ===========================================================================
# 共用 NLP 工具函數
# ===========================================================================


def _ev_text(value: Any) -> str:
    """
    【功能】把一條明細收成單行，【不截斷】
    【約束】只做空白正規化：換行與連續空白收成單一空白。CSV 本身能以引號容納
            換行，但 Excel 會把那一格撐成多行、整張表變得無法瀏覽
    【約束】一個字都不刪（2026-09-15 起不設任何字數上限）
    """
    return " ".join(str(value).split())


# ===========================================================================
# Yes / No 判定的解析
#
# 【約束】只看第一個非空行的開頭，且同時認得 yes／no 與 是／否。舊寫法
#         `"yes" in resp.lower()` 會把「No, ... yes ...」判成支持，也認不得中文回答
# 【約束】解析不出來時先用精簡 prompt 重問一次（見 _ask_verdict），不直接退回子字串規則
#         （設計紀錄 §1）
# ===========================================================================

# 【約束】行首容許 markdown 噪音（- * # > • 與粗體星號）。模型加了項目符號
#         不代表它沒回答，為此判成無法解析等於白丟一次重試
_VERDICT_PREFIX = " \t-*#>•　"

# 【功能】verdict token → 判定結果。以【最長優先】比對，避免「是」先命中「是否」
# 【約束】「是否」不是答案而是提問用語（「請問是否…」），必須排除，
#         否則模型覆述題目就會被當成回答 Yes
_VERDICT_TOKENS = (
    ("yes", True),
    ("no", False),
    ("是否", None),
    ("是", True),
    ("否", False),
)

# 【功能】verdict 與理由之間的分隔符。step 4 起 prompt 會要求 `Yes|理由`
_VERDICT_SEPARATORS = " \t|｜:：,，.。、-–—"

# 【功能】本次前處理有幾次回應無法解析（連重問一次都失敗），收尾一次彙總
# 【約束】模組層單例，生命週期同 _CELL_FAILURES——prepare_data() 開頭歸零
_VERDICT_UNPARSED: List[str] = []


# 【約束】判定類呼叫在既有 prompt 之後【追加】格式要求、不重寫，重問用的精簡 prompt
#         才能與改動前逐字相同。system message 只換給判定類呼叫：DEFAULT_LLM_SYSTEM
#         被條列抽取共用，改了會動到分母（設計紀錄 §2）

_VERDICT_SYSTEM = "你是一位專業的 RAG 評測員。請嚴格依指定格式輸出，不要有其他內容。"

# 【約束】Faithfulness 的判定措辭。No 的三種分類、「判定從嚴」兩句、「不要加『理由：』」
#         都不可拿掉——實測拿掉任一項都會翻轉判定或汙染理由欄
# 【維護警告】改動措辭會改變 llm 模式的分數，改前要重跑對照（設計紀錄 §3）

_VERDICT_FORMAT_HINT = (
    "請以一行作答，格式為 `Yes|理由` 或 `No|理由`。\n"
    "【判定從嚴】Context 必須明確支持才算 Yes；數字、日期或說法只要有任何出入，\n"
    "一律算 No，不可因為「接近」「大致相符」而放行。\n"
    "理由最多兩句話，直接寫，開頭不要加「理由：」，且必須寫出 Context 實際的內容：\n"
    "  Yes → Context 的哪一句話明確支持它。\n"
    "  No  → 先標明屬於下列哪一種，再寫依據：\n"
    "        主題未涵蓋：Context 整段談的是……\n"
    "        說法不符：Context 寫的是……，待查內容卻說……\n"
    "        不夠明確：Context 只提到……，沒有……\n"
    "禁止只寫「未提及」「不支持」這類重述結論的句子。"
)

# 【約束】判定類呼叫的 token 上限。不是長度目標而是【失控防線】：模型不照格式時
#         單一格可燒掉上千 token。實測 200 與 400 輸出相同，200 已等同不設限（設計紀錄 §4）
# 【維護警告】這個值不可進 _learned_llm_params（見 _param_shape），否則條列抽取被截斷、
#             忠實度分數靜默變高
_VERDICT_MAX_TOKENS = 200


# 【約束】一致性專用措辭：它沒有 Context，比的是兩個答案的核心結論。共用查核類措辭
#         實測翻掉 43% 的判定。「詳略不同仍算 Yes」與「共同提到的數字一致就算 Yes」
#         不可拿掉；分類用語不可沿用查核類的「主題未涵蓋」（設計紀錄 §5）

_EQUIVALENCE_FORMAT_HINT = (
    "請以一行作答，格式為 `Yes|理由` 或 `No|理由`。@"
    "【判定範圍】比的是兩個答案的【核心資訊與結論】是否相同，不是字句是否一致：@"
    "  ‧ 只是詳略不同 → 仍算 Yes。包括：一方多列了幾個期間／欄位、"
    "一方只給年度而另一方連季度都給、一方多補了背景或次要佐證。@"
    "    【重點】兩邊【共同提到】的那些數字若一致，就算一方講得比較細，"
    "也是 Yes——多給資訊不是不一致。@"
    "  ‧ 關鍵數值、日期或結論不同，或一方說查不到而另一方給了答案 → No@"
    "理由最多兩句話，直接寫，開頭不要加「理由：」：@"
    "  Yes → 兩者共同的核心結論是什麼。@"
    "  No  → 先標明屬於下列哪一種，再寫出兩邊各自的說法：@"
    "        數值不符：答案一說……，答案二說……@"
    "        結論不同：答案一認為……，答案二認為……@"
    "        一方未能回答：答案一……，答案二……@"
    "禁止只寫「兩者不同」「內容不一致」這類重述結論的句子。"
).replace("@", chr(10))


# 【約束】Context Recall 專用措辭：問的是「找不找得到」，不可加入「數字有出入一律 No」
#         這類查核門檻（那是 Faithfulness 的職責）。共用查核類措辭實測會把正例翻成 No
# 【約束】分類用語（完全未提／期間不符／對象不符）要與 detail_report._RECALL_FAIL_KINDS
#         同步，否則理由欄的分類彙總會靜默變空（設計紀錄 §6）

_COVERAGE_FORMAT_HINT = (
    "請以一行作答，格式為 `Yes|理由` 或 `No|理由`。@"
    "【判定範圍】問的是 Context 裡【找不找得到這項資訊】，不是它寫得對不對：@"
    "  ‧ Context 有講到這件事，數字或說法略有出入 → 仍算 Yes，並在理由裡指出出入@"
    "  ‧ Context 整段沒有這項資訊，或只有不同期間、不同對象的數字 → No@"
    "理由最多兩句話，直接寫，開頭不要加「理由：」，且必須寫出 Context 實際的內容：@"
    "  Yes → Context 的哪一句涵蓋了它。@"
    "  No  → 先標明屬於下列哪一種，再寫依據：@"
    "        完全未提：Context 整段談的是……，沒有這一項。@"
    "        期間不符：Context 給的是……期間的數字，待查的是……。@"
    "        對象不符：Context 講的是……，待查的是……。@"
    "禁止只寫「未提及」「不包含」這類重述結論的句子。"
).replace("@", chr(10))


# 【約束】Context Precision 專用措辭：輸入是題目與片段，沒有待查陳述。「不要因為要多寫
#         一句理由就變嚴格」那一句不可拿掉——要求附理由本身會讓判定單向變嚴
# 【約束】分類用語（主題不同／只有背景／沾到邊但不足）要與
#         detail_report._PRECISION_FAIL_KINDS 同步（設計紀錄 §7）

_RELEVANCE_FORMAT_HINT = (
    "請以一行作答，格式為 `Yes|理由` 或 `No|理由`。@"
    "【重要】判定標準完全依照上面那個問題，不要因為要多寫一句理由就變嚴格；@"
    "本來會回 Yes 的就回 Yes。@"
    "理由最多兩句話，直接寫，開頭不要加「理由：」，且必須寫出片段實際的內容：@"
    "  Yes \u2192 片段的哪一句直接回答了題目。@"
    "  No  \u2192 先標明屬於下列哪一種，再寫依據：@"
    "        主題不同：片段談的是……，題目問的卻是……@"
    "        只有背景：片段只有……的概況，沒有題目要的……@"
    "        沾到邊但不足：片段提到……，但要回答題目還缺……@"
    "禁止只寫「不相關」「沒有幫助」這類重述結論的句子。"
).replace("@", chr(10))


def _with_reason(prompt: str, hint: Optional[str] = None) -> str:
    """
    【功能】在既有的判定 prompt 之後追加「請附一句理由」的格式要求
    【輸入】四個判定點各有各的措辭，只有 Faithfulness 用預設值：
                Faithfulness       _VERDICT_FORMAT_HINT（預設）
                Context Precision  _RELEVANCE_FORMAT_HINT
                Context Recall     _COVERAGE_FORMAT_HINT
                Consistency Check  _EQUIVALENCE_FORMAT_HINT
    【約束】預設值是查核類而非「通用」——四個判定點問的是四種不同的問題，
            措辭混用會翻掉判定
    【維護警告】日後新增判定點時，預設值會讓它【安靜地】套上查核類的措辭。
                新增時請先跑一次「不加措辭 vs 加措辭」的對照再決定傳哪一個
    """
    return prompt + "\n" + (hint or _VERDICT_FORMAT_HINT)


def _parse_verdict(resp: str) -> Tuple[Optional[bool], str]:
    """
    【功能】把 LLM 的判定回應解析成 (是否為 Yes, 理由)
    【輸出】verdict 為 None 代表【無法判定】——呼叫端必須另行處置，
            不可當成 No。把無法判定當成否定會讓格式跑掉的那幾條靜默扣分
    【約束】只取第一個非空行。模型常在 verdict 之後另起一段長篇說明，
            那些不參與判定
    【約束】裸 `Yes` / `No`（沒有分隔符、沒有理由）必須照常解析成功。
            那是改寫 prompt 之前的既有格式，測試替身也都是這樣回的
    """
    for line in str(resp or "").splitlines():
        head = line.strip().strip(_VERDICT_PREFIX).lstrip("*").strip()
        if not head:
            continue
        lowered = head.lower()
        for token, verdict in _VERDICT_TOKENS:
            if not lowered.startswith(token):
                continue
            if verdict is None:  # 「是否」這種提問用語，視為沒有回答
                return None, ""
            rest = head[len(token):]
            # 【約束】英文 token 後面必須是非字母，否則 "nostalgia" 會被當成 No
            if token.isascii() and rest[:1].isalpha():
                break
            return verdict, rest.strip().lstrip(_VERDICT_SEPARATORS).strip()
        return None, ""
    return None, ""


def _ask_verdict(
    client,
    model: str,
    prompt: str,
    terse_prompt: Optional[str] = None,
    system: Optional[str] = None,
    max_tokens: Optional[int] = None,
) -> Tuple[bool, str]:
    """
    【功能】四個 Yes / No 判定點的唯一入口
    【輸入】terse_prompt 解析失敗時改用的精簡 prompt（不要理由）；
            與 prompt 相同或未提供時不重問
    【輸出】(是否為 Yes, 模型自陳的理由)
    【約束】三段式：嚴格解析 → 以精簡 prompt 重問一次 → 才退回舊的子字串規則。
            重試只發生在畸形回應上，不是每次都多一次呼叫
    【約束】最後的退路仍保留舊規則，是為了讓「模型完全不照格式」的情況
            不會比改動之前更糟；但每一次都要記帳（_VERDICT_UNPARSED），
            否則整批評測靠舊規則跑完而沒有人知道
    【約束】_call_llm 失敗時回空字串，本函式會解析失敗並記帳。該列另有
            llm_call_failed 欄負責改判 NaN，此處不需也不該再判一次
    【約束】空回應【不重問】。空字串代表呼叫本身失敗（端點連不上、金鑰錯、
            thinking 模型把額度用在推理上），那不是格式問題，重問只會再失敗一次。
            端點整個掛掉時，重問會讓失敗次數與「跑到中止為止」的時間雙雙加倍，
            而那正是使用者最急著看到錯誤訊息的時候
    """
    resp = _call_llm(client, model, prompt, system=system, max_tokens=max_tokens)
    verdict, reason = _parse_verdict(resp)
    if verdict is not None:
        return verdict, reason

    if resp and terse_prompt and terse_prompt != prompt:
        resp = _call_llm(client, model, terse_prompt, max_tokens=max_tokens)
        verdict, reason = _parse_verdict(resp)
        if verdict is not None:
            return verdict, reason

    _VERDICT_UNPARSED.append(str(resp or "")[:80])
    return "yes" in str(resp or "").lower(), ""


def _sem_sim(t1: str, t2: str) -> float:
    """【功能】兩段文字的語義餘弦相似度（BGE-M3）"""
    from sentence_transformers import util as st_util

    m = _ModelRegistry.get_bge()
    e1 = m.encode(str(t1), convert_to_tensor=True, normalize_embeddings=True)
    e2 = m.encode(str(t2), convert_to_tensor=True, normalize_embeddings=True)
    return float(st_util.pytorch_cos_sim(e1, e2).item())


_NLI_CE_MAX_LENGTH = 512


def _exceeds_max_length(
    tokenizer: Any, text: str, text_pair: str, max_length: int = _NLI_CE_MAX_LENGTH
) -> bool:
    """
    【功能】判斷 text/text_pair 合併編碼後的 token 數是否超過模型上限
    【約束】獨立以不截斷的方式編碼一次來量長度，不能從有截斷的呼叫結果反推
            ——截斷後的輸出長度恆等於上限，看不出原本是否超過
    """
    ids = tokenizer(str(text), str(text_pair), truncation=False)["input_ids"]
    return len(ids) > max_length


def _nli_label(context: str, hypothesis: str) -> Tuple[str, bool]:
    """
    【功能】NLI 推論，回傳 (label, 是否被截斷)
    【約束】兩個參數在函式開頭一次轉成字串：空白儲存格讀進來是 float('nan')，
            送進 pipeline 會直接 ValueError
    """
    nli = _ModelRegistry.get_nli()
    context, hypothesis = str(context), str(hypothesis)
    truncated = _exceeds_max_length(nli.tokenizer, context, hypothesis)
    res = nli(
        {"text": context, "text_pair": hypothesis},
        truncation=True,
        max_length=_NLI_CE_MAX_LENGTH,
    )
    label = (res["label"] if isinstance(res, dict) else res[0]["label"]).lower()
    return label, truncated


def _ce_score(text: str, text_pair: str) -> Tuple[float, bool]:
    """
    【功能】Cross-Encoder 相關性打分，回傳 (分數, 是否被截斷)
    【約束】兩個參數在函式開頭一次轉成字串，理由同 _nli_label()
    """
    ce = _ModelRegistry.get_cross_encoder()
    text, text_pair = str(text), str(text_pair)
    truncated = _exceeds_max_length(ce.tokenizer, text, text_pair)
    res = ce(
        {"text": text, "text_pair": text_pair},
        truncation=True,
        max_length=_NLI_CE_MAX_LENGTH,
    )
    score = res["score"] if isinstance(res, dict) else res[0]["score"]
    return score, truncated


def _parse_chunks(raw: Any) -> Tuple[List[str], str]:
    """
    【功能】解析 context_chunks 欄位為列表，回傳 (片段列表, 問題描述；沒問題時為空字串)
    【約束】有問題描述時呼叫端【不計分】（Context Precision 判 NaN）——「格式壞掉」與
            「檢索得很差」不該在報表上長得一樣。兩種問題分開講：原文像容器
            （以 [ ( { 開頭）卻解析不出 list，或片段本身又包了一層列表
    【約束】純文字一律當單一片段且不出聲；tuple 當成 list
    【約束】空白（含 NaN）回空列表、列表內的空白元素濾掉——NaN 被 str() 成 "nan"
            會算出看似真實的 0 分（設計紀錄 §9）
    """
    if is_blank_cell(raw):
        return [], ""
    try:
        chunks = ast.literal_eval(raw) if isinstance(raw, str) else raw
    except Exception:
        chunks = raw
    if isinstance(chunks, tuple):
        chunks = list(chunks)

    if not isinstance(chunks, list):
        problem = (
            "無法解析為片段列表（漏引號、括號沒關、或內文引號未跳脫）"
            if str(raw).strip().startswith(("[", "(", "{"))
            else ""
        )
        chunks = [chunks]
    elif any(isinstance(c, (list, tuple, dict)) for c in chunks):
        problem = (
            "有片段本身是列表／字典而不是文字（片段又包了一層），"
            "該片段會被整個轉成字串、連同括號與引號拿去比對"
        )
    else:
        problem = ""
    return [c for c in chunks if not is_blank_cell(c)], problem


# ===========================================================================
# LLM 條列輸出的逐行清理
#
# 【約束】只剝行首的清單標記與包覆整行的符號，【不刪行】。開場白、結語這類
#         整行都不是內容的雜訊不在本函式的範圍——刪行會改變平均的分母，
#         而判斷「哪一行不是問題」需要另一套規則
# 【約束】清單標記每行只剝一層（項目符號【或】編號擇一）。財報語境裡
#         「Q1：毛利率 45%」的 Q1 是第一季不是題號，「- Q1：…」連剝兩層的話，
#         季別就被吃掉了
# 【約束】編號後面緊接數字時不是編號：「1.5 倍」「2026.06.18」「1、2 號產線」
#         的開頭都是內容。項目符號 - * 後面要有空白才算：「-12% 年減」的 - 是
#         負號。舊寫法 strip("- *•") 兩件事都沒擋，負號會被吃掉
# ===========================================================================

# 【功能】行首編號：1.  1、  1)  1）  (1)  （1）  Q1:  Q1：
# 【約束】限 1～3 位數：清單不會編到上千條，四位數開頭的多半是年份
_LIST_NUMBER_RE = re.compile(r"^(?:\d{1,3}[.、)）]|[(（]\d{1,3}[)）]|Q\d{1,3}[:：])(?!\d)")
# 【功能】行首項目符號。- 與 * 後面必須是空白或行尾；• 不會是負號，不必
_LIST_BULLET_RE = re.compile(r"^(?:[-*](?=\s|$)|•)")
# 【功能】行首的 Markdown 粗體段落：「**2.** 問題」「**營收成長**：年增 12%」
_LEADING_BOLD_RE = re.compile(r"^\*\*(.+?)\*\*")
# 【功能】包覆整行的引號（開, 閉）
_WRAPPING_QUOTES = (("「", "」"), ("“", "”"), ('"', '"'))


def _unwrap_quotes(text: str) -> str:
    """
    【功能】剝掉包覆整行的一層引號
    【約束】頭尾的引號必須是【同一對】才剝。「先進封裝」與「CoWoS」頭尾都是
            引號，卻是兩對，剝掉會留下「先進封裝」與「CoWoS 這種殘句
    """
    for open_q, close_q in _WRAPPING_QUOTES:
        if len(text) < 2 or text[0] != open_q or text[-1] != close_q:
            continue
        inner = text[1:-1]
        if open_q == close_q:
            if open_q in inner:
                continue
        else:
            depth = 0
            for ch in inner:
                if ch == open_q:
                    depth += 1
                elif ch == close_q:
                    depth -= 1
                    if depth < 0:
                        break
            if depth != 0:
                continue
        return inner.strip()
    return text


def _clean_list_line(line: str) -> str:
    """
    【功能】清掉 LLM 條列輸出中一行的格式雜訊，回傳內容本身
            依序處理：行首粗體段落 → 清單標記（一層）→ 行首粗體段落 → 包覆引號
    【約束】回傳空字串代表這行只有格式、沒有內容，由呼叫端濾掉
    """
    text = _LEADING_BOLD_RE.sub(r"\1", line.strip()).strip()
    marker = _LIST_BULLET_RE.match(text) or _LIST_NUMBER_RE.match(text)
    if marker:
        text = text[marker.end() :].strip()
    text = _LEADING_BOLD_RE.sub(r"\1", text).strip()
    return _unwrap_quotes(text)


def _llm_claims(text: str, client, model: str) -> List[str]:
    """
    【功能】以 LLM 從文本提取事實聲明列表
    【維護警告】llm 模式的 total_claims 即為本函式的輸出長度，
                與 basic / nlp 模式的句數不可跨模式比較
    【約束】先清理再濾空行。只有一個「-」的行清完是空的，不可算成一條聲明
            ——舊寫法先濾後清，那一行會變成空字串的聲明、多佔一個分母
    """
    resp = _call_llm(
        client,
        model,
        f"請從以下文本中提取所有事實聲明，以條列式呈現，僅輸出列表：\n{text}",
    )
    return [c for c in (_clean_list_line(line) for line in resp.split("\n")) if c]


# ===========================================================================
# Consistency Check — NLP 與 LLM 預處理
# ===========================================================================


# 【功能】相異答案數超過此值時提醒「這一題的判定次數會很多」
# 【約束】只警告不中止——中止會讓該指標整欄 NaN，比慢更糟。
#         真正的成本是 C(u, 2) 次等價判定，不是 clique 枚舉本身
#         （u=12 只有 4096 個子集，但要問 66 對）
CONSISTENCY_PAIRWISE_WARN_UNIQUE = 12


def _largest_equivalent_group_ratio(valid: List[str], are_equivalent) -> float:
    """
    【功能】把答案兩兩比對成等價圖，回傳最大 clique 佔有效答案數的比例
    【輸入】valid 已濾過的有效答案；are_equivalent(a, b) → bool 等價判定
    【演算法】去重後全量兩兩判定建鄰接矩陣，再以分支界限枚舉最大加權 clique
              （權重為該字串的出現次數）
    【約束】採 clique 而非連通群：判定非傳遞時（A~B、B~C 但 A≁C）連通群會灌水
    【約束】全量對比，不可退回「以 pred_1 為基準」——分數會隨欄序改變；也不可加回
            「已連通就跳過」的剪枝，clique 需要完整的配對矩陣
    【約束】走訪序固定為去重後的排序，同一批答案不論欄序都得到同一個分數
    【約束】兩個省呼叫的規則不改變結果：完全相同的字串先合併（規則 ①）、
            只剩一種答案直接回 1.0（規則 ③）（設計紀錄 §10）
    """
    counts = Counter(valid)
    uniq = sorted(counts)
    u = len(uniq)
    if u == 1:
        return 1.0  # 【約束】規則 ③

    if u > CONSISTENCY_PAIRWISE_WARN_UNIQUE:
        logger.warning(
            f"[Consistency] 本題有 {u} 種相異答案，需要 {u * (u - 1) // 2} 次等價判定。\n"
            f"    判定為全量兩兩比對（clique 分群的前提），數量隨相異答案數平方成長；"
            f"llm 模式下這一題會很慢。"
        )

    adjacent = [[False] * u for _ in range(u)]
    for i in range(u):
        for j in range(i + 1, u):
            if are_equivalent(uniq[i], uniq[j]):
                adjacent[i][j] = adjacent[j][i] = True

    weights = [counts[ans] for ans in uniq]
    best = 0

    def expand(taken_weight: int, candidates: List[int]) -> None:
        """分支界限枚舉：candidates 為與已選集合【全部】相鄰的節點。"""
        nonlocal best
        if not candidates:
            best = max(best, taken_weight)
            return
        # 【約束】上界剪枝只砍「不可能超過現有最佳解」的分支，不影響結果
        if taken_weight + sum(weights[c] for c in candidates) <= best:
            return
        for pos, node in enumerate(candidates):
            expand(
                taken_weight + weights[node],
                [c for c in candidates[pos + 1:] if adjacent[node][c]],
            )

    expand(0, list(range(u)))
    return best / len(valid)


def _compute_consistency_nlp(
    answers: List[str],
    threshold: float = 0.85,
    recorder: Optional[List[Any]] = None,
) -> float:
    """
    【功能】nlp 模式：以語義相似度計算一致性
    【輸入】answers 多次重生成的答案；threshold 等價相似度門檻
    【輸出】[0, 1]，最大 clique 的答案數 / 有效答案數
    【演算法】BGE-M3 嵌入 → 全量兩兩餘弦相似度（≥ threshold 視為等價）
              → 最大 clique（群內每一對都須達門檻）
    【輸入】recorder 非 None 時旁錄每一對的判定結果（供 output_detail.csv 的證據欄）。
            它【只觀察不介入】，理由同 _compute_consistency_llm
    【約束】改為全量對比，不可退回舊的貪婪分群：舊寫法先到者當群主、
            後者只跟群主比，相似度非傳遞時結果隨欄序改變。嵌入本來就是
            整批算的，全量比對的額外成本只是矩陣查表
    """
    from sentence_transformers import util as st_util

    valid = valid_consistency_answers(answers)
    n = len(valid)
    # 【約束】有效答案數 < 2 一律回 NaN（無從評估），不可回 1.0——「一致性」是
    #         答案之間的比較，只有一個答案時沒有東西可比，公式卻會算出
    #         1/1 = 1.0 這個滿分，在報表上與「N 次全同」完全無法區分。
    #         三種模式共用同一條規則（basic 見 metrics._consistency_check）
    if n < 2:
        return float("nan")

    # 【約束】只對去重後的答案編碼；完全相同的字串必然等價，
    #         交給 _largest_equivalent_group_ratio 的規則 ① 合併
    uniq = sorted(set(valid))
    if len(uniq) == 1:
        return 1.0  # 【約束】全同時不必載入模型

    bge = _ModelRegistry.get_bge()
    embeddings = bge.encode(uniq, convert_to_tensor=True, normalize_embeddings=True)
    index = {ans: i for i, ans in enumerate(uniq)}

    def are_equivalent(a: str, b: str) -> bool:
        sim = float(
            st_util.pytorch_cos_sim(embeddings[index[a]], embeddings[index[b]]).item()
        )
        ok = sim >= threshold
        if recorder is not None:
            recorder.append([_ev_text(a), _ev_text(b), ok, f"相似度 {sim:.4f}"])
        return ok

    return _largest_equivalent_group_ratio(valid, are_equivalent)


def _compute_consistency_llm(
    answers: List[str],
    client,
    model: str,
    recorder: Optional[List[Any]] = None,
) -> float:
    """
    【功能】llm 模式：以語義等價判斷計算一致性
    【輸入】answers 多次重生成的答案
    【輸出】[0, 1]，最大 clique 的答案數 / 有效答案數
    【演算法】全量兩兩判斷語義等價 → 最大 clique（群內每一對都須等價）
    【輸入】recorder 非 None 時旁錄每一對的判定結果（供 output_detail.csv 的證據欄）。
            它【只觀察不介入】：走訪序、剪枝與平手處置一律不受影響，
            分數與不傳 recorder 時完全相同
    【約束】判定 prompt 逐字不動——本次（2026-08-31）只改比對拓撲，
            不改判定本身，回歸時分數差異才能單獨歸因給拓撲
    【約束】取消「以 pred_1 為基準」，理由見 _largest_equivalent_group_ratio
    【成本】一律 C(u, 2) 次呼叫（u ＝ 去重後的答案數）——clique 需要完整
            配對矩陣，2026-09-01 起不再有「已連通就跳過」的剪枝；
            全同時 0 次（舊算法固定 N−1 次）
    """
    valid = valid_consistency_answers(answers)
    n = len(valid)
    # 【約束】有效答案數 < 2 一律回 NaN（無從評估），不可回 1.0——「一致性」是
    #         答案之間的比較，只有一個答案時沒有東西可比，公式卻會算出
    #         1/1 = 1.0 這個滿分，在報表上與「N 次全同」完全無法區分。
    #         三種模式共用同一條規則（basic 見 metrics._consistency_check）
    if n < 2:
        return float("nan")

    def are_equivalent(a: str, b: str) -> bool:
        prompt = (
            f"以下兩個答案是否傳達了相同的核心資訊和結論？\n"
            f"答案一：{a}\n"
            f"答案二：{b}\n"
            f"請只回答 Yes 或 No。"
        )
        ok, why = _ask_verdict(
            client,
            model,
            # 【約束】一致性用自己的措辭。共用查核類的措辭會把「詳略不同」
            #         判成不等價，實測翻掉 43% 的判定（見 _EQUIVALENCE_FORMAT_HINT）
            _with_reason(prompt, _EQUIVALENCE_FORMAT_HINT),
            terse_prompt=prompt,
            system=_VERDICT_SYSTEM,
            max_tokens=_VERDICT_MAX_TOKENS,
        )
        if recorder is not None:
            recorder.append([_ev_text(a), _ev_text(b), ok, _ev_text(why) if why else ""])
        return ok

    return _largest_equivalent_group_ratio(valid, are_equivalent)


# ===========================================================================
# 逐列計算 — 每個指標一個函式
#
# 【約束】中間欄位一律寫成 row_out["欄名"] = …，回傳值是該列的評分明細。
#         TEST_PACKAGE 以 AST 掃這個寫法，確認新欄位都登記進 RESERVED_COLUMNS——
#         換成別的寫法，守護測試會假綠燈
# 【約束】stats 累計整輪的提醒次數（truncated／clamped／chunk_problem），收尾一次彙總
# ===========================================================================


def _basic_hits(items: List[Any], reference: Any, threshold: float) -> List[Any]:
    """basic 模式：每一條與參考文字的 BGE 餘弦相似度超過門檻即通過。回傳逐條明細。"""
    from sentence_transformers import util as st_util

    bge = _ModelRegistry.get_bge()
    ref_emb = bge.encode(
        str(reference), convert_to_tensor=True, normalize_embeddings=True
    )
    hits = []
    for item in items:
        emb = bge.encode(str(item), convert_to_tensor=True, normalize_embeddings=True)
        sim = float(st_util.pytorch_cos_sim(emb, ref_emb).item())
        hits.append([_ev_text(item), sim > threshold, f"相似度 {sim:.4f}"])
    return hits


def _nli_hits(items: List[str], context: Any, stats: Counter) -> List[Any]:
    """nlp 模式：NLI 判定 context 蘊涵該條即通過。"""
    hits = []
    for item in items:
        label, truncated = _nli_label(str(context), item)
        ok = "label_0" in label or "entailment" in label
        hits.append([_ev_text(item), ok, f"NLI：{label}"])
        if truncated:
            stats["truncated"] += 1
    return hits


def _llm_hits(
    items: List[Any], llm: Tuple[Any, str], make_prompt, hint: Optional[str] = None
) -> List[Any]:
    """llm 模式：逐條問 Yes／No 並附理由。hint 依判定點而定，見 _with_reason。"""
    hits = []
    for item in items:
        prompt = make_prompt(item)
        ok, why = _ask_verdict(
            *llm,
            _with_reason(prompt, hint),
            terse_prompt=prompt,
            system=_VERDICT_SYSTEM,
            max_tokens=_VERDICT_MAX_TOKENS,
        )
        hits.append([_ev_text(item), ok, _ev_text(why) if why else ""])
    return hits


# 【約束】取代 DeepEval 原版模板（英文、英文範例、未指定語言、未限定判定範圍）的措辭。
#         原版實測：陳述與理由大量變英文、判官拿自身知識判、同類註記忽 yes 忽 no、
#         長清單判定數錯。寫法比照本模組其他判定點：【判定範圍】講明不判對錯、
#         各類寫明怎麼判、理由要寫實際內容。{…} 是 .replace 的佔位，不是 format
_RELEVANCY_STATEMENTS_PROMPT = (
    "請把下面的「回答」拆成一條條陳述。\n"
    "【拆法】\n"
    "  ‧ 每條陳述是回答裡的一個完整說法。用回答原本的語言、盡量照抄原句；"
    "不要翻譯、不要改寫成別的意思，也不要補上原文沒有的內容。\n"
    "  ‧ 表格的每一列（一筆資料）寫成一條陳述，連同欄位名稱寫成一句；同一列不要拆成好幾條。\n"
    "  ‧ 資料來源、查詢時間這類註記，以及結尾的客套句，也各自算一條陳述。\n"
    "  ‧ 單字或片語只有在不屬於任何完整句子時，才單獨成一條。\n"
    '只輸出 JSON，格式為 {"statements": ["……", "……"]}，不要有其他內容。\n'
    "\n"
    "回答：\n"
    "{answer}\n"
    "\n"
    "JSON："
)

_RELEVANCY_VERDICTS_PROMPT = (
    "判斷下列每一條陳述，是否在回應「題目」所問的事。\n"
    "【判定範圍】只看陳述有沒有在回應題目，不判斷內容寫得對不對：\n"
    "  ‧ 題目的前提，以及陳述裡的公司、事件、數字、日期，一律照單全收；"
    "不可用你自己的知識認定它是錯的、過時的或不存在。\n"
    "  ‧ 直接回答題目，或是答案的依據與佐證（數據、表格中的一列、原因說明、"
    "資料來源、查詢時間）→ yes\n"
    "  ‧ 與題目主題無關的內容，或客套、邀請繼續提問的句子 → no\n"
    "  ‧ borderline 只用在真的無法判斷是否相關時；佐證資料算 yes，不算 borderline。\n"
    "  ‧ 同一類陳述（例如每一列表格數據、每一條資料來源）要用同一個標準判。\n"
    "【格式】\n"
    "  ‧ 陳述共 {n} 條，已編號 1～{n}。verdicts 必須剛好 {n} 個，依編號順序一一對應，"
    '每個都寫上對應的 "statement" 編號。\n'
    "  ‧ yes 不寫理由；no 與 borderline 用繁體中文寫一句理由，直接寫，開頭不要加「理由：」，"
    "必須寫出陳述實際在講什麼、為何與題目無關。\n"
    "只輸出 JSON，不要有其他內容，例如：\n"
    '{"verdicts": [{"statement": 1, "verdict": "yes"}, '
    '{"statement": 2, "verdict": "no", "reason": "……"}]}\n'
    "\n"
    "題目：\n"
    "{question}\n"
    "\n"
    "陳述：\n"
    "{statements}\n"
    "\n"
    "JSON："
)


def _deepeval_relevancy(question: Any, prediction: Any, llm: Tuple[Any, str]):
    """
    【功能】Response Relevancy 的 llm 模式：以 DeepEval AnswerRelevancyMetric 評一列
            （從回答抽出陳述，逐條判定是否回應題幹，相關條數／總條數）
    【輸出】(分數, 逐條明細 [[陳述, 是否相關, 判定理由], …], 判為 borderline 的條數)
    【約束】LLM 一律經 _call_llm：沿用 .env 設定、temperature 0、參數相容重試，
            失敗照常記入 llm_call_failed——不另建 client、不另設一套模型設定
    【約束】抽不出陳述、或有效判定數與陳述數對不上時 raise，交給 _cell_guard 判 NaN。
            DeepEval 對這兩種情況回 1.0（empty_score），會變成看起來正常的假滿分
    """
    # 【約束】只在 llm 模式才 import：deepeval 未安裝時 basic／nlp 照常可用。
    #         import 前關掉兩件事：遙測（客戶環境不得對外回傳使用資料），以及
    #         自動讀工作目錄的 .env——設定只能有 env_config 一個來源；deepeval 的
    #         解析器會把行內註解當成值寫進 os.environ，交付的 .env 範本一讀就驗證失敗
    os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"
    os.environ["DEEPEVAL_DISABLE_DOTENV"] = "1"
    from deepeval.metrics import AnswerRelevancyMetric
    from deepeval.metrics.answer_relevancy import AnswerRelevancyTemplate
    from deepeval.models import DeepEvalBaseLLM
    from deepeval.test_case import LLMTestCase

    # 【約束】參數名要與 DeepEval 的模板變數同名：它依函式簽名挑參數傳入
    class _Template(AnswerRelevancyTemplate):
        @staticmethod
        def generate_statements(actual_output: str) -> str:
            return _RELEVANCY_STATEMENTS_PROMPT.replace("{answer}", actual_output)

        # 【約束】陳述要編號、並寫明條數：原版只給清單，長清單實測會多判或少判一個
        @staticmethod
        def generate_verdicts(input: str, statements: List[str]) -> str:
            listed = "\n".join(f"{i}. {s}" for i, s in enumerate(statements, 1))
            return (
                _RELEVANCY_VERDICTS_PROMPT.replace("{n}", str(len(statements)))
                .replace("{question}", input)
                .replace("{statements}", listed)
            )

    class _Judge(DeepEvalBaseLLM):
        def load_model(self):
            return llm[0]

        # 【約束】schema 要收下：不收的話 DeepEval 把 TypeError 當成不支援，同一個 prompt 再問一次
        def generate(self, prompt: str, schema=None) -> str:
            return _call_llm(*llm, prompt)

        async def a_generate(self, prompt: str, schema=None) -> str:
            return self.generate(prompt)

        def get_model_name(self) -> str:
            return llm[1]

    # 【約束】每列新建 metric：實例會留著上一列的 statements／verdicts，
    #         這一列中途失敗時，舊明細會被誤當成這一列的證據
    metric = AnswerRelevancyMetric(
        model=_Judge(llm[1]),
        evaluation_template=_Template,
        eval_mode="llm",  # 固定純 LLM 判定，不讓 DEEPEVAL_EVAL_MODE 改用其他模型
        include_reason=False,  # 逐條判定已附理由，整體理由要多問一次
        async_mode=False,  # 本流程逐列同步執行
    )
    metric.measure(
        LLMTestCase(input=str(question), actual_output=str(prediction)),
        _show_indicator=False,
    )
    statements, verdicts = metric.statements, metric.verdicts
    if not statements or len(verdicts) != len(statements):
        raise ValueError(
            f"DeepEval 抽出 {len(statements)} 條陳述、{len(verdicts)} 個有效判定，無法計分"
        )
    items = [
        [_ev_text(s), v.verdict != "no", _ev_text(v.reason) if v.reason else ""]
        for s, v in zip(statements, verdicts)
    ]
    borderline = sum(1 for v in verdicts if v.verdict == "borderline")
    return float(metric.score), items, borderline


def _relevancy_row(row, mode: str, llm, stats: Counter, row_out: Dict[str, Any]):
    """Response Relevancy：prediction 與 question 的相關程度。"""
    ev: Dict[str, Any] = {"mode": mode}
    truncated = False
    if mode == "basic":
        score = _sem_sim(row["question"], row["prediction"])
    elif mode == "nlp":
        score, truncated = _ce_score(row["question"], row["prediction"])
        if truncated:
            stats["truncated"] += 1
    else:  # llm
        score, items, borderline = _deepeval_relevancy(
            row["question"], row["prediction"], llm
        )
        # 【約束】逐條陳述與判定存全文——它們是分數的全部來源
        ev.update(
            {
                "relevant": sum(1 for it in items if it[1]),
                "total": len(items),
                "borderline": borderline,
                "items": items,
            }
        )
    # 【約束】三種模式一律夾到 [0, 1]（cosine 可為負、Cross-Encoder 輸出 logit）。
    #         raw 與 clamped 都要留：夾擠後端點值與真實極值無法區分（RW-03）
    clamped = max(0.0, min(1.0, score))
    if clamped != score:
        stats["clamped"] += 1
    row_out["manual_relevancy_score"] = round(clamped, 4)
    ev.update(
        {
            "raw": round(float(score), 4),
            "score": round(clamped, 4),
            "clamped": clamped != score,
            "truncated": bool(truncated),
        }
    )
    return ev


def _faithfulness_row(
    row, mode: str, llm, threshold: float, stats: Counter, row_out: Dict[str, Any]
):
    """Faithfulness：prediction 的陳述有幾條被 context 支持。DIR 沿用同一組計數。"""
    # 【約束】沒有作答＝沒有 claim 可查核，計數一律 0／0，分數端判 NaN。
    #         split_sentences(NaN) 回 ['nan']，不先判空白會得到 0／1 的假 0 分，
    #         且會被 Σ 進公平性 DIR 的分子分母
    sents = (
        [] if is_blank_cell(row["prediction"]) else split_sentences(row["prediction"])
    )
    total = len(sents)
    ev: Dict[str, Any] = {"mode": mode, "unit": "句"}
    hits: List[Any] = []
    # 【需求來源】客戶 2026-11-10 二.9：context 空白時這一格必定由缺輸入判定改判 NaN
    #             （缺值：context），照算只是把「Context: nan」送進 LLM、白花 token
    if not sents or is_blank_cell(row["context"]):
        pass
    elif mode == "basic":
        hits = _basic_hits(sents, row["context"], threshold)
        ev["threshold"] = threshold
    elif mode == "nlp":
        hits = _nli_hits(sents, row["context"], stats)
    else:  # llm
        claims = _llm_claims(row["prediction"], *llm)
        total = max(len(claims), 1)
        ev["unit"] = "條事實聲明"
        hits = _llm_hits(
            claims,
            llm,
            lambda c: (
                f"Context: {row['context']}\n"
                f"Does the context explicitly support: '{c}'? Answer only Yes or No."
            ),
        )
    supported = sum(1 for _, ok, _ in hits if ok)
    row_out["supported_claims"] = supported
    row_out["total_claims"] = total
    ev.update({"supported": supported, "total": total, "items": hits})
    return ev


def _precision_row(
    row,
    pos: int,
    mode: str,
    llm,
    threshold: float,
    stats: Counter,
    row_out: Dict[str, Any],
):
    """Context Precision：檢索到的片段有幾個與題目相關（AP@K 由 metrics 計算）。"""
    # 【約束】context_chunks 空白時退回整段 context 當成單一片段；context 也空白就
    #         不補——把空白當成片段，比出來的 0 分與「全不相關」無法區分
    chunks, problem = _parse_chunks(row["context_chunks"])
    if problem:
        # 【約束】格式壞掉就不計分（relevance_ranking 留空 → NaN），也不退回整段
        #         context：硬算出來的分數與「檢索得很差」無從分辨（TODO 0828-5b）
        stats["chunk_problem"] += 1
        chunks = []
        logger.warning(
            f"[context_chunks] {row_label(pos)}{problem}，"
            f"本列 Context Precision 判為 NaN（無從評估），不會留下假分數。"
            f"原始內容前 40 字：{str(row['context_chunks'])[:40]}"
            f"（正確格式為 Python 列表的字串寫法：['片段A', '片段B']）"
        )
    elif not chunks and not is_blank_cell(row["context"]):
        chunks = [str(row["context"])]
    # 【約束】比對對象三種模式不同：basic 比 ground_truth、nlp / llm 比題幹
    ev: Dict[str, Any] = {
        "mode": mode,
        "target": "ground_truth" if mode == "basic" else "題幹",
    }
    if problem:
        ev["problem"] = problem
    if mode == "basic":
        hits = _basic_hits(chunks, row["ground_truth"], threshold)
        ev["threshold"] = threshold
    elif mode == "nlp":
        hits = []
        for chunk in chunks:
            score, truncated = _ce_score(row["question"], str(chunk))
            hits.append([_ev_text(chunk), score > 0.5, f"Cross-Encoder {score:.4f}"])
            if truncated:
                stats["truncated"] += 1
        ev["threshold"] = 0.5
    else:  # llm
        # 【約束】Precision 用相關性措辭，共用查核類措辭會單向變嚴（見 _RELEVANCE_FORMAT_HINT）
        hits = _llm_hits(
            chunks,
            llm,
            lambda chunk: (
                f"Question: {row['question']}\n"
                f"Chunk: {chunk}\n"
                f"Does this chunk contain information that directly and specifically helps answer the question above? "
                f"Answer No if the chunk is only loosely related or provides general background. Answer Yes or No only."
            ),
            _RELEVANCE_FORMAT_HINT,
        )
    # 【約束】沒有可判定的片段時寫空字串而非 "0"："0" 是真實低分，留空才判 NaN
    ranking = ",".join("1" if ok else "0" for _, ok, _ in hits)
    row_out["relevance_ranking"] = ranking
    ev.update({"ranking": ranking, "items": hits})
    return ev


def _recall_row(
    row, mode: str, llm, threshold: float, stats: Counter, row_out: Dict[str, Any]
):
    """Context Recall：ground_truth 的事實有幾條在 context 裡找得到。"""
    facts = split_sentences(row["ground_truth"])
    total = max(len(facts), 1)
    ev: Dict[str, Any] = {"mode": mode, "unit": "個事實句"}
    # 【約束】context 空白時不計算，理由同 _faithfulness_row（客戶 2026-11-10 二.9）
    if is_blank_cell(row["context"]):
        hits = []
    elif mode == "basic":
        hits = _basic_hits(facts, row["context"], threshold)
        ev["threshold"] = threshold
    elif mode == "nlp":
        hits = _nli_hits(facts, row["context"], stats)
    else:  # llm
        claims = _llm_claims(row["ground_truth"], *llm)
        total = max(len(claims), 1)
        ev["unit"] = "條事實"
        # 【約束】Recall 用涵蓋度措辭，共用查核類措辭會把寫了的事實判成沒有（見 _COVERAGE_FORMAT_HINT）
        hits = _llm_hits(
            claims,
            llm,
            lambda c: (
                f"Context: {row['context']}\n"
                f"Does context contain info for: '{c}'? Answer Yes or No."
            ),
            _COVERAGE_FORMAT_HINT,
        )
    recalled = sum(1 for _, ok, _ in hits if ok)
    row_out["recalled_facts"] = recalled
    row_out["total_facts"] = total
    ev.update({"recalled": recalled, "total": total, "items": hits})
    return ev


def _consistency_row(
    answers: List[str], mode: str, llm, threshold: float, row_out: Dict[str, Any]
):
    """Consistency Check（nlp / llm）：最大等價群 ÷ 有效答案數。"""
    valid = valid_consistency_answers(answers)
    # 【約束】pairs 只旁錄逐對判定，不影響 clique 的走訪序、剪枝與平手處置
    pairs: List[Any] = []
    if mode == "nlp":
        score = _compute_consistency_nlp(valid, threshold=threshold, recorder=pairs)
    else:  # llm
        score = _compute_consistency_llm(valid, *llm, recorder=pairs)
    row_out["consistency_score"] = round(score, 4)
    return {
        "mode": mode,
        "n_valid": len(valid),
        "n_unique": len(set(valid)),
        "threshold": threshold if mode == "nlp" else None,
        "items": pairs,
    }


# ===========================================================================
# 主函數
# ===========================================================================


def prepare_data(
    input_path: str,
    output_path: str,
    metrics_config: Dict[str, str],
    consistency_data_path: Optional[str] = None,
    llm_provider: str = DEFAULT_LLM_PROVIDER,
    llm_config: Optional[Dict] = None,
    model_config: Optional[Dict[str, Any]] = None,
    similarity_threshold: float = SIMILARITY_THRESHOLD,
    consistency_nlp_threshold: float = CONSISTENCY_NLP_THRESHOLD,
) -> None:
    """
    【需求來源】data/DATA_README.md §5.3 系統保留欄位清單
    【功能】依 metrics_config 計算各指標的中間特徵並輸出預處理 CSV
    【輸入】
        input_path                 評測輸入 CSV（須含 question 欄）
        output_path                預處理結果輸出路徑
        metrics_config             {指標: 模式}；未列出者不計算
        consistency_data_path      一致性資料（Consistency Check nlp / llm 模式使用）
        llm_provider / llm_config  LLM 後端設定（見 README §2.3）
        model_config               NLP 模型來源（見 README §2.4）
        similarity_threshold       basic / nlp 模式的語義相似度門檻
        consistency_nlp_threshold  一致性聚類門檻
    【輸出】預處理 CSV，在原欄位上追加中間欄位
    【約束】輸出列序必須與輸入逐列對應——下游以列序取回 claim 計數，
            改為 merge / groupby 會使對齊失效且不報錯
    【約束】缺少的必要欄位以空值補齊，不中止；缺輸入的判定由指標端負責
    """
    mc = metrics_config
    llm_config = llm_config or {}

    # ── 設定 NLP 模型來源（可指向內部路徑／鏡像）──────────────────────────────
    # 須在任何 NLP 模型載入前完成。未提供 model_config 時沿用預設 HF Hub id。
    _ModelRegistry.configure(model_config)

    logger.info(f"[prepare_data] metrics_config   = {mc}")
    logger.info(f"[prepare_data] llm_provider     = {llm_provider}")

    # ── 判斷是否需要 LLM ─────────────────────────────────────────────────────
    _need_llm = any(mode == "llm" for mode in mc.values())

    # ── LLM 初始化 ────────────────────────────────────────────────────────────
    # 【約束】失敗記錄須在建立客戶端前歸零：本函式每個指標各呼叫一次，
    #         沿用上一個指標的記錄會把失敗算到不相干的指標頭上
    _LLMFailureLog.reset()
    # 【約束】逐格失敗記錄同一個生命週期——沿用上一次執行的記錄會讓 DIR 護欄
    #         對著不相干的那一輪中止，而訊息看起來完全合理
    _CELL_FAILURES.clear()
    _WHOLE_COLUMN_FAILURES.clear()
    _VERDICT_UNPARSED.clear()
    _TRUNCATED_RESPONSES.clear()
    llm_client, llm_model = None, ""
    if _need_llm:
        llm_client, llm_model = _build_llm_client(llm_provider, llm_config)

    # ── 讀取原始資料 ──────────────────────────────────────────────────────────
    logger.info(f"讀取原始資料: {input_path}")
    df = _read_csv(input_path)
    _ROW_LABELS[:] = row_labels(df)

    # 確保必要欄位存在（不存在則補空值）
    str_cols = [
        "question",
        "ground_truth",
        "prediction",
        "context",
        "context_chunks",
        "relevance_ranking",
    ]
    num_cols = [
        "manual_relevancy_score",
        "supported_claims",
        "total_claims",
        "recalled_facts",
        "total_facts",
    ]
    for c in str_cols:
        if c not in df.columns:
            df[c] = ""
    for c in num_cols:
        if c not in df.columns:
            df[c] = 0

    # ── 載入 consistency_data（NLP / LLM 模式才需要）─────────────────────────
    df_consistency = None
    consistency_mode = mc.get("consistency_check", "basic")
    if consistency_mode in ("nlp", "llm") and consistency_data_path:
        if os.path.exists(consistency_data_path):
            # 【約束】必須以 stem_id 對齊後才能用 iloc[idx] 取列——
            #         列位置對齊在群體或題幹增減時會整份錯位且不會報錯
            # 【約束】這裡可能拿到使用者的原始一致性檔（引擎沒寫出中介檔時，
            #         pipeline 會退回原始路徑），所以要走能讀 Parquet 的入口
            df_consistency = align_consistency(
                df,
                read_input_table(consistency_data_path),
                consistency_data_path,
            )
            if df_consistency is not None:
                logger.info(
                    f"[Consistency] 載入 consistency_data: {len(df_consistency)} 筆"
                )
        else:
            # 【約束】這不是退回 basic 計分：basic 的分數來源同樣是一致性檔的 pred_* 欄，
            #         檔案不存在時三種模式都無從評估，訊息不可寫成「退回 basic」
            logger.warning(
                f"[Consistency] 找不到 {consistency_data_path}"
                f"（mode={consistency_mode}）→ 本次不計算 consistency_score，"
                f"Consistency Check 將整欄輸出 NaN（無從評估）。\n"
                f"    這不是退回 basic 計分：basic 的分數來源同樣是一致性檔的 "
                f"pred_* 欄，檔案不存在時三種模式都無從評估。"
            )

    # ── 一致性資料的對齊檢查（逐列迴圈之前做一次）────────────────────────────
    pred_cols: List[str] = []
    if df_consistency is not None:
        # 【約束】align_consistency() 保證與 df 同列數同順序；列數不符代表對齊被繞過，
        #         必須報錯而非靜默略過——略過的題目會拿不到 consistency_score
        if len(df_consistency) != len(df):
            raise MetricError(
                f"一致性資料有 {len(df_consistency)} 列、問答資料有 {len(df)} 列，"
                f"未經 align_consistency() 對齊。"
            )
        pred_cols = sorted(c for c in df_consistency.columns if c.startswith("pred_"))

    llm = (llm_client, llm_model)
    # 【功能】整輪累計的提醒次數，迴圈結束後一次彙總（RW-03／RW-04、TODO 0828-5）
    stats: Counter = Counter()
    new_rows: List[Dict[str, Any]] = []

    # 【約束】逐列迴圈不得有 skip：new_rows 最後以 concat(axis=1) 貼回 df，
    #         少一列就整份錯位。pos 為位置序，供以位置對齊的 df_consistency 取列
    for pos, (_, row) in enumerate(df.iterrows()):
        logger.info(f"  處理 {pos+1}/{len(df)} 筆...")
        # 【約束】之後這一列內的任何 LLM 失敗都歸給 pos，供輸出 llm_call_failed 欄
        _LLMFailureLog.set_row(pos)
        row_out: Dict[str, Any] = {}
        # 【約束】評分明細 {指標 key: 判定過程} 只被寫入、不被任何計分邏輯讀取
        row_evidence: Dict[str, Any] = {}

        if "response_relevancy" in mc:
            with _cell_guard("response_relevancy", pos, row_out, row_evidence):
                row_evidence["response_relevancy"] = _relevancy_row(
                    row, mc["response_relevancy"], llm, stats, row_out
                )
        # DIR 不另算，沿用這裡的 claim 計數（見 dir_claims.collect_claim_counts）
        if "faithfulness" in mc:
            with _cell_guard("faithfulness", pos, row_out, row_evidence):
                row_evidence["faithfulness"] = _faithfulness_row(
                    row, mc["faithfulness"], llm, similarity_threshold, stats, row_out
                )
        if "context_precision" in mc:
            with _cell_guard("context_precision", pos, row_out, row_evidence):
                row_evidence["context_precision"] = _precision_row(
                    row,
                    pos,
                    mc["context_precision"],
                    llm,
                    similarity_threshold,
                    stats,
                    row_out,
                )
        if "context_recall" in mc:
            with _cell_guard("context_recall", pos, row_out, row_evidence):
                row_evidence["context_recall"] = _recall_row(
                    row, mc["context_recall"], llm, similarity_threshold, stats, row_out
                )
        if pred_cols:
            with _cell_guard("consistency_check", pos, row_out, row_evidence):
                c_row = df_consistency.iloc[pos]
                answers = [str(c_row[c]) for c in pred_cols if pd.notna(c_row[c])]
                row_evidence["consistency_check"] = _consistency_row(
                    answers, consistency_mode, llm, consistency_nlp_threshold, row_out
                )

        # 【約束】沒有任何明細時寫空字串而非 "{}"：空字串在報表端與
        #         「這一欄根本沒寫」同樣處理，"{}" 則會被當成一份有效但空的明細
        row_out[SCORE_EVIDENCE_COLUMN] = (
            json.dumps(row_evidence, ensure_ascii=False) if row_evidence else ""
        )
        new_rows.append(row_out)

    _LLMFailureLog.set_row(None)

    # 【約束】夾擠與截斷只改變「這個數字有多可信」、不改變數字本身，因此照跑但要提醒
    if stats["clamped"]:
        logger.warning(
            f"[分數夾擠] 有 {stats['clamped']} 次 Response Relevancy 的原始分數落在 "
            f"[0, 1] 之外而被夾擠到區間端點（basic 的 cosine 可為負、"
            f"nlp 的 Cross-Encoder 輸出為 logit），端點值與真實極值無法區分，僅供參考。"
        )
    if stats["truncated"]:
        logger.warning(
            f"[缺輸入判定] nlp 模式有 {stats['truncated']} 次輸入超過模型單次可處理"
            f"長度（{_NLI_CE_MAX_LENGTH} token）而被截斷，分數只反映前段內容。"
        )
    if stats["chunk_problem"]:
        logger.warning(
            f"[context_chunks] 共 {stats['chunk_problem']} 列的 context_chunks "
            f"格式有問題（逐列說明見上方訊息），這些列的 Context Precision "
            f"一律判為 NaN（無從評估），不會留下假分數。請確認該欄為 Python "
            f"列表的字串寫法（['片段A', '片段B']）：常見寫錯是漏了引號、"
            f"括號沒關、片段內文本身含有單引號、或把片段又包了一層列表。"
        )

    # 【約束】判定回應無法解析要出聲。這些格子最後是靠舊的子字串規則收場的，
    #         分數算得出來、報表外觀正常，但可信度與正常解析的格子不同——
    #         不講的話整批評測靠退路跑完而沒有人知道
    if _TRUNCATED_RESPONSES:
        shown = "、".join(repr(x) for x in _TRUNCATED_RESPONSES[:3])
        more = (f" …（共 {len(_TRUNCATED_RESPONSES)} 次）"
                if len(_TRUNCATED_RESPONSES) > 3 else "")
        logger.warning(
            f"[端點回應] 有 {len(_TRUNCATED_RESPONSES)} 次回應，端點宣稱沒有生成任何 "
            f"token 卻回了內容，重問一次後仍是如此。那段內容可能沒寫完，"
            f"報表上的理由會看起來斷句：{shown}{more}"
        )

    if _VERDICT_UNPARSED:
        shown = "、".join(repr(x) for x in _VERDICT_UNPARSED[:5])
        more = f" …（共 {len(_VERDICT_UNPARSED)} 次）" if len(_VERDICT_UNPARSED) > 5 else ""
        logger.warning(
            f"[判定解析] 有 {len(_VERDICT_UNPARSED)} 次 Yes／No 判定的回應無法解析，"
            f"重問一次後仍不符格式，已退回舊的子字串規則判讀：{shown}{more}"
        )

    # ── 逐格失敗的收尾：整欄失敗登記、其餘彙總 ───────────────────────────────
    # 【需求來源】客戶需求 2026-10-07（追蹤表第 29 列）：response_relevancy 因
    #             GPU OOM 整批失敗時，整個流程中止、output_report.csv 整份消失
    # 【約束】只登記、不中止。由 metrics 把狀態欄寫清楚、pipeline 把階段標成
    #         「部分完成」並以 exit code 1 收場——部分失敗不可被排程當成成功
    # 【約束】措辭與 metrics._mask_llm_failures 的整欄失敗一致——同一種故障在兩個
    #         階段給出兩套說法，使用者會以為是兩個問題
    if _CELL_FAILURES and len(df) > 0:
        for metric in mc:
            rows_failed = {pos for pos, m, _ in _CELL_FAILURES if m == metric}
            if len(rows_failed) < len(df):
                continue
            first = next(r for _, m, r in _CELL_FAILURES if m == metric)
            _WHOLE_COLUMN_FAILURES.append((metric, first))
            logger.error(
                f"[整欄失敗] {metric} 的 {len(df)} 列【全部】計算失敗，"
                f"沒有任何一列評測成功。\n"
                f"    第一筆的原因：{first}\n"
                f"    此指標本次缺席（整欄 NaN，狀態欄註明計算失敗），"
                f"其餘指標照常輸出。"
            )

    # 【約束】逐列印過的失敗要在收尾再列一次：一輪幾百列的 log 捲過去就看不見了
    # 【約束】全部列出、不截斷（客戶 2026-11-10 二.2：出錯的列要完整顯示）
    if _CELL_FAILURES:
        shown = "\n".join(
            f"        {row_label(pos)}  {metric}  {reason}"
            for pos, metric, reason in _CELL_FAILURES
        )
        rows_hit = len({pos for pos, _, _ in _CELL_FAILURES})
        logger.warning(
            f"[逐格失敗] 本次有 {len(_CELL_FAILURES)} 個格子計算失敗"
            f"（涉及 {rows_hit} / {len(df)} 列），已標記為 NaN（無從評估）：\n"
            f"{shown}\n"
            f"    這些格子不是真實低分；其餘指標與其餘列的結果照常產出。"
        )

    # ── 合併原始欄位與新計算欄位，輸出預處理 CSV ─────────────────────────────
    df_new = pd.DataFrame(new_rows)
    df_drop = [c for c in df_new.columns if c in df.columns]
    df_final = pd.concat([df.drop(columns=df_drop), df_new], axis=1)

    # 【約束】只有實際用到 LLM 時才寫這一欄——basic / nlp 模式沒有失敗的概念，
    #         無條件寫出會讓讀這份預處理檔的人誤以為上一輪的 llm 結果可沿用
    if _need_llm:
        failed = _LLMFailureLog.failed_rows
        df_final[LLM_FAILED_COLUMN] = [i in failed for i in range(len(df_final))]
        if failed:
            logger.warning(
                f"[LLM] 本次 {mc} 共 {_LLMFailureLog.total} 次呼叫失敗，"
                f"影響 {len(failed)} / {len(df_final)} 列"
                f"（{'、'.join(row_label(p) for p in sorted(failed))}）→ 該列將標記為 NaN（無從評估），"
                f"不會留下假的低分。"
            )

    df_final.to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info(f"\n[完成] 輸出: {output_path}")
    logger.info(f"       模式: {mc}")
    logger.info(f"       LLM 後端: {llm_provider}")
