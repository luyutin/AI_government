"""
generative_model_eval.env_config — .env 設定的載入與驗證

【需求來源】2026-08-07 回饋：MODEL_CONFIG / LLM_CONFIG / LLM_PROVIDER
            連同 API 金鑰一律移至 .env，並以扁平變數表示；
            且設定有問題時要指名是哪一個變數
【功能】讀 .env → 組出 llm_provider / llm_config / model_config → 逐項驗證
【輸入】交付包根目錄（.env 與 .env.example 所在處）
【輸出】EnvConfig，可直接餵給 EvalSettings
【約束】本模組是 .env 變數名稱的唯一事實來源。run_eval.py 不得自己寫
        os.getenv("...")——兩處各寫一份，改名時只會改到其中一處
【約束】只依賴 common 與 prepare。模型來源的變數名沿用 prepare 既有的那一組
        （BGE_MODEL_PATH 等），不另立第二套名稱：同一個設定兩個名字，
        使用者設了其中一個卻沒生效時完全無從察覺
【維護警告】驗證訊息一律要帶「.env 變數名稱」。只說「設定不完整」的話，
            使用者得自己在文件與程式碼之間反推是哪一行寫錯
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .common import MetricError, ensure_utf8_output, mask_secret
from .prepare import (
    _DEFAULT_LLM_CONFIGS,
    _ENV_HF_ENDPOINT,
    _ENV_LOCAL_FILES_ONLY,
    _LLM_ENV_VARS,
    _MODEL_SOURCE_ENV_VARS,
    SUPPORTED_LLM_PROVIDERS,
    _ModelRegistry,
    _resolve_model_source,
    check_llm_connection,
    check_nlp_model,
    required_nlp_models,
)

DOTENV_FILENAME = ".env"

_ENV_LLM_PROVIDER = "LLM_PROVIDER"

_TRUE_TOKENS = ("1", "true", "yes")
_FALSE_TOKENS = ("", "0", "false", "no")

# 【功能】判斷 BGE_MODEL_PATH 這類值是「本地路徑」還是「Hugging Face Hub id」
# 【約束】Hub id 形如 BAAI/bge-m3，不是檔案系統路徑，不可拿去檢查存不存在——
#         那會讓正常使用 Hub 的人收到「找不到模型」而完全無法理解
def _looks_like_local_path(value: str) -> bool:
    return (
        value.startswith((".", "~", "/", "\\"))
        or (len(value) > 1 and value[1] == ":")  # 磁碟機代號（如 C:）
        or "\\" in value
    )


def _clean(value: Optional[str]) -> str:
    """去空白；未設定與只有空白視為同一件事。"""
    return (value or "").strip()


# 【約束】以變數名判斷是不是機敏值，不維護一份白名單。使用者可以在 .env 裡
#         加自己的變數（下方的衝突警告會一併涵蓋），白名單漏掉哪一個，
#         代價就是把金鑰印在主控台上
_SECRET_HINTS = ("KEY", "TOKEN", "SECRET", "PASSWORD")


def _masked(env_name: str, value: str) -> str:
    """【功能】機敏變數只回遮蔽後的值，其餘原樣回傳。"""
    if any(word in env_name.upper() for word in _SECRET_HINTS):
        return mask_secret(value)
    return value


@dataclass
class EnvConfig:
    """
    .env 解析結果。三個欄位可直接對應 EvalSettings 的同名參數。

    【約束】本類別只負責「讀出來、檢查對不對」，不負責決定預設行為——
            模型來源的優先序（參數 ＞ 環境變數 ＞ 內建預設）仍由 prepare 決定
    """

    llm_provider: str
    llm_config: Dict[str, Any]
    model_config: Dict[str, Any]
    source: Path
    dotenv_found: bool
    dotenv_loaded: bool = True
    problems: List[str] = field(default_factory=list)
    # 【功能】.env 有寫、但 shell 已有【不同值】而未生效的變數：
    #         (變數名, shell 的值, .env 的值)
    overrides: List[Tuple[str, str, str]] = field(default_factory=list)

    # -- 載入 ---------------------------------------------------------------

    @classmethod
    def load(cls, package_root) -> "EnvConfig":
        """
        【功能】載入 <package_root>/.env 並組出三份設定
        【約束】路徑釘死在交付包根目錄，不用目前工作目錄——python-dotenv 預設
                從 CWD 往上找，從別的目錄執行時會安靜地載到別份 .env
        【約束】encoding 必須是 utf-8-sig：部分編輯器與工具另存 UTF-8 時會在檔頭加 BOM，
                以預設編碼讀會把第一個變數解析成 "﻿LLM_PROVIDER" 而靜默失效
        【約束】python-dotenv 未安裝時不中止，改為沿用系統既有的環境變數。
                真的缺設定會在 validate() 被指名攔下，不會靜默算出假結果
        【約束】留空的變數一律【不匯出】，不可改用 load_dotenv()——
                .env.example 明載「留空 = 沿用預設」，而 load_dotenv() 會把
                `HF_ENDPOINT=` 匯出成空字串。本檔自己讀得到空字串會略過，
                但 huggingface_hub 是【直接讀 os.environ】的，拿到空字串就組出
                沒有協定的網址，模型載入會以 httpx.UnsupportedProtocol 中止，
                訊息完全看不出是設定檔的問題。改用 dotenv_values() 逐項過濾，
                其餘語意與 load_dotenv() 相同（不覆寫系統既有的環境變數）
        【約束】被 shell 蓋掉的變數要記進 overrides。優先序（shell ＞ .env）本身
                不改——那是既有行為，改了會讓 CI 與容器的既有做法失效；問題
                在於它是【安靜】的：使用者改了 .env、重跑、數字沒變，而畫面上
                沒有任何一行提到那份設定沒生效（客戶回饋 2026-09-07）
        """
        root = Path(package_root)
        dotenv_path = root / DOTENV_FILENAME
        loaded = True
        overrides: List[Tuple[str, str, str]] = []
        try:
            from dotenv import dotenv_values

            for key, value in dotenv_values(
                dotenv_path, encoding="utf-8-sig"
            ).items():
                # 【約束】「KEY=   # 例：…」被 python-dotenv 讀成值 "# 例：…"，實際是
                #         留空加行內註解（.env.example 的 AZURE_OPENAI_ENDPOINT），同樣
                #         不匯出——直接讀 os.environ 的套件（如 deepeval）會拿註解當值。
                #         只認 # 後接空白：以 # 開頭的金鑰仍照常匯出
                text = (value or "").strip()
                if not text or text.startswith(("# ", "#\t")):
                    continue
                shell = os.environ.get(key)
                if shell is None:
                    os.environ[key] = value
                elif shell.strip() != value.strip():
                    overrides.append((key, shell, value))
        except ImportError:  # 未安裝 python-dotenv
            loaded = False

        provider = _clean(os.getenv(_ENV_LLM_PROVIDER)).lower() or "vllm"

        # 【約束】沒填的欄位用 prepare 的預設值：vLLM 有本機慣例值，Azure 一律空字串
        defaults = _DEFAULT_LLM_CONFIGS.get(provider, {})
        llm_config: Dict[str, Any] = {
            field_name: _clean(os.getenv(env_name)) or defaults.get(field_name, "")
            for field_name, env_name in _LLM_ENV_VARS.get(provider, {}).items()
        }

        model_config: Dict[str, Any] = {}
        for name, env_name in _MODEL_SOURCE_ENV_VARS.items():
            value = _clean(os.getenv(env_name))
            if value:
                model_config[name] = value
        endpoint = _clean(os.getenv(_ENV_HF_ENDPOINT))
        if endpoint:
            model_config["hf_endpoint"] = endpoint
        offline = _clean(os.getenv(_ENV_LOCAL_FILES_ONLY))
        if offline:
            model_config["local_files_only"] = offline.lower() in _TRUE_TOKENS

        return cls(
            llm_provider=provider,
            llm_config=llm_config,
            model_config=model_config,
            source=dotenv_path,
            dotenv_found=dotenv_path.is_file(),
            dotenv_loaded=loaded,
            overrides=overrides,
        )

    # -- 驗證 ---------------------------------------------------------------

    def validate(self, *, require_llm: bool = False) -> None:
        """
        【功能】逐項檢查 .env，有問題時指名是哪一個變數
        【輸入】require_llm＝本次是否有指標設為 llm 模式
        【約束】LLM 連線設定只在 require_llm 為真時才要求齊全。README §2.3 明載
                basic / nlp 模式下 LLM 設定不影響結果，此時不應因它而失敗
        【約束】一次回報全部問題而非遇到第一個就中止——使用者填 .env 時
                通常不只錯一項，一次只講一個會來回好幾輪
        【約束】訊息一律帶變數名稱與「該填什麼」，不可只說「設定錯誤」
        """
        self.problems = []
        self._check_provider()
        self._check_model_sources()
        self._check_offline_flag()
        self._check_hf_endpoint()
        # 【約束】格式與「有沒有填」分兩關，適用時機不同：
        #     格式 — 只要填了就檢查。填錯的值不會因為本次用不到就變成對的，
        #            而且使用者填了就代表打算用，越早講越好
        #     必填 — 只在 require_llm 為真時才要求。basic / nlp 模式下
        #            LLM 設定不影響結果，不該因為它沒填而讓整個流程失敗
        self._check_llm_formats()
        if require_llm:
            self._check_llm_required()

        if not self.problems:
            return

        listed = "\n".join(f"  - {p}" for p in self.problems)
        where = (
            f"設定檔：{self.source}"
            if self.dotenv_found
            else f"找不到 {self.source}（請由 .env.example 複製一份）"
        )
        hint = (
            ""
            if self.dotenv_loaded
            else "\n注意：未安裝 python-dotenv，目前只讀得到系統環境變數，"
            "\n      .env 檔的內容不會生效。請執行 pip install -r requirements.txt。"
        )
        raise MetricError(f".env 設定有 {len(self.problems)} 項問題：\n{listed}\n{where}{hint}")

    def _check_provider(self) -> None:
        if self.llm_provider not in SUPPORTED_LLM_PROVIDERS:
            self.problems.append(
                f"{_ENV_LLM_PROVIDER}={self.llm_provider!r} 不是合法值，"
                f"可填 {list(SUPPORTED_LLM_PROVIDERS)}"
            )

    def _check_model_sources(self) -> None:
        """
        本地模型路徑必須存在。

        【約束】只檢查「看起來像路徑」的值。BGE_MODEL_PATH 也可以填 Hugging Face
                Hub id（如 BAAI/bge-m3），對 Hub id 做存在性檢查會誤報
        【約束】離線模式下例外：HF_LOCAL_FILES_ONLY 為真時無法向 Hub 取模型，
                此時填 Hub id 必定失敗，故一律要求是存在的本地路徑
        """
        offline = bool(self.model_config.get("local_files_only"))
        for name, env_name in _MODEL_SOURCE_ENV_VARS.items():
            value = self.model_config.get(name)
            if not value:
                continue
            if _looks_like_local_path(str(value)):
                if not Path(str(value)).exists():
                    self.problems.append(
                        f"{env_name} 指向的路徑不存在：{value}"
                    )
            elif offline:
                self.problems.append(
                    f"{env_name}={value!r} 看起來是 Hugging Face Hub id，"
                    f"但 {_ENV_LOCAL_FILES_ONLY} 已啟用離線模式，"
                    f"離線時無法向 Hub 取模型；請改填本地資料夾路徑"
                )

    def _check_offline_flag(self) -> None:
        raw = _clean(os.getenv(_ENV_LOCAL_FILES_ONLY))
        if raw and raw.lower() not in _TRUE_TOKENS + _FALSE_TOKENS:
            self.problems.append(
                f"{_ENV_LOCAL_FILES_ONLY}={raw!r} 無法辨識，"
                f"請填 {list(_TRUE_TOKENS)} 之一代表啟用、留空或 0 代表停用"
                f"（無法辨識的值會被當成停用，離線設定安靜失效）"
            )

    def _check_hf_endpoint(self) -> None:
        endpoint = self.model_config.get("hf_endpoint")
        if endpoint and not str(endpoint).startswith(("http://", "https://")):
            self.problems.append(
                f"{_ENV_HF_ENDPOINT}={endpoint!r} 不是合法網址，"
                f"應以 http:// 或 https:// 開頭"
            )

    def _check_llm_formats(self) -> None:
        """
        端點位址只要填了就檢查格式，不看本次用不用得到。

        【約束】少了 https:// 前綴時 openai SDK 的行為是連線失敗或 404，
                訊息不會指向 .env；在這裡攔下才講得清楚是哪一個變數
        """
        env_vars = _LLM_ENV_VARS.get(self.llm_provider, {})
        for field_name in ("base_url", "azure_endpoint"):
            env_name = env_vars.get(field_name)
            if env_name is None:
                continue
            value = _clean(str(self.llm_config.get(field_name, "")))
            if value and not value.startswith(("http://", "https://")):
                self.problems.append(
                    f"{env_name}={value!r} 不是合法網址，應以 http:// 或 https:// 開頭"
                )

    # -- 設定來源的可見性 ---------------------------------------------------

    def override_warning(self) -> str:
        """
        【需求來源】客戶回饋 2026-09-07：shell 已有同名變數時 .env 會被靜默忽略，
                    系統也不顯示目前實際採用的設定來源
        【功能】列出被 shell 蓋掉而未生效的 .env 變數
        【輸出】可直接印出的整段文字；沒有衝突時回空字串
        【約束】兩邊的值都要印出來。只說「有衝突」的話使用者仍得自己去比對，
                而 shell 那一份往往是別的指令或前一次除錯留下的，
                他根本不記得自己設過
        【約束】機敏變數的值一律遮蔽（同 pipeline._config_snapshot 的處理）
        【約束】要附上清除的指令。這是「知道有問題卻不知道怎麼解」最典型的
                一關——shell 變數不在任何檔案裡，改 .env 是改不掉它的
        """
        if not self.overrides:
            return ""
        width = max(len(name) for name, _, _ in self.overrides)
        rows = "\n".join(
            f"      {name:<{width}}  實際採用 {_masked(name, shell)!r}（shell）"
            f"　{DOTENV_FILENAME} 寫的是 {_masked(name, value)!r}"
            for name, shell, value in self.overrides
        )
        sh = " ".join(name for name, _, _ in self.overrides)
        return (
            f"\n⚠ 下列變數在 shell 環境中已有值，{DOTENV_FILENAME} 的設定【未生效】"
            f"（優先序：shell 環境變數 ＞ {DOTENV_FILENAME}）：\n{rows}\n"
            f"  要改用 {DOTENV_FILENAME} 的設定，請先清掉 shell 的同名變數再重跑：\n"
            f"      bash / zsh    unset {sh}\n"
        )

    def _check_llm_required(self) -> None:
        """本次有指標用 llm 模式時，該後端的欄位一個都不能少。"""
        env_vars = _LLM_ENV_VARS.get(self.llm_provider)
        if env_vars is None:  # provider 已在 _check_provider 報過
            return
        for field_name, env_name in env_vars.items():
            if not _clean(str(self.llm_config.get(field_name, ""))):
                self.problems.append(
                    f"{env_name} 未設定（{self.llm_provider} 後端必填）"
                )


# ---------------------------------------------------------------------------
# 執行前的 LLM 設定摘要與連線測試
#
# 【需求來源】客戶回饋 2026-09-07 三項要求的第 1 與第 3 項
# 【約束】印的必須是【本次實際採用的】llm_config，不是本模組從 .env 解出來的
#         那一份。兩者可能不同（系統測試會在 run_eval.py 匯入後就地改設定），
#         印解析結果而非實際值，等於把要防的「看不出實際採用什麼」再犯一次。
#         這也是本函式由 pipeline.run_pipeline 呼叫、而不是接在 load_env_config
#         後面的理由
# ---------------------------------------------------------------------------


def preflight_llm(
    provider: str, llm_config: Optional[Dict[str, Any]] = None
) -> None:
    """
    【功能】印出本次實際採用的後端／端點／模型（Azure 為部署名稱），
            並在執行前實測端點連得上
    【約束】只在本次真的有指標設為 llm 模式時呼叫。README §2.3 明載 basic／nlp
            模式下 LLM 設定不影響結果，此時連線與否不該影響任何事
    【約束】標籤用 .env 的變數名。印「端點：…」而不印變數名的話，使用者
            看得出值不對，卻還要回頭查是哪一個變數在管它
    【約束】api_key 只印遮蔽後的值
    【約束】連不上時把 MetricError 原樣往上拋，由 run_pipeline 收成 exit code 1
    """
    ensure_utf8_output()
    cfg = {**_DEFAULT_LLM_CONFIGS.get(provider, {}), **(llm_config or {})}
    rows = [(_ENV_LLM_PROVIDER, provider)]
    for field_name, env_name in _LLM_ENV_VARS.get(provider, {}).items():
        value = _clean(str(cfg.get(field_name, "") or ""))
        rows.append((env_name, _masked(env_name, value) or "（未設定）"))

    width = max(len(name) for name, _ in rows)
    print("\n" + "=" * 78)
    print("本次採用的 LLM 設定")
    print("=" * 78)
    for name, value in rows:
        print(f"  {name:<{width}}  {value}")

    note = check_llm_connection(provider, cfg)
    print(f"  ⚠ 連線測試未完成：{note}" if note else "  ✓ 連線測試通過")
    print("=" * 78)


def preflight_nlp(
    metric_modes: Dict[str, str], model_config: Optional[Dict[str, Any]] = None
) -> None:
    """
    【需求來源】客戶需求 2026-10-07（追蹤表第 30 列）：NLP 模型比照 LLM 做開跑前檢核
    【功能】印出本次要用的 NLP 模型與實際來源，逐一載入並做一筆極小推論
    【輸入】metric_modes 本次會執行的 {指標: 模式}（可含 "dir"）
    【約束】沒有任何指標需要 NLP 模型時什麼都不印、什麼都不載——全 llm 模式下
            只有 response_relevancy 用到 BGE，連它也關掉時這一段不該出現
    【約束】標籤用 .env 的變數名，理由同 preflight_llm
    【約束】逐一印出、逐一檢查，不先全部載完再印：載入可能要數十秒，
            失敗時使用者要看得出卡在哪一個模型
    【約束】失敗時把 MetricError 原樣往上拋，由 run_pipeline 收成 exit code 1
    """
    names = required_nlp_models(metric_modes)
    if not names:
        return
    ensure_utf8_output()
    # 【約束】設定與正式計算相同：prepare_data() 開頭會以同一份 model_config
    #         再呼叫一次 configure()，該方法不清快取，預檢載入的模型直接沿用
    _ModelRegistry.configure(model_config)
    rows = [
        (_MODEL_SOURCE_ENV_VARS[name], _resolve_model_source(name, model_config or {}))
        for name in names
    ]
    width = max(len(env_name) for env_name, _ in rows)
    print("\n" + "=" * 78)
    print("本次採用的 NLP 模型")
    print("=" * 78)
    for name, (env_name, source) in zip(names, rows):
        print(f"  {env_name:<{width}}  {source}", flush=True)
        check_nlp_model(name)
        print(f"  {'':<{width}}  ✓ 載入測試通過")
    print("=" * 78)


def load_env_config(package_root, *, require_llm: bool = False) -> EnvConfig:
    """
    【功能】載入 .env、指出被 shell 蓋掉的設定，並立即驗證，供 run_eval.py 一行呼叫
    【約束】驗證在此就做完，早於 run_pipeline 的任何前置檢查——
            .env 寫錯屬於「連設定都還沒組好」，應該是最早失敗的一關
    【約束】衝突警告要印在驗證【之前】。設定錯誤時最需要知道的正是「實際
            採用的是哪一組值、從哪裡來」，而驗證訊息本身指不出這件事：
            .env 明明填了 azure，錯誤卻說 vllm 的欄位有問題
    """
    config = EnvConfig.load(package_root)
    warning = config.override_warning()
    if warning:
        ensure_utf8_output()
        print(warning)
    config.validate(require_llm=require_llm)
    return config
