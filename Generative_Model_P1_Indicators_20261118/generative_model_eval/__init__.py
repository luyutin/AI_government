"""
generative_model_eval — RAG 評測引擎

【需求來源】data/DATA_README.md §5.2 引擎模組職責
【功能】五個逐題指標與公平性 DIR 的計算、報表輸出與執行流程控制
【約束】對外只曝 EvalSettings 與 run_pipeline。使用者只需修改 run_eval.py，
        不需要認識本套件的內部結構

模組與依賴方向（由下而上，無循環）：

    common           工具、欄名常數、MetricError        ← 最底層，不依賴任何模組
    input_schema     輸入格式契約、一致性對齊            ← common
    prepare          模型／LLM 前處理                   ← common, input_schema
    env_config       .env 設定的載入與驗證              ← common, prepare
    metrics          五個指標的計算與報表                ← common, input_schema, prepare
    dir_claims       DIR 的逐列 claim 計數              ← common, input_schema, metrics, prepare
    dir_group_faith  DIR 彙總、配對比值與兩份報表        ← common, dir_claims
    pipeline         前置檢查、兩個階段、產出清單        ← 以上全部

【維護警告】新增跨模組依賴前先確認方向：只能由上往下（後者依賴前者）。
            反向依賴會造成循環匯入，Python 會在載入期直接失敗
"""

from .common import MetricError, new_run_dir
from .env_config import EnvConfig, load_env_config
from .metrics import EvaluationOrchestrator, GenerativeModelEvaluator
from .pipeline import EvalSettings, run_pipeline

__all__ = [
    "EvalSettings",
    "run_pipeline",
    # 【約束】run_eval.py 由此取得 .env 的設定。變數名稱的唯一事實來源在
    #         env_config.py，入口檔不得自行呼叫 os.getenv()
    "load_env_config",
    "EnvConfig",
    # 【約束】入口檔要攔設定錯誤並印成乾淨訊息，因此需要這個型別。
    #         由本檔轉出，入口檔不必去認識 common 這個內部模組
    "MetricError",
    # 【約束】入口檔要在載入時就決定本次的產出資料夾（見 run_eval.py 的
    #         OUTPUT_DIR）。同樣由本檔轉出，入口檔不必去認識 common
    "new_run_dir",
    # 【約束】以下兩者只供 TEST_PACKAGE 直接驅動計分與報表，README 不對客戶記載
    "EvaluationOrchestrator",
    "GenerativeModelEvaluator",
]
