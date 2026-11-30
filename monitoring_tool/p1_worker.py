"""Run one P1 batch in its own process and write the evaluator's output files."""

import json
import os
from pathlib import Path
import sys

from .contracts import CONSISTENCY, INDICATOR_SET, RAW, ROOT


def main(work: Path) -> int:
    sys.path.insert(0, str(ROOT / INDICATOR_SET))
    from generative_model_eval import EvalSettings, MetricError, load_env_config, run_pipeline
    from generative_model_eval.common import preserve_csv_text
    from generative_model_eval.metric_json import write_metric_jsons

    config = json.loads((work / "monitoring.json").read_text(encoding="utf-8"))
    settings = config["metrics"]
    modes = {key: metric["mode"] for key, metric in settings.items()}
    needs_llm = "llm" in modes.values()
    status_path = work / "status.json"

    try:
        env = load_env_config(ROOT, require_llm=needs_llm)
        if needs_llm and env.llm_provider == "vllm" and not all(
            os.environ.get(name, "").strip() for name in ("LLM_BASE_URL", "LLM_MODEL")
        ):
            raise MetricError("使用 vLLM 時請設定 LLM_BASE_URL 與 LLM_MODEL。")
    except MetricError as exc:
        status_path.write_text(json.dumps({"error": "請確認監測工具 .env 的評估模型及端點設定。"}), encoding="utf-8")
        raise SystemExit(1) from exc

    output = work / "output"
    with preserve_csv_text():
        code = run_pipeline(EvalSettings(
            raw_data=str(work / f"{RAW}.csv"),
            consistency_data=str(work / f"{CONSISTENCY}.csv"),
            output_dir=str(output),
            output=str(output / "output_report.csv"),
            dir_group_report=str(output / "dir_report.csv"),
            dir_faith_report=str(output / "dir_detail.csv"),
            dir_json_report=str(output / "dir_output.json"),
            metric_modes=modes,
            model_config=env.model_config,
            llm_provider=env.llm_provider,
            llm_config=env.llm_config,
        ))
        write_metric_jsons(str(output), {key: metric["threshold"] for key, metric in settings.items() if key != "dir"}, modes)

    audit = {"model": env.llm_config.get("model"), "provider": env.llm_provider} if needs_llm else {}
    status_path.write_text(json.dumps(audit, ensure_ascii=False), encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
