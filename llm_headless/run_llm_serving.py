"""Run the built-in C++ OpenAI-compatible LLM Serving backend headlessly."""

import json
import sys
from pathlib import Path

try:
    from .bmt_runtime import bmt
except ImportError:
    from bmt_runtime import bmt


HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = HERE / "configs" / "offline_openai_completions.json"


def run(config_path):
    """Run one headless benchmark and return the generated result path."""
    interface = bmt.AI_BMT_OpenAI_Completions_Interface()
    return Path(
        bmt.AI_BMT_LLM_SERVING_HEADLESS_CALLER.run_llm_serving_headless_test(
            interface,
            str(Path(config_path).resolve()),
        )
    )


def main():
    config_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CONFIG_PATH
    result_path = run(config_path)
    result = json.loads(result_path.read_text(encoding="utf-8"))
    metrics = result.get("metrics", {})
    print(f"LLM Serving headless result: {result_path}")
    print(
        "status="
        f"{result.get('status')} "
        f"scenario={result.get('scenario')} "
        f"samples={result.get('total_sample_count')} "
        f"requests_per_second={metrics.get('requests_per_second')}"
    )


if __name__ == "__main__":
    main()
