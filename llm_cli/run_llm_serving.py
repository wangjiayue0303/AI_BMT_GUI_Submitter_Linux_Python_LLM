"""Run the built-in C++ OpenAI-compatible chat completions backend from the CLI."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
sys.path.insert(0, str(PACKAGE_ROOT / "bin"))

import ai_bmt_interface_python as bmt  # noqa: E402


DEFAULT_CONFIG_PATH = HERE / "configs" / "performance.json"


def run(config_path):
    """Run one CLI benchmark and return the path of its summary.json."""
    interface = bmt.AI_BMT_OpenAI_Chat_Completions_Interface()
    return Path(
        bmt.AI_BMT_LLM_SERVING_CLI_CALLER.run_llm_serving_benchmark(
            interface,
            str(Path(config_path).resolve()),
        )
    )


def headline(summary):
    """One line with the main numbers of a summary.json record (flat fields)."""
    if summary["run_mode"] == "accuracy":
        tasks = ["tinyMMLU", "tinyAI2_arc", "tinyGSM8k", "tinyHellaswag", "tinyWinogrande"]
        parts = [f"{task}={summary[task + '_accuracy']:.2f}%" for task in tasks]
        parts.append(f"openorca_rougeL={summary['openorca_rougeL']:.2f}")
        if summary.get("mmvp_accuracy") is not None:
            parts.append(f"mmvp={summary['mmvp_accuracy']:.2f}% mmvp_pair={summary['mmvp_pair_accuracy']:.2f}%")
        return " ".join(parts)
    if summary["requests_per_second"] is None:
        return "open loop steady-stage metrics not reported (see the report above)"
    line = (f"requests_per_second={summary['requests_per_second']:.3f} "
            f"output_tokens_per_second={summary['output_tokens_per_second']:.1f}")
    if summary["ttft_p99_ms"] is not None:
        line += f" ttft_p99_ms={summary['ttft_p99_ms']:.1f} itl_p99_ms={summary['itl_p99_ms']:.2f}"
    return line


def main():
    config_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CONFIG_PATH
    summary_path = run(config_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    print(f"LLM Serving summary: {summary_path}")
    print(f"run_mode={summary['run_mode']} scenario={summary['scenario']} " + headline(summary))


if __name__ == "__main__":
    main()
