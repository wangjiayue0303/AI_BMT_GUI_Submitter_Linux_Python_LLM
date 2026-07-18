import json
import sys
from pathlib import Path

from LLM_Offline_HTTP_BlockTest import LLMOfflineHTTPBlockTest, bmt
from local_rouge import evaluate_local_rouge


def default_config_path():
    return Path(__file__).resolve().parent / "step3_1_llm_offline_http_config.json"


def resolve_from_working_directory(path):
    configured = Path(path)
    return configured.resolve() if configured.is_absolute() else (Path.cwd() / configured).resolve()


def print_section(title, rows):
    width = 78
    print("=" * width)
    print(f" {title}")
    print("-" * width)
    for label, value in rows:
        print(f" {label:<34} {value}")
    print("=" * width, flush=True)


def main():
    config_path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else default_config_path()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    input_path = config.get("input_path", config.get("dataset_path"))
    if not isinstance(input_path, str):
        raise RuntimeError("Config must provide input_path or legacy dataset_path")
    dataset_path = resolve_from_working_directory(input_path)

    interface = LLMOfflineHTTPBlockTest()
    output_path = Path(bmt.AI_BMT_LLM_SERVING_HEADLESS_CALLER.run_llm_serving_headless_test(
        interface,
        str(config_path),
    ))

    print("[post] Computing local ROUGE from output.json...", flush=True)
    try:
        rouge_scores = evaluate_local_rouge(
            output_path,
            dataset_path,
            int(config["total_sample_count"]),
        )
    except Exception as error:
        print(f"[post] Local ROUGE unavailable: {error}", flush=True)
    else:
        print_section(
            "Local ROUGE (debug only; not written to result.log)",
            [(name, f"{score:.4f}") for name, score in rouge_scores.items()],
        )


if __name__ == "__main__":
    main()
