"""Run one LLM Serving benchmark from the CLI (the GUI equivalent is main.py).

Usage:
  python llm_serving/cli/run_llm_serving.py [CONFIG]

Like main.py, this file chooses what to benchmark:
- create_interface(): the serving backend, by default the built-in
  OpenAI-compatible HTTP backend; switch to the Hugging Face example or your
  own bmt.AI_BMT_LLM_Serving_Interface implementation here;
- create_telemetry_meter(): the power meter for "power_measurement_enabled",
  or None.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "bin"))
sys.path.insert(0, str(PACKAGE_ROOT))

# Import PyTorch-based backends (the Hugging Face example) before the AI-BMT
# module: importing torch after it crashes (libstdc++ symbol clash).
#from example.LLM_Serving_Implementation_HuggingFace import create_huggingface_interface  # noqa: E402
import ai_bmt_interface_python as bmt  # noqa: E402
from example.LLM_Serving_Implementation import create_openai_chat_completions_interface  # noqa: E402
#from llm_serving.telemetry import FuriosaTelemetryMeter, NvidiaGPUTelemetryMeter  # noqa: E402


DEFAULT_CONFIG_PATH = HERE / "configs" / "performance.json"


def create_telemetry_meter():
    """The power meter (llm_serving/telemetry.py), or None for no power readings."""
    return None
    #return FuriosaTelemetryMeter(device_ids=[0])
    #return NvidiaGPUTelemetryMeter(device_ids=[0])


def create_interface(telemetry_meter):
    """The serving backend to benchmark, like the interface in main.py."""
    return create_openai_chat_completions_interface(telemetry_meter)
    #return create_huggingface_interface(device="cuda:0", telemetry_meter=telemetry_meter)


def run(config_path, interface):
    """Run one CLI benchmark with an LLM Serving interface and return the path
    of its summary.json."""
    return Path(
        bmt.AI_BMT_LLM_SERVING_CLI_CALLER.run_llm_serving_benchmark(
            interface,
            str(Path(config_path).resolve()),
        )
    )


def power_enabled(config_path):
    """True when the config enables power measurement; config errors are
    left to the benchmark, which reports them in its failure block."""
    try:
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(config, dict) and config.get("power_measurement_enabled") is True


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", nargs="?", default=DEFAULT_CONFIG_PATH, type=Path)
    args = parser.parse_args()
    meter = create_telemetry_meter()
    interface = create_interface(meter)
    if meter is None and power_enabled(args.config):
        print("Note: power_measurement_enabled is set but no telemetry meter is attached "
              "(create_telemetry_meter() in llm_serving/cli/run_llm_serving.py); "
              "the run will have no power readings.", file=sys.stderr)
    # The C++ report already ends with the result block and the file paths.
    run(args.config, interface)


if __name__ == "__main__":
    main()
