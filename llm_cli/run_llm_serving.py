"""Run the built-in C++ OpenAI-compatible chat completions backend from the CLI.

Usage:
  python llm_cli/run_llm_serving.py [CONFIG] [--telemetry furiosa[:IDS] | nvidia[:IDS]]

--telemetry attaches a device telemetry meter, the same one main.py uses in
the GUI, so that "power_measurement_enabled" has power readings: for example
--telemetry furiosa:0 (Furiosa NPU 0, needs furiosa_smi_py) or
--telemetry nvidia:0,1 (needs nvidia-ml-py). Without IDS every device is read.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
sys.path.insert(0, str(PACKAGE_ROOT / "bin"))
sys.path.insert(0, str(PACKAGE_ROOT))

import ai_bmt_interface_python as bmt  # noqa: E402
from example.LLM_Serving_Implementation import (  # noqa: E402
    create_furiosa_telemetry_meter,
    create_nvidia_telemetry_meter,
    create_openai_chat_completions_interface,
)


DEFAULT_CONFIG_PATH = HERE / "configs" / "performance.json"
TELEMETRY_METERS = {
    "furiosa": create_furiosa_telemetry_meter,
    "nvidia": create_nvidia_telemetry_meter,
}


def parse_telemetry(spec):
    """'furiosa', 'furiosa:0' or 'nvidia:0,1' -> (vendor, device ids or None)."""
    vendor, _, ids = spec.partition(":")
    if vendor not in TELEMETRY_METERS:
        raise ValueError(f"--telemetry must be furiosa[:IDS] or nvidia[:IDS], not {spec!r}")
    try:
        device_ids = [int(value) for value in ids.split(",")] if ids else None
    except ValueError:
        raise ValueError(f"--telemetry device ids must be integers, e.g. furiosa:0,1, not {spec!r}") from None
    return vendor, device_ids


def create_telemetry_meter(spec):
    vendor, device_ids = parse_telemetry(spec)
    return TELEMETRY_METERS[vendor](device_ids=device_ids)


def run(config_path, telemetry=None):
    """Run one CLI benchmark and return the path of its summary.json.

    telemetry: a --telemetry value such as "furiosa:0", or None for no meter.
    """
    meter = create_telemetry_meter(telemetry) if telemetry else None
    interface = create_openai_chat_completions_interface(meter)
    return Path(
        bmt.AI_BMT_LLM_SERVING_CLI_CALLER.run_llm_serving_benchmark(
            interface,
            str(Path(config_path).resolve()),
        )
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", nargs="?", default=DEFAULT_CONFIG_PATH, type=Path)
    parser.add_argument("--telemetry", metavar="VENDOR[:IDS]",
                        help="attach a power meter: furiosa[:IDS] or nvidia[:IDS]")
    args = parser.parse_args()
    if args.telemetry:
        try:
            parse_telemetry(args.telemetry)
        except ValueError as error:
            parser.error(str(error))
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("power_measurement_enabled") and not args.telemetry:
        print("Note: power_measurement_enabled is set but no --telemetry meter is attached; "
              "the run will have no power readings.", file=sys.stderr)
    # The C++ report already ends with the result block and the file paths.
    run(args.config, args.telemetry)


if __name__ == "__main__":
    main()
