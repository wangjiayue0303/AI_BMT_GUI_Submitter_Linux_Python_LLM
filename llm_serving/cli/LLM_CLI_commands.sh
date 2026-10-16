#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SUBMITTER_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"

cd "$SUBMITTER_ROOT"
export LD_LIBRARY_PATH="$SUBMITTER_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

for config in \
    performance_sharegpt_closed_loop \
    performance_openorca_closed_loop \
    performance_crosscodeeval_closed_loop \
    performance_sharegpt_offline \
    performance_openorca_offline \
    performance_crosscodeeval_offline \
    performance_sharegpt_open_loop \
    accuracy_subset; do
  python llm_serving/cli/run_llm_serving.py "llm_serving/cli/configs/examples/$config.json"
done
