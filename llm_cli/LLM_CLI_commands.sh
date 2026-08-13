#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SUBMITTER_ROOT="$(dirname -- "$SCRIPT_DIR")"

cd "$SUBMITTER_ROOT"
export LD_LIBRARY_PATH="$SUBMITTER_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

python llm_cli/run_llm_serving.py \
  llm_cli/configs/offline_openai_completions.json
python llm_cli/run_llm_serving.py \
  llm_cli/configs/concurrency_openai_completions.json
