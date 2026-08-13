# LLM Serving CLI

This directory contains the CLI entry point, example configs, and usage
documentation for the current AI-BMT LLM Serving path.

The standard OpenAI Text Completions-compatible HTTP/SSE implementation is
owned by C++. Python only loads the packaged bindings, selects the C++ backend,
and supplies a config. Non-standard NPU SDKs can instead implement the Python
callbacks shown in `../example/LLM_Serving_Implementation.py`.

For a complete local (non-HTTP) reference, see
`../example/LLM_Serving_Implementation_HuggingFace.py`. Its concurrency
callback demonstrates the stream observer contract: pass every non-empty
generated text fragment to `observer.onTextDelta(fragment)`. The first such
call marks TTFT, and AI-BMT owns finalization and final-text reconstruction.

Run commands from `AI_BMT_GUI_Submitter_Linux_Python/` so relative dataset,
template, and output paths in the configs resolve consistently:

```bash
export LD_LIBRARY_PATH=$(pwd)/lib

python llm_cli/run_llm_serving.py \
  llm_cli/configs/offline_openai_completions.json

python llm_cli/run_llm_serving.py \
  llm_cli/configs/concurrency_openai_completions.json
```

The wrapper resolves the submitter root internally, so it is safe to invoke
through its path without first changing directories:

```bash
bash llm_cli/LLM_CLI_commands.sh
```

Run the CLI regression suite with:

```bash
export LD_LIBRARY_PATH=$(pwd)/lib
python -m unittest tests.test_llm_serving_cli
```

The GUI path is separate and remains:

```text
main.py -> example/LLM_Serving_Implementation.py -> GUI_Mananger.ExecuteGUI()
```

The CLI invokes `AI_BMT_LLM_SERVING_CLI_CALLER.run_llm_serving_benchmark()`.

LLM Serving configs support `warmup_request_count` and the optional
`power_measurement_enabled` / `power_sampling_interval_ms` fields. Power
sampling intervals are 100, 500, or 1000 ms and default to 1000 ms. The old
`warmup_input_path` field is no longer accepted. HTTP retry behavior is fixed
by the benchmark at five total attempts per request (one initial request plus
up to four retries); it is not a GUI or JSON configuration option.
