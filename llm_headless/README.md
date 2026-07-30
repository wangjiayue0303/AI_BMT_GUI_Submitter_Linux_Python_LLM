# LLM Serving Headless

This directory contains the non-GUI entry point and regression coverage for
the current AI-BMT LLM Serving path.

The standard OpenAI Text Completions-compatible HTTP/SSE implementation is
owned by C++. Python only loads the packaged bindings, selects the C++ backend,
and supplies a config. Non-standard NPU SDKs can instead implement the Python
callbacks shown in `custom_backend_example.py`.

Run commands from `AI_BMT_GUI_Submitter_Linux_Python/` so relative dataset,
template, and output paths in the configs resolve consistently:

```bash
python llm_headless/run_llm_serving.py \
  llm_headless/configs/offline_openai_completions.json

python llm_headless/run_llm_serving.py \
  llm_headless/configs/concurrency_openai_completions.json
```

Run the headless regression suite with:

```bash
python -m unittest llm_headless/test_llm_serving_headless.py
```

The GUI path is separate and remains:

```text
main.py -> example/LLM_Serving_Implementation.py -> GUI_Mananger.ExecuteGUI()
```

Historical Step 1-4 BlockTest files and generated results are owned by the
AI-BMT development repository under
`../wjy_backup/AI_BMT_GUI_Submitter_Linux_Python/block_test_legacy/`.
