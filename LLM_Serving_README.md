# AI-BMT LLM Serving

> **Last Updated:** 2026-10-13

The AI-BMT LLM Serving benchmark evaluates a large language model deployed
behind a serving endpoint. It measures **accuracy** on fixed question sets and
**performance** (throughput, latency and, optionally, power) under a defined
load. It can be run from the GUI or from the command line (CLI); both use the
same benchmark core and produce comparable results.

## Contents

1. [Overview](#1-overview)
2. [Requirements](#2-requirements)
3. [Datasets](#3-datasets)
4. [Running with the GUI](#4-running-with-the-gui)
5. [Running with the CLI](#5-running-with-the-cli)
6. [Config Reference](#6-config-reference)
7. [Results](#7-results)
8. [Custom Backends](#8-custom-backends)
9. [Power Measurement](#9-power-measurement)
- [Appendix: Datasets and Scoring](#appendix-datasets-and-scoring)

---
## 1. Overview

```text
download (3.2) ─► preprocess (3.3) ─► run in the GUI (4) or CLI (5) ─► summary.json (7)
```

| Run mode | Workload | Output |
|---|---|---|
| Accuracy | Five Tiny* datasets and OpenOrca; MMVP for vision-language models | Per-task accuracy; ROUGE for OpenOrca |
| Performance | ShareGPT, OpenOrca or CrossCodeEval | Throughput, latency distributions, optionally power |

A performance run uses one of three load scenarios:

| Scenario | Load pattern |
|---|---|
| Closed loop | A fixed number of requests is kept in flight. |
| Offline | All requests are submitted at once, up to a maximum number in flight. |
| Open loop | Requests are sent at a target rate (requests per second), independently of completions. |

The built-in backend sends streaming OpenAI-compatible
`/v1/chat/completions` requests to a server such as vLLM or SGLang. Other
serving stacks can be integrated through a Python interface (Section 8).

| Term | Definition |
|---|---|
| TTFT | Time to first token |
| E2E latency | Time from the start of a request to its completion |
| ITL | Inter-token latency: (completion time − first-token time) / (output tokens − 1) |
| TPS | Tokens per second (*output TPS*: generated tokens only) |
| TPS/W | Output tokens per second per watt |

---
## 2. Requirements

All commands are run from `AI_BMT_GUI_Submitter_Linux_Python/`, and relative
paths in configurations are resolved against this directory:

```bash
export LD_LIBRARY_PATH=$(pwd)/lib
```

| Requirement | Details |
|---|---|
| Python | 3.8–3.13 for the GUI and the CLI; 3.10 or later for dataset preprocessing. |
| Hugging Face CLI | `pip install -U huggingface_hub` (provides the `hf` command). |
| Authentication | Gated tokenizers (for example, Llama) require `hf auth login`; see [ReadMe.md](ReadMe.md). |
| Serving endpoint | For the built-in backend: an OpenAI-compatible server whose `GET <api_server>/models` lists the configured model. Disable the prefix cache for performance runs (for example, SGLang `--disable-radix-cache`). |
| Hugging Face cache | Use the same `HF_HOME` for preprocessing and for benchmark runs; performance runs load the tokenizer from this cache. |

---
## 3. Datasets

### 3.1 Directory Layout

```text
llm_dataset_prep/            download.sh, prepare.py
Dataset/LLM/raw/             downloaded datasets
Dataset/LLM/preprocessed/    benchmark input files (MMVP images in mmvp/)
```

### 3.2 Download

```bash
bash llm_dataset_prep/download.sh                       # all text datasets
bash llm_dataset_prep/download.sh accuracy              # the six accuracy datasets
bash llm_dataset_prep/download.sh performance           # ShareGPT, CrossCodeEval, OpenOrca
bash llm_dataset_prep/download.sh tinyMMLU openorca     # selected datasets
bash llm_dataset_prep/download.sh vlm                   # MMVP (vision-language models)
```

Interrupted downloads resume when the command is run again.

| ID | Used for | Size |
|---|---|---|
| `tinyMMLU`, `tinyAI2_arc`, `tinyGSM8k`, `tinyWinogrande`, `tinyHellaswag` | Accuracy | < 1 MB each |
| `openorca` | Accuracy, performance | 22 MB |
| `sharegpt` | Performance | 673 MB |
| `crosscodeeval` | Performance | 20 MB |
| `mmvp` | Accuracy (vision-language models) | 5 MB |

### 3.3 Preprocessing

```bash
pip install -r llm_dataset_prep/requirements.txt

# Accuracy datasets (independent of the model)
python llm_dataset_prep/prepare.py --dataset accuracy

# Performance datasets (specific to the tokenizer of the served model)
python llm_dataset_prep/prepare.py --dataset performance \
    --tokenizer meta-llama/Llama-3.1-8B-Instruct

# MMVP (vision-language models only)
python llm_dataset_prep/prepare.py --dataset vlm
```

Performance files are named `<dataset>.<tokenizer name>.jsonl`, for example
`sharegpt.Llama-3.1-8B-Instruct.jsonl`. Prepare them with the tokenizer of
the model to be served.

| Option | Description |
|---|---|
| `--dataset <id>` | `accuracy`, `performance`, `vlm`, or a single dataset ID (for example, `tinyMMLU`, `sharegpt`, `openorca_performance`) |
| `--tokenizer <name> ...` | Performance only: one or more tokenizers, by Hugging Face ID or local path |
| `--out <dir>` | Output directory (default: `Dataset/LLM/preprocessed`) |
| `--raw <dir>` | Download directory (default: `Dataset/LLM/raw`) |

### 3.4 Accuracy Scope

| Scope | Tiny* datasets | OpenOrca | Total | With MMVP |
|---|---|---|---|---|
| `full` | 100 records each | First 200 | 700 questions | + 300 |
| `subset` | First 10 each | First 50 | 100 questions | + 20 |

Accuracy results are comparable only between runs with the same scope.

---
## 4. Running with the GUI

The interface is selected in `main.py`; the default is the built-in backend
without a power meter:

```python
interface = create_openai_chat_completions_interface()
```

```bash
python main.py
```

The **Accuracy** and **Performance** tabs select the run mode. Each field
corresponds to a configuration key (Section 6):

| GUI field | Config key |
|---|---|
| *Datasets folder* (Accuracy) | `accuracy_input_paths` (the six files in that folder) |
| *Scope*, *Include MMVP* | `accuracy_scope`, `include_mmvp` |
| *Concurrency* | `concurrency` |
| *Dataset*, *Dataset file* (Performance) | `performance_dataset`, `input_path` |
| *Input / output tokens* (CrossCodeEval) | `target_input_tokens`, `target_output_tokens` |
| *Scenario* | `scenario` |
| *Max in flight* (offline) | `offline_max_in_flight` |
| *Target RPS*, *Max in flight*, *Arrivals*, *Seed* (open loop) | `target_rps`, `open_loop_max_in_flight`, `arrival_distribution`, `arrival_seed` |
| *Total sample count*, *Warmup count*, *Max sequence length* | `total_sample_count`, `warmup_request_count`, `max_sequence_length` |
| *Force output length* | `send_ignore_eos`, `send_min_tokens` |
| *Power measurement* | `power_measurement_enabled`, `power_sampling_interval_ms` (Section 9) |
| *Model*, *API server* | `model_path`, `api_server` |
| *Temperature*, *Top-k*, *Thinking mode* | `temperature`, `top_k`, `chat_template_kwargs` |
| *Also save per-request details* | `save_details` |

Results are written to `Logs/llm-serving/<timestamp>/`, and the report is
shown in the log pane.

---
## 5. Running with the CLI

```bash
python llm_cli/run_llm_serving.py llm_cli/configs/accuracy.json
python llm_cli/run_llm_serving.py llm_cli/configs/performance.json
```

The report is printed to the terminal, and `summary.json` is written to
`output_dir`. The backend and the power meter are selected in
`create_interface()` and `create_telemetry_meter()` of
`llm_cli/run_llm_serving.py` (Sections 8 and 9).

### 5.1 Configuration Files

`llm_cli/configs/accuracy.json` and `performance.json` list every key, with
optional keys at their defaults. `llm_cli/configs/examples/` contains one
minimal configuration per case. The examples assume `google/gemma-4-12B-it`
at `http://localhost:8001/v1`; adjust `model_path`, `api_server` and the
tokenizer part of `input_path` for the target model.

| Example | Measurement |
|---|---|
| `accuracy_full.json` / `accuracy_subset.json` | Full (700) or subset (100) accuracy |
| `accuracy_subset_mmvp.json` | Subset plus 20 MMVP questions (vision-language model) |
| `performance_<dataset>_closed_loop.json` | ShareGPT, OpenOrca or CrossCodeEval with 32 requests in flight |
| `performance_<dataset>_offline.json` | The same datasets, all requests at once |
| `performance_sharegpt_open_loop.json` | ShareGPT at 4 requests per second |

Unknown keys, and keys that do not apply to the selected run mode or
scenario, are reported as errors.

---
## 6. Config Reference

GUI fields map to these keys as listed in Section 4. The comments are for
explanation only; JSON files cannot contain comments.

### 6.1 Accuracy

```jsonc
{
  "task": "LLM_Serving",                  // required; always "LLM_Serving"
  "mode": "ai_bmt_cli_llm_serving",       // required; always this value
  "run_mode": "accuracy",                 // optional: "performance" (default) | "accuracy"
  "scenario": "closed_loop",              // required; accuracy runs always use "closed_loop"
  "model_path": "google/gemma-4-12B-it",  // required: model name listed by GET <api_server>/models

  "accuracy_input_paths": [               // required: the six official files
    "Dataset/LLM/preprocessed/tinyMMLU.jsonl",
    "Dataset/LLM/preprocessed/tinyAI2_arc.jsonl",
    "Dataset/LLM/preprocessed/tinyGSM8k.jsonl",
    "Dataset/LLM/preprocessed/tinyHellaswag.jsonl",
    "Dataset/LLM/preprocessed/tinyWinogrande.jsonl",
    "Dataset/LLM/preprocessed/openorca.jsonl"
  ],
  "accuracy_scope": "full",               // optional: "full" (default) | "subset"
  "include_mmvp": false,                  // optional: true also runs MMVP (vision-language models only);
                                          //   then add "Dataset/LLM/preprocessed/mmvp.jsonl" to accuracy_input_paths
  "concurrency": 32,                      // required: requests kept in flight, >= 1

  "http_backend": {
    "api_server": "http://localhost:8001/v1", // required: OpenAI-compatible base URL
    "temperature": 0.0,                   // required: 0.0 - 2.0 (0.0 = greedy decoding)
    "top_k": 1,                           // required: -1 (disabled) or 1 - 1000000
    "chat_template_kwargs": {"enable_thinking": false}, // optional: default shown; null = not sent
    "request_timeout_s": 7200             // optional: default 7200
  },

  "output_dir": "llm_cli/output/accuracy", // required: directory that receives summary.json
  "save_details": false                    // optional: true also writes details.json
}
```

- The maximum output length per task is fixed: 8 tokens (multiple choice),
  512 (tinyGSM8k) and 1,024 (OpenOrca).
- MMVP is scored separately from the other six tasks and reports question
  accuracy and pair accuracy (both questions about a pair of similar images
  answered correctly).

### 6.2 Performance

```jsonc
{
  "task": "LLM_Serving",                  // required; always "LLM_Serving"
  "mode": "ai_bmt_cli_llm_serving",       // required; always this value
  "run_mode": "performance",              // optional: "performance" (default) | "accuracy"
  "scenario": "closed_loop",              // required: "closed_loop" | "offline" | "open_loop"
  "model_path": "google/gemma-4-12B-it",  // required: model name listed by GET <api_server>/models

  "performance_dataset": "sharegpt",      // required: "sharegpt" | "openorca" | "crosscodeeval"
  "input_path": "Dataset/LLM/preprocessed/sharegpt.gemma-4-12B-it.jsonl",
                                          // required: <dataset>.<tokenizer>.jsonl
  "target_input_tokens": 2048,            // crosscodeeval only: 256 | 512 | 1024 | 2048 | 4096 | 8192
  "target_output_tokens": 128,            // crosscodeeval only: 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192
  "total_sample_count": 1000,             // required: number of requests

  "concurrency": 32,                      // closed_loop only, required: requests kept in flight
  "offline_max_in_flight": 256,           // offline only, optional: default 256
  "target_rps": 4.0,                      // open_loop only, required: requests per second
  "arrival_distribution": "poisson",      // open_loop only, required: "constant" | "poisson"
  "arrival_seed": 42,                     // open_loop only, optional: default 42
  "open_loop_max_in_flight": 1024,        // open_loop only, optional: default 1024

  "max_sequence_length": 0,               // optional: maximum prompt + output tokens; 0 (default) = no limit
  "tokenizer_path": "...",                // optional: tokenizer.json for token counting; default: Hugging Face cache
  "warmup_request_count": 0,              // optional: default 0
  "power_measurement_enabled": false,     // optional: requires a telemetry meter (Section 9)
  "power_sampling_interval_ms": 1000,     // optional: 100 | 500 | 1000 (default)

  "http_backend": {
    "api_server": "http://localhost:8001/v1", // required: OpenAI-compatible base URL
    "temperature": 0.0,                   // required: 0.0 - 2.0
    "top_k": 1,                           // required: -1 (disabled) or 1 - 1000000
    "chat_template_kwargs": {"enable_thinking": false}, // optional: default shown; null = not sent
    "request_timeout_s": 7200,            // optional: default 7200
    "send_ignore_eos": true,              // optional: default true
    "send_min_tokens": true               // optional: default true
  },

  "output_dir": "llm_cli/output/performance", // required: directory that receives summary.json
  "save_details": false                       // optional: true also writes details.json
}
```

- **Request lengths.** ShareGPT and OpenOrca use the lengths stored in the
  dataset. CrossCodeEval requires `target_input_tokens` and
  `target_output_tokens`, in any combination.
- **Closed loop** reports throughput and TTFT, latency and ITL distributions.
  `total_sample_count` must exceed 4 × `concurrency`, because
  2 × `concurrency` requests are excluded from each end of the latency
  statistics.
- **Offline** reports throughput only.
- **Open loop** measures latency from each request's planned arrival time.
  Metrics are taken from the steady stage of the run. If the server cannot
  keep up with `target_rps` (*overloaded*), no steady-stage metrics are
  reported; lower `target_rps` in that case.
- **Run duration.** A run should last at least 600 seconds; shorter runs
  complete with a warning and a recommended `total_sample_count`.
- **Token counting.** Output tokens are counted with the tokenizer of the
  dataset, loaded from the Hugging Face cache or from `tokenizer_path`. A
  difference of more than 1% from the server's reported count produces a
  warning.
- **`max_sequence_length`** should be set to the server's context length, or
  left at 0. Longer ShareGPT and OpenOrca requests are skipped.
- **`send_ignore_eos` / `send_min_tokens`** force each request to its target
  length (vLLM / SGLang extensions). Disable them only for backends that
  reject them; such runs are not eligible for DB upload.

---
## 7. Results

| | GUI | CLI |
|---|---|---|
| Output directory | `Logs/llm-serving/<timestamp>/` | `output_dir` |
| Report | Log pane | Terminal |

The report lists the effective settings, the execution steps, checks and
warnings, and ends with the result block. A failed run ends with
`BENCHMARK FAILED`, the failed step and the error.

**summary.json** is written by every completed run and contains the results
and the settings needed to compare them. Fields that do not apply to the run
are `null`.

**DB upload.** The result block title states whether the run is eligible for
upload. Accuracy runs are always eligible. A performance run is eligible if:

- it lasted at least 600 seconds;
- in the open loop, the server was not overloaded;
- no prefix-cache use was detected;
- every request generated its requested output length.

Only the GUI uploads results (when logged in and *Skip Database Upload* is
cleared); LLM Serving uploads are not yet enabled. The CLI never uploads.

**details.json** (with `save_details`) contains per-request outputs and
timings for debugging. It is never uploaded.

---
## 8. Custom Backends

To benchmark a serving stack without an OpenAI-compatible endpoint,
implement `bmt.AI_BMT_LLM_Serving_Interface` in Python:

| File | Description |
|---|---|
| `example/LLM_Serving_Implementation.py` | Template with the callbacks to implement |
| `example/LLM_Serving_Implementation_HuggingFace.py` | Complete local backend using Hugging Face `transformers` (text models only) |

The inference callback `inferLLMServingRequest(backend_config, request, observer)` must:

- apply the model's chat template to `request.messages` (with `include_mmvp`,
  a message also has `images`: absolute image paths);
- limit the output to `request.maxTokens` (or `backend_config.maxTokens` if it
  is `None`) and honor `sendIgnoreEos` / `sendMinTokens` where supported;
- pass every non-empty text fragment to `observer.onTextDelta()` (the first
  call marks TTFT) and return the token usage;
- stop and raise an exception when `observer.isCancelled()` returns `True`.

Register the backend where the built-in one is created:

| Entry point | Location | Example |
|---|---|---|
| GUI | `main.py` | `interface = create_huggingface_interface(device="cuda:0")` |
| CLI | `create_interface()` in `llm_cli/run_llm_serving.py` | `return create_huggingface_interface(device="cuda:0", telemetry_meter=telemetry_meter)` |

- Uncomment the corresponding import. PyTorch-based backends must be imported
  **before** the AI-BMT module (`GUI_Mananger`); the commented imports are
  already in this order.
- Custom backends ignore `api_server`, but the CLI configuration still
  requires a valid URL.

---
## 9. Power Measurement

Power readings require a telemetry meter attached to the interface:

| Entry point | Location | Example |
|---|---|---|
| GUI | `main.py` | `interface = create_openai_chat_completions_interface(FuriosaTelemetryMeter(device_ids=[0]))` |
| CLI | `create_telemetry_meter()` in `llm_cli/run_llm_serving.py` | `return FuriosaTelemetryMeter(device_ids=[0])` |

Then enable *Power measurement* (GUI) or set
`"power_measurement_enabled": true` (CLI). Power is sampled during the
measured run of a performance run; the result block reports average power,
output TPS per watt and device temperature.

`FuriosaTelemetryMeter` (requires `furiosa_smi_py`) and
`NvidiaGPUTelemetryMeter` (requires `nvidia-ml-py`) in
`llm_serving_telemetry.py` are examples. For other hardware, subclass
`LLMServingTelemetryMeter` and implement `measure()`, as described in that
file.

---
## Appendix: Datasets and Scoring

### Accuracy

Each question is sent as a single user message; the server applies the
model's chat template.

| Dataset | Shots | Answer | Scoring |
|---|---|---|---|
| tinyMMLU | 5 | Option letter (A–D) | Exact match |
| tinyAI2_arc | 0 | Option letter (A–D, one question A–E) | Exact match |
| tinyGSM8k | 5 | Number | Numeric match of the final number |
| tinyHellaswag | 0 | Option letter (A–D) | Exact match |
| tinyWinogrande | 0 | Option letter (A–B) | Exact match |
| OpenOrca | 0 | Free text | ROUGE-1, ROUGE-2, ROUGE-L, ROUGE-Lsum |
| MMVP | 0 | Option letter (A–B) | Exact match; pair accuracy |

A response from which no answer can be extracted is scored as incorrect
(`no_answer`).

### Performance

| Dataset | Load profile | Input tokens, median (p90) | Output tokens, median (p90) |
|---|---|---|---|
| OpenOrca | Short single-turn Q&A | 124 (351) | 114 (313) |
| ShareGPT | Multi-turn chat | 1,167 (1,906) | 309 (628) |
| CrossCodeEval | Code completion with configured lengths | 256–8,192 | 64–8,192 |

Token counts were measured with the Llama-3.1-8B-Instruct tokenizer,
including the chat template. ShareGPT and OpenOrca requests must generate
exactly the length of the original reply.
