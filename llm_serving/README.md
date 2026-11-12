# AI-BMT LLM Serving

This guide describes the LLM Serving benchmark in AI-BMT, including
environment setup, dataset preparation, GUI-based accuracy and performance
evaluation, and result interpretation. Additional sections cover power
measurement, CLI usage and custom backends.

- [Quickstart](#1-quickstart)
- [GUI settings](#2-gui-settings)
- [Prepare datasets](#3-prepare-datasets)
- [Measure performance](#4-measure-performance)
- [Read results](#5-read-results)
- [Measure power](#6-measure-power)
- [CLI (optional)](#7-cli-optional)
- [Config reference (CLI)](#8-config-reference-cli)
- [Custom backend (optional)](#9-custom-backend-optional)
- [Troubleshooting](#10-troubleshooting)

## 1. Quickstart

Run a 100-question accuracy evaluation in the GUI using an OpenAI-compatible
serving endpoint.

### Check the requirements

- Use the runtime package for your architecture (Linux x86_64 or aarch64).
  Python 3.12 is recommended for dataset preparation and the benchmark; the
  packaged benchmark supports Python 3.8–3.13. See the
  [package setup instructions](../ReadMe.md) for downloading the package, system
  dependencies and remote GUI access.
- Start your model's serving endpoint. It must support streaming
  `/v1/chat/completions` and list the model at `GET <api_server>/models`.
- Open a terminal in the extracted package directory
  (`AI_BMT_GUI_Submitter_Linux_Python-<version>-linux-<arch>/`) and run the
  commands below from there.

### Prepare the datasets

```bash
export LD_LIBRARY_PATH="$PWD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m pip install -U huggingface_hub
python -m pip install -r llm_serving/dataset_prep/requirements.txt
bash llm_serving/dataset_prep/download.sh
python llm_serving/dataset_prep/prepare.py --tokenizer <model ID>
```

`--tokenizer` takes the Hugging Face ID (or local tokenizer directory) of the
model you will benchmark; for gated repositories, run `hf auth login` first.
The prepared files are written to `Dataset/LLM/preprocessed/`.

### Launch and configure the GUI

```bash
python main.py
```

The supplied `main.py` selects the built-in OpenAI-compatible backend.
In the GUI, configure the first run as follows:

| Location | Setting | Value |
|---|---|---|
| Model and backend | Model | The exact model name returned by your server's `/models` endpoint |
| Model and backend | API server | The server's base URL, for example `http://localhost:8001/v1` |
| Accuracy | Datasets folder | Select `Dataset/LLM/preprocessed` with Browse… |
| Accuracy | Scope | Subset (100) |
| Accuracy | Concurrency | 32, or a lower value supported by the server |
| Accuracy | Include MMVP | Leave unchecked for a text-model evaluation |
| Benchmark controls | Skip Database Upload | Select to run locally without signing in |

Keep **Request params** set to `llm_serving/request_params.json` if the
endpoint supports the supplied generation parameters. See
[Request parameters](#request-parameters) for endpoint-specific settings.
An OpenOrca **Baseline GT** is optional; `Not found: dataset GT only.` allows
the evaluation to proceed with the dataset reference answers.

### Run and inspect the results

Click **Start LLM Serving Benchmark**. The log pane displays validation,
progress and the final scores. This scope evaluates 10 questions from each
of the five TinyBenchmarks tasks and 50 OpenOrca questions, for 100 in total.

A completed run saves `summary.json` under
`Logs/llm-serving/<timestamp>/`. The log pane lists the output location.
See [Read results](#5-read-results) for score and metric definitions.

## 2. GUI settings

Use the **Accuracy** and **Performance** tabs to select the evaluation type.
The **Model and backend** settings apply to both tabs.

### Model and output settings

| Setting | Purpose |
|---|---|
| **Model** | Model name exposed by the serving endpoint |
| **API server** | OpenAI-compatible base URL |
| **Request params** | JSON file containing generation parameters; select a file with **Browse…** |
| **Also save per-request details (details.json)** | Save individual responses and timings alongside the summary |

### Request parameters

Use **Request params** to select a JSON file containing generation settings.
The supplied `llm_serving/request_params.json` contains:

```json
{
  "temperature": 0.0,
  "top_k": 1,
  "chat_template_kwargs": {"enable_thinking": false}
}
```

Adjust these fields to match the serving endpoint. The report lists the
effective generation parameters; **Also save per-request details** records
them in `details.json` as well.

The benchmark reserves `model`, `messages`, `max_tokens`,
`max_completion_tokens`, `min_tokens`, `ignore_eos`, `stream`, `stream_options`
and `n`. Reserved fields in this file are ignored with a warning. Configure
the workload through the GUI's accuracy and performance controls.

### Accuracy settings

| Setting | Purpose |
|---|---|
| **Datasets folder** | Directory containing the prepared accuracy files; **Files** reports any missing inputs |
| **Scope** | Select **Subset (100)**, **Full (700)**, **TinyBenchmarks (500)** or **OpenOrca (200)** |
| **Baseline GT** | Optional model-generated OpenOrca reference; see [OpenOrca baseline](#35-openorca-baseline-optional) |
| **Include MMVP** | Add image questions for vision-language models |
| **Concurrency** | Maximum number of accuracy requests in flight |
| **Max sequence length** | Optional server context limit; questions whose prompt plus maximum output tokens exceed it are not sent and score as wrong |
| **Lengths file** | `accuracy_lengths.<model>.json` with the question lengths, filled in from the model name; select another with **Browse…** or restore the default with **Reset** |

Select the scope before checking the file status. The selected scope
determines the required files and number of questions; see
[Accuracy scope and scoring](#34-accuracy-scope-and-scoring).

### Performance settings

| Setting | Purpose |
|---|---|
| **Dataset**, **Dataset file** | Select ShareGPT, OpenOrca or CrossCodeEval and its tokenizer-specific input file |
| **Input / output tokens** | Select request lengths for CrossCodeEval |
| **Scenario** | Select **Closed loop**, **Offline** or **Open loop** |
| **Concurrency** | Requests in flight for closed loop |
| **Max in flight** | Maximum simultaneous requests for offline or open loop |
| **Target RPS**, **Arrivals**, **Seed** | Configure open-loop request rate and arrival schedule; the seed applies to Poisson arrivals |
| **Total sample count**, **Warmup count** | Measured requests and optional warmup requests |
| **Max sequence length** | Server context limit; longer ShareGPT and OpenOrca requests are skipped |
| **Force output length** | Send `ignore_eos` and `min_tokens` when supported by the endpoint |
| **Power measurement** | Enable sampling from an attached telemetry meter and select the sampling interval |

The GUI displays controls relevant to the selected dataset and scenario.
Follow [Measure performance](#4-measure-performance) to prepare the input
and configure a performance run.

Use **Start LLM Serving Benchmark** to begin and **Stop BMT** to cancel an
active run. For local evaluation, keep **Skip Database Upload** selected.

## 3. Prepare datasets

### 3.1 Files and directories

| Directory | Content |
|---|---|
| `Dataset/LLM/raw/` | Downloaded source datasets |
| `Dataset/LLM/preprocessed/` | Prepared benchmark inputs |
| `Dataset/LLM/preprocessed/mmvp/` | Images referenced by `mmvp.jsonl` |
| `Dataset/LLM/baseline/` | Optional OpenOrca model references |

Accuracy inputs are model-independent files such as `tinyMMLU.jsonl` and
`openorca.jsonl`. Performance inputs include a tokenizer name, for example
`sharegpt.gemma-4-12B-it.jsonl`. Use the tokenizer of the model being measured
when preparing performance inputs.

### 3.2 Download

```bash
bash llm_serving/dataset_prep/download.sh        # every text dataset
bash llm_serving/dataset_prep/download.sh vlm    # MMVP, vision-language models only
```

| Command | Datasets |
|---|---|
| `download.sh` | tinyMMLU, tinyAI2_arc, tinyGSM8k, tinyWinogrande, tinyHellaswag, OpenOrca, ShareGPT and CrossCodeEval: everything `prepare.py` needs, for accuracy and performance alike |
| `download.sh vlm` | MMVP for vision-language accuracy evaluation |

Repeat an interrupted command to resume downloading.

### 3.3 Preprocess

Install `llm_serving/dataset_prep/requirements.txt` in the Python environment
used for preprocessing. One command prepares every dataset for the models
you will benchmark:

```bash
python llm_serving/dataset_prep/prepare.py --tokenizer <model ID> [<model ID> ...]
```

| Output | Written for | Contents |
|---|---|---|
| `tiny*.jsonl`, `openorca.jsonl` | every model (shared) | Accuracy questions |
| `mmvp.jsonl`, `mmvp/` | every model (shared) | MMVP questions and images, when MMVP was downloaded |
| `openorca.<model>.jsonl` | each tokenizer | OpenOrca performance input |
| `sharegpt.<model>.jsonl`, `crosscodeeval.<model>.jsonl` | each tokenizer | ShareGPT and CrossCodeEval performance inputs |
| `accuracy_lengths.<model>.json` | each tokenizer | Prompt length of every accuracy question, chat template included (and image tokens for MMVP), used by **Max sequence length** in accuracy runs |

Every text dataset is required (`download.sh`); `prepare.py` stops and lists
any that are missing. MMVP is optional: without its download it is skipped
with a note. For MMVP, download
`vlm` first and pass the vision-language model's tokenizer: its image tokens
are counted with the model's Hugging Face processor. Select the prepared
folder in the GUI and enable **Include MMVP**; the serving model must accept
image inputs.

| Preprocessing option | Description |
|---|---|
| `--tokenizer` | Required: one or more Hugging Face model IDs or local tokenizer directories |
| `--raw` | Source directory; default `Dataset/LLM/raw` |
| `--out` | Destination directory; default `Dataset/LLM/preprocessed` |

Performance preparation is covered in [Measure performance](#4-measure-performance).

### 3.4 Accuracy scope and scoring

Choose a scope and provide the corresponding dataset files:

| Scope | TinyBenchmarks | OpenOrca | Total questions | Additional MMVP questions |
|---|---|---|---|---|
| `subset` | First 10 per task | First 50 | 100 | 20 |
| `full` | 100 per task | First 200 | 700 | 300 |
| `tinybenchmarks` | 100 per task | — | 500 | 300 |
| `openorca` | — | First 200 | 200 | 300 |
| `tinymmlu` | tinyMMLU only, 100 | — | 100 | 300 |

`tinymmlu` is a demo scope for slow devices: its summary.json is written
locally, the report marks it *not eligible for DB upload*, and it is never
uploaded.

Totals refer to the supplied preprocessing outputs. Provide exactly the files
of the selected scope (plus `mmvp.jsonl` with MMVP): a missing file or a file
from another scope is a validation error, so results with the same scope are
always comparable.

| Task | Scoring | Maximum output tokens |
|---|---|---|
| tinyMMLU, tinyAI2_arc, tinyHellaswag, tinyWinogrande | Exact match on the extracted option letter | 8 |
| tinyGSM8k | Numeric match on the extracted final answer | 512 |
| OpenOrca | Mean ROUGE-1, ROUGE-2, ROUGE-L and ROUGE-Lsum F1, scaled to 0–100 | 1,024 |
| MMVP | Question accuracy and pair accuracy; both questions must be correct for a correct pair | 8 |

For choice and numeric tasks, responses without an extractable answer count
as incorrect and appear under `No answer` in the report.

### 3.5 OpenOrca baseline (optional)

OpenOrca reports ROUGE against its dataset reference answers (**dataset
GT**). To compare a deployment with the same model on a reference platform,
provide model-generated reference answers (**baseline GT**). The report then
shows both sets of ROUGE scores.

To generate a baseline, prepare `openorca.jsonl` and start an
OpenAI-compatible endpoint for the reference model:

```bash
python llm_serving/dataset_prep/openorca_baseline.py \
    --api-server http://reference-host:8000/v1 \
    --model google/gemma-4-12B-it \
    --engine-note "Reference engine, hardware and precision"
```

The generator uses 200 questions with `temperature: 0`, `top_k: 1`,
`max_tokens: 1024` and `chat_template_kwargs: {"enable_thinking": false}`.
It writes `openorca.gemma-4-12B-it.jsonl` and a companion `.meta.json` under
`Dataset/LLM/baseline/`. Keep both files together.

| Option | Description |
|---|---|
| `--api-server`, `--model` | Required: reference endpoint and served model name |
| `--engine-note` | Optional: reference engine, hardware and settings |
| `--gt-concurrency` | Requests in flight during generation; default 1 |
| `--repeat` | Generation runs; default 1; the first run becomes the baseline |
| `--compare-concurrency` | Optional: concurrency for additional runs after saving the baseline |
| `--compare-repeat` | Comparison runs; default 2; requires `--compare-concurrency` |

**Baseline GT** defaults to `Dataset/LLM/baseline/openorca.<name>.jsonl`,
where `<name>` is the final component of **Model**; a baseline generated
under the default name is found automatically. To use another file, select
it with **Browse…**. **Reset** returns to the default path, and changing
**Model** does the same, because a baseline belongs to one model. If the
file is absent, the GUI displays `Not found: dataset GT only.` and continues
with dataset GT scores.

The baseline must come from the same model, cover the selected questions and
match their content. Models are compared by the final component of their
names, so `furiosa-ai/Llama-3.1-8B-Instruct` matches a baseline made with
`meta-llama/Llama-3.1-8B-Instruct`. The GUI shows `Model mismatch` before the
run starts; a mismatched model, missing metadata or mismatched questions
cause a validation error.

For optional reference comparisons, add
`--compare-concurrency 16 --compare-repeat 2` to the generation command.
The accuracy report includes the saved experiment's sample count,
concurrency, status and two ROUGE-L means:

| Field | Meaning |
|---|---|
| `Baseline match` | Mean score of completed comparison runs against the saved baseline |
| `Repeat match` | Mean score across all pairs of completed comparison runs |

Reference scores retain the saved experiment's sample count even when the
current run uses a smaller scope. Missing scores are omitted; `Repeat match`
requires at least two completed runs. ROUGE measures text overlap; these
reference scores do not define a deployment pass threshold.

## 4. Measure performance

Performance inputs require the target model's tokenizer. For gated
repositories, obtain access and run `hf auth login` before preprocessing.
Use the same Hugging Face cache environment (`HF_HOME` or `HF_HUB_CACHE`)
during preprocessing and benchmark execution.

Prepare the inputs for the example model:

```bash
bash llm_serving/dataset_prep/download.sh
python llm_serving/dataset_prep/prepare.py --tokenizer google/gemma-4-12B-it
```

This creates `Dataset/LLM/preprocessed/sharegpt.gemma-4-12B-it.jsonl`, with
the OpenOrca and CrossCodeEval inputs and the accuracy files. Replace the
tokenizer ID with your model's ID or local tokenizer directory.

Disable prefix caching on the server before performance measurement.
In the GUI, configure a closed-loop evaluation:

1. Enter the served model name and endpoint URL under **Model and backend**.
2. Open **Performance** and select **ShareGPT (multi-turn chat)** in **Dataset**.
3. Use **Browse…** next to **Dataset file** to select the prepared `.jsonl`.
4. Select **Closed loop** in **Scenario**. Set **Concurrency** to 32 and
   **Total sample count** to 1,000 as an initial workload, adjusting the
   concurrency to the server's capacity.
5. Set **Max sequence length** to the server's context limit. Leave
   **Warmup count** at 0 and **Power measurement** disabled for the first run.
6. Select **Skip Database Upload** and click **Start LLM Serving Benchmark**.

Inspect throughput and latency in the log pane. The report recommends a
sample count when a longer evaluation is needed.

### Select a load scenario

| Scenario | Load | Measurements |
|---|---|---|
| **Closed loop** | Keep **Concurrency** requests in flight | Throughput, TTFT, E2E latency and estimated ITL |
| **Offline** | Submit requests as capacity becomes available, up to **Max in flight** | Throughput |
| **Open loop** | Send requests at **Target RPS**, independently of completions | Throughput and steady-stage latency metrics |

![Request timelines comparing Closed loop, Offline and Open loop](assets/scenario-timelines.svg)

The figure uses a simplified server with two processing slots and a
first-come-first-served queue. Each request has the same service time across
scenarios; its end-to-end latency also includes time waiting in the server
queue. Yellow segments show queueing, colored segments show service, and
dots mark sends. The right column lists illustrative request latencies.

- **Closed loop:** With concurrency two, a completion triggers the next send.
  In this example, requests can start service immediately.
- **Offline:** The full workload is sent at the start. Requests beyond the
  server's processing capacity queue, increasing their latency. These
  request latencies illustrate scheduling; the Offline benchmark reports
  aggregate throughput.
- **Open loop:** Requests are sent once per second independently of earlier
  completions. A request queues at the server if both processing slots are
  busy, so later requests can have longer latency.

Offline and Open loop have enough client **Max in flight** capacity in this
example. This limit controls outstanding requests, rather than the server's
processing capacity. If the client limit is reached, sending can also be
delayed; Open loop latency includes that delay from the planned arrival.

These are illustrative queueing timings, not measured LLM results. Actual
service time can also change with load and server batching; a scenario does
not imply a fixed latency or a universal latency ranking.

For closed loop, **Total sample count** must exceed `4 × Concurrency`: the
first and last `2 × Concurrency` requests are excluded from latency statistics.
For open loop, also select **Arrivals** (**Constant** or **Poisson**) and
**Max in flight**. **Seed** controls the Poisson arrival schedule.

ShareGPT and OpenOrca use prompt and output lengths from the prepared files.
For CrossCodeEval, select **Input / output tokens**. The combined length
must fit within **Max sequence length** when a limit is set.

Performance runs shorter than 600 seconds complete with a warning and a
recommended request count. If open-loop load overloads the server or its
steady-stage measurement window is too short, steady-stage metrics are
omitted. Reduce **Target RPS** for an overloaded server.

## 5. Read results

| Entry point | Report | Result directory |
|---|---|---|
| GUI | Log pane | `Logs/llm-serving/<timestamp>/` |
| CLI | Terminal | `output_dir` |

Every successful run writes `summary.json` with aggregate scores, metrics
and identifying settings. Fields that do not apply are `null`. Select
**Also save per-request details (details.json)** to save individual outputs,
timing and request parameters alongside the summary.

For OpenOrca, `openorca_rouge*` fields use dataset GT.
`openorca_baseline_rouge*` fields use baseline GT and are `null` when no
baseline is configured. Compare baseline scores using the same baseline.

### Performance metrics

| Metric | Interpretation |
|---|---|
| Output tok/s | Generated tokens per second |
| TTFT | Time to the first non-empty streamed text fragment |
| E2E latency | Time from request start to completion; open loop includes time since planned arrival |
| ITL (estimated) | Average time per token after the first: `(completion time − first-token time) / (output tokens − 1)` |
| Output tok/s/W | Output throughput divided by measured average device power |

The benchmark checks locally counted output tokens against the server's
reported usage. A difference greater than 1% produces a warning.

A failed run reports its stage and error instead of producing a successful
summary.

### Upload eligibility

LLM Serving results are saved locally in this release; database upload is
unavailable, so keep **Skip Database Upload** selected. The result heading
already indicates whether a measurement would meet the upload criteria.
Accuracy runs are eligible. Performance runs require:

- At least 600 seconds of measurement.
- A valid steady-stage window without overload for open loop.
- No suspected prefix-cache use.
- No output-length mismatches.

## 6. Measure power

Attach a telemetry meter in `main.py`, then enable **Power measurement**
on the GUI's **Performance** tab and select the sampling interval.

| Meter | Dependency |
|---|---|
| `NvidiaGPUTelemetryMeter` | `nvidia-ml-py` |
| `FuriosaTelemetryMeter` | `furiosa-smi` (Furiosa SDK 2026.4+; replaces `furiosa-smi-py`) |

In `main.py`, enable the meter import and pass the meter to the interface
factory, for example:

```python
from llm_serving.telemetry import NvidiaGPUTelemetryMeter

interface = create_openai_chat_completions_interface(
    NvidiaGPUTelemetryMeter(device_ids=[0])
)
```

Power is sampled only during the measured performance workload. Results
include average device power, output tokens per second per watt and
available temperature readings. If sampling fails, the run continues with a
warning. For other devices, implement `measure()` in a subclass of
`LLMServingTelemetryMeter`; see [telemetry.py](telemetry.py).

## 7. CLI (optional)

Use the CLI for scripted runs or in environments without a graphical interface.

Run commands from `AI_BMT_GUI_Submitter_Linux_Python/`. Relative paths in
JSON configurations resolve against this working directory, not the JSON
file's directory. Pass a configuration to the CLI:

```bash
python llm_serving/cli/run_llm_serving.py llm_serving/cli/configs/accuracy.json
```

The CLI prints the report and saves results to `output_dir`. Without a
configuration argument, it uses `llm_serving/cli/configs/performance.json`.

| Configuration | Workload |
|---|---|
| [accuracy.json](cli/configs/accuracy.json) | Full text accuracy; [examples/accuracy_full.json](cli/configs/examples/accuracy_full.json) runs the same workload with defaults omitted |
| [performance.json](cli/configs/performance.json) | Closed-loop ShareGPT performance |
| [accuracy_subset.json](cli/configs/examples/accuracy_subset.json) | 100-question text accuracy |
| [accuracy_tinybenchmarks.json](cli/configs/examples/accuracy_tinybenchmarks.json) | TinyBenchmarks only |
| [accuracy_openorca.json](cli/configs/examples/accuracy_openorca.json) | OpenOrca only |
| [accuracy_tinymmlu.json](cli/configs/examples/accuracy_tinymmlu.json) | tinyMMLU only (100 questions, demo; not uploaded) |
| [accuracy_subset_mmvp.json](cli/configs/examples/accuracy_subset_mmvp.json) | Subset accuracy plus 20 MMVP questions |
| [performance_sharegpt_closed_loop.json](cli/configs/examples/performance_sharegpt_closed_loop.json) | Closed-loop ShareGPT |
| [performance_sharegpt_offline.json](cli/configs/examples/performance_sharegpt_offline.json) | Offline ShareGPT |
| [performance_sharegpt_open_loop.json](cli/configs/examples/performance_sharegpt_open_loop.json) | Open-loop ShareGPT |

The [examples directory](cli/configs/examples) also contains closed-loop and
offline configurations for OpenOrca and CrossCodeEval. Update model,
endpoint and input paths before running an example.

For CLI power measurement, enable the meter import and return it from
`create_telemetry_meter()` in `llm_serving/cli/run_llm_serving.py`, then set
`power_measurement_enabled` to `true` in the configuration.

## 8. Config reference (CLI)

This reference applies to CLI JSON configurations. Use JSON without comments
and include only fields for the selected run mode and scenario. Unknown and
inapplicable fields cause validation errors.

### Common settings

| Field | Requirement or default |
|---|---|
| `task` | Required: `LLM_Serving` |
| `mode` | Required: `ai_bmt_cli_llm_serving` |
| `run_mode` | `accuracy` or `performance`; default `performance` |
| `scenario` | Required: `closed_loop`, `offline` or `open_loop`; accuracy requires `closed_loop` |
| `model_path` | Required: served model name, or model identifier used by a custom backend |
| `http_backend.api_server` | Required: HTTP/HTTPS base URL; the built-in backend requires the model to appear at `/models` |
| `http_backend.request_timeout_s` | Default 7200 seconds |
| `request_params_path` | Default `llm_serving/request_params.json` |
| `output_dir` | Required: result directory |
| `save_details` | Default `false`; set `true` to save per-request details |

### 8.1 Accuracy settings

| Field | Requirement or default |
|---|---|
| `accuracy_input_paths` | Required: exactly the prepared files of the selected scope, plus `mmvp.jsonl` with `include_mmvp` |
| `accuracy_scope` | `full` (default), `subset`, `tinybenchmarks`, `openorca` or `tinymmlu` (demo, never uploaded) |
| `concurrency` | Required: requests in flight, at least 1 |
| `include_mmvp` | Default `false`; when enabled, also include `mmvp.jsonl` in `accuracy_input_paths` |
| `openorca_baseline_path` | Optional: baseline `.jsonl` with companion `.meta.json`; available for scopes containing OpenOrca |
| `max_sequence_length` | Optional server context limit; default 0 (no limit). Questions whose prompt plus their task's maximum output tokens exceed it are not sent and score as wrong (ROUGE 0 for OpenOrca) |
| `accuracy_lengths_path` | Required with `max_sequence_length`: `Dataset/LLM/preprocessed/accuracy_lengths.<model>.json`; not read without a limit |

The lengths file must come from the model's tokenizer and the same
`chat_template_kwargs` as the request parameters. Results with a limit are
comparable only with results that used the same limit: `summary.json`
records `max_sequence_length` and `accuracy_filtered_count`.

For MMVP, add `Dataset/LLM/preprocessed/mmvp.jsonl` to
`accuracy_input_paths` as well as enabling `include_mmvp`. For dataset-only
OpenOrca evaluation, omit `openorca_baseline_path`; an empty or nonexistent
baseline path is an error.

### 8.2 Performance settings

| Field | Requirement or default |
|---|---|
| `performance_dataset` | Required: `sharegpt`, `openorca` or `crosscodeeval` |
| `input_path` | Required: tokenizer-specific input file |
| `total_sample_count` | Required: measured request count, at least 1 |
| `max_sequence_length` | Maximum prompt plus output tokens; default 0 (no limit). ShareGPT and OpenOrca rows above it are skipped (the report's **Dataset rows** line and `performance_filtered_rows` in `summary.json`); CrossCodeEval rejects an input/output pair above it |
| `tokenizer_path` | Optional: local `tokenizer.json` file or directory containing it; otherwise use the dataset tokenizer in the local Hugging Face cache |
| `warmup_request_count` | Default 0; accepted range 0–100,000 |
| `power_measurement_enabled` | Default `false`; requires an attached meter |
| `power_sampling_interval_ms` | `100`, `500` or `1000` (default) |
| `http_backend.send_ignore_eos` | Default `true`; request generation past EOS |
| `http_backend.send_min_tokens` | Default `true`; request the target minimum output length |

Scenario-specific fields:

| Scenario | Fields |
|---|---|
| `closed_loop` | `concurrency`: required, at least 1 |
| `offline` | `offline_max_in_flight`: default 256, at least 1 |
| `open_loop` | `target_rps`: required, greater than 0 and at most 100,000; `arrival_distribution`: required, `constant` or `poisson`; `arrival_seed`: default 42; `open_loop_max_in_flight`: default 1024, at least 1 |

CrossCodeEval also requires both length settings; omit them for other datasets:

| Field | Supported values |
|---|---|
| `target_input_tokens` | 256, 512, 1024, 2048, 4096, 8192 |
| `target_output_tokens` | 64, 128, 256, 512, 1024, 2048, 4096, 8192 |

The built-in backend uses `ignore_eos` and `min_tokens` to request the target
output length. Disable the corresponding options for endpoints that reject
these fields. Output-length mismatches affect upload eligibility.

### 8.3 Request parameters

Set `request_params_path` to the generation parameters file. The default is
`llm_serving/request_params.json`. File contents and reserved fields are
described under [Request parameters](#request-parameters).

## 9. Custom backend (optional)

The built-in backend requires an OpenAI-compatible endpoint. For a local
model or another serving API, select or implement a Python backend:

| File | Use |
|---|---|
| [LLM_Serving_Implementation.py](../example/LLM_Serving_Implementation.py) | Template for a custom serving API |
| [LLM_Serving_Implementation_HuggingFace.py](../example/LLM_Serving_Implementation_HuggingFace.py) | Local Hugging Face backend for text models; requires `torch` and `transformers` |

### Switch to the local Hugging Face backend

Use an environment with `torch` and `transformers`. No HTTP server is needed.
Choose the entry point you use; GUI and CLI select their backends separately.

1. In `main.py` (GUI) or `llm_serving/cli/run_llm_serving.py` (CLI), uncomment
   the Hugging Face import at the top of the file:

   ```python
   from example.LLM_Serving_Implementation_HuggingFace import create_huggingface_interface
   ```

   Keep it **before** `GUI_Mananger` or `ai_bmt_interface_python`: importing
   PyTorch after the AI-BMT module crashes the process.

2. **GUI:** in `main.py`, comment out
   `interface = create_openai_chat_completions_interface()` and use the
   Hugging Face line instead:

   ```python
   interface = create_huggingface_interface(device="cuda:0")
   ```

   The commented example in `main.py` also passes a telemetry meter; keep it
   only if you have set up power measurement as in
   [Measure power](#6-measure-power).

3. **CLI:** in `create_interface()`, comment out the
   `create_openai_chat_completions_interface` return and uncomment the
   `create_huggingface_interface` return below it.

Launch from the submitter package directory, for example on GPU 1:

```bash
CUDA_VISIBLE_DEVICES=1 python main.py
# Or use the CLI with an edited configuration:
CUDA_VISIBLE_DEVICES=1 python llm_serving/cli/run_llm_serving.py \
    llm_serving/cli/configs/examples/accuracy_subset.json
```

Set **Model** in the GUI or `model_path` in JSON to the Hugging Face model
ID or local model directory. Start with **Subset**, concurrency 1 and MMVP
disabled. In CLI JSON, set `concurrency` to `1`. Each HF `generate()` call
uses batch size 1; increasing concurrency does not automatically batch the
requests. Performance inputs must use the selected model's tokenizer.

The GUI disables **API server** for custom backends. Its saved address is
unused by this HF example; CLI JSON still requires a valid placeholder such
as `"http_backend": {"api_server": "http://localhost:8001/v1"}`. The report
identifies a custom backend without printing HTTP server settings.

### Implement another backend

A custom backend subclasses `bmt.AI_BMT_LLM_Serving_Interface`. Its
`inferLLMServingRequest(backend_config, request, observer)` callback must:

- Apply the model's chat template to `request.messages`; MMVP messages also
  contain absolute image paths in `images`.
- Apply `request.maxTokens`, falling back to `backend_config.maxTokens` when
  unset, and supported fields in `backend_config.requestParamsJson`.
- Honor `sendIgnoreEos` and `sendMinTokens` where supported.
- Pass each non-empty text fragment to `observer.onTextDelta()` and return
  `LLMServingRequestUsage`.
- Stop and raise an exception when `observer.isCancelled()` becomes true.

## 10. Troubleshooting

| Symptom | Action |
|---|---|
| `hf` command not found | Install `huggingface_hub` in the active Python environment. |
| Dataset source file missing | Run `bash llm_serving/dataset_prep/download.sh` (every text dataset) before `prepare.py`, plus `download.sh vlm` for MMVP; check `--raw` if using another directory. |
| Model not listed by the server | Check **Model** against the endpoint's `/models` response and confirm **API server**. |
| Unsupported request parameter | Remove or adjust the field in the request parameters file to match the endpoint. |
| `tokenizer.json` not found | Use the same Hugging Face cache environment for preprocessing and the GUI; the CLI also accepts `tokenizer_path`. |
| Closed-loop request count rejected | Set **Total sample count** greater than `4 × Concurrency`. |
| Server rejects a request as longer than its context | Set **Max sequence length** a little below the server's context limit (for example 3968 for 4096): longer requests are then not sent. Accuracy also needs the model's lengths file. |
| `accuracy_lengths_path …` errors | Rerun `prepare.py --tokenizer <model>`; for MMVP use the vision-language model's tokenizer after downloading `vlm`. |
| `accuracy_scope '…' needs …` or `… does not include …` | Provide exactly the files of the selected scope in `accuracy_input_paths`. |
| `OpenOrca baseline GT was made with model …` | Use the baseline of the model being measured, or press **Reset** in the GUI. |
| Baseline validation fails | Check the selected **Baseline GT** file, companion `.meta.json`, question coverage and model. |
| `Config field 'http_backend.temperature' moved …` | Move `temperature`, `top_k` and `chat_template_kwargs` from older configurations into the request parameters file. |
| Power metrics absent | Attach a meter, install its dependency and enable power measurement. |
| GUI asks for login | Select **Skip Database Upload** for a local run. |
