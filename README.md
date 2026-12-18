> **Last Updated:** 2026-12-18 (Version 3.0.0-alpha.5)

# AI-BMT LLM Serving

This guide describes the LLM Serving benchmark in AI-BMT, including
environment setup, dataset preparation, GUI-based accuracy and performance
evaluation, and result interpretation. Additional sections cover power
measurement, CLI usage and custom backends.

- [Installation](#1-installation)
- [Quickstart](#2-quickstart)
- [GUI settings](#3-gui-settings)
- [Prepare datasets](#4-prepare-datasets)
- [Measure accuracy](#5-measure-accuracy)
- [Measure performance](#6-measure-performance)
- [Read results](#7-read-results)
- [Measure power (optional)](#8-measure-power-optional)
- [CLI (optional)](#9-cli-optional)
- [Config reference (CLI)](#10-config-reference-cli)
- [Custom backend (optional)](#11-custom-backend-optional)
- [Troubleshooting](#12-troubleshooting)
- [License](#13-license)

## 1. Installation

### System requirements

| Item | Supported |
|---|---|
| CPU architecture | x86_64 (AMD64), aarch64 (ARM64) |
| OS | Ubuntu 22.04 LTS or newer, e.g. 22.04, 24.04 (the runtime needs glibc 2.34 or newer) |
| Python | Benchmark (GUI, CLI): 3.8–3.13. Dataset preparation: 3.10 or newer. Python 3.12 is recommended for both |

The GUI needs an X11 display and these system libraries:

```bash
sudo apt update
sudo apt install libgl1 libegl1 libxcb-cursor0 libxkbcommon-x11-0 libxcb-xinerama0
```

### Download the release package

The AI-BMT runtime (`bin/`, `lib/`, `plugins/`) depends on the CPU
architecture and is not stored in this repository. Download the package for
your architecture from the
[Releases](https://github.com/wangjiayue0303/AI_BMT_GUI_Submitter_Linux_Python_LLM/releases)
page. The package contains this
Python code together with the runtime, for all supported Python versions.

```bash
ARCH=$(uname -m)
sha256sum -c AI_BMT_GUI_Submitter_Linux_Python_LLM-<version>-linux-$ARCH.tar.gz.sha256
tar -xzf AI_BMT_GUI_Submitter_Linux_Python_LLM-<version>-linux-$ARCH.tar.gz
cd AI_BMT_GUI_Submitter_Linux_Python_LLM-<version>-linux-$ARCH
```

`RELEASE_INFO` in the package records the release version and the build of
the runtime. If you work from a clone of this repository instead, copy
`bin/`, `lib/` and `plugins/` from the package of the same version into the
clone.

Run every command in this guide from the package directory, with the
runtime on the library path:

```bash
export LD_LIBRARY_PATH="$PWD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

### Python packages

Running the benchmark with the built-in HTTP backend needs no extra package.
For dataset preparation:

```bash
python -m pip install -r requirements.txt
```

[requirements.txt](requirements.txt) also lists optional packages (OpenOrca
baseline, NVIDIA power readings, local Hugging Face backend) as comments.

## 2. Quickstart

Run a 100-question accuracy evaluation in the GUI using an OpenAI-compatible
serving endpoint.

### Check the requirements

- Install the package and Python packages as in [Installation](#1-installation).
- Start your model's serving endpoint. It must support streaming
  `/v1/chat/completions` and list the model at `GET <api_server>/models`.
- Open a terminal in the extracted package directory
  (`AI_BMT_GUI_Submitter_Linux_Python_LLM-<version>-linux-<arch>/`) and run the
  commands below from there.

### Prepare the datasets

```bash
bash llm_serving/dataset_prep/download.sh
python llm_serving/dataset_prep/prepare.py --tokenizer <model ID>
```

`--tokenizer` takes the Hugging Face ID (or local tokenizer directory) of the
model you will benchmark.  
The prepared files are written to `Dataset/LLM/preprocessed/`.

### Launch and configure the GUI

```bash
python main.py
```

The supplied `main.py` selects the built-in OpenAI-compatible backend.
Set the following in the GUI. 

| Location | Setting | Value |
|---|---|---|
| Model and backend | Model | The exact model name returned by your server's `/models` endpoint |
| Model and backend | API server | The server's base URL, for example `http://localhost:8001/v1` |
| Accuracy | Datasets folder | Select `Dataset/LLM/preprocessed` with Browse… |
| Accuracy | Scope | Subset (100) |
| Accuracy | Concurrency | 32, or a lower value supported by the server |
| Accuracy | Include MMVP | Leave unchecked for a text-model evaluation |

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
See [Read results](#7-read-results) for score and metric definitions.

## 3. GUI settings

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
| **Scope** | Select **Subset (100)**, **Full (700)**, **TinyBenchmarks (500)**, **OpenOrca (200)** or **TinyMMLU (100, demo)** |
| **Baseline GT** | Optional model-generated OpenOrca reference; see [OpenOrca baseline](#52-openorca-baseline-optional) |
| **Include MMVP** | Add image questions for vision-language models |
| **Concurrency** | Maximum number of accuracy requests in flight |
| **Max sequence length** | Optional server context limit; questions whose prompt plus maximum output tokens exceed it are not sent and score as wrong |
| **Lengths file** | `accuracy_lengths.<model>.json` with the question lengths, filled in from the model name; select another with **Browse…** or restore the default with **Reset** |

The selected scope
determines the required files and number of questions; see
[Accuracy scope and scoring](#51-accuracy-scope-and-scoring).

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
Follow [Measure performance](#6-measure-performance) to prepare the input
and configure a performance run.

Use **Start LLM Serving Benchmark** to begin and **Stop BMT** to cancel an
active run.

## 4. Prepare datasets

### 4.1 Files and directories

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

### 4.2 Download

```bash
bash llm_serving/dataset_prep/download.sh        # every text dataset
bash llm_serving/dataset_prep/download.sh vlm    # MMVP, vision-language models only
```

| Command | Datasets |
|---|---|
| `download.sh` | tinyMMLU, tinyAI2_arc, tinyGSM8k, tinyWinogrande, tinyHellaswag, OpenOrca, ShareGPT and CrossCodeEval |
| `download.sh vlm` | MMVP for vision-language accuracy evaluation |


### 4.3 Preprocess

Install [requirements.txt](requirements.txt) in the Python environment used
for preprocessing (Python 3.10 or newer). Then run `prepare.py` with the
tokenizer of the model you will benchmark. It prepares the accuracy and
performance inputs in one run; to prepare inputs for several models at once,
list all their tokenizers after `--tokenizer`:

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


| Preprocessing option | Description |
|---|---|
| `--tokenizer` | Required: one or more Hugging Face model IDs or local tokenizer directories |
| `--raw` | Source directory; default `Dataset/LLM/raw` |
| `--out` | Destination directory; default `Dataset/LLM/preprocessed` |

Performance preparation is covered in [Measure performance](#6-measure-performance).

## 5. Measure accuracy

Accuracy runs send the prepared questions to the endpoint and score the
answers. The [Quickstart](#2-quickstart) runs the 100-question **Subset**. For
other runs, open the **Accuracy** tab:

1. Select the prepared folder in **Datasets folder** and choose a **Scope**
   (see [Accuracy scope and scoring](#51-accuracy-scope-and-scoring)).
2. Set **Concurrency** to a value the server supports.
3. Optionally select an OpenOrca **Baseline GT**
   (see [OpenOrca baseline](#52-openorca-baseline-optional)), enable
   **Include MMVP** for a vision-language model, and set
   **Max sequence length** with the model's **Lengths file** when the server
   has a context limit.
4. Click **Start LLM Serving Benchmark**.

Every setting is described in [Accuracy settings](#accuracy-settings).

### 5.1 Accuracy scope and scoring

Choose a scope and provide the corresponding dataset files:

| Scope | TinyBenchmarks | OpenOrca | Total questions | Additional MMVP questions |
|---|---|---|---|---|
| `subset` | First 10 per task | First 50 | 100 | 20 |
| `full` | 100 per task | First 200 | 700 | 300 |
| `tinybenchmarks` | 100 per task | — | 500 | 300 |
| `openorca` | — | First 200 | 200 | 300 |
| `tinymmlu` | tinyMMLU only, 100 | — | 100 | 300 |

`tinymmlu` is a demo scope for slow devices; the report marks it as not
eligible for upload (see [Upload eligibility](#upload-eligibility)).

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

### 5.2 OpenOrca baseline (optional)

GT (ground truth) means the reference answers that OpenOrca responses are
scored against with ROUGE. Two kinds are available:

| GT | Reference answers | Shows |
|---|---|---|
| **Dataset GT** (always) | The answers in the OpenOrca dataset, written by GPT-4 | How close the model's answers are to GPT-4's |
| **Baseline GT** (optional) | Answers of the **same model** on a reference platform, typically a GPU server, generated with `openorca_baseline.py` | How much the deployment under test (for example an NPU, a quantized model or another serving engine) changes the model's answers |

The dataset GT score mostly reflects the model's ability, so it is low for
small models even on a correct deployment. To check the deployment itself,
provide a baseline GT; the report then shows both sets of ROUGE scores.

To generate a baseline, install `rouge_score` (see
[requirements.txt](requirements.txt)), prepare `openorca.jsonl` and start an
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

## 6. Measure performance

Performance inputs require the target model's tokenizer. For gated
repositories, obtain access and run `hf auth login` before preprocessing.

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
6. Click **Start LLM Serving Benchmark**.

Inspect throughput and latency in the log pane. The report recommends a
sample count when a longer evaluation is needed.

### Select a load scenario

| Scenario | Load | Measurements |
|---|---|---|
| **Closed loop** | Keep **Concurrency** requests in flight | Throughput, TTFT, E2E latency and estimated ITL |
| **Offline** | Submit requests as capacity becomes available, up to **Max in flight** | Throughput |
| **Open loop** | Send requests at **Target RPS**, independently of completions | Throughput and steady-stage latency metrics |

![Request timelines comparing Closed loop, Offline and Open loop](llm_serving/assets/scenario-timelines.svg)

The figure uses a simplified server with two processing slots and a
first-come-first-served queue. Each request has the same service time across
scenarios; its end-to-end latency also includes time waiting in the server
queue. Yellow segments show queueing, colored segments show service, and
dots mark sends.

- **Closed loop:** With concurrency two, a completion triggers the next send.
  In this example, requests can start service immediately.
- **Offline:** The full workload is sent at the start. Requests beyond the
  server's processing capacity queue, increasing their latency. These
  request latencies illustrate scheduling; the Offline benchmark reports
  aggregate throughput.
- **Open loop:** Requests are sent once per second independently of earlier
  completions. A request queues at the server if both processing slots are
  busy, so later requests can have longer latency.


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

## 7. Read results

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

Results are saved locally; this release does not upload results to a
database and does not need a sign-in. The result heading of the report still
states whether a measurement meets the criteria for comparable, publishable
results. Accuracy runs are eligible, except the `tinymmlu` demo scope.
Performance runs require:

- At least 600 seconds of measurement.
- A valid steady-stage window without overload for open loop.
- No suspected prefix-cache use.
- No output-length mismatches.

## 8. Measure power (optional)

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
`LLMServingTelemetryMeter`; see [telemetry.py](llm_serving/telemetry.py).

## 9. CLI (optional)

Use the CLI for scripted runs or in environments without a graphical interface.

Run commands from the package directory. Relative paths in JSON
configurations resolve against this working directory, not the JSON file's
directory. Pass a configuration to the CLI:

```bash
python llm_serving/cli/run_llm_serving.py llm_serving/cli/configs/accuracy.json
```

The CLI prints the report and saves results to `output_dir`. Without a
configuration argument, it uses `llm_serving/cli/configs/performance.json`.

| Configuration | Workload |
|---|---|
| [accuracy.json](llm_serving/cli/configs/accuracy.json) | Full text accuracy; [examples/accuracy_full.json](llm_serving/cli/configs/examples/accuracy_full.json) runs the same workload with defaults omitted |
| [performance.json](llm_serving/cli/configs/performance.json) | Closed-loop ShareGPT performance |
| [accuracy_subset.json](llm_serving/cli/configs/examples/accuracy_subset.json) | 100-question text accuracy |
| [accuracy_tinybenchmarks.json](llm_serving/cli/configs/examples/accuracy_tinybenchmarks.json) | TinyBenchmarks only |
| [accuracy_openorca.json](llm_serving/cli/configs/examples/accuracy_openorca.json) | OpenOrca only |
| [accuracy_tinymmlu.json](llm_serving/cli/configs/examples/accuracy_tinymmlu.json) | tinyMMLU only (100 questions, demo) |
| [accuracy_subset_mmvp.json](llm_serving/cli/configs/examples/accuracy_subset_mmvp.json) | Subset accuracy plus 20 MMVP questions |
| [performance_sharegpt_closed_loop.json](llm_serving/cli/configs/examples/performance_sharegpt_closed_loop.json) | Closed-loop ShareGPT |
| [performance_sharegpt_offline.json](llm_serving/cli/configs/examples/performance_sharegpt_offline.json) | Offline ShareGPT |
| [performance_sharegpt_open_loop.json](llm_serving/cli/configs/examples/performance_sharegpt_open_loop.json) | Open-loop ShareGPT |

The [examples directory](llm_serving/cli/configs/examples) also contains
closed-loop and offline configurations for OpenOrca and CrossCodeEval. Update
model, endpoint and input paths before running an example.
[LLM_CLI_commands.sh](llm_serving/cli/LLM_CLI_commands.sh) runs a series of
example configurations one after another.

For CLI power measurement, enable the meter import and return it from
`create_telemetry_meter()` in `llm_serving/cli/run_llm_serving.py`, then set
`power_measurement_enabled` to `true` in the configuration.

## 10. Config reference (CLI)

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

### 10.1 Accuracy settings

| Field | Requirement or default |
|---|---|
| `accuracy_input_paths` | Required: exactly the prepared files of the selected scope, plus `mmvp.jsonl` with `include_mmvp` |
| `accuracy_scope` | `full` (default), `subset`, `tinybenchmarks`, `openorca` or `tinymmlu` (demo) |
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

### 10.2 Performance settings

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

### 10.3 Request parameters

Set `request_params_path` to the generation parameters file. The default is
`llm_serving/request_params.json`. File contents and reserved fields are
described under [Request parameters](#request-parameters).

## 11. Custom backend (optional)

The built-in backend requires an OpenAI-compatible endpoint. For a local
model or another serving API, select or implement a Python backend:

| File | Use |
|---|---|
| [LLM_Serving_Implementation.py](example/LLM_Serving_Implementation.py) | Template for a custom serving API |
| [LLM_Serving_Implementation_HuggingFace.py](example/LLM_Serving_Implementation_HuggingFace.py) | Local Hugging Face backend for text models; requires `torch` and `transformers` |

### Switch to the local Hugging Face backend

Use an environment with `torch` and `transformers`. No HTTP server is needed.
Choose the entry point you use; GUI and CLI select their backends separately.

1. In `main.py` (GUI) or `llm_serving/cli/run_llm_serving.py` (CLI), uncomment
   the Hugging Face import at the top of the file:

   ```python
   from example.LLM_Serving_Implementation_HuggingFace import create_huggingface_interface
   ```

   Keep it **before** `GUI_Manager` or `ai_bmt_interface_python`: importing
   PyTorch after the AI-BMT module crashes the process.

2. **GUI:** in `main.py`, comment out
   `interface = create_openai_chat_completions_interface()` and use the
   Hugging Face line instead:

   ```python
   interface = create_huggingface_interface(device="cuda:0")
   ```

   The commented example in `main.py` also passes a telemetry meter; keep it
   only if you have set up power measurement as in
   [Measure power](#8-measure-power-optional).

3. **CLI:** in `create_interface()`, comment out the
   `create_openai_chat_completions_interface` return and uncomment the
   `create_huggingface_interface` return below it.

Launch from the package directory, for example on GPU 1:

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

### Describe the system under test (optional)

Any backend, including the built-in HTTP backend's subclass in
[LLM_Serving_Implementation.py](example/LLM_Serving_Implementation.py), can
override `getOptionalData()` to describe the hardware. The values are
recorded in the system fields of `summary.json`:

```python
class MyBackend(bmt.AI_BMT_LLM_Serving_Interface):
    def getOptionalData(self):
        data = bmt.Optional_Data()
        data.submitter = "Your organization"
        data.accelerator_type = "Your NPU (PCIe card)"
        data.cpu_type = "AMD EPYC 9354"
        data.cpu_core_count = "32"
        data.cpu_ram_capacity = "512GB"
        data.cooling = "Air"
        data.cooling_option = "Active"
        data.cpu_accelerator_interconnect_interface = "PCIe Gen5 x16"
        data.benchmark_model = "Llama-3.1-8B-Instruct"
        data.operating_system = "Ubuntu 22.04"
        return data
```

## 12. Troubleshooting

| Symptom | Action |
|---|---|
| Model not listed by the server | Set **Model** to the exact name in the endpoint's `/models` response and check **API server**. |
| Unsupported request parameter | Remove or adjust the field in the request parameters file to match the endpoint. |
| `tokenizer.json` not found | Use the same Hugging Face cache environment (`HF_HOME`, `HF_HUB_CACHE`) for preprocessing and the benchmark; the CLI also accepts `tokenizer_path`. |
| Server rejects a request as longer than its context | Set **Max sequence length** a little below the server's context limit (for example 3968 for 4096): longer requests are then not sent. Accuracy also needs the model's lengths file from `prepare.py --tokenizer <model>`. |
| OpenOrca baseline model mismatch or validation error | Use the baseline of the model being measured (**Reset** in the GUI restores the default), keep its `.meta.json` next to it, and make sure it covers the selected questions. |
| `This build supports LLM Serving only` in the terminal | `main.py` passed an interface that is not an LLM Serving backend; use `create_openai_chat_completions_interface()` or a subclass of `bmt.AI_BMT_LLM_Serving_Interface`. |
| `Could not load the Qt platform plugin "xcb"` | Install the system libraries listed in [Installation](#1-installation) and check `$DISPLAY`. |

## 13. License

- The Python code in this repository is licensed under the
  [Apache License 2.0](LICENSE).
- The AI-BMT runtime (`bin/`, `lib/`, `plugins/` in the release packages) is
  distributed in binary form. It includes third-party software, including
  Qt 6.7.3 under the LGPL-3.0 (dynamically linked, replaceable in `lib/` and
  `plugins/`), ICU, pybind11 and tokenizers-cpp with its dependencies.
  Versions and license texts:
  [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES/README.md).
- The dataset scripts download public datasets that are not redistributed
  here; each has its own license and terms, listed in [NOTICE](NOTICE).
  Models and tokenizers are provided by the user and keep their own licenses.
