# LLM Serving CLI

Run the AI-BMT LLM Serving benchmark from the command line, without the GUI.
The CLI and the GUI use the same C++ benchmark core and the same config rules;
the GUI only builds the config from its form.

The built-in backend sends OpenAI-compatible `/v1/chat/completions` requests
(streaming) to a serving endpoint such as vLLM or SGLang. The server applies
the model's chat template. Python only loads the packaged bindings, picks the
backend, and passes a config file.

## Before you run

1. Prepare the datasets as described in `../LLM_Dataset_ReadMe.md`:
   - accuracy: `Dataset/LLM/preprocessed/{tinyMMLU,tinyAI2_arc,tinyGSM8k,tinyHellaswag,tinyWinogrande,openorca}.jsonl`;
   - performance: `Dataset/LLM/preprocessed/<dataset>.<tokenizer>.jsonl`,
     generated with the tokenizer of the model you serve.
2. Start an OpenAI-compatible server and make sure `GET <api_server>/models`
   lists the `model_path` you put in the config. Turn the server's prefix cache
   off for performance runs (for example SGLang `--disable-radix-cache`).

## Run

Run from `AI_BMT_GUI_Submitter_Linux_Python/` so the relative paths in the
configs resolve:

```bash
export LD_LIBRARY_PATH=$(pwd)/lib
python llm_cli/run_llm_serving.py llm_cli/configs/accuracy.json
python llm_cli/run_llm_serving.py llm_cli/configs/performance.json
```

Power readings come from a telemetry meter attached to the backend, the same
one `main.py` attaches in the GUI. Without one, `"power_measurement_enabled":
true` only adds a warning that no device was found. Attach it with
`--telemetry`:

```bash
python llm_cli/run_llm_serving.py llm_cli/configs/performance.json --telemetry furiosa:0
python llm_cli/run_llm_serving.py llm_cli/configs/performance.json --telemetry nvidia:0,1
```

`furiosa[:IDS]` needs `furiosa_smi_py`, `nvidia[:IDS]` needs `nvidia-ml-py`
(the Python environment that runs the GUI); without `IDS` every device is
read.

The report is printed to the terminal, and `<output_dir>/summary.json` is
written (see [Results](#results)). The report has four parts: the effective
settings (starting with the config file), the steps (`[3/6] Preparing
workers: 32`), the checks and warnings, and the result block last. On a
terminal the result block is colored; output redirected to a file, or with
`NO_COLOR` set, has no colors. A failed run ends with `BENCHMARK FAILED`, the
step it failed in and the error.

## Configs

```
configs/
  accuracy.json      complete accuracy config: every key, optional ones at their defaults
  performance.json   complete performance config (ShareGPT, closed loop)
  examples/          one short config per case: only the required keys and what the case changes
```

To write your own config, copy `accuracy.json` or `performance.json` and edit
it with the reference below. The examples serve `google/gemma-4-12B-it` at
`http://localhost:8001/v1`; change `model_path`, `api_server` and the
`<tokenizer>` part of `input_path` for your model.
`bash llm_cli/LLM_CLI_commands.sh` runs the examples in turn.

| Example | What it measures |
|---|---|
| `accuracy_full.json` | 5 Tiny* (100 each) + OpenOrca (200): 700 questions |
| `accuracy_subset.json` | first 10 of each Tiny* + first 50 OpenOrca: 100 questions |
| `accuracy_subset_mmvp.json` | the subset plus the first 20 MMVP image questions (vision-language model; serves `Qwen/Qwen3-VL-8B-Instruct`) |
| `performance_sharegpt_closed_loop.json` | ShareGPT multi-turn chat, 1000 requests, 32 in flight |
| `performance_openorca_closed_loop.json` | OpenOrca short Q&A, 1000 requests, 32 in flight |
| `performance_crosscodeeval_closed_loop.json` | CrossCodeEval, 2048 input / 128 output tokens, 400 requests, 32 in flight |
| `performance_*_offline.json` | the same three datasets, all requests submitted at once |
| `performance_sharegpt_open_loop.json` | ShareGPT at 4 requests per second (Poisson arrivals), 2600 requests |

The config is checked strictly: a misspelled key, a key that belongs to the
other run mode or scenario, or a key the benchmark fixes is an error that
names the key. Nothing is silently ignored.

## Config reference

Comments are for reading only; JSON config files cannot contain them.

### Accuracy

```jsonc
{
  "task": "LLM_Serving",                  // required, always "LLM_Serving"
  "mode": "ai_bmt_cli_llm_serving",       // required, always this value
  "run_mode": "accuracy",                 // optional: "performance" (default) | "accuracy"
  "scenario": "closed_loop",              // required; accuracy always uses "closed_loop"
  "model_path": "google/gemma-4-12B-it",  // required: model name listed by GET <api_server>/models

  "accuracy_input_paths": [               // required: the official files (a full result uses all six); other tasks are rejected
    "Dataset/LLM/preprocessed/tinyMMLU.jsonl",
    "Dataset/LLM/preprocessed/tinyAI2_arc.jsonl",
    "Dataset/LLM/preprocessed/tinyGSM8k.jsonl",
    "Dataset/LLM/preprocessed/tinyHellaswag.jsonl",
    "Dataset/LLM/preprocessed/tinyWinogrande.jsonl",
    "Dataset/LLM/preprocessed/openorca.jsonl"
  ],
  "accuracy_scope": "full",               // optional: "full" (default, 700 questions) | "subset" (100)
  "include_mmvp": false,                  // optional: true also runs MMVP (vision-language models only);
                                          //   then add "Dataset/LLM/preprocessed/mmvp.jsonl" to accuracy_input_paths
  "concurrency": 32,                      // required: requests kept in flight, any integer >= 1

  "http_backend": {
    "api_server": "http://localhost:8001/v1", // required: OpenAI-compatible base URL
    "temperature": 0.0,                   // required: 0.0 - 2.0 (0.0 = greedy)
    "top_k": 1,                           // required: -1 (disabled) or 1 - 1000000
    "chat_template_kwargs": {"enable_thinking": false}, // optional: default shown; null = not sent
    "request_timeout_s": 7200             // optional: 1 - 2147483, default 7200
  },

  "output_dir": "llm_cli/output/accuracy", // required: receives summary.json
  "save_details": false                    // optional: default false; true also writes details.json
}
```

- Results are only comparable within the same `accuracy_scope`.
- The output length is never forced in accuracy runs, and `max_tokens` per task
  is fixed by the benchmark: 8 (multiple choice), 512 (tinyGSM8k), 1024
  (OpenOrca). `accuracy_max_tokens`, `max_sequence_length`, warmup, power and the
  `send_*` switches are not accuracy keys.
- **MMVP** (`include_mmvp: true`, vision-language models only): 300 image
  questions with two options (`subset`: the first 20). Prepare it with
  `bash llm_dataset_prep/download.sh vlm` and
  `python llm_dataset_prep/prepare.py --dataset vlm`. Each request sends the
  image as a base64 data URL before the question (OpenAI `content` array).
  MMVP is scored as its own task, so the other six tasks stay comparable with
  text-only models: question accuracy, and **pair accuracy** (the questions
  come in pairs about two similar images; a pair counts only when both are
  answered correctly). Before the run, one MMVP request checks that the
  server accepts images.
- Multiple-choice and GSM8K answers are extracted and compared with the
  reference (each sample is `correct`, `wrong_answer` or `no_answer`); OpenOrca
  is scored with ROUGE-1/2/L/Lsum.

### Performance

```jsonc
{
  "task": "LLM_Serving",                  // required, always "LLM_Serving"
  "mode": "ai_bmt_cli_llm_serving",       // required, always this value
  "run_mode": "performance",              // optional: "performance" (default) | "accuracy"
  "scenario": "closed_loop",              // required: "closed_loop" | "offline" | "open_loop"
  "model_path": "google/gemma-4-12B-it",  // required: model name listed by GET <api_server>/models

  "performance_dataset": "sharegpt",      // required: "sharegpt" | "openorca" | "crosscodeeval"
  "input_path": "Dataset/LLM/preprocessed/sharegpt.gemma-4-12B-it.jsonl",
                                          // required: <dataset>.<tokenizer>.jsonl for that dataset
  "target_input_tokens": 2048,            // crosscodeeval only, required there: 256 | 512 | 1024 | 2048 | 4096 | 8192
  "target_output_tokens": 128,            // crosscodeeval only, required there: 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192
  "total_sample_count": 1000,             // required: requests to send 

  "concurrency": 32,                      // closed_loop only, required there: requests kept in flight
  "offline_max_in_flight": 256,           // offline only, optional: default 256
  "target_rps": 4.0,                      // open_loop only, required: requests per second, > 0
  "arrival_distribution": "poisson",      // open_loop only, required: "constant" | "poisson"
  "arrival_seed": 42,                     // open_loop only, optional: default 42 (poisson only)
  "open_loop_max_in_flight": 1024,        // open_loop only, optional: default 1024

  "max_sequence_length": 0,               // optional: max prompt + output tokens per request; 0 (default) = no check
  "tokenizer_path": "...",                // optional: tokenizer.json (or its directory) for local token counting;
                                          //   default: the dataset's tokenizer_id in the local HF cache
  "warmup_request_count": 0,              // optional: synthetic warmup requests, default 0
  "power_measurement_enabled": false,     // optional: default false; needs --telemetry (see Run)
  "power_sampling_interval_ms": 1000,     // optional: 100 | 500 | 1000 (default)

  "http_backend": {
    "api_server": "http://localhost:8001/v1", // required: OpenAI-compatible base URL
    "temperature": 0.0,                   // required: 0.0 - 2.0 (0.0 = greedy)
    "top_k": 1,                           // required: -1 (disabled) or 1 - 1000000
    "chat_template_kwargs": {"enable_thinking": false}, // optional: default shown; null = not sent
    "request_timeout_s": 7200,            // optional: 1 - 2147483, default 7200
    "send_ignore_eos": true,              // optional: default true
    "send_min_tokens": true               // optional: default true
  },

  "output_dir": "llm_cli/output/performance", // required: receives summary.json
  "save_details": false                       // optional: default false; true also writes details.json
}
```

- **Lengths**: ShareGPT and OpenOrca use the lengths stored in the dataset
  (each request generates exactly `expected_output_tokens`), so
  `target_input_tokens` / `target_output_tokens` are an error for them.
  CrossCodeEval needs both (any input can be paired with any output); inputs
  above 1024 tokens join several dataset rows.
- **Closed loop** reports throughput and TTFT / latency / ITL. It needs
  `total_sample_count` > 4 × `concurrency`, because 2 × `concurrency` requests
  are trimmed from each end of the latency statistics. A run shorter than 600
  seconds still passes but reports a warning and a recommended
  `total_sample_count`.
- **Open loop** sends request i at its planned arrival time, without waiting
  for earlier requests: every `1 / target_rps` seconds (`constant`) or with
  exponential gaps from `arrival_seed` (`poisson`; the same seed gives the
  same schedule on every platform). TTFT and latency are measured from the
  planned arrival, so time spent waiting for a free worker counts. With L95 =
  the 95th-percentile latency and T_last = the last planned arrival:
  - the steady window `[L95, T_last]` is used for the overload check and the
    steady-stage power;
  - TTFT / latency / ITL use the requests that arrive in `[L95, T_last − L95]`
    (they finish before the arrivals stop);
  - **overloaded** when the requests in flight rise across the three thirds of
    the steady window (first < middle < last) and the last third exceeds the
    first by more than max(20%, 5);
  - steady-stage output TPS = arrival rate in the steady window × average
    output length, and steady TPS/W uses the steady-stage power;
  - when overloaded, or when `[L95, T_last − L95]` is shorter than 120 s, no
    steady-stage metric is reported, only the end-to-end ones. Warnings (the
    run still passes) also cover a steady window under 300 s, an end-to-end
    duration under 600 s (both with a recommended `total_sample_count`) and
    reaching `open_loop_max_in_flight`.
- **Local token counting**: output tokens are counted with the model's
  `tokenizer.json` after the run, not taken from the server's `usage`.
  Output length, TPS, ITL and TPS/W use the local count; input lengths come
  from preprocessing. The tokenizer is found from the dataset's `tokenizer_id`
  in the local Hugging Face cache (`$HF_HUB_CACHE`, `$HF_HOME/hub`, then
  `~/.cache/huggingface/hub`; set `HF_HOME` the same way as for
  preprocessing), or set with `tokenizer_path`. A missing tokenizer stops the
  run before it starts. `token_count_check` in the result compares the local
  count with `usage`; a total difference above 1% is a warning. Small
  per-request differences are normal: re-tokenizing text gives the standard
  split, while a model can emit other splits (for example Gemma's single
  `</div>` token), and a natural stop token is counted by `usage` but is not
  in the text. Whether each request generated the requested length is still
  checked with `usage`.
- **Offline** submits every request at once (at most `offline_max_in_flight`
  in flight) and reports throughput only.
- **`max_sequence_length`**: the longest request (prompt + output tokens) the
  server accepts. Set it to the server's context length (vLLM and SGLang show
  it as `max_model_len` in `GET <api_server>/models`), or leave it at 0.
  ShareGPT / OpenOrca rows whose prompt plus output exceed it are skipped and
  counted in the result, so a smaller value changes the workload. For
  CrossCodeEval, input + output above it is an error.
- **`send_ignore_eos` / `send_min_tokens`** force each request to its target
  length. They are vLLM / SGLang extensions: turn them off for backends that
  reject them; the result then reports how many requests did not generate the
  requested length; such a run cannot be uploaded to the DB.
- HTTP retries (five attempts per request) and the output length of each
  request are fixed by the benchmark; `http_backend.max_tokens` and
  `max_retries` are not keys.

## Results

A completed run writes `<output_dir>/summary.json`: the record meant for the
result DB, with the results and the settings needed to compare them (fields:
`docs/step7/llm_serving_record_fields.json`). Fields that do not apply to the
run are `null`, for example TTFT in an accuracy run. A failed run writes no
summary.json. Its path is in the report's `Files:` line.

The result block's title says whether the run may be uploaded to the DB
(`BENCHMARK RESULT (DB upload eligible)` or `(not eligible for DB upload)`):
only valid runs may be uploaded.

**The CLI does not support DB upload.** The title only tells whether the
results meet the upload rules; the CLI never uploads them. To upload, run the
benchmark again in the GUI (logged in, "Skip Database Upload" unchecked),
once LLM Serving uploads are enabled there.
Accuracy runs always may. A performance run needs at least 600 s, steady-stage
metrics in an open loop (not overloaded), no suspected prefix cache, and
every request at the requested output length; otherwise the reasons are
listed.

With `"save_details": true`, `<output_dir>/details.json` is written as well,
for debugging; it is several MB for large runs. It contains the settings, one
entry per request in `outputs` (with the original `dataset_id`), and:

- performance: `token_count_check` (local vs. `usage` output tokens; per
  request `local_completion_tokens` in `outputs`), `metrics` (throughput; TTFT / latency / ITL distributions for
  closed loop; end-to-end values for open loop), `open_loop` (open loop only:
  windows, requests in flight, overload decision and the `steady` metrics), `workload` (rows used, cycling, length mismatches), the
  prefix-cache check and power telemetry;
- accuracy: `accuracy` with the score of each task and, per request, the
  extracted answer and judgment.

A closed-loop run shorter than 600 seconds still passes but reports a warning
and a recommended `total_sample_count`.

## Custom backends

To benchmark an SDK that is not an OpenAI-compatible server, implement
`bmt.AI_BMT_LLM_Serving_Interface` in Python (`../example/LLM_Serving_Implementation.py`;
a complete local example is `../example/LLM_Serving_Implementation_HuggingFace.py`).
The only inference callback is `inferLLMServingRequest(backend_config, request, observer)`:

- `request.messages` is a list of `role` / `content` messages; apply the
  model's chat template to them. With `include_mmvp`, a message also has
  `images`: absolute image paths (like the `image_path` of the CV tasks);
  read the files yourself and pass them to your vision-language model. The HF
  example only runs text models and raises an error for image requests;
- use `request.maxTokens` (or `backend_config.maxTokens` when it is `None`),
  and honor `backend_config.sendIgnoreEos` / `sendMinTokens` if you can;
- pass every non-empty generated text fragment to `observer.onTextDelta()`
  (the first call marks TTFT) and return the token usage;
- check `observer.isCancelled()` while generating (the HF example does it in a
  `StoppingCriteria`); when it is true, stop and raise, so the GUI's Stop does
  not have to wait for the request to finish.
