# LLM Serving Dataset Preparation

> **Last Updated:** 2026-10-11

This document describes how the datasets of the AI-BMT LLM Serving benchmark
are obtained and converted into benchmark input files.

```text
Hugging Face (pinned revision)
        │  1. Download (Section 3)
        ▼
./Dataset/LLM/raw/<dataset>/...
        │  2. Preprocess (Section 4)
        ▼
./Dataset/LLM/preprocessed/<dataset>.jsonl   (performance: <dataset>.<tokenizer>.jsonl)
        │  3. Select in the GUI or the CLI configuration (Section 6)
        ▼
AI-BMT LLM Serving run
```

---
## 1. Requirements

- **Python 3.10 or later** for preprocessing (required by `pyarrow` and
  `transformers`). The submitter package itself also supports older versions.
- **Hugging Face CLI** (`hf`, shipped with `huggingface_hub` 1.x):

  ```bash
  pip install -U huggingface_hub
  hf --version
  ```

- **Authentication.** The datasets are public. Gated tokenizers (e.g. Llama)
  require `hf auth login`; see [Hugging Face Authentication](ReadMe.md).
  Access tokens must not appear in configurations, logs or result files.

---
## 2. Directory Layout

All commands are run from `AI_BMT_GUI_Submitter_Linux_Python/`, against which
relative paths in LLM Serving configurations are also resolved.

```text
AI_BMT_GUI_Submitter_Linux_Python/         ← working directory
├── llm_dataset_prep/                      ← download.sh, prepare.py
└── Dataset/
    ├── Classification/                    ← vision datasets
    └── LLM/
        ├── raw/                           ← unmodified downloads
        │   ├── tinyMMLU/  tinyAI2_arc/  tinyGSM8k/  tinyWinogrande/  tinyHellaswag/
        │   ├── OpenOrca/  ShareGPT/  CrossCodeEval/
        │   └── MMVP/                      ← vlm group only
        └── preprocessed/                  ← JSONL outputs; MMVP images in mmvp/
```

Both scripts create these directories as needed. The `.cache/huggingface/`
folder inside each raw dataset holds download metadata and should be kept.

---
## 3. Download

`llm_dataset_prep/download.sh` fetches each dataset at its pinned revision
into `Dataset/LLM/raw/`:

```bash
bash llm_dataset_prep/download.sh                       # all text datasets
bash llm_dataset_prep/download.sh accuracy              # the six accuracy datasets
bash llm_dataset_prep/download.sh performance           # ShareGPT, CrossCodeEval, OpenOrca
bash llm_dataset_prep/download.sh tinyMMLU openorca     # selected datasets
bash llm_dataset_prep/download.sh vlm                   # MMVP (vision-language models)
```

Completed files are skipped and interrupted downloads resume on re-execution.
`DATA_RAW=/path/to/raw` selects another output directory.

| ID | Purpose | Repository | File | Size | Records |
|---|---|---|---|---|---|
| `tinyMMLU` | Accuracy | `tinyBenchmarks/tinyMMLU` | `all/test-00000-of-00001.parquet` | 178 KB | 100 |
| `tinyAI2_arc` | Accuracy | `tinyBenchmarks/tinyAI2_arc` | `ARC-Challenge/test-00000-of-00001.parquet` | 247 KB | 100 |
| `tinyGSM8k` | Accuracy | `tinyBenchmarks/tinyGSM8k` | `main/test-00000-of-00001.parquet` | 213 KB | 100 |
| `tinyWinogrande` | Accuracy | `tinyBenchmarks/tinyWinogrande` | `winogrande_xl/validation-00000-of-00001.parquet` | 52 KB | 100 |
| `tinyHellaswag` | Accuracy | `tinyBenchmarks/tinyHellaswag` | `data/validation-00000-of-00001.parquet` | 302 KB | 100 |
| `openorca` | Accuracy, performance | `Open-Orca/OpenOrca` | `003-100k-GPT4-AugmentedSmallSubmix/100k-GPT4-AugmentedSmallSubmix-test.jsonl` | 22 MB | 14,904 |
| `sharegpt` | Performance | `anon8231489123/ShareGPT_Vicuna_unfiltered` | `ShareGPT_V3_unfiltered_cleaned_split.json` | 673 MB | 94,145 conversations |
| `crosscodeeval` | Performance | `Vincentvmt/CrossCodeEval` | `crosscodeeval_data/python/line_completion.jsonl` | 20 MB | 2,665 |
| `mmvp` | Accuracy (vision-language) | `MMVP/MMVP` | `Questions.csv`, `MMVP Images/*.jpg` | 5 MB | 300 |

Notes:

- The pinned revisions are listed in `download.sh`. They must not be changed:
  a different revision may contain different items, and results would no
  longer be comparable.
- tinyWinogrande and tinyHellaswag use the `validation` split. Their `test`
  split is the full original test set (1,767 and 10,003 rows) without public
  labels.
- Only the listed files are downloaded; the OpenOrca and CrossCodeEval
  repositories contain further files that AI-BMT does not use.

---
## 4. Preprocessing

```bash
pip install -r llm_dataset_prep/requirements.txt
```

`pyarrow` reads the Parquet files; `transformers` is needed for the
performance datasets.

### 4.1 Accuracy Datasets

```bash
python llm_dataset_prep/prepare.py --dataset accuracy
```

A single dataset can be selected by its ID (e.g. `--dataset tinyMMLU`).
Accuracy files are model-independent.

### 4.2 Performance Datasets

Performance datasets are tokenizer-specific, since input and output lengths
are measured in tokens. The tokenizer of the target model is given by
Hugging Face ID or local path:

```bash
python llm_dataset_prep/prepare.py --dataset performance \
    --tokenizer meta-llama/Llama-3.1-8B-Instruct
```

- `performance` converts `sharegpt`, `crosscodeeval` and
  `openorca_performance`. The last is derived from the OpenOrca download and
  written as `openorca.<tokenizer name>.jsonl`.
- `--tokenizer` accepts several tokenizers; one file is written per dataset
  and tokenizer, named `<dataset>.<tokenizer name>.jsonl` (e.g.
  `sharegpt.Llama-3.1-8B-Instruct.jsonl`).
- Models in a non-default Hugging Face cache require `HF_HOME` (or
  `HF_HUB_CACHE`), or a local model directory as `--tokenizer`. The same
  setting must be used when running the benchmark (Section 6).

### 4.3 Vision-Language Dataset (MMVP)

```bash
python llm_dataset_prep/prepare.py --dataset vlm
```

This writes `mmvp.jsonl` and copies the 300 images, unmodified, to
`Dataset/LLM/preprocessed/mmvp/`. No tokenizer is required. Each question has
two options; consecutive questions (1–2, 3–4, …) form pairs over similar
images with opposite answers. MMVP applies only to vision-language models and
is enabled with `include_mmvp` (GUI: **Accuracy** tab, *Include MMVP*).

### 4.4 Options

| Option | Required | Description |
|---|---|---|
| `--dataset <id>` | Yes | Accuracy: `tinyMMLU`, `tinyAI2_arc`, `tinyGSM8k`, `tinyWinogrande`, `tinyHellaswag`, `openorca`, or `accuracy` (all six). Performance: `sharegpt`, `crosscodeeval`, `openorca_performance`, or `performance` (all three). Vision-language: `mmvp` or `vlm` |
| `--tokenizer <name> ...` | Performance only | Tokenizer(s) of the target model(s): Hugging Face ID or local path |
| `--out <dir>` | No | Output directory (default `Dataset/LLM/preprocessed`) |
| `--raw <dir>` | No | Download directory (default `Dataset/LLM/raw`) |

The script reports one line per output file, e.g.
`tinyMMLU: wrote 100 records to <path>/Dataset/LLM/preprocessed/tinyMMLU.jsonl`.
If a required download is missing, it lists the missing paths and writes
nothing.

---
## 5. Dataset Format

All files are UTF-8 JSON Lines, one record per line.

### 5.1 Accuracy Datasets

| Field | Description |
|---|---|
| `id` | Record index, starting from 0 |
| `task` | Dataset name; results are grouped by it |
| `content` | The question as provided by the dataset, with options as `A. …` lines; for OpenOrca, preceded by the system prompt |
| `additional_instruction` | Text added by AI-BMT: the answer-format instruction and, for some datasets, a one-sentence task description. Empty for OpenOrca |
| `gt` | Ground truth: an option letter (`choice`), a number (`number`) or the reference answer (`text`) |
| `answer_type` | `choice`, `number` or `text` |
| `labels` | `choice` only: the valid option letters of the record, e.g. `"ABCD"` |

**Request.** Each record is sent as a single `user` message, without a system
message, to `/v1/chat/completions`; the server applies the model's chat
template:

```text
user message = additional_instruction + "\n\n" + content     (content alone if the instruction is empty)
```

**Scoring.**

| `answer_type` | Scoring |
|---|---|
| `choice` | A single option letter is extracted and compared with `gt`; only letters in `labels` are accepted |
| `number` | The final number is extracted (the number after `####` if present, otherwise the last number) and compared numerically (`12` = `12.0`) |
| `text` | The response is compared with `gt` by ROUGE-1, ROUGE-2, ROUGE-L and ROUGE-Lsum |

A `choice` or `number` response from which no answer can be extracted is
scored as incorrect and counted per task as `no_answer`.

| Dataset | `content` | Shots | `answer_type` | `labels` |
|---|---|---|---|---|
| tinyMMLU | tinyBenchmarks' formatted prompt, unchanged | 5 | `choice` | `ABCD` |
| tinyGSM8k | tinyBenchmarks' formatted prompt, unchanged | 5 | `number` | — |
| tinyAI2_arc | Question and options | 0 | `choice` | `ABCD` (one record: `ABCDE`) |
| tinyHellaswag | Context and four candidate endings; WikiHow markup (e.g. `[header]`) removed | 0 | `choice` | `ABCD` |
| tinyWinogrande | Sentence with a `_` blank and two options | 0 | `choice` | `AB` |
| openorca | System prompt (if any) and question | 0 | `text` | — |

Each Tiny* dataset has 100 records. `openorca` has 200 records drawn from the
14,904-record test file: records with an empty reference answer and repeated
questions are removed, and the first 200 remaining records are kept in file
order. The OpenOrca performance files use the first 1,000 records of the same
selection.

**Example** (`tinyAI2_arc`, `id` 0):

```json
{"id": 0, "task": "tinyAI2_arc", "content": "Which of these substances would be a good material for use as insulation?\nA. air\nB. iron\nC. glass\nD. aluminum", "additional_instruction": "Answer with only the letter of the correct option (A, B, C, or D).", "gt": "A", "answer_type": "choice", "labels": "ABCD"}
```

Resulting user message:

```text
Answer with only the letter of the correct option (A, B, C, or D).

Which of these substances would be a good material for use as insulation?
A. air
B. iron
C. glass
D. aluminum
```

**MMVP** records (`mmvp.jsonl`) add two fields: `images`, the image path
relative to `mmvp.jsonl` (e.g. `"mmvp/1.jpg"`), and `pair_id`, the question
pair. Pair accuracy counts a pair as correct only if both of its questions
are answered correctly. The built-in HTTP backend sends the image as a base64
data URL; a custom Python backend receives its absolute path.

```json
{"id": 0, "task": "mmvp", "pair_id": 0, "content": "Are the butterfly's wings closer to being open or closed?\nA. Open\nB. Closed", "additional_instruction": "Answer with only the letter of the correct option (A or B).", "gt": "A", "answer_type": "choice", "labels": "AB", "images": ["mmvp/1.jpg"]}
```

### 5.2 Performance Datasets

Performance records are not scored (`answer_type` is `none`) and therefore
have no `gt`, `labels` or `additional_instruction`. Each record carries
`tokenizer_id`, the tokenizer it was generated with.

The three datasets represent distinct load profiles. Token counts below use
the Llama-3.1-8B-Instruct tokenizer; input includes the chat template.

| Dataset | Load profile | Input tokens, median (p90) | Output tokens, median (p90) |
|---|---|---|---|
| `openorca` | Short input, short output (single-turn Q&A) | 124 (351) | 114 (313) |
| `sharegpt` | Medium-to-long input, medium output (multi-turn chat) | 1,167 (1,906) | 309 (628) |
| `crosscodeeval` | Configurable: input 256 / 512 / 1024 / 2048 / 4096 / 8192, output 64 / 128 / 256 / 512 / 1024 / 2048 / 4096 / 8192 tokens, in any combination | chosen | chosen |

| Dataset | Records | Request content |
|---|---|---|
| `sharegpt` | 1,000 | `messages`: a multi-turn ChatGPT conversation (alternating `user` / `assistant`, ending with `user`), sent unchanged. `expected_output_tokens` is the length of the original reply, which the model is required to generate exactly. `prompt_tokens` is the input length after the chat template |
| `openorca` (`openorca.<tokenizer>.jsonl`) | 1,000 | `messages`: one user message with the question of the accuracy file (same `id`s). `expected_output_tokens` is the length of the reference answer; `prompt_tokens` as above |
| `crosscodeeval` | about 600–800, depending on the tokenizer | `segments`: four consecutive Python code fragments. The first *k* are joined into one user message of about 256 × *k* tokens including the chat template; longer inputs join several records. The output length is set in the configuration |

All models receive the same 1,000 ShareGPT conversations; only the token
counts differ between tokenizers. Conversations have 128–8,192 input tokens
and more than 64 output tokens, and most are multi-turn. Chat templates are
applied with thinking mode disabled (`enable_thinking=False`).

---
## 6. Using the Datasets

| Files | Used by | Selection |
|---|---|---|
| Six accuracy files (`tinyMMLU.jsonl` … `openorca.jsonl`) | Accuracy runs | GUI: **Accuracy** tab, *Datasets folder* = `Dataset/LLM/preprocessed`. CLI: `run_mode: "accuracy"`, `accuracy_input_paths` |
| `mmvp.jsonl`, `mmvp/` | Accuracy runs of vision-language models | GUI: *Include MMVP*. CLI: `include_mmvp: true` and `mmvp.jsonl` in `accuracy_input_paths` |
| `sharegpt.<tokenizer>.jsonl`, `openorca.<tokenizer>.jsonl` | Performance runs, lengths from the dataset | GUI: **Performance** tab, *Dataset* = ShareGPT / OpenOrca. CLI: `performance_dataset`, `input_path` |
| `crosscodeeval.<tokenizer>.jsonl` | Performance runs, chosen lengths | GUI: *Dataset* = CrossCodeEval with input and output lengths. CLI: additionally `target_input_tokens`, `target_output_tokens` |

**Accuracy scope.** `full` uses all Tiny* records and the first 200 OpenOrca
records (700 questions); `subset` uses the first 10 Tiny* records and the
first 50 OpenOrca records (100 questions). MMVP adds 300 (`full`) or 20
(`subset`) questions. Results are comparable only within the same scope.

Example CLI configurations and all configuration keys are documented in
`llm_cli/README.md`.
