"""Converter for OpenOrca.

Rules: docs/step7/dataset_preprocessing.md, Section 9 (accuracy) and
Section 17 (performance).
"""

import collections
import json


SOURCE = "OpenOrca/003-100k-GPT4-AugmentedSmallSubmix/100k-GPT4-AugmentedSmallSubmix-test.jsonl"
REQUIRED_FIELDS = ["system_prompt", "question", "response"]
# Both files take the first N rows of the same filtered selection, so their
# ids agree: the accuracy file (openorca.jsonl, with gt) keeps the 200 rows
# that accuracy runs score; the performance files keep 1000.
ACCURACY_LIMIT = 200
PERFORMANCE_LIMIT = 1000


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = [k for k in REQUIRED_FIELDS if k not in row]
            if missing:
                raise ValueError(f"{path}:{line_number} is missing fields: " + ", ".join(missing))
            rows.append(row)
    return rows


def convert_openorca(rows, limit):
    counts = collections.Counter((r["question"], r["system_prompt"]) for r in rows)
    kept = [r for r in rows
            if r["response"].strip() and counts[(r["question"], r["system_prompt"])] == 1]
    records = []
    for i, r in enumerate(kept[:limit]):
        if r["system_prompt"] == "":
            content = r["question"]
        else:
            content = r["system_prompt"] + "\n\n" + r["question"]
        records.append({"id": i, "task": "openorca", "content": content,
                        "additional_instruction": "",
                        "gt": r["response"], "answer_type": "text"})
    return records


def convert(raw_dir, limit=ACCURACY_LIMIT):
    return convert_openorca(load_rows(raw_dir / SOURCE), limit)


def convert_performance(selected_records, tokenizer, tokenizer_id):
    """The first PERFORMANCE_LIMIT selected rows (same ids and user message as
    the accuracy file for the first ACCURACY_LIMIT), in the performance
    `messages` layout. The output length of each request is the reference
    answer's token count under the target model's tokenizer."""
    from sources import tokenizer_utils

    records = []
    for r in selected_records:
        messages = [{"role": "user", "content": r["content"]}]
        records.append({"id": r["id"], "task": "openorca", "messages": messages,
                        "answer_type": "none",
                        "expected_output_tokens": tokenizer_utils.count_tokens(tokenizer, r["gt"]),
                        "prompt_tokens": tokenizer_utils.prompt_tokens(tokenizer, messages),
                        "tokenizer_id": tokenizer_id})
    return records
