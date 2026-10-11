"""Converter for CrossCodeEval (Python, performance dataset).

Rules: docs/step7/dataset_preprocessing.md, Section 15.
"""

import json

from sources import tokenizer_utils


SOURCE = "CrossCodeEval/crosscodeeval_data/python/line_completion.jsonl"
WINDOW_TOKENS = 1024
SEGMENT_TOKENS = 256


def load_prompts(path):
    prompts = []
    with open(path, encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "prompt" not in row:
                raise ValueError(f"{path}:{line_number} is missing field: prompt")
            prompts.append(row["prompt"])
    return prompts


def convert(raw_dir, tokenizer, tokenizer_id):
    t = tokenizer_utils.template_tokens(tokenizer)
    if not 0 <= t < SEGMENT_TOKENS:
        raise ValueError(f"template_tokens={t} must be in [0, {SEGMENT_TOKENS}) for {tokenizer_id}")
    records = []
    for prompt in load_prompts(raw_dir / SOURCE):
        ids = tokenizer_utils.encode(tokenizer, prompt)
        if len(ids) < WINDOW_TOKENS:
            continue
        w = ids[-WINDOW_TOKENS:]
        bounds = [(t, 256), (256, 512), (512, 768), (768, 1024)]
        segments = [tokenizer_utils.decode(tokenizer, w[a:b]) for a, b in bounds]
        records.append({"id": len(records), "task": "crosscodeeval", "segments": segments,
                        "head_full": tokenizer_utils.decode(tokenizer, w[0:SEGMENT_TOKENS]),
                        "answer_type": "none",
                        "segment_tokens": [tokenizer_utils.count_tokens(tokenizer, s) for s in segments],
                        "template_tokens": t,
                        "tokenizer_id": tokenizer_id})
    return records
