"""Converter for ShareGPT (performance dataset).

Rules: docs/step7/dataset_preprocessing.md, Section 14.
"""

import json

from sources import tokenizer_utils


SOURCE = "ShareGPT/ShareGPT_V3_unfiltered_cleaned_split.json"
LIMIT = 1000

# Fixed for every target model, so that all models get the same conversations.
SELECTION_TOKENIZER = "Qwen/Qwen3-0.6B"
SELECTION_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
MIN_INPUT_TOKENS = 128    # exclusive
MAX_INPUT_TOKENS = 8192   # exclusive
MIN_OUTPUT_TOKENS = 64    # exclusive

ROLES = {"human": "user", "gpt": "assistant"}


def build_request(conversation):
    """Steps 1-4: return (messages, reference reply) or None."""
    if not conversation["id"].endswith("_0"):
        return None
    msgs = [m for m in conversation["conversations"] if m["from"] in ROLES]
    if len(msgs) < 2 or msgs[0]["from"] != "human":
        return None
    if any(msgs[i]["from"] == msgs[i + 1]["from"] for i in range(len(msgs) - 1)):
        return None
    if msgs[-1]["from"] != "gpt":
        msgs = msgs[:-1]
    if len(msgs) < 2 or any(not m["value"].strip() for m in msgs):
        return None
    messages = [{"role": ROLES[m["from"]], "content": m["value"]} for m in msgs[:-1]]
    return messages, msgs[-1]["value"]


def select(raw_dir, limit=LIMIT):
    """Steps 1-7: the first `limit` conversations, independent of the target model."""
    with open(raw_dir / SOURCE, encoding="utf-8") as f:
        conversations = json.load(f)
    selector = tokenizer_utils.load_tokenizer(SELECTION_TOKENIZER, revision=SELECTION_REVISION)
    seen = set()
    selected = []
    for conversation in conversations:
        request = build_request(conversation)
        if request is None:
            continue
        messages, reply = request
        key = json.dumps(messages, ensure_ascii=False)
        if key in seen:
            continue
        seen.add(key)
        input_tokens = tokenizer_utils.prompt_tokens(selector, messages)
        output_tokens = tokenizer_utils.count_tokens(selector, reply)
        if MIN_INPUT_TOKENS < input_tokens < MAX_INPUT_TOKENS and output_tokens > MIN_OUTPUT_TOKENS:
            selected.append(request)
            if len(selected) == limit:
                break
    return selected


def convert(selected, tokenizer, tokenizer_id):
    records = []
    for i, (messages, reply) in enumerate(selected):
        records.append({"id": i, "task": "sharegpt", "messages": messages,
                        "answer_type": "none",
                        "expected_output_tokens": tokenizer_utils.count_tokens(tokenizer, reply),
                        "prompt_tokens": tokenizer_utils.prompt_tokens(tokenizer, messages),
                        "tokenizer_id": tokenizer_id})
    return records
