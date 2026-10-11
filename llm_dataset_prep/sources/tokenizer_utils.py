"""Tokenizer helpers shared by the performance dataset converters.

Rules: docs/step7/dataset_preprocessing.md, Section 13.2.
"""

from pathlib import PurePath


def load_tokenizer(name_or_path, revision=None):
    # Imported here so that the accuracy datasets do not need transformers.
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name_or_path, revision=revision)


def count_tokens(tokenizer, text):
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def encode(tokenizer, text):
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def decode(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def render_chat(tokenizer, messages):
    # tokenize=False: with tokenize=True, transformers 5.x returns a BatchEncoding, not a list of ids.
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
    )


def prompt_tokens(tokenizer, messages):
    return count_tokens(tokenizer, render_chat(tokenizer, messages))


def template_tokens(tokenizer):
    return prompt_tokens(tokenizer, [{"role": "user", "content": "x"}]) - 1


def tokenizer_identity(name_or_path):
    """Return (tokenizer_id, file tag) for an HF model ID or a local path.

    A local HF cache snapshot (.../models--<org>--<name>/snapshots/<hash>) is
    mapped back to "<org>/<name>" so that the file tag is not the commit hash.
    """
    parts = PurePath(str(name_or_path).rstrip("/")).parts
    if len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3].startswith("models--"):
        org_and_name = parts[-3][len("models--"):].split("--", 1)
        tokenizer_id = "/".join(org_and_name)
        return tokenizer_id, org_and_name[-1]
    return str(name_or_path), parts[-1]
