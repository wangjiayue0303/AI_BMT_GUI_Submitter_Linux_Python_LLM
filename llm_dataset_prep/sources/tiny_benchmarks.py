"""Converters for the tinyBenchmarks datasets.

Rules: docs/step7/dataset_preprocessing.md, Sections 3-8.
"""

import re

import pyarrow.parquet as pq


LETTERS = "ABCDEFGHIJ"

NUMBER_INSTRUCTION = (
    'Solve the problem step by step. End your response with the final answer '
    'in the form "#### <number>".'
)


def choice_instruction(labels):
    if len(labels) == 2:
        listed = f"{labels[0]} or {labels[1]}"
    else:
        listed = ", ".join(labels[:-1]) + f", or {labels[-1]}"
    return f"Answer with only the letter of the correct option ({listed})."


def options_block(texts):
    return "\n".join(f"{LETTERS[i]}. {t}" for i, t in enumerate(texts))


def clean_wikihow(text):
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    text = text.replace("  ", " ")
    return text.strip()


def convert_mmlu(i, row):
    labels = "ABCD"
    return {"id": i, "task": "tinyMMLU",
            "content": row["input_formatted"],
            "additional_instruction": choice_instruction(labels),
            "gt": labels[row["answer"]], "answer_type": "choice", "labels": labels}


def convert_gsm8k(i, row):
    gt = row["answer"].split("####")[-1].strip().replace(",", "")
    return {"id": i, "task": "tinyGSM8k",
            "content": row["input_formatted"],
            "additional_instruction": NUMBER_INSTRUCTION,
            "gt": gt, "answer_type": "number"}


def convert_arc(i, row):
    texts = list(row["choices"]["text"])
    labels = LETTERS[:len(texts)]
    gt = labels[list(row["choices"]["label"]).index(row["answerKey"])]
    return {"id": i, "task": "tinyAI2_arc",
            "content": row["question"] + "\n" + options_block(texts),
            "additional_instruction": choice_instruction(labels),
            "gt": gt, "answer_type": "choice", "labels": labels}


def convert_hellaswag(i, row):
    labels = "ABCD"
    endings = [clean_wikihow(e) for e in row["endings"]]
    return {"id": i, "task": "tinyHellaswag",
            "content": clean_wikihow(row["ctx"]) + "\n" + options_block(endings),
            "additional_instruction": "Choose the most plausible continuation of the text below. "
                                      + choice_instruction(labels),
            "gt": labels[int(row["label"])], "answer_type": "choice", "labels": labels}


def convert_winogrande(i, row):
    labels = "AB"
    return {"id": i, "task": "tinyWinogrande",
            "content": row["sentence"] + "\n" + options_block([row["option1"], row["option2"]]),
            "additional_instruction": "Choose the option that correctly fills the blank (_) in the sentence below. "
                                      + choice_instruction(labels),
            "gt": labels[int(row["answer"]) - 1], "answer_type": "choice", "labels": labels}


# task -> (source file relative to Dataset/LLM/raw, required columns, converter)
DATASETS = {
    "tinyMMLU": ("tinyMMLU/all/test-00000-of-00001.parquet",
                 ["answer", "input_formatted"], convert_mmlu),
    "tinyGSM8k": ("tinyGSM8k/main/test-00000-of-00001.parquet",
                  ["answer", "input_formatted"], convert_gsm8k),
    "tinyAI2_arc": ("tinyAI2_arc/ARC-Challenge/test-00000-of-00001.parquet",
                    ["question", "choices", "answerKey"], convert_arc),
    "tinyHellaswag": ("tinyHellaswag/data/validation-00000-of-00001.parquet",
                      ["ctx", "endings", "label"], convert_hellaswag),
    "tinyWinogrande": ("tinyWinogrande/winogrande_xl/validation-00000-of-00001.parquet",
                       ["sentence", "option1", "option2", "answer"], convert_winogrande),
}


def load_rows(path, required_columns):
    table = pq.read_table(path)
    missing = [c for c in required_columns if c not in table.column_names]
    if missing:
        raise ValueError(f"{path} is missing required columns: " + ", ".join(missing))
    return table.to_pylist()


def convert(task, raw_dir):
    rel_path, required_columns, converter = DATASETS[task]
    rows = load_rows(raw_dir / rel_path, required_columns)
    return [converter(i, row) for i, row in enumerate(rows)]
