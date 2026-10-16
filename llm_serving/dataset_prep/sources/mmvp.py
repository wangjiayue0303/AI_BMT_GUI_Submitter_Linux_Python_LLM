"""Converter for MMVP (vision-language accuracy).

Rules: docs/step7/dataset_preprocessing.md, Section 18.

Each Questions.csv row (Index, Question, Options, Correct Answer) becomes one
choice record whose image is MMVP Images/<Index>.jpg. Rows come in pairs
(1-2, 3-4, ...) with the same question and options and opposite answers; the
pair is recorded so that pair accuracy (both answers correct) can be scored.
Images are copied unchanged (no resizing or re-encoding) next to mmvp.jsonl.
"""

import csv
import re
import shutil

from .tiny_benchmarks import choice_instruction, options_block

SOURCE = "MMVP/Questions.csv"
IMAGE_DIR = "MMVP/MMVP Images"
# Written next to mmvp.jsonl; records refer to images relative to it.
OUT_IMAGE_DIR = "mmvp"
EXPECTED_ROWS = 300

# "(a) Open (b) Closed" -> [("a", "Open"), ("b", "Closed")]
OPTION_PATTERN = re.compile(r"\(([a-z])\)\s*(.*?)\s*(?=\([a-z]\)|$)", re.S)


def parse_options(text, index):
    options = OPTION_PATTERN.findall(text.strip())
    letters = [letter for letter, _ in options]
    if len(options) < 2 or letters != [chr(ord("a") + i) for i in range(len(options))]:
        raise ValueError(f"MMVP row {index}: cannot parse options {text!r}")
    return [option.strip() for _, option in options]


def convert(raw_dir, out_dir):
    image_dir = raw_dir / IMAGE_DIR
    out_images = out_dir / OUT_IMAGE_DIR
    out_images.mkdir(parents=True, exist_ok=True)
    with open(raw_dir / SOURCE, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != EXPECTED_ROWS:
        raise ValueError(f"MMVP: expected {EXPECTED_ROWS} rows, found {len(rows)}")

    records = []
    for position, row in enumerate(rows):
        index = int(row["Index"])
        if index != position + 1:
            raise ValueError(f"MMVP: row {position + 1} has Index {index}; rows must be in order")
        texts = parse_options(row["Options"], index)
        labels = "AB"[:len(texts)] if len(texts) == 2 else "ABCDEFGHIJ"[:len(texts)]
        answer = row["Correct Answer"].strip()
        match = re.fullmatch(r"\(([a-z])\)", answer)
        if not match or ord(match.group(1)) - ord("a") >= len(texts):
            raise ValueError(f"MMVP row {index}: unexpected answer {answer!r}")
        image = image_dir / f"{index}.jpg"
        if not image.is_file():
            raise ValueError(f"MMVP row {index}: image not found: {image}")
        shutil.copyfile(image, out_images / image.name)
        records.append({
            "id": index - 1,
            "task": "mmvp",
            "pair_id": (index - 1) // 2,
            "content": row["Question"].strip() + "\n" + options_block(texts),
            "additional_instruction": choice_instruction(labels),
            "gt": labels[ord(match.group(1)) - ord("a")],
            "answer_type": "choice",
            "labels": labels,
            "images": [f"{OUT_IMAGE_DIR}/{image.name}"],
        })

    # Sanity check of the pair structure: same question and options.
    for first, second in zip(records[0::2], records[1::2]):
        if first["content"] != second["content"]:
            raise ValueError(f"MMVP: rows {first['id'] + 1} and {second['id'] + 1} are not a question pair")
    return records
