#!/usr/bin/env python3
"""Convert downloaded LLM Serving datasets into AI-BMT dataset files.

Download commands and usage: README.md, "4. Prepare datasets"
Preprocessing rules (AI-BMT development docs): docs/step7/dataset_preprocessing.md,
docs/step8/max_sequence_length_plan.md (accuracy lengths)

Run from the package directory (the repository root), with the tokenizer of every model
to be benchmarked:
    python llm_serving/dataset_prep/prepare.py --tokenizer meta-llama/Llama-3.1-8B-Instruct [<model> ...]

One run writes every dataset file:
    tiny*.jsonl, openorca.jsonl                     accuracy questions (shared by every model)
    mmvp.jsonl, mmvp/                               MMVP questions and images (when MMVP was downloaded)
    sharegpt.<tag>.jsonl, openorca.<tag>.jsonl,     performance inputs (per tokenizer)
    crosscodeeval.<tag>.jsonl
    accuracy_lengths.<tag>.json                     accuracy prompt lengths (per tokenizer), for
                                                    max_sequence_length in accuracy runs

Directory layout (created if missing):
    Dataset/LLM/raw/            downloaded files (input)
    Dataset/LLM/preprocessed/   output
"""

import argparse
import json
import sys
from pathlib import Path

from sources import accuracy_lengths, crosscodeeval, mmvp, openorca, sharegpt, tiny_benchmarks


SCRIPT_DIR = Path(__file__).resolve().parent
LLM_DATASET_DIR = SCRIPT_DIR.parents[1] / "Dataset" / "LLM"
DEFAULT_RAW_DIR = LLM_DATASET_DIR / "raw"
DEFAULT_OUT_DIR = LLM_DATASET_DIR / "preprocessed"
ACCURACY_IDS = list(tiny_benchmarks.DATASETS) + ["openorca"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Convert downloaded LLM Serving datasets into AI-BMT dataset files "
                    "(accuracy, MMVP, performance and accuracy lengths) in one run."
    )
    parser.add_argument(
        "--tokenizer",
        nargs="+",
        required=True,
        metavar="NAME_OR_PATH",
        help="Tokenizer(s) of the target model(s), as an HF model ID or a local path. "
             "The per-tokenizer files (performance inputs, accuracy lengths) are written for each.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--raw",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help=f"Directory holding the downloaded datasets (default: {DEFAULT_RAW_DIR}).",
    )
    return parser.parse_args(argv)


def required_sources(raw_dir):
    """Source files every run needs: every text dataset (bash download.sh).
    MMVP is optional (vision-language models only; bash download.sh vlm)."""
    paths = [raw_dir / tiny_benchmarks.DATASETS[task][0] for task in tiny_benchmarks.DATASETS]
    paths += [raw_dir / openorca.SOURCE, raw_dir / sharegpt.SOURCE, raw_dir / crosscodeeval.SOURCE]
    return paths


def convert_accuracy(task, raw_dir):
    if task == "openorca":
        return openorca.convert(raw_dir)
    return tiny_benchmarks.convert(task, raw_dir)


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_and_report(task, records, out_path):
    write_jsonl(out_path, records)
    print(f"{task}: wrote {len(records)} records to {out_path}")


def write_lengths(document, out_path):
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(document, f, ensure_ascii=False, indent=1)
        f.write("\n")
    counts = ", ".join(f"{task} {len(rows)}" for task, rows in document["prompt_tokens"].items())
    print(f"accuracy lengths: wrote {out_path} ({counts})")


def run(tokenizer_names, raw_dir, out_dir):
    from sources import tokenizer_utils

    # Model-independent accuracy files.
    accuracy_records = {}
    for task in ACCURACY_IDS:
        accuracy_records[task] = convert_accuracy(task, raw_dir)
        write_and_report(task, accuracy_records[task], out_dir / f"{task}.jsonl")
    if (raw_dir / mmvp.SOURCE).is_file():
        accuracy_records["mmvp"] = mmvp.convert(raw_dir, out_dir)
        write_and_report("mmvp", accuracy_records["mmvp"], out_dir / "mmvp.jsonl")
        print(f"mmvp: copied {len(accuracy_records['mmvp'])} images to {out_dir / mmvp.OUT_IMAGE_DIR}")
    else:
        print(f"mmvp: skipped ({raw_dir / mmvp.SOURCE} not found; "
              "download it with: bash llm_serving/dataset_prep/download.sh vlm)")

    # Per-tokenizer files.
    selected = sharegpt.select(raw_dir)
    orca_rows = openorca.convert(raw_dir, openorca.PERFORMANCE_LIMIT)
    for name in tokenizer_names:
        tokenizer = tokenizer_utils.load_tokenizer(name)
        tokenizer_id, tag = tokenizer_utils.tokenizer_identity(name)
        write_and_report("sharegpt", sharegpt.convert(selected, tokenizer, tokenizer_id),
                         out_dir / f"sharegpt.{tag}.jsonl")
        write_and_report("openorca_performance", openorca.convert_performance(orca_rows, tokenizer, tokenizer_id),
                         out_dir / f"openorca.{tag}.jsonl")
        write_and_report("crosscodeeval", crosscodeeval.convert(raw_dir, tokenizer, tokenizer_id),
                         out_dir / f"crosscodeeval.{tag}.jsonl")

        processor = accuracy_lengths.load_image_processor(name) if "mmvp" in accuracy_records else None
        if "mmvp" in accuracy_records and processor is None:
            print(f"accuracy lengths: {tag} has no image processor (text-only model); mmvp lengths left out")
        document = accuracy_lengths.build(accuracy_records, tokenizer, tokenizer_id, processor, out_dir)
        write_lengths(document, out_dir / f"accuracy_lengths.{tag}.json")


def main(argv=None):
    args = parse_args(argv)
    args.raw.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)

    missing = [path for path in required_sources(args.raw) if not path.is_file()]
    if missing:
        print("Source file not found:", file=sys.stderr)
        for path in missing:
            print(f"  {path}", file=sys.stderr)
        print("Download them first with: bash llm_serving/dataset_prep/download.sh "
              "(every text dataset; see '4.2 Download' in README.md), or pass --raw <dir>.",
              file=sys.stderr)
        return 1
    run(args.tokenizer, args.raw, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
