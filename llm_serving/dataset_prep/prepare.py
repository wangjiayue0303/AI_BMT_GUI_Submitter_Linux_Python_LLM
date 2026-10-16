#!/usr/bin/env python3
"""Convert downloaded LLM Serving datasets into AI-BMT JSONL files.

Download commands and usage: ../README.md (Section 3)
Preprocessing rules (AI-BMT development docs): docs/step7/dataset_preprocessing.md

Run from AI_BMT_GUI_Submitter_Linux_Python/:
    python llm_serving/dataset_prep/prepare.py --dataset accuracy
    python llm_serving/dataset_prep/prepare.py --dataset performance --tokenizer meta-llama/Llama-3.1-8B-Instruct
    python llm_serving/dataset_prep/prepare.py --dataset openorca_performance --tokenizer <model ID or path>
    python llm_serving/dataset_prep/prepare.py --dataset vlm     # MMVP (vision-language models only)

Directory layout (created if missing):
    Dataset/LLM/raw/            downloaded files (input)
    Dataset/LLM/preprocessed/   <dataset>.jsonl, <dataset>.<tokenizer>.jsonl, mmvp/ images (output)
"""

import argparse
import json
import sys
from pathlib import Path

from sources import crosscodeeval, mmvp, openorca, sharegpt, tiny_benchmarks


SCRIPT_DIR = Path(__file__).resolve().parent
LLM_DATASET_DIR = SCRIPT_DIR.parents[1] / "Dataset" / "LLM"
DEFAULT_RAW_DIR = LLM_DATASET_DIR / "raw"
DEFAULT_OUT_DIR = LLM_DATASET_DIR / "preprocessed"
DATASET_IDS = list(tiny_benchmarks.DATASETS) + ["openorca"]
# openorca_performance writes openorca.<tokenizer>.jsonl: the OpenOrca rows of
# openorca.jsonl with per-request output lengths for the target tokenizer.
PERFORMANCE_IDS = ["sharegpt", "crosscodeeval", "openorca_performance"]
# Vision-language accuracy datasets (model-independent, images copied unchanged).
VLM_IDS = ["mmvp"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert downloaded LLM Serving datasets into AI-BMT JSONL files."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=DATASET_IDS + PERFORMANCE_IDS + VLM_IDS + ["accuracy", "performance", "vlm"],
        help="Dataset to convert. 'accuracy' = every text accuracy dataset; "
             "'performance' = sharegpt, crosscodeeval and openorca_performance (needs --tokenizer); "
             "'vlm' = mmvp (vision-language models only).",
    )
    parser.add_argument(
        "--tokenizer",
        nargs="+",
        metavar="NAME_OR_PATH",
        help="Tokenizer(s) of the target model(s), as an HF model ID or a local path. "
             "Required for performance datasets; one output file is written per tokenizer.",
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
    args = parser.parse_args()
    if args.dataset == "accuracy":
        args.tasks = DATASET_IDS
    elif args.dataset == "performance":
        args.tasks = PERFORMANCE_IDS
    elif args.dataset == "vlm":
        args.tasks = VLM_IDS
    else:
        args.tasks = [args.dataset]
    needs_tokenizer = any(task in PERFORMANCE_IDS for task in args.tasks)
    if needs_tokenizer and not args.tokenizer:
        parser.error(f"--dataset {args.dataset} needs --tokenizer, "
                     "e.g. --tokenizer meta-llama/Llama-3.1-8B-Instruct")
    if args.tokenizer and not needs_tokenizer:
        parser.error("--tokenizer is only used with performance datasets "
                     "(sharegpt, crosscodeeval, openorca_performance, performance)")
    return args


def source_path(task, raw_dir):
    if task in ("openorca", "openorca_performance"):
        return raw_dir / openorca.SOURCE
    if task == "sharegpt":
        return raw_dir / sharegpt.SOURCE
    if task == "crosscodeeval":
        return raw_dir / crosscodeeval.SOURCE
    if task == "mmvp":
        return raw_dir / mmvp.SOURCE
    return raw_dir / tiny_benchmarks.DATASETS[task][0]


def convert(task, raw_dir):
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


def run_performance(tasks, tokenizer_names, raw_dir, out_dir):
    from sources import tokenizer_utils

    selected = sharegpt.select(raw_dir) if "sharegpt" in tasks else None
    orca_rows = (openorca.convert(raw_dir, openorca.PERFORMANCE_LIMIT)
                 if "openorca_performance" in tasks else None)
    for name in tokenizer_names:
        tokenizer = tokenizer_utils.load_tokenizer(name)
        tokenizer_id, tag = tokenizer_utils.tokenizer_identity(name)
        for task in tasks:
            if task == "sharegpt":
                records = sharegpt.convert(selected, tokenizer, tokenizer_id)
                stem = "sharegpt"
            elif task == "openorca_performance":
                records = openorca.convert_performance(orca_rows, tokenizer, tokenizer_id)
                stem = "openorca"
            else:
                records = crosscodeeval.convert(raw_dir, tokenizer, tokenizer_id)
                stem = "crosscodeeval"
            write_and_report(task, records, out_dir / f"{stem}.{tag}.jsonl")


def main():
    args = parse_args()
    args.raw.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)

    missing = [source_path(task, args.raw) for task in args.tasks
               if not source_path(task, args.raw).is_file()]
    if missing:
        print("Source file not found:", file=sys.stderr)
        for path in missing:
            print(f"  {path}", file=sys.stderr)
        print("Download it first with: bash llm_serving/dataset_prep/download.sh "
              "(see Section 3.2 of llm_serving/README.md), or pass --raw <dir>.", file=sys.stderr)
        return 1

    accuracy_tasks = [task for task in args.tasks if task not in PERFORMANCE_IDS + VLM_IDS]
    performance_tasks = [task for task in args.tasks if task in PERFORMANCE_IDS]
    for task in accuracy_tasks:
        write_and_report(task, convert(task, args.raw), args.out / f"{task}.jsonl")
    if "mmvp" in args.tasks:
        records = mmvp.convert(args.raw, args.out)
        write_and_report("mmvp", records, args.out / "mmvp.jsonl")
        print(f"mmvp: copied {len(records)} images to {args.out / mmvp.OUT_IMAGE_DIR}")
    if performance_tasks:
        run_performance(performance_tasks, args.tokenizer, args.raw, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
