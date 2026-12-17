#!/usr/bin/env python3
"""Generate the OpenOrca baseline GT: the answers of the same model on a
reference platform (usually a GPU server), used to score NPU answers for
deployment fidelity next to the dataset GT (GPT-4 answers).

Usage: README.md, "4.5 OpenOrca baseline (optional)"
Design (AI-BMT development docs): docs/step7/openorca_model_reference_plan.md

Run from the package directory (the repository root):
    python llm_serving/dataset_prep/openorca_baseline.py \\
        --api-server http://gpu-host:8000/v1 --model meta-llama/Llama-3.1-8B-Instruct \\
        --engine-note "sglang 0.5.18, bf16, 1x H100 80GB"

The 200 rows of Dataset/LLM/preprocessed/openorca.jsonl are sent with the
requests of an AI-BMT accuracy run (greedy, max_tokens 1024, thinking disabled);
those settings are fixed so that all baselines are generated the same way.
By default every question is sent alone (--gt-concurrency 1). --repeat N
repeats GT generation and keeps run 1. Add --compare-concurrency 16
--compare-repeat 2 to then run two separate comparisons against that GT.
All ROUGE scores and the run settings are saved in the baseline metadata,
which the accuracy report displays as reference-platform variation.

Output (Dataset/LLM/baseline/, created if missing):
    openorca.<name>.jsonl            baseline GT (run 1), openorca.jsonl rows with gt replaced
    openorca.<name>.meta.json        model, time, settings, dataset and comparison ROUGE
    raw/openorca.<name>.run<k>.jsonl each run in the same format, plus finish_reason
    raw/openorca.<name>.compare.c<C>.run<k>.jsonl comparison outputs (never kept as GT)
<name> is the last part of --model.
"""

import argparse
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from sources import tokenizer_utils


SCRIPT_DIR = Path(__file__).resolve().parent
LLM_DATASET_DIR = SCRIPT_DIR.parents[1] / "Dataset" / "LLM"
DATASET_PATH = LLM_DATASET_DIR / "preprocessed" / "openorca.jsonl"
OUT_DIR = LLM_DATASET_DIR / "baseline"

KEPT_RUN = 1
# The same values as an AI-BMT accuracy run with the GUI defaults.
GENERATION = {
    "max_tokens": 1024,
    "temperature": 0.0,
    "top_k": 1,
    "chat_template_kwargs": {"enable_thinking": False},
}
REQUEST_TIMEOUT_S = 7200
MAX_ATTEMPTS = 5
ROUGE_TYPES = ("rouge1", "rouge2", "rougeL", "rougeLsum")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate the OpenOrca baseline GT with the same model on a reference server."
    )
    parser.add_argument("--api-server", required=True,
                        help="OpenAI-compatible base URL of the reference server, e.g. http://gpu-host:8000/v1")
    parser.add_argument("--model", required=True,
                        help="Model name on that server (GET <api-server>/models)")
    parser.add_argument("--engine-note", default=None,
                        help="Free text about the inference engine and hardware, "
                             "e.g. 'sglang 0.5.18, bf16, 1x H100 80GB'")
    parser.add_argument("--gt-concurrency", type=positive_int, default=1,
                        help="Requests in flight when generating the baseline GT (default 1)")
    parser.add_argument("--repeat", type=positive_int, default=1,
                        help="GT generation runs (default 1); with more, their cross ROUGE is "
                             "reported and GT run 1 is kept")
    parser.add_argument("--compare-concurrency", type=positive_int,
                        help="After saving the GT, run comparisons at this concurrency (optional)")
    parser.add_argument("--compare-repeat", type=positive_int,
                        help="Comparison runs, default 2; requires --compare-concurrency")
    args = parser.parse_args()
    if args.compare_repeat is not None and args.compare_concurrency is None:
        parser.error("--compare-repeat requires --compare-concurrency")
    if args.compare_repeat is None:
        args.compare_repeat = 2
    return args


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def http_json(url, payload=None):
    """GET (payload None) or POST a JSON request; retries network errors and
    5xx responses, like the AI-BMT HTTP backend."""
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    for attempt in range(1, MAX_ATTEMPTS + 1):
        request = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")[:500]
            if error.code < 500 or attempt == MAX_ATTEMPTS:
                raise RuntimeError(f"{url}: HTTP {error.code}: {body}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if attempt == MAX_ATTEMPTS:
                raise RuntimeError(f"{url}: {error}") from None
        time.sleep(min(2 ** attempt, 30))
    raise AssertionError("unreachable")


def check_model(api_server, model):
    models = http_json(api_server + "/models")
    ids = [entry.get("id") for entry in models.get("data", [])]
    if model not in ids:
        sys.exit(f"Model '{model}' is not served by {api_server}; available: {', '.join(map(str, ids))}")


def user_message(row):
    """The single user message of an AI-BMT accuracy request
    (composeLLMServingUserMessage in the C++ request builder)."""
    if row["additional_instruction"]:
        return row["additional_instruction"] + "\n\n" + row["content"]
    return row["content"]


def strip_thinking(text):
    """Drop <think>...</think> like the AI-BMT scorer does before ROUGE."""
    close = text.rfind("</think>")
    if close >= 0:
        return text[close + len("</think>"):]
    open_ = text.find("<think>")
    if open_ >= 0:
        return text[:open_]
    return text


def generate(api_server, model, row):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": user_message(row)}],
        **GENERATION,
    }
    response = http_json(api_server + "/chat/completions", payload)
    choice = response["choices"][0]
    text = choice.get("message", {}).get("content") or ""
    return strip_thinking(text).strip(), choice.get("finish_reason")


def run_once(api_server, model, rows, run, runs, concurrency, label="GT"):
    done = 0
    lock = threading.Lock()

    def task(row):
        nonlocal done
        result = generate(api_server, model, row)
        with lock:
            done += 1
            print(f"\r  {label} run {run}/{runs} (concurrency {concurrency}): {done}/{len(rows)}",
                  end="", flush=True)
        return result

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(task, rows))
    print()
    return results


def baseline_rows(rows, results, with_finish_reason):
    out = []
    for row, (text, finish_reason) in zip(rows, results):
        record = dict(row)
        record["gt"] = text
        record["gt_source"] = "baseline"
        if with_finish_reason:
            record["finish_reason"] = finish_reason
        out.append(record)
    return out


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_meta(path, meta):
    # Readers see either the previous complete JSON document or the new one.
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.write("\n")
    temporary.replace(path)


def sentence_lines(text):
    """llmServingRougeSentenceLines(): one sentence per line for ROUGE-Lsum."""
    stripped = text.strip()
    if not stripped:
        return ""
    parts = re.split(r"(?<=[.!?])(?:[\"')\]]*)\s+|\n+", stripped)
    return "\n".join(part.strip() for part in parts if part.strip())


def mean_rouge(scorer, references, predictions):
    """Mean F1 x 100 with the AI-BMT ROUGE pipeline (scoreLLMServingRouge)."""
    if not references or len(references) != len(predictions):
        raise ValueError("ROUGE requires nonempty, equally sized reference and prediction lists")
    totals = dict.fromkeys(ROUGE_TYPES, 0.0)
    for reference, prediction in zip(references, predictions):
        scores = scorer.score(sentence_lines(reference), sentence_lines(prediction))
        for name in ROUGE_TYPES:
            totals[name] += scores[name].fmeasure
    return {name: totals[name] / len(references) * 100.0 for name in ROUGE_TYPES}


def make_rouge_scorer():
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        sys.exit("rouge_score is required: pip install -r requirements.txt")
    return rouge_scorer.RougeScorer(list(ROUGE_TYPES), use_stemmer=True)


def cross_rouge(runs, scorer=None):
    if len(runs) < 2:
        return None
    if scorer is None:
        scorer = make_rouge_scorer()
    texts = [[text for text, _ in run] for run in runs]
    pairs = {}
    for first in range(len(texts)):
        for second in range(first + 1, len(texts)):
            # The earlier run is the reference, the later run the prediction.
            pairs[f"run{first + 1}_run{second + 1}"] = mean_rouge(scorer, texts[first], texts[second])
    pairs["mean"] = {name: sum(p[name] for p in pairs.values()) / len(pairs) for name in ROUGE_TYPES}
    return pairs


def print_rouge(label, scores):
    print(f"  {label:24s} " + " | ".join(f"{name} {scores[name]:.2f}" for name in ROUGE_TYPES))


def compare_runs(args, api_server, rows, name, baseline, scorer, meta, meta_path):
    """Each comparison finishes before the next one starts. Persist progress
    after each run, retaining the saved GT even if a later request fails."""
    comparison = {
        "concurrency": args.compare_concurrency,
        "requested_runs": args.compare_repeat,
        "sample_count": len(rows),
        "status": "in_progress",
        "runs": [],
        "cross_rouge": None,
    }
    meta["comparison"] = comparison
    write_meta(meta_path, meta)
    dataset_gt = [row["gt"] for row in rows]
    baseline_gt = [text for text, _ in baseline]
    runs = []
    try:
        for run in range(1, args.compare_repeat + 1):
            results = run_once(api_server, args.model, rows, run, args.compare_repeat,
                               args.compare_concurrency, label="Compare")
            raw_path = Path("raw") / f"openorca.{name}.compare.c{args.compare_concurrency}.run{run}.jsonl"
            write_jsonl(OUT_DIR / raw_path, baseline_rows(rows, results, True))
            predictions = [text for text, _ in results]
            scores = {
                "run": run,
                "raw_file": raw_path.as_posix(),
                "dataset_rouge": mean_rouge(scorer, dataset_gt, predictions),
                "baseline_rouge": mean_rouge(scorer, baseline_gt, predictions),
                "truncated": sum(reason == "length" for _, reason in results),
                "empty": sum(not text for text in predictions),
            }
            runs.append(results)
            comparison["runs"].append(scores)
            comparison["cross_rouge"] = cross_rouge(runs, scorer)
            print_rouge(f"compare {run} / dataset GT", scores["dataset_rouge"])
            print_rouge(f"compare {run} / baseline GT", scores["baseline_rouge"])
            write_meta(meta_path, meta)
        comparison["status"] = "complete"
    except (Exception, KeyboardInterrupt):
        comparison["status"] = "failed"
        raise
    finally:
        write_meta(meta_path, meta)
    if comparison["cross_rouge"]:
        print("Comparison ROUGE (later run / earlier run as GT; F1 x 100):")
        for pair, scores in comparison["cross_rouge"].items():
            print_rouge(pair, scores)


def main():
    args = parse_args()
    api_server = args.api_server.rstrip("/")
    _, name = tokenizer_utils.tokenizer_identity(args.model)
    if not DATASET_PATH.is_file():
        sys.exit(f"{DATASET_PATH} not found; run: python llm_serving/dataset_prep/prepare.py --tokenizer {args.model}")
    with open(DATASET_PATH, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        sys.exit(f"{DATASET_PATH} contains no questions")
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        sys.exit(f"{DATASET_PATH} has duplicate question ids")

    # Fail before sending potentially long-running GT requests if ROUGE is unavailable.
    scorer = make_rouge_scorer()
    check_model(api_server, args.model)
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"OpenOrca baseline: {len(rows)} questions x {args.repeat} run(s), "
          f"GT concurrency {args.gt_concurrency}, model {args.model}")

    raw_dir = OUT_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    for run in range(1, args.repeat + 1):
        results = run_once(api_server, args.model, rows, run, args.repeat, args.gt_concurrency)
        runs.append(results)
        write_jsonl(raw_dir / f"openorca.{name}.run{run}.jsonl", baseline_rows(rows, results, True))

    kept = runs[KEPT_RUN - 1]
    empty = [row["id"] for row, (text, _) in zip(rows, kept) if not text]
    if empty:
        sys.exit(f"Run {KEPT_RUN} has empty answers for id(s) {empty}; the baseline was not written "
                 f"(raw outputs are in {raw_dir}).")
    pairs = cross_rouge(runs, scorer)
    meta = {
        "model": args.model,
        "created_at": created_at,
        "engine_note": args.engine_note,
        "generation": GENERATION,
        "gt_concurrency": args.gt_concurrency,
        "concurrency": args.gt_concurrency,  # compatibility with earlier accuracy report readers
        "sample_count": len(rows),
        "runs": args.repeat,
        "kept_run": KEPT_RUN,
        "cross_rouge": pairs,
        "truncated": sum(1 for _, finish_reason in kept if finish_reason == "length"),
        "dataset_rouge": mean_rouge(scorer, [row["gt"] for row in rows], [text for text, _ in kept]),
        "comparison": None,
    }
    baseline_path = OUT_DIR / f"openorca.{name}.jsonl"
    meta_path = OUT_DIR / f"openorca.{name}.meta.json"
    write_jsonl(baseline_path, baseline_rows(rows, kept, False))
    write_meta(meta_path, meta)

    print_rouge("baseline GT / dataset GT", meta["dataset_rouge"])
    if pairs:
        print("Cross ROUGE between GT runs (F1 x 100):")
        for pair, scores in pairs.items():
            print_rouge(pair, scores)
    print(f"Truncated at max_tokens (run {KEPT_RUN}): {meta['truncated']} of {len(rows)}")
    print(f"Wrote {baseline_path}")
    print(f"Wrote {meta_path}")
    if args.compare_concurrency is not None:
        compare_runs(args, api_server, rows, name, kept, scorer, meta, meta_path)


if __name__ == "__main__":
    main()
