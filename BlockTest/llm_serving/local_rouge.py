import json
import tempfile
from pathlib import Path


def _load_references(dataset_path, total_sample_count):
    references = {}
    with Path(dataset_path).open("r", encoding="utf-8") as dataset_file:
        for line_number in range(1, total_sample_count + 1):
            line = dataset_file.readline()
            if not line:
                raise RuntimeError(
                    f"Dataset ended after {line_number - 1} rows; "
                    f"expected {total_sample_count}"
                )
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise RuntimeError(f"Dataset line {line_number} is invalid JSON") from error

            sample_id = row.get("id")
            reference = row.get("output")
            if isinstance(sample_id, bool) or not isinstance(sample_id, int):
                raise RuntimeError(f"Dataset line {line_number} has an invalid id")
            if not isinstance(reference, str):
                raise RuntimeError(f"Dataset line {line_number} has an invalid output")
            if sample_id in references:
                raise RuntimeError(f"Dataset contains duplicate selected id {sample_id}")
            references[sample_id] = reference
    return references


def _load_predictions(output_path):
    artifact = json.loads(Path(output_path).read_text(encoding="utf-8"))
    outputs = artifact.get("outputs") if isinstance(artifact, dict) else None
    if not isinstance(outputs, list):
        raise RuntimeError("output.json must contain an outputs list")

    predictions = {}
    for index, output in enumerate(outputs):
        if not isinstance(output, dict):
            raise RuntimeError(f"Output entry {index} must be an object")
        sample_id = output.get("id")
        generated_text = output.get("generated_text")
        if isinstance(sample_id, bool) or not isinstance(sample_id, int):
            raise RuntimeError(f"Output entry {index} has an invalid id")
        if not isinstance(generated_text, str):
            raise RuntimeError(f"Output entry {index} has an invalid generated_text")
        if sample_id in predictions:
            raise RuntimeError(f"output.json contains duplicate id {sample_id}")
        predictions[sample_id] = generated_text
    return predictions


def evaluate_local_rouge(output_path, dataset_path, total_sample_count):
    try:
        import evaluate
        import nltk
    except ImportError as error:
        raise RuntimeError(
            "Local ROUGE requires the Python packages 'evaluate', 'nltk', and 'rouge-score'"
        ) from error

    references_by_id = _load_references(dataset_path, total_sample_count)
    predictions_by_id = _load_predictions(output_path)
    expected_ids = set(references_by_id)
    actual_ids = set(predictions_by_id)
    if actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)[:10]
        unknown = sorted(actual_ids - expected_ids)[:10]
        raise RuntimeError(
            f"Prediction/reference id mismatch: missing={missing}, unknown={unknown}"
        )

    predictions = []
    references = []
    try:
        for sample_id in references_by_id:
            prediction = predictions_by_id[sample_id].strip()
            reference = references_by_id[sample_id].strip()
            predictions.append("\n".join(nltk.sent_tokenize(prediction)))
            references.append("\n".join(nltk.sent_tokenize(reference)))
    except LookupError as error:
        raise RuntimeError(
            "NLTK sentence data is missing; run nltk.download('punkt_tab') once"
        ) from error

    with tempfile.TemporaryDirectory(prefix="ai_bmt_rouge_") as cache_dir:
        metric = evaluate.load("rouge", cache_dir=cache_dir)
        raw_scores = metric.compute(
            predictions=predictions,
            references=references,
            use_stemmer=True,
            use_aggregator=False,
        )
    return {
        name: round((sum(values) / len(values)) * 100.0, 4)
        for name, values in raw_scores.items()
    }
