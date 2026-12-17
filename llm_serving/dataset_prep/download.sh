#!/usr/bin/env bash
# Download the LLM Serving datasets at the revisions AI-BMT pins.
#
# Usage (from the package directory, i.e. the repository root):
#   bash llm_serving/dataset_prep/download.sh        # every text dataset (accuracy + performance), which
#                                                    # prepare.py needs together
#   bash llm_serving/dataset_prep/download.sh vlm    # MMVP (vision-language models only)
# Repeat an interrupted command to resume.
#
# Files are written to Dataset/LLM/raw/ in the submitter folder.
# Set DATA_RAW to download somewhere else.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUBMITTER_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
DATA_RAW="${DATA_RAW:-$SUBMITTER_DIR/Dataset/LLM/raw}"

TEXT=(tinyMMLU tinyAI2_arc tinyGSM8k tinyWinogrande tinyHellaswag openorca sharegpt crosscodeeval)
# Only needed to test vision-language models; downloaded on request.
VLM=(mmvp)

download_tinyMMLU() {
    hf download tinyBenchmarks/tinyMMLU \
        --repo-type dataset \
        --revision cd6a8ee9e1e6f3f18f683535f6c096c386a85da3 \
        --include "all/test-*" \
        --local-dir "$DATA_RAW/tinyMMLU"
}

download_tinyAI2_arc() {
    hf download tinyBenchmarks/tinyAI2_arc \
        --repo-type dataset \
        --revision 3e80f78c6dd458aeff20c8cb4e683871f2300996 \
        --include "ARC-Challenge/test-*" \
        --local-dir "$DATA_RAW/tinyAI2_arc"
}

download_tinyGSM8k() {
    hf download tinyBenchmarks/tinyGSM8k \
        --repo-type dataset \
        --revision b870449ed96ee3e308748b550908332450ec4098 \
        --include "main/test-*" \
        --local-dir "$DATA_RAW/tinyGSM8k"
}

download_tinyWinogrande() {
    hf download tinyBenchmarks/tinyWinogrande \
        --repo-type dataset \
        --revision 2b04bc77b76a80b972cb903400df3ca7f5c99d31 \
        --include "winogrande_xl/validation-*" \
        --local-dir "$DATA_RAW/tinyWinogrande"
}

download_tinyHellaswag() {
    hf download tinyBenchmarks/tinyHellaswag \
        --repo-type dataset \
        --revision 5bb903986ca293b54d364c8c0423c768e20fb801 \
        --include "data/validation-*" \
        --local-dir "$DATA_RAW/tinyHellaswag"
}

download_openorca() {
    hf download Open-Orca/OpenOrca \
        003-100k-GPT4-AugmentedSmallSubmix/100k-GPT4-AugmentedSmallSubmix-test.jsonl \
        --repo-type dataset \
        --revision f012c4f2c4878c5f3ca3480f45086ee5bf55e82f \
        --local-dir "$DATA_RAW/OpenOrca"
}

download_sharegpt() {
    hf download anon8231489123/ShareGPT_Vicuna_unfiltered \
        ShareGPT_V3_unfiltered_cleaned_split.json \
        --repo-type dataset \
        --revision 192ab2185289094fc556ec8ce5ce1e8e587154ca \
        --local-dir "$DATA_RAW/ShareGPT"
}

download_crosscodeeval() {
    hf download Vincentvmt/CrossCodeEval \
        crosscodeeval_data/python/line_completion.jsonl \
        --repo-type dataset \
        --revision 41f916e35cc48bcca5dc369664f931afd9ffa22f \
        --local-dir "$DATA_RAW/CrossCodeEval"
}

download_mmvp() {
    hf download MMVP/MMVP \
        --include "Questions.csv" \
        --include "MMVP Images/*" \
        --repo-type dataset \
        --revision 37eafecab8a3940c50c2ade5b36de69dbc99a8cf \
        --local-dir "$DATA_RAW/MMVP"
}

if [[ $# -eq 0 ]]; then
    datasets=("${TEXT[@]}")
elif [[ $# -eq 1 && "$1" == "vlm" ]]; then
    datasets=("${VLM[@]}")
else
    echo "Unknown arguments: $*" >&2
    echo "Usage: bash llm_serving/dataset_prep/download.sh        (every text dataset: accuracy + performance)" >&2
    echo "       bash llm_serving/dataset_prep/download.sh vlm    (MMVP, vision-language models only)" >&2
    exit 1
fi

if ! command -v hf >/dev/null 2>&1; then
    echo "The 'hf' command was not found. Install it with: pip install -U huggingface_hub" >&2
    exit 1
fi

mkdir -p "$DATA_RAW"
total=${#datasets[@]}
for i in "${!datasets[@]}"; do
    name="${datasets[$i]}"
    echo "[$((i + 1))/$total] Downloading $name"
    "download_$name"
done

echo
echo "Done. Files are in: $DATA_RAW"
echo "Next: python llm_serving/dataset_prep/prepare.py --tokenizer <model ID or path> [<model> ...]"
