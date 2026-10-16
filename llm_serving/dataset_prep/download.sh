#!/usr/bin/env bash
# Download the LLM Serving datasets at the revisions AI-BMT pins.
#
# Usage (from AI_BMT_GUI_Submitter_Linux_Python/):
#   bash llm_serving/dataset_prep/download.sh                       # all text datasets (accuracy + performance)
#   bash llm_serving/dataset_prep/download.sh accuracy              # the 6 accuracy datasets
#   bash llm_serving/dataset_prep/download.sh performance           # ShareGPT, CrossCodeEval and OpenOrca
#   bash llm_serving/dataset_prep/download.sh vlm                   # MMVP (vision-language models only)
#   bash llm_serving/dataset_prep/download.sh tinyMMLU openorca     # selected datasets
#
# Files are written to Dataset/LLM/raw/ in the submitter folder.
# Set DATA_RAW to download somewhere else.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUBMITTER_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
DATA_RAW="${DATA_RAW:-$SUBMITTER_DIR/Dataset/LLM/raw}"

ACCURACY=(tinyMMLU tinyAI2_arc tinyGSM8k tinyWinogrande tinyHellaswag openorca)
PERFORMANCE=(sharegpt crosscodeeval)
# Only needed to test vision-language models; not part of "all".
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

if ! command -v hf >/dev/null 2>&1; then
    echo "The 'hf' command was not found. Install it with: pip install -U huggingface_hub" >&2
    exit 1
fi

if [[ $# -eq 0 ]]; then
    set -- all
fi

datasets=()
for arg in "$@"; do
    case "$arg" in
        all)         datasets+=("${ACCURACY[@]}" "${PERFORMANCE[@]}") ;;
        accuracy)    datasets+=("${ACCURACY[@]}") ;;
        # The OpenOrca performance files are built from the accuracy download.
        performance) datasets+=("${PERFORMANCE[@]}" openorca) ;;
        vlm)         datasets+=("${VLM[@]}") ;;
        *)
            if ! declare -F "download_$arg" >/dev/null; then
                echo "Unknown dataset: $arg" >&2
                echo "Choose from: all accuracy performance vlm ${ACCURACY[*]} ${PERFORMANCE[*]} ${VLM[*]}" >&2
                exit 1
            fi
            datasets+=("$arg")
            ;;
    esac
done

# Keep the first occurrence of each dataset (e.g. "accuracy performance").
unique=()
for name in "${datasets[@]}"; do
    [[ " ${unique[*]} " == *" $name "* ]] || unique+=("$name")
done
datasets=("${unique[@]}")

mkdir -p "$DATA_RAW"
total=${#datasets[@]}
for i in "${!datasets[@]}"; do
    name="${datasets[$i]}"
    echo "[$((i + 1))/$total] Downloading $name"
    "download_$name"
done

echo
echo "Done. Files are in: $DATA_RAW"
if [[ " ${datasets[*]} " == *" mmvp "* ]]; then
    echo "Next: python llm_serving/dataset_prep/prepare.py --dataset vlm"
else
    echo "Next: python llm_serving/dataset_prep/prepare.py --dataset accuracy"
fi
