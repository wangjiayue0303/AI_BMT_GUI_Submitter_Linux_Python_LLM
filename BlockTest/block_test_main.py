import json
from pathlib import Path

from Block_Test_Manager import ExecuteBlockTest
from Image_Classification_Synthetic_BlockTest import ImageClassificationSyntheticBlockTest


def main():
    output_path = Path(__file__).resolve().parent / "output" / "headless_classification_result.json"
    interface = ImageClassificationSyntheticBlockTest()

    result_path = ExecuteBlockTest(interface, output_path=output_path)
    result = json.loads(Path(result_path).read_text(encoding="utf-8"))

    print(f"Headless classification result: {result_path}")
    print(f"status={result.get('status')} actual_accuracy={result.get('actual_accuracy')}")
    print(
        "callbacks="
        f"preprocess:{interface.preprocess_calls},"
        f"infer:{interface.infer_calls},"
        f"transfer:{interface.transfer_calls}"
    )


if __name__ == "__main__":
    main()
