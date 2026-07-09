import json
import sys
from pathlib import Path

from Block_Test_Manager import ExecuteBlockTest
from Image_Classification_Synthetic_BlockTest import ImageClassificationOfficialBlockTest


def default_config_path():
    return Path(__file__).resolve().parent / "step2_official_classification_config.json"


def main():
    config_path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else default_config_path()
    interface = ImageClassificationOfficialBlockTest()

    result_path = ExecuteBlockTest(interface, config_path=config_path)
    result = json.loads(Path(result_path).read_text(encoding="utf-8"))

    print(f"Headless official classification result: {result_path}")
    print(
        "status="
        f"{result.get('status')} "
        f"accuracy={result.get('actual_accuracy')} "
        f"epochs={result.get('epochs')} "
        f"samples={result.get('total_samples')}"
    )
    """
    print(
        "callbacks="
        f"preprocess:{interface.preprocess_calls},"
        f"infer:{interface.infer_calls},"
        f"transfer:{interface.transfer_calls},"
        f"inference_samples:{interface.inference_samples}"
    )
    """


if __name__ == "__main__":
    main()
