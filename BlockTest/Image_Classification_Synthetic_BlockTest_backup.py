import os
import sys
from pathlib import Path

import numpy as np

from Block_Test_Manager import bmt


def _import_onnxruntime():
    try:
        import onnxruntime as ort

        return ort
    except ModuleNotFoundError:
        pass

    candidates = []
    env_path = os.environ.get("AI_BMT_ONNXRUNTIME_SITE_PACKAGES")
    if env_path:
        candidates.append(Path(env_path))
    candidates.append(
        Path.home()
        / "anaconda3"
        / "pkgs"
        / "onnxruntime-1.18.1-py312h2a9cbd2_1_cpu"
        / "lib"
        / "python3.12"
        / "site-packages"
    )

    for candidate in candidates:
        if candidate.exists():
            sys.path.insert(0, candidate.as_posix())
            try:
                import onnxruntime as ort

                return ort
            except ModuleNotFoundError:
                continue

    raise ModuleNotFoundError(
        "onnxruntime is required for the Step 2 real ONNX block test. "
        "Install it in the active Python env or set AI_BMT_ONNXRUNTIME_SITE_PACKAGES."
    )


def _import_cv2():
    try:
        import cv2

        return cv2
    except ModuleNotFoundError as error:
        env_path = os.environ.get("AI_BMT_OPENCV_SITE_PACKAGES")
        if env_path:
            sys.path.insert(0, env_path)
            try:
                import cv2

                return cv2
            except ModuleNotFoundError:
                pass

        raise ModuleNotFoundError(
            "opencv-python is required for the Step 2 block test because this "
            "submitter now follows example/Image_Classification_Implementaion.py. "
            "Install cv2 in the active Python environment or set AI_BMT_OPENCV_SITE_PACKAGES."
        ) from error


class ImageClassificationOfficialBlockTest(bmt.AI_BMT_Interface):
    def __init__(self):
        super().__init__()
        self.session = None
        self.input_name = None
        self.output_name = None
        self.preprocess_calls = 0
        self.infer_calls = 0
        self.transfer_calls = 0
        self.inference_samples = 0

    def getOptionalData(self):
        optional = bmt.Optional_Data()
        optional.benchmark_model = "ResNet18-1.onnx"
        optional.submitter = "AI-BMT BlockTest"
        return optional

    def getInterfaceType(self):
        return bmt.InterfaceType.ImageClassification

    def getPowerDeviceType(self):
        return bmt.PowerDeviceType.None_

    def initialize(self, model_path):
        model = Path(model_path)
        if not model.exists():
            raise FileNotFoundError(f"Model not found: {model}")

        ort = _import_onnxruntime()
        self.session = ort.InferenceSession(model.as_posix(), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        return True

    def preprocessVisionData(self, image_path):
        self.preprocess_calls += 1
        cv2 = _import_cv2()

        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        image = (image - mean) / std

        image = np.transpose(image, (2, 0, 1)).astype(np.float32)
        return np.array(image, dtype=np.float32).reshape(1, 3, 224, 224)

    def inferVision(self, preprocessed_data_list):
        self._require_session()
        self.infer_calls += 1
        self.inference_samples += len(preprocessed_data_list)

        output_tensors = []
        for preprocessed_data in preprocessed_data_list:
            outputs = self.session.run([self.output_name], {self.input_name: preprocessed_data})
            output_tensors.append(outputs[0])
        return output_tensors

    def dataTransferVision(self, output_tensors):
        self.transfer_calls += 1
        results = []
        for output_tensor in output_tensors:
            result = bmt.BMTVisionResult()
            result.classProbabilities = output_tensor.flatten()
            results.append(result)
        return results

    def close(self):
        self.session = None
        self.input_name = None
        self.output_name = None

    def _require_session(self):
        if self.session is None:
            raise RuntimeError("ONNX session is not initialized. initialize(model_path) must be called first.")

    def __del__(self):
        self.close()
