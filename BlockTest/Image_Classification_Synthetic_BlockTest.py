from Block_Test_Manager import bmt


class ImageClassificationSyntheticBlockTest(bmt.AI_BMT_Interface):
    def __init__(self):
        super().__init__()
        self.model_path = ""
        self.preprocess_calls = 0
        self.infer_calls = 0
        self.transfer_calls = 0

    def getOptionalData(self):
        optional = bmt.Optional_Data()
        optional.benchmark_model = "synthetic-classification"
        optional.submitter = "AI-BMT BlockTest"
        return optional

    def getInterfaceType(self):
        return bmt.InterfaceType.ImageClassification

    def getPowerDeviceType(self):
        return bmt.PowerDeviceType.None_

    def initialize(self, model_path):
        self.model_path = model_path

    def preprocessVisionData(self, image_path):
        self.preprocess_calls += 1
        return {"sample": image_path, "synthetic_class": 0}

    def inferVision(self, preprocessed_data_list):
        self.infer_calls += 1
        output_tensors = []
        for _ in preprocessed_data_list:
            scores = [0.0] * 1000
            scores[0] = 1.0
            output_tensors.append(scores)
        return output_tensors

    def dataTransferVision(self, output_tensors):
        self.transfer_calls += 1
        results = []
        for output_tensor in output_tensors:
            result = bmt.BMTVisionResult()
            result.classProbabilities = output_tensor
            results.append(result)
        return results
