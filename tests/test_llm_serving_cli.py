"""CLI smoke coverage for the packaged C++ LLM Serving API."""

import json
import tempfile
import unittest
from pathlib import Path

from llm_cli.run_llm_serving import bmt


class OfflineSubmitter(bmt.AI_BMT_LLM_Serving_Interface):
    def initialize(self, _model_path):
        return None

    def inferLLMServing(self, _backend_config, requests):
        result = bmt.LLMServingBatchResult()
        result.outputs = []
        for request in requests:
            output = bmt.LLMServingOutput()
            output.id = request.id
            output.generatedText = f"answer-{request.id}"
            result.outputs.append(output)
        result.promptTokens = len(requests)
        result.completionTokens = len(requests)
        result.totalTokens = 2 * len(requests)
        return result


class LLMServingCLITests(unittest.TestCase):
    def test_offline_cli_api_writes_a_success_result(self):
        with tempfile.TemporaryDirectory(prefix="ai_bmt_cli_") as temporary:
            directory = Path(temporary)
            dataset = directory / "dataset.jsonl"
            dataset.write_text(
                json.dumps({"id": 7, "system_prompt": "", "question": "request-7"}) + "\n",
                encoding="utf-8",
            )
            template = directory / "prompt.txt"
            template.write_text("{{ user_prompt }}", encoding="utf-8")
            output = directory / "result.json"
            config = directory / "config.json"
            config.write_text(
                json.dumps(
                    {
                        "task": "LLM_Serving",
                        "mode": "ai_bmt_cli_llm_serving_offline_http",
                        "scenario": "offline",
                        "model_path": "test-model",
                        "input_path": str(dataset),
                        "prompt_template_path": str(template),
                        "total_sample_count": 1,
                        "batch_size": 1,
                        "concurrency": 1,
                        "output_json": str(output),
                        "output_log": str(directory / "result.log"),
                        "http_backend": {"api_server": "http://127.0.0.1:1/v1"},
                    }
                ),
                encoding="utf-8",
            )

            result_path = bmt.AI_BMT_LLM_SERVING_CLI_CALLER.run_llm_serving_benchmark(
                OfflineSubmitter(), str(config)
            )

            self.assertEqual(Path(result_path), output)
            artifact = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(artifact["status"], "passed")
            self.assertEqual(artifact["scenario"], "offline")
            self.assertEqual(artifact["request_results"][0]["generated_text"], "answer-7")


if __name__ == "__main__":
    unittest.main()
