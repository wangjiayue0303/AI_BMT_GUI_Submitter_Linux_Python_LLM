"""Regression tests for the current C++-owned LLM Serving headless path."""

import json
import math
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:
    from .bmt_runtime import bmt
except ImportError:
    from bmt_runtime import bmt


class _BackendState:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = 0
        self.maximum_active = 0
        self.posts = []
        self.attempts = {}
        self.starts = {}
        self.ends = {}
        self.first_delays = {}
        self.tail_delays = {}
        self.transient_failures = {}
        self.missing_usage_ids = set()

    def record_attempt(self, request_id):
        with self.lock:
            self.attempts[request_id] = self.attempts.get(request_id, 0) + 1
            remaining = self.transient_failures.get(request_id, 0)
            if remaining:
                self.transient_failures[request_id] = remaining - 1
                return True
        return False

    def begin(self, prompt, streaming):
        now = time.perf_counter()
        with self.lock:
            self.active += 1
            self.maximum_active = max(self.maximum_active, self.active)
            self.posts.append((prompt, streaming))
            self.starts[prompt] = now

    def end(self, prompt):
        with self.lock:
            self.ends[prompt] = time.perf_counter()
            self.active -= 1


def _request_id(prompt):
    return int(prompt.rsplit("-", 1)[-1].strip())


def _handler(state):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, _format, *_args):
            return

        def do_GET(self):
            if self.path.endswith("/models"):
                payload = json.dumps(
                    {"data": [{"id": "test-model"}]}
                ).encode("utf-8")
                self._send_json(200, payload)
                return
            self.send_error(404)

        def do_POST(self):
            content_length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(content_length).decode("utf-8"))
            prompt = body["prompt"]
            streaming = body.get("stream") is True

            if streaming:
                request_id = _request_id(prompt)
                if state.record_attempt(request_id):
                    self._send_json(503, b'{"error":"temporarily unavailable"}')
                    return

            state_prompt = prompt if isinstance(prompt, str) else tuple(prompt)
            state.begin(state_prompt, streaming)
            try:
                if streaming:
                    self._stream(prompt, body)
                else:
                    self._offline(prompt)
            finally:
                state.end(state_prompt)

        def _send_json(self, status, payload):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def _offline(self, prompts):
            if not isinstance(prompts, list):
                self.send_error(400)
                return
            choices = []
            for prompt in prompts:
                choices.append({"text": f"answer-{_request_id(prompt)}"})
            usage = {
                "prompt_tokens": 3 * len(prompts),
                "completion_tokens": 2 * len(prompts),
                "total_tokens": 5 * len(prompts),
            }
            payload = json.dumps(
                {"choices": choices, "usage": usage}
            ).encode("utf-8")
            self._send_json(200, payload)

        def _send_event(self, value):
            data = value if isinstance(value, str) else json.dumps(value)
            self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
            self.wfile.flush()

        def _stream(self, prompt, body):
            request_id = _request_id(prompt)
            if body.get("stream_options") != {"include_usage": True}:
                self.send_error(400)
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                self._send_event({"choices": [{"text": ""}]})
                time.sleep(state.first_delays.get(request_id, 0.01))
                self._send_event({"choices": [{"text": "answer-"}]})
                time.sleep(state.tail_delays.get(request_id, 0.01))
                self._send_event({"choices": [{"text": str(request_id)}]})
                if request_id not in state.missing_usage_ids:
                    self._send_event(
                        {
                            "choices": [],
                            "usage": {
                                "prompt_tokens": 3,
                                "completion_tokens": 2,
                                "total_tokens": 5,
                            },
                        }
                    )
                self._send_event("[DONE]")
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


@contextmanager
def _fake_backend(state):
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(state))
    except PermissionError as error:
        raise unittest.SkipTest(
            "localhost sockets are unavailable in this environment"
        ) from error
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class _CustomSubmitter(bmt.AI_BMT_LLM_Serving_Interface):
    def __init__(self):
        super().__init__()
        self.model_path = None
        self.validation_calls = 0
        self.stream_calls = 0

    def initialize(self, model_path):
        self.model_path = model_path

    def validateLLMServingBackend(self, _backend_config):
        self.validation_calls += 1

    def inferLLMServing(self, _backend_config, requests):
        outputs = []
        for request in requests:
            output = bmt.LLMServingOutput()
            output.id = request.id
            output.generatedText = f"custom-{request.id}"
            outputs.append(output)

        result = bmt.LLMServingBatchResult()
        result.outputs = outputs
        result.promptTokens = len(requests)
        result.completionTokens = len(requests)
        result.totalTokens = 2 * len(requests)
        return result

    def inferLLMServingRequest(
        self, _backend_config, request, observer
    ):
        self.stream_calls += 1
        observer.onTextDelta(f"custom-{request.id}")
        usage = bmt.LLMServingRequestUsage()
        usage.promptTokens = 1
        usage.completionTokens = 1
        usage.totalTokens = 2
        return usage


class _OfflineOnlySubmitter(bmt.AI_BMT_LLM_Serving_Interface):
    def initialize(self, _model_path):
        return None

    def inferLLMServing(self, _backend_config, _requests):
        return bmt.LLMServingBatchResult()


class LLMServingHeadlessTests(unittest.TestCase):
    def _write_dataset(self, path, request_ids):
        with path.open("w", encoding="utf-8") as output:
            for request_id in request_ids:
                output.write(
                    json.dumps(
                        {
                            "id": request_id,
                            "system_prompt": "",
                            "question": f"request-{request_id}",
                            "output": f"answer-{request_id}",
                        }
                    )
                    + "\n"
                )

    def _write_config(
        self,
        directory,
        api_server,
        dataset,
        *,
        scenario="concurrency",
        concurrency=2,
        max_attempts=2,
    ):
        template = directory / "prompt.txt"
        template.write_text("{{ user_prompt }}", encoding="utf-8")
        output = directory / "output.json"
        log = directory / "result.log"
        sample_count = len(dataset.read_text(encoding="utf-8").splitlines())
        config = {
            "task": "LLM_Serving",
            "mode": (
                "ai_bmt_headless_llm_serving_offline_http"
                if scenario == "offline"
                else "ai_bmt_headless_llm_serving_http"
            ),
            "scenario": scenario,
            "model_path": "test-model",
            "input_path": str(dataset),
            "warmup_input_path": None,
            "prompt_template_path": str(template),
            "use_dataset_system_prompt": True,
            "system_prompt_override": None,
            "total_sample_count": sample_count,
            "batch_size": sample_count if scenario == "offline" else 1,
            "concurrency": 1 if scenario == "offline" else concurrency,
            "http_backend": {
                "api_server": api_server,
                "max_retries": max_attempts,
                "min_tokens": 1,
                "max_tokens": 8,
                "temperature": 0.0,
                "top_k": 1,
            },
            "output_json": str(output),
            "output_log": str(log),
        }
        config_path = directory / "config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        return config_path, output, log

    def test_cpp_backend_supports_offline_and_concurrency(self):
        for scenario, sample_count, concurrency in (
            ("offline", 3, 1),
            ("concurrency", 4, 2),
        ):
            with self.subTest(scenario=scenario):
                state = _BackendState()
                state.first_delays = {
                    request_id: 0.02 for request_id in range(sample_count)
                }
                with tempfile.TemporaryDirectory(
                    prefix=f"ai_bmt_headless_{scenario}_"
                ) as temp, _fake_backend(state) as api_server:
                    directory = Path(temp)
                    dataset = directory / "dataset.jsonl"
                    self._write_dataset(dataset, range(sample_count))
                    config, output, log = self._write_config(
                        directory,
                        api_server,
                        dataset,
                        scenario=scenario,
                        concurrency=concurrency,
                    )

                    result_path = (
                        bmt.AI_BMT_LLM_SERVING_HEADLESS_CALLER
                        .run_llm_serving_headless_test(
                            bmt.AI_BMT_OpenAI_Completions_Interface(),
                            str(config),
                        )
                    )

                    self.assertEqual(Path(result_path), output)
                    artifact = json.loads(output.read_text(encoding="utf-8"))
                    self.assertEqual(artifact["status"], "passed")
                    self.assertEqual(
                        [
                            entry["generated_text"]
                            for entry in artifact["outputs"]
                        ],
                        [
                            f"answer-{request_id}"
                            for request_id in range(sample_count)
                        ],
                    )
                    self.assertEqual(
                        state.maximum_active,
                        1 if scenario == "offline" else concurrency,
                    )
                    self.assertTrue(
                        all(
                            streaming is (scenario == "concurrency")
                            for _prompt, streaming in state.posts
                        )
                    )
                    self.assertIn(
                        f"scenario={scenario}",
                        log.read_text(encoding="utf-8"),
                    )

                    if scenario == "offline":
                        self.assertEqual(artifact["request_timings"], [])
                        self.assertNotIn(
                            "latency_mean_ms", artifact["metrics"]
                        )
                    else:
                        self.assertEqual(
                            len(artifact["request_timings"]), sample_count
                        )
                        self.assertGreater(
                            artifact["metrics"]["ttft_mean_ms"], 10.0
                        )
                        for value in artifact["metrics"].values():
                            if isinstance(value, (int, float)):
                                self.assertTrue(math.isfinite(value))

    def test_cpp_backend_retries_before_output_and_rejects_missing_usage(self):
        state = _BackendState()
        state.transient_failures[0] = 1
        with tempfile.TemporaryDirectory(
            prefix="ai_bmt_headless_retry_"
        ) as temp, _fake_backend(state) as api_server:
            directory = Path(temp)
            dataset = directory / "dataset.jsonl"
            self._write_dataset(dataset, [0])
            config, output, _log = self._write_config(
                directory, api_server, dataset, concurrency=1
            )

            bmt.AI_BMT_LLM_SERVING_HEADLESS_CALLER.run_llm_serving_headless_test(
                bmt.AI_BMT_OpenAI_Completions_Interface(),
                str(config),
            )
            self.assertEqual(state.attempts[0], 2)
            self.assertEqual(
                json.loads(output.read_text(encoding="utf-8"))["status"],
                "passed",
            )

        state = _BackendState()
        state.missing_usage_ids.add(0)
        with tempfile.TemporaryDirectory(
            prefix="ai_bmt_headless_usage_"
        ) as temp, _fake_backend(state) as api_server:
            directory = Path(temp)
            dataset = directory / "dataset.jsonl"
            self._write_dataset(dataset, [0])
            config, output, _log = self._write_config(
                directory, api_server, dataset, concurrency=1
            )

            with self.assertRaisesRegex(
                RuntimeError, "missing final usage"
            ):
                bmt.AI_BMT_LLM_SERVING_HEADLESS_CALLER.run_llm_serving_headless_test(
                    bmt.AI_BMT_OpenAI_Completions_Interface(),
                    str(config),
                )
            artifact = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(artifact["status"], "failed")
            self.assertEqual(artifact["outputs"], [])
            self.assertEqual(state.active, 0)

    def test_custom_python_backend_contract_supports_both_scenarios(self):
        for scenario, sample_count, concurrency in (
            ("offline", 2, 1),
            ("concurrency", 3, 2),
        ):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory(
                prefix=f"ai_bmt_custom_{scenario}_"
            ) as temp:
                directory = Path(temp)
                dataset = directory / "dataset.jsonl"
                self._write_dataset(dataset, range(sample_count))
                config, output, _log = self._write_config(
                    directory,
                    "http://127.0.0.1:1/v1",
                    dataset,
                    scenario=scenario,
                    concurrency=concurrency,
                )
                submitter = _CustomSubmitter()

                bmt.AI_BMT_LLM_SERVING_HEADLESS_CALLER.run_llm_serving_headless_test(
                    submitter,
                    str(config),
                )

                artifact = json.loads(output.read_text(encoding="utf-8"))
                self.assertEqual(artifact["status"], "passed")
                self.assertEqual(submitter.model_path, "test-model")
                self.assertEqual(submitter.validation_calls, 1)
                self.assertEqual(
                    submitter.stream_calls,
                    sample_count if scenario == "concurrency" else 0,
                )
                outputs_by_id = {
                    entry["request_id"]: entry["generated_text"]
                    for entry in artifact["outputs"]
                }
                self.assertEqual(
                    outputs_by_id,
                    {
                        request_id: f"custom-{request_id}"
                        for request_id in range(sample_count)
                    },
                )

    def test_config_validation_and_optional_concurrency_callback(self):
        with tempfile.TemporaryDirectory(
            prefix="ai_bmt_headless_config_"
        ) as temp:
            directory = Path(temp)
            dataset = directory / "dataset.jsonl"
            self._write_dataset(dataset, range(2))
            config, _output, _log = self._write_config(
                directory,
                "http://127.0.0.1:1/v1",
                dataset,
                concurrency=2,
            )

            with self.assertRaisesRegex(
                RuntimeError, "concurrency is not implemented"
            ):
                bmt.AI_BMT_LLM_SERVING_HEADLESS_CALLER.run_llm_serving_headless_test(
                    _OfflineOnlySubmitter(),
                    str(config),
                )

            invalid = json.loads(config.read_text(encoding="utf-8"))
            invalid["concurrency"] = 257
            config.write_text(json.dumps(invalid), encoding="utf-8")
            with self.assertRaisesRegex(
                RuntimeError, "between 1 and 256"
            ):
                bmt.AI_BMT_LLM_SERVING_HEADLESS_CALLER.run_llm_serving_headless_test(
                    _OfflineOnlySubmitter(),
                    str(config),
                )

    def test_accuracy_response_contract(self):
        valid = {
            "schema_version": "ai-bmt.llm-serving.accuracy-result.v1",
            "sample_count": 2,
            "request_ids": [9, 4],
            "metrics": {"rouge1": 75.0, "rougeLsum": 70.0},
        }
        metrics = (
            bmt.AI_BMT_LLM_SERVING_HEADLESS_CALLER
            .validate_accuracy_response_json(json.dumps(valid), [4, 9])
        )
        self.assertEqual(metrics["rouge1"], 75.0)

        invalid = {
            **valid,
            "metrics": {"rouge1": 101.0},
        }
        with self.assertRaisesRegex(
            RuntimeError, "finite percentages"
        ):
            bmt.AI_BMT_LLM_SERVING_HEADLESS_CALLER.validate_accuracy_response_json(
                json.dumps(invalid),
                [4, 9],
            )


if __name__ == "__main__":
    unittest.main()
