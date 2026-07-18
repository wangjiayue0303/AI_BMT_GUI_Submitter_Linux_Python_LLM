import json
import math
import sys
import tempfile
import threading
import time
import types
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock


HERE = Path(__file__).resolve().parent
BLOCK_TEST_DIR = HERE.parent
if str(BLOCK_TEST_DIR) not in sys.path:
    sys.path.insert(0, str(BLOCK_TEST_DIR))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from LLM_Offline_HTTP_BlockTest import LLMOfflineHTTPBlockTest, bmt
from local_rouge import _load_predictions, _load_references, evaluate_local_rouge


class _BackendState:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = 0
        self.maximum_active = 0
        self.posts = []
        self.starts = {}
        self.ends = {}
        self.fail_request_ids = set()
        self.first_delays = {}
        self.tail_delays = {}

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
    marker = prompt.rsplit("-", 1)[-1].strip()
    return int(marker)


def _handler(state):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, _format, *_args):
            return

        def do_GET(self):
            if self.path.endswith("/models"):
                payload = json.dumps({"data": [{"id": "test-model"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_error(404)

        def do_POST(self):
            content_length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(content_length).decode("utf-8"))
            prompt = body["prompt"]
            streaming = body.get("stream") is True
            state.begin(prompt if isinstance(prompt, str) else tuple(prompt), streaming)
            try:
                if streaming:
                    self._stream(prompt, body)
                else:
                    self._offline(prompt)
            finally:
                state.end(prompt if isinstance(prompt, str) else tuple(prompt))

        def _offline(self, prompts):
            if not isinstance(prompts, list):
                self.send_error(400)
                return
            choices = []
            for prompt in prompts:
                request_id = _request_id(prompt)
                choices.append({"text": f"answer-{request_id}"})
            usage = {
                "prompt_tokens": 3 * len(prompts),
                "completion_tokens": 2 * len(prompts),
                "total_tokens": 5 * len(prompts),
            }
            payload = json.dumps({"choices": choices, "usage": usage}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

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
                time.sleep(state.first_delays.get(request_id, 0.02))
                self._send_event({"choices": [{"text": "answer-"}]})
                time.sleep(state.tail_delays.get(request_id, 0.02))
                self._send_event({"choices": [{"text": str(request_id)}]})
                if request_id not in state.fail_request_ids:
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
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(state))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class _RetainingSubmitter(LLMOfflineHTTPBlockTest):
    def __init__(self):
        super().__init__()
        self.observers = []

    def inferLLMServingRequest(self, backend_config, request, observer):
        self.observers.append(observer)
        return super().inferLLMServingRequest(backend_config, request, observer)


class _OfflineOnlySubmitter(bmt.AI_BMT_LLM_Serving_Interface):
    def initialize(self, _model_path):
        return None

    def inferLLMServing(self, _backend_config, _requests):
        return bmt.LLMServingBatchResult()


class LLMStep4EndToEndTests(unittest.TestCase):
    def _write_dataset(self, path, ids, prefix="request"):
        with path.open("w", encoding="utf-8") as output:
            for request_id in ids:
                output.write(
                    json.dumps(
                        {
                            "id": request_id,
                            "system_prompt": "",
                            "question": f"{prefix}-{request_id}",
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
        concurrency=3,
        warmup=None,
        legacy_input_key=False,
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
            "prompt_template_path": str(template),
            "use_dataset_system_prompt": True,
            "system_prompt_override": None,
            "total_sample_count": sample_count,
            "batch_size": sample_count if scenario == "offline" else 1,
            "concurrency": 1 if scenario == "offline" else concurrency,
            "warmup_input_path": str(warmup) if warmup is not None else None,
            "http_backend": {
                "api_server": api_server,
                "max_retries": 1,
                "min_tokens": 1,
                "max_tokens": 8,
                "temperature": 0.0,
                "top_k": 1,
            },
            "output_json": str(output),
            "output_log": str(log),
        }
        config["dataset_path" if legacy_input_key else "input_path"] = str(dataset)
        config_path = directory / "config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        return config_path, output, log

    def test_concurrency_is_closed_loop_parallel_and_cpp_timed(self):
        state = _BackendState()
        state.first_delays = {0: 0.06, 1: 0.02, 2: 0.03, 3: 0.02, 4: 0.02, 5: 0.02, 100: 0.01}
        state.tail_delays = {0: 0.18, 1: 0.02, 2: 0.04, 3: 0.02, 4: 0.02, 5: 0.02, 100: 0.01}
        with tempfile.TemporaryDirectory(prefix="ai_bmt_step4_") as temp, _fake_backend(state) as api_server:
            directory = Path(temp)
            measured = directory / "measured.jsonl"
            warmup = directory / "warmup.jsonl"
            self._write_dataset(measured, range(6))
            self._write_dataset(warmup, [100], prefix="warmup")
            config, output, log = self._write_config(
                directory, api_server, measured, concurrency=3, warmup=warmup
            )
            submitter = _RetainingSubmitter()

            result_path = bmt.AI_BMT_LLM_SERVING_HEADLESS_CALLER.run_llm_serving_headless_test(
                submitter, str(config)
            )

            self.assertEqual(Path(result_path), output)
            artifact = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(artifact["status"], "passed")
            self.assertEqual(artifact["scenario"], "concurrency")
            self.assertEqual(artifact["maximum_observed_in_flight"], 3)
            self.assertEqual(state.maximum_active, 3)
            self.assertEqual(state.active, 0)
            self.assertEqual(len(state.posts), 7)
            self.assertEqual(sum(streaming for _, streaming in state.posts), 7)
            measured_prompts = [prompt for prompt, _ in state.posts if "request-" in prompt]
            self.assertCountEqual(measured_prompts, [f"request-{index}" for index in range(6)])
            self.assertEqual(
                [prompt for prompt, _ in state.posts if "warmup-" in prompt], ["warmup-100"]
            )

            # Request 1 finishes quickly and replenishes the third slot while request 0 is active.
            self.assertLess(state.starts["request-3"], state.ends["request-0"])
            self.assertLess(artifact["metrics"]["overall_duration_s"], 0.45)

            outputs = artifact["outputs"]
            self.assertEqual(len(outputs), 6)
            self.assertEqual([entry["completion_sequence"] for entry in outputs], list(range(6)))
            self.assertNotEqual([entry["request_id"] for entry in outputs], list(range(6)))
            for entry in outputs:
                request_id = entry["request_id"]
                self.assertEqual(entry["generated_text"], f"answer-{request_id}")
                self.assertEqual(entry["reference"], f"answer-{request_id}")
                self.assertEqual(entry["dataset_index"], request_id)
                self.assertEqual(entry["usage"], {
                    "prompt_tokens": 3,
                    "completion_tokens": 2,
                    "total_tokens": 5,
                })

            timings = artifact["request_timings"]
            self.assertEqual(len(timings), 6)
            for timing in timings:
                self.assertLessEqual(timing["dispatch_offset_ns"], timing["first_token_offset_ns"])
                self.assertLessEqual(timing["first_token_offset_ns"], timing["end_offset_ns"])
                # The server emits an empty metadata event immediately; it must not set TTFT.
                self.assertGreater(
                    timing["first_token_offset_ns"] - timing["dispatch_offset_ns"],
                    15_000_000,
                )

            metrics = artifact["metrics"]
            for name in (
                "latency_mean_ms", "latency_std_ms", "latency_median_ms",
                "latency_p90_ms", "latency_p95_ms", "latency_p99_ms",
                "ttft_mean_ms", "ttft_std_ms", "ttft_median_ms",
                "ttft_p90_ms", "ttft_p95_ms", "ttft_p99_ms",
                "estimated_itl_mean_ms", "estimated_itl_std_ms",
                "estimated_itl_median_ms", "estimated_itl_p90_ms",
                "estimated_itl_p95_ms", "estimated_itl_p99_ms",
                "total_tokens_per_second", "completion_tokens_per_second",
                "requests_per_second", "average_prompt_tokens",
                "average_completion_tokens", "request_span_duration_s",
            ):
                self.assertIn(name, metrics)
                self.assertTrue(math.isfinite(metrics[name]))
            self.assertEqual(metrics["prompt_tokens"], 18)
            self.assertEqual(metrics["completion_tokens"], 12)
            self.assertAlmostEqual(metrics["average_prompt_tokens"], 3.0)
            self.assertAlmostEqual(metrics["average_completion_tokens"], 2.0)
            self.assertIn("scenario=concurrency", log.read_text(encoding="utf-8"))

            # Submitter-visible usage has no timing fields, and retained observers are finalized.
            usage = bmt.LLMServingRequestUsage()
            with self.assertRaises(AttributeError):
                usage.dispatchOffsetNs = 0
            with self.assertRaisesRegex(RuntimeError, "after completion"):
                submitter.observers[0].onTextDelta("late")

            references = _load_references(measured, 6)
            predictions = _load_predictions(output)
            self.assertEqual(predictions, references)
            fake_metric = types.SimpleNamespace(
                compute=lambda **kwargs: {
                    "rouge1": [
                        1.0 if prediction == reference else 0.0
                        for prediction, reference in zip(
                            kwargs["predictions"], kwargs["references"]
                        )
                    ],
                    "rougeLsum": [
                        1.0 if prediction == reference else 0.0
                        for prediction, reference in zip(
                            kwargs["predictions"], kwargs["references"]
                        )
                    ],
                }
            )
            fake_evaluate = types.SimpleNamespace(load=lambda *_args, **_kwargs: fake_metric)
            fake_nltk = types.SimpleNamespace(sent_tokenize=lambda text: [text])
            with mock.patch.dict(
                sys.modules, {"evaluate": fake_evaluate, "nltk": fake_nltk}
            ):
                self.assertEqual(
                    evaluate_local_rouge(output, measured, 6),
                    {"rouge1": 100.0, "rougeLsum": 100.0},
                )
            accuracy_request = artifact["accuracy_request"]
            self.assertEqual(accuracy_request["schema_version"], "ai-bmt.llm-serving.accuracy.v1")
            self.assertEqual(accuracy_request["sample_count"], 6)

    def test_offline_remains_one_non_streaming_batch_without_warmup(self):
        state = _BackendState()
        with tempfile.TemporaryDirectory(prefix="ai_bmt_step4_offline_") as temp, _fake_backend(state) as api_server:
            directory = Path(temp)
            measured = directory / "measured.jsonl"
            self._write_dataset(measured, range(4))
            config, output, _log = self._write_config(
                directory,
                api_server,
                measured,
                scenario="offline",
                legacy_input_key=True,
            )
            config_data = json.loads(config.read_text(encoding="utf-8"))
            del config_data["warmup_input_path"]
            config.write_text(json.dumps(config_data), encoding="utf-8")

            bmt.AI_BMT_LLM_SERVING_HEADLESS_CALLER.run_llm_serving_headless_test(
                LLMOfflineHTTPBlockTest(), str(config)
            )

            artifact = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(artifact["status"], "passed")
            self.assertEqual(len(state.posts), 1)
            prompts, streaming = state.posts[0]
            self.assertFalse(streaming)
            self.assertEqual(prompts, tuple(f"request-{index}" for index in range(4)))
            self.assertEqual([entry["request_id"] for entry in artifact["outputs"]], list(range(4)))
            self.assertEqual(artifact["request_timings"], [])
            self.assertNotIn("latency_mean_ms", artifact["metrics"])

    def test_scenario_config_rules_and_default_streaming_callback_are_enforced(self):
        with tempfile.TemporaryDirectory(prefix="ai_bmt_step4_config_") as temp:
            directory = Path(temp)
            measured = directory / "measured.jsonl"
            warmup = directory / "warmup.jsonl"
            self._write_dataset(measured, range(2))
            self._write_dataset(warmup, [100], prefix="warmup")
            config, _output, _log = self._write_config(
                directory, "http://127.0.0.1:1/v1", measured, concurrency=2
            )
            valid = json.loads(config.read_text(encoding="utf-8"))

            invalid_cases = [
                ({**valid, "concurrency": 257}, "between 1 and 256"),
                ({**valid, "batch_size": 2}, "batch_size=1"),
                ({**valid, "scenario": "offline", "concurrency": 2, "batch_size": 2}, "concurrency=1"),
                ({**valid, "warmup_input_path": str(measured)}, "separate from input_path"),
                ({**valid, "warmup_input_path": str(directory / "missing.jsonl")}, "does not exist"),
            ]
            for index, (candidate, message) in enumerate(invalid_cases):
                candidate_path = directory / f"invalid-{index}.json"
                candidate_path.write_text(json.dumps(candidate), encoding="utf-8")
                with self.subTest(message=message):
                    with self.assertRaisesRegex(RuntimeError, message):
                        bmt.AI_BMT_LLM_SERVING_HEADLESS_CALLER.run_llm_serving_headless_test(
                            _OfflineOnlySubmitter(), str(candidate_path)
                        )

            with self.assertRaisesRegex(RuntimeError, "concurrency is not implemented"):
                bmt.AI_BMT_LLM_SERVING_HEADLESS_CALLER.run_llm_serving_headless_test(
                    _OfflineOnlySubmitter(), str(config)
                )

    def test_worker_error_joins_active_requests_and_writes_no_partial_success(self):
        state = _BackendState()
        state.fail_request_ids = {1}
        state.first_delays = {0: 0.03, 1: 0.01, 2: 0.02}
        state.tail_delays = {0: 0.16, 1: 0.01, 2: 0.08}
        with tempfile.TemporaryDirectory(prefix="ai_bmt_step4_failure_") as temp, _fake_backend(state) as api_server:
            directory = Path(temp)
            measured = directory / "measured.jsonl"
            self._write_dataset(measured, range(6))
            config, output, _log = self._write_config(
                directory, api_server, measured, concurrency=3
            )

            submitter = _RetainingSubmitter()
            with self.assertRaisesRegex(RuntimeError, "missing final usage"):
                bmt.AI_BMT_LLM_SERVING_HEADLESS_CALLER.run_llm_serving_headless_test(
                    submitter, str(config)
                )

            self.assertEqual(state.active, 0)
            self.assertGreaterEqual(len(submitter.observers), 3)
            for observer in submitter.observers:
                with self.assertRaisesRegex(RuntimeError, "after completion"):
                    observer.onTextDelta("late")
            artifact = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(artifact["status"], "failed")
            self.assertEqual(artifact["outputs"], [])
            self.assertEqual(artifact["request_timings"], [])

    def test_accuracy_response_contract_rejects_schema_count_ids_and_bad_metrics(self):
        valid = {
            "schema_version": "ai-bmt.llm-serving.accuracy-result.v1",
            "sample_count": 2,
            "request_ids": [9, 4],
            "metrics": {"rouge1": 75.0, "rougeLsum": 70.0},
        }
        metrics = bmt.AI_BMT_LLM_SERVING_HEADLESS_CALLER.validate_accuracy_response_json(
            json.dumps(valid), [4, 9]
        )
        self.assertEqual(metrics["rouge1"], 75.0)

        invalid_cases = [
            ({**valid, "schema_version": "v2"}, "Unsupported"),
            ({**valid, "sample_count": 1}, "sample count"),
            ({**valid, "request_ids": [4, 8]}, "request IDs"),
            ({**valid, "metrics": {"accuracy": 1.0}}, "unsupported metric"),
            ({**valid, "metrics": {"rouge1": 101.0}}, "finite percentages"),
        ]
        for response, message in invalid_cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(RuntimeError, message):
                    bmt.AI_BMT_LLM_SERVING_HEADLESS_CALLER.validate_accuracy_response_json(
                        json.dumps(response), [4, 9]
                    )


if __name__ == "__main__":
    unittest.main()
