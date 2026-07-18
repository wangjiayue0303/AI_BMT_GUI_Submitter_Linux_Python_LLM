import http.client
import json
import socket
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit


BLOCK_TEST_DIR = Path(__file__).resolve().parent.parent
if str(BLOCK_TEST_DIR) not in sys.path:
    sys.path.insert(0, str(BLOCK_TEST_DIR))

from Block_Test_Manager import bmt


class LLMOfflineHTTPBlockTest(bmt.AI_BMT_LLM_Serving_Interface):
    _CONNECT_TIMEOUT_SECONDS = 10.0
    _MODEL_INFO_TIMEOUT_SECONDS = 10.0
    _READ_TIMEOUT_SECONDS = 7200.0
    _RETRY_DELAY_SECONDS = 1.0

    def __init__(self):
        super().__init__()
        self.model_path = None

    def initialize(self, model_path):
        if not isinstance(model_path, str) or not model_path.strip():
            raise ValueError("model_path must be a non-empty string")
        self.model_path = model_path

    def validateLLMServingBackend(self, backend_config):
        if self.model_path is None:
            raise RuntimeError("initialize(model_path) must be called before backend validation")
        self._validate_backend_model(backend_config.apiServer)

    def inferLLMServing(self, backend_config, requests):
        if self.model_path is None:
            raise RuntimeError("initialize(model_path) must be called before inferLLMServing")
        payload = self._build_payload(backend_config, requests)
        response = self._post_completions(backend_config, payload)
        return self._parse_response(requests, response)

    def inferLLMServingRequest(self, backend_config, request, observer):
        if self.model_path is None:
            raise RuntimeError("initialize(model_path) must be called before inferLLMServingRequest")
        if observer is None:
            raise RuntimeError("inferLLMServingRequest requires a stream observer")
        payload = self._build_streaming_payload(backend_config, request)
        usage = self._post_streaming_completion(backend_config, payload, observer)
        result = bmt.LLMServingRequestUsage()
        result.promptTokens = self._usage_count(usage, "prompt_tokens")
        result.completionTokens = self._usage_count(usage, "completion_tokens")
        result.totalTokens = self._usage_count(usage, "total_tokens")
        if result.totalTokens != result.promptTokens + result.completionTokens:
            raise RuntimeError("usage.total_tokens must equal prompt_tokens + completion_tokens")
        return result

    def _build_payload(self, backend_config, requests):
        return {
            "model": self.model_path,
            "prompt": [request.prompt for request in requests],
            "min_tokens": backend_config.minTokens,
            "max_tokens": backend_config.maxTokens,
            "temperature": backend_config.temperature,
            "top_k": backend_config.topK,
        }

    def _build_streaming_payload(self, backend_config, request):
        return {
            "model": self.model_path,
            "prompt": request.prompt,
            "min_tokens": backend_config.minTokens,
            "max_tokens": backend_config.maxTokens,
            "temperature": backend_config.temperature,
            "top_k": backend_config.topK,
            "stream": True,
            "stream_options": {
                "include_usage": True,
            },
        }

    @staticmethod
    def _endpoint(api_server, resource="completions"):
        parsed = urlsplit(api_server)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise RuntimeError("apiServer must be a valid HTTP or HTTPS URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise RuntimeError("apiServer must not contain credentials, a query, or a fragment")
        path = parsed.path.rstrip("/") + "/" + resource
        return parsed, path

    def _connection(self, parsed):
        connection_type = (
            http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        )
        return connection_type(
            parsed.hostname,
            parsed.port,
            timeout=self._CONNECT_TIMEOUT_SECONDS,
        )

    def _validate_backend_model(self, api_server):
        parsed, endpoint = self._endpoint(api_server, "models")
        connection = self._connection(parsed)
        try:
            connection.request("GET", endpoint, headers={"Accept": "application/json"})
            if connection.sock is not None:
                connection.sock.settimeout(self._MODEL_INFO_TIMEOUT_SECONDS)
            response = connection.getresponse()
            response_body = response.read()

            if response.status in {404, 405}:
                return
            if response.status != 200:
                detail = response_body.decode("utf-8", errors="replace")[:2000]
                raise RuntimeError(
                    f"Model information request failed with status {response.status}: {detail}"
                )

            try:
                model_response = json.loads(response_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise RuntimeError("Model information response is not valid UTF-8 JSON") from error

            model_data = model_response.get("data") if isinstance(model_response, dict) else None
            if not isinstance(model_data, list):
                raise RuntimeError("Model information response.data must be a list")

            model_ids = []
            for model in model_data:
                if not isinstance(model, dict) or not isinstance(model.get("id"), str):
                    raise RuntimeError("Every model information entry must contain a string id")
                model_ids.append(model["id"])

            if self.model_path not in model_ids:
                available = ", ".join(model_ids) if model_ids else "<none>"
                raise RuntimeError(
                    f"Configured model '{self.model_path}' is not advertised by the backend; "
                    f"available models: {available}"
                )
        except RuntimeError:
            raise
        except (socket.timeout, TimeoutError, ConnectionError, OSError, http.client.HTTPException) as error:
            raise RuntimeError("Failed to query backend model information") from error
        finally:
            connection.close()

    def _post_completions(self, backend_config, payload):
        parsed, endpoint = self._endpoint(backend_config.apiServer)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        attempts = int(backend_config.maxRetries)
        last_error = None

        for attempt in range(1, attempts + 1):
            connection = self._connection(parsed)
            try:
                connection.request("POST", endpoint, body=body, headers=headers)
                if connection.sock is not None:
                    connection.sock.settimeout(self._READ_TIMEOUT_SECONDS)
                response = connection.getresponse()
                response_body = response.read()

                if response.status == 200:
                    try:
                        decoded = response_body.decode("utf-8")
                        parsed_response = json.loads(decoded)
                    except (UnicodeDecodeError, json.JSONDecodeError) as error:
                        raise RuntimeError("HTTP 200 response is not valid UTF-8 JSON") from error
                    if not isinstance(parsed_response, dict):
                        raise RuntimeError("HTTP 200 JSON response must be an object")
                    return parsed_response

                detail = response_body.decode("utf-8", errors="replace")[:2000]
                transient = response.status in {408, 429} or 500 <= response.status < 600
                message = f"HTTP request failed with status {response.status}: {detail}"
                if not transient:
                    raise RuntimeError(message)
                last_error = RuntimeError(message)
            except RuntimeError:
                raise
            except (socket.timeout, TimeoutError, ConnectionError, OSError, http.client.HTTPException) as error:
                last_error = error
            finally:
                connection.close()

            if attempt < attempts:
                time.sleep(self._RETRY_DELAY_SECONDS)

        raise RuntimeError(f"HTTP request failed after {attempts} total attempts") from last_error

    @staticmethod
    def _iter_sse_data(response):
        data_lines = []
        while True:
            raw_line = response.readline(1024 * 1024 + 1)
            if len(raw_line) > 1024 * 1024:
                raise RuntimeError("SSE line exceeds the 1 MiB safety limit")
            if not raw_line:
                if data_lines:
                    yield "\n".join(data_lines)
                return
            try:
                line = raw_line.decode("utf-8").rstrip("\r\n")
            except UnicodeDecodeError as error:
                raise RuntimeError("Streaming response is not valid UTF-8") from error

            if not line:
                if data_lines:
                    yield "\n".join(data_lines)
                    data_lines = []
                continue
            if line.startswith(":"):
                continue
            field, separator, value = line.partition(":")
            if field != "data":
                continue
            if separator and value.startswith(" "):
                value = value[1:]
            data_lines.append(value)

    def _post_streaming_completion(self, backend_config, payload, observer):
        parsed, endpoint = self._endpoint(backend_config.apiServer)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        attempts = int(backend_config.maxRetries)
        last_error = None

        for attempt in range(1, attempts + 1):
            connection = self._connection(parsed)
            emitted_text = False
            try:
                connection.request("POST", endpoint, body=body, headers=headers)
                if connection.sock is not None:
                    connection.sock.settimeout(self._READ_TIMEOUT_SECONDS)
                response = connection.getresponse()

                if response.status != 200:
                    detail = response.read(2000).decode("utf-8", errors="replace")
                    transient = response.status in {408, 429} or 500 <= response.status < 600
                    message = f"HTTP streaming request failed with status {response.status}: {detail}"
                    if not transient:
                        raise RuntimeError(message)
                    last_error = RuntimeError(message)
                else:
                    usage = None
                    done_received = False
                    for event_data in self._iter_sse_data(response):
                        if event_data == "[DONE]":
                            done_received = True
                            break
                        try:
                            event = json.loads(event_data)
                        except json.JSONDecodeError as error:
                            raise RuntimeError("SSE data record is not valid JSON") from error
                        if not isinstance(event, dict):
                            raise RuntimeError("SSE JSON record must be an object")

                        event_usage = event.get("usage")
                        if event_usage is not None:
                            if not isinstance(event_usage, dict):
                                raise RuntimeError("streaming usage must be an object")
                            if usage is not None and usage != event_usage:
                                raise RuntimeError("streaming response contains inconsistent usage records")
                            usage = event_usage

                        choices = event.get("choices", [])
                        if not isinstance(choices, list):
                            raise RuntimeError("streaming choices must be a list")
                        if len(choices) > 1:
                            raise RuntimeError("streaming response must contain at most one choice")
                        if choices:
                            choice = choices[0]
                            if not isinstance(choice, dict) or not isinstance(choice.get("text"), str):
                                raise RuntimeError("streaming choice must contain a string text field")
                            delta = choice["text"]
                            if delta:
                                observer.onTextDelta(delta)
                                emitted_text = True

                    if not done_received:
                        raise RuntimeError("streaming response ended without a [DONE] record")
                    if usage is None:
                        raise RuntimeError("streaming response is missing final usage")
                    return usage
            except RuntimeError:
                raise
            except (socket.timeout, TimeoutError, ConnectionError, OSError, http.client.HTTPException) as error:
                if emitted_text:
                    raise RuntimeError(
                        "Streaming request failed after emitting text; retry would duplicate output"
                    ) from error
                last_error = error
            finally:
                connection.close()

            if attempt < attempts:
                time.sleep(self._RETRY_DELAY_SECONDS)

        raise RuntimeError(
            f"HTTP streaming request failed after {attempts} total attempts"
        ) from last_error

    @staticmethod
    def _usage_count(usage, key):
        value = usage.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise RuntimeError(f"usage.{key} must be a non-negative integer")
        return value

    def _parse_response(self, requests, response):
        choices = response.get("choices")
        if not isinstance(choices, list):
            raise RuntimeError("response.choices must be a list")
        if len(choices) != len(requests):
            raise RuntimeError("response choice count does not match request count")

        outputs = []
        for request, choice in zip(requests, choices):
            if not isinstance(choice, dict) or not isinstance(choice.get("text"), str):
                raise RuntimeError("every response choice must contain a string text field")
            output = bmt.LLMServingOutput()
            output.id = request.id
            output.generatedText = choice["text"]
            outputs.append(output)

        usage = response.get("usage")
        if not isinstance(usage, dict):
            raise RuntimeError("response.usage must be an object")
        prompt_tokens = self._usage_count(usage, "prompt_tokens")
        completion_tokens = self._usage_count(usage, "completion_tokens")
        total_tokens = self._usage_count(usage, "total_tokens")
        if total_tokens != prompt_tokens + completion_tokens:
            raise RuntimeError("usage.total_tokens must equal prompt_tokens + completion_tokens")

        result = bmt.LLMServingBatchResult()
        result.outputs = outputs
        result.promptTokens = prompt_tokens
        result.completionTokens = completion_tokens
        result.totalTokens = total_tokens
        return result
