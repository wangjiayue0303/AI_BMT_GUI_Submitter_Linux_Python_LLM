"""AI-BMT LLM Serving GUI example.

The built-in C++ interface implements OpenAI-compatible
/v1/chat/completions HTTP and SSE transport. Scenario scheduling, timing, metrics, dataset loading,
and result artifacts remain owned by the AI-BMT C++ benchmark core.
"""

from GUI_Mananger import ExecuteGUI, bmt
from llm_serving_telemetry import FuriosaTelemetryMeter, NvidiaGPUTelemetryMeter


class LLM_Serving_Implementation(bmt.AI_BMT_LLM_Serving_Interface):
    """Template for a non-standard NPU serving runtime.

    Keep request scheduling and timestamps in AI-BMT. Implement only the
    vendor API boundary represented by these callbacks.
    """

    def __init__(self, telemetry_meter=None):
        super().__init__()
        self.telemetry_meter = telemetry_meter

    def initialize(self, model_path):
        """Load the model path selected in the AI-BMT configuration."""
        self.model_path = model_path

    def validateLLMServingBackend(self, backend_config):
        # Validate vendor/backend capabilities without running the workload.
        del backend_config

    def inferLLMServingRequest(self, backend_config, request, observer):
        """Stream text through ``observer`` and return token usage.

        ``request.messages`` is a list of ``bmt.LLMServingMessage`` with
        ``role``, ``content`` and ``images`` (absolute image paths, set for
        MMVP with ``include_mmvp``; read the files yourself, like the
        ``image_path`` of the CV tasks; empty for text): send it to the vendor's chat API, which
        applies the model's chat template. Use ``request.maxTokens`` when it is
        not ``None``, otherwise ``backend_config.maxTokens``. If the vendor
        template supports it, honor ``backend_config.chatTemplateKwargsJson``
        (JSON text, empty when disabled), which defaults to
        ``{"enable_thinking":false}``.

        ``observer`` belongs to the AI-BMT scenario engine. Call
        ``observer.onTextDelta(delta)`` once for every non-empty text fragment
        received from the vendor's streaming API. Its first non-empty call is
        the benchmark's TTFT event; the core collects all deltas and completes
        the observer after this method returns. Do not finalize it here.

        Poll ``observer.isCancelled()`` while the request runs (for example
        once per streamed fragment) and stop early when it becomes ``True``:
        the user pressed Stop and the result will be discarded.
        """
        raise NotImplementedError(
            "Call the vendor streaming API and return LLMServingRequestUsage"
        )

    def measureLLMServingTelemetry(self):
        if self.telemetry_meter is None:
            return []
        return self.telemetry_meter.measure()

    def closeLLMServingTelemetry(self):
        if self.telemetry_meter is not None:
            self.telemetry_meter.close()


def create_furiosa_telemetry_meter(device_ids=None):
    return FuriosaTelemetryMeter(bmt.LLMServingDeviceTelemetry, device_ids)


def create_nvidia_telemetry_meter(device_ids=None):
    return NvidiaGPUTelemetryMeter(bmt.LLMServingDeviceTelemetry, device_ids)


class OpenAI_Chat_Completions_With_Telemetry(
    bmt.AI_BMT_OpenAI_Chat_Completions_Interface
):
    """Reuse the built-in C++ HTTP backend and override only device telemetry."""

    def __init__(self, telemetry_meter=None):
        super().__init__()
        self.telemetry_meter = telemetry_meter

    def measureLLMServingTelemetry(self):
        if self.telemetry_meter is None:
            return []
        return self.telemetry_meter.measure()

    def closeLLMServingTelemetry(self):
        if self.telemetry_meter is not None:
            self.telemetry_meter.close()


def create_openai_chat_completions_interface(telemetry_meter=None):
    # Use LLM_Serving_Implementation instead only for a non-standard serving API.
    return OpenAI_Chat_Completions_With_Telemetry(telemetry_meter)


def main():
    ExecuteGUI(create_openai_chat_completions_interface())


if __name__ == "__main__":
    main()
