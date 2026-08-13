"""AI-BMT LLM Serving GUI example.

The built-in C++ interface implements OpenAI Text Completions-compatible
HTTP and SSE transport. Scenario scheduling, timing, metrics, dataset loading,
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

    def inferLLMServing(self, backend_config, requests):
        """Return an ``bmt.LLMServingBatchResult`` for offline serving.

        Build one ``bmt.LLMServingOutput`` for every input request:

        * ``output.id`` must equal the matching ``request.id``. AI-BMT uses
          this stable ID, rather than list position, to associate a completion
          with its dataset record.
        * ``output.generatedText`` is only the generated completion. Do not
          include ``request.prompt`` and do not return tokens or logits.

        Set ``result.outputs`` to the complete Python list (instead of calling
        ``result.outputs.append``), then set aggregate ``promptTokens``,
        ``completionTokens``, and ``totalTokens`` for the whole batch.
        ``totalTokens`` must be their sum.
        """
        raise NotImplementedError(
            "Call the vendor batch API and return LLMServingBatchResult"
        )

    def inferLLMServingRequest(self, backend_config, request, observer):
        """Stream text through ``observer`` and return token usage.

        ``observer`` belongs to the AI-BMT scenario engine. Call
        ``observer.onTextDelta(delta)`` once for every non-empty text fragment
        received from the vendor's streaming API. Its first non-empty call is
        the benchmark's TTFT event; the core collects all deltas and completes
        the observer after this method returns. Do not finalize it here.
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


class OpenAI_Completions_With_Telemetry(
    bmt.AI_BMT_OpenAI_Completions_Interface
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


def create_openai_completions_interface(telemetry_meter=None):
    # Use LLM_Serving_Implementation instead only for a non-standard serving API.
    return OpenAI_Completions_With_Telemetry(telemetry_meter)


def main():
    ExecuteGUI(create_openai_completions_interface())


if __name__ == "__main__":
    main()
