"""Headless extension template for a non-OpenAI-compatible LLM backend."""

try:
    from .bmt_runtime import bmt
except ImportError:
    from bmt_runtime import bmt


class CustomLLMServingBackend(bmt.AI_BMT_LLM_Serving_Interface):
    """Implement only the vendor-specific inference boundary.

    AI-BMT continues to own dataset loading, scheduling, timestamps, metrics,
    result validation, and artifact writing.
    """

    def initialize(self, model_path):
        self.model_path = model_path
        # Load or connect to the vendor runtime here.

    def validateLLMServingBackend(self, backend_config):
        # Validate capabilities without running the measured workload.
        del backend_config

    def inferLLMServing(self, backend_config, requests):
        """Return one LLMServingOutput per request plus aggregate token usage."""
        raise NotImplementedError(
            "Call the vendor batch API and return LLMServingBatchResult"
        )

    def inferLLMServingRequest(self, backend_config, request, observer):
        """Report text deltas to observer and return per-request token usage."""
        raise NotImplementedError(
            "Call the vendor streaming API and return LLMServingRequestUsage"
        )


def run(config_path):
    """Run a completed custom backend implementation headlessly."""
    return bmt.AI_BMT_LLM_SERVING_HEADLESS_CALLER.run_llm_serving_headless_test(
        CustomLLMServingBackend(),
        str(config_path),
    )
