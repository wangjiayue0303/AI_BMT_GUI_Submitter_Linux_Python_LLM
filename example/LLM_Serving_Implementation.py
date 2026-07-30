"""AI-BMT LLM Serving GUI example.

The built-in C++ interface implements OpenAI Text Completions-compatible
HTTP and SSE transport. Scenario scheduling, timing, metrics, dataset loading,
and result artifacts remain owned by the AI-BMT C++ benchmark core.
"""

from GUI_Mananger import ExecuteGUI, bmt


class VendorLLMServingImplementation(bmt.AI_BMT_LLM_Serving_Interface):
    """Template for a non-standard NPU serving runtime.

    Keep request scheduling and timestamps in AI-BMT. Implement only the
    vendor API boundary represented by these callbacks.
    """

    def initialize(self, model_path):
        self.model_path = model_path
        # Load or connect to the vendor runtime here.

    def validateLLMServingBackend(self, backend_config):
        # Validate vendor/backend capabilities without running the workload.
        del backend_config

    def inferLLMServing(self, backend_config, requests):
        """Return one LLMServingOutput per request and aggregate token usage."""
        raise NotImplementedError(
            "Call the vendor batch API and return LLMServingBatchResult"
        )

    def inferLLMServingRequest(self, backend_config, request, observer):
        """Stream text through observer and return LLMServingRequestUsage."""
        raise NotImplementedError(
            "Call the vendor streaming API and return LLMServingRequestUsage"
        )


def create_interface():
    # Replace this with VendorLLMServingImplementation() for a non-standard
    # NPU API after implementing the callbacks above.
    return bmt.AI_BMT_OpenAI_Completions_Interface()


def main():
    ExecuteGUI(create_interface())


if __name__ == "__main__":
    main()
