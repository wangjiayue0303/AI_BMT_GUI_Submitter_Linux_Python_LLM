"""Local Hugging Face implementation of the AI-BMT LLM Serving API.

This is a reference implementation for a non-HTTP serving backend. Run it
like the other GUI submitter examples after installing ``torch`` and
``transformers``. AI-BMT owns request scheduling, timing, and metrics; this
file owns only model loading and generation.
"""

import os
import threading
from queue import Empty

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from GUI_Mananger import ExecuteGUI, bmt


class HuggingFaceLocalServing_With_Telemetry(bmt.AI_BMT_LLM_Serving_Interface):

    def __init__(self, device=None, telemetry_meter=None):
        super().__init__()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.tokenizer = None
        self.telemetry_meter = telemetry_meter

    def initialize(self, model_path):
        """Load the model path selected in the AI-BMT configuration."""
        token = os.environ.get("HF_TOKEN")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, token=token
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, trust_remote_code=True, token=token
        ).to(self.device)
        self.model.eval()
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def validateLLMServingBackend(self, backend_config):
        pass

    def inferLLMServing(self, backend_config, requests):
        """Offline mode: generate one completion for every supplied request."""
        result = bmt.LLMServingBatchResult()
        outputs = []
        for request in requests:
            text, prompt_tokens, completion_tokens = self._generate(
                backend_config, request.prompt
            )
            output = bmt.LLMServingOutput()
            output.id = request.id
            output.generatedText = text
            outputs.append(output)
            result.promptTokens += prompt_tokens
            result.completionTokens += completion_tokens
        # pybind exposes the vector as a Python value: assign the completed
        # list rather than mutating the temporary value from ``result.outputs``.
        result.outputs = outputs
        result.totalTokens = result.promptTokens + result.completionTokens
        return result

    def inferLLMServingRequest(self, backend_config, request, observer):
        """Concurrency mode: forward every generated fragment to AI-BMT.

        ``observer`` is created by the benchmark core. Calling
        ``onTextDelta`` with the first non-empty fragment records TTFT; later
        fragments measure inter-token latency and reconstruct the completion.
        Never finalize the observer: that is owned by the benchmark core.
        """
        inputs = self._tokenize(request.prompt)
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            # Poll rather than waiting forever if the generation thread fails.
            timeout=1.0,
        )
        generation = self._generation_kwargs(backend_config, inputs)
        generation["streamer"] = streamer

        worker_errors = []

        def generate_in_worker():
            try:
                self.model.generate(**generation)
            except BaseException as error:
                # ``generate`` normally calls streamer.end(). On failure it
                # may not, so wake the consumer and preserve the real error.
                worker_errors.append(error)
                streamer.end()

        worker = threading.Thread(target=generate_in_worker)
        worker.start()
        completion_text = ""
        while True:
            try:
                delta = next(streamer)
            except StopIteration:
                break
            except Empty:
                if worker_errors:
                    break
                if not worker.is_alive():
                    raise RuntimeError(
                        "Hugging Face generation worker stopped without ending the stream."
                    )
                continue
            if delta:  # Empty deltas must not start the TTFT clock.
                observer.onTextDelta(delta)
                completion_text += delta
        worker.join()
        if worker_errors:
            raise worker_errors[0]

        usage = bmt.LLMServingRequestUsage()
        usage.promptTokens = int(inputs["input_ids"].shape[-1])
        usage.completionTokens = self._token_count(completion_text)
        usage.totalTokens = usage.promptTokens + usage.completionTokens
        return usage

    def _generate(self, backend_config, prompt):
        inputs = self._tokenize(prompt)
        with torch.inference_mode():
            generated_ids = self.model.generate(
                **self._generation_kwargs(backend_config, inputs)
            )
        prompt_tokens = int(inputs["input_ids"].shape[-1])
        new_ids = generated_ids[0, prompt_tokens:]
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        return text, prompt_tokens, int(new_ids.numel())

    def _tokenize(self, prompt):
        return self.tokenizer(prompt, return_tensors="pt").to(self.device)

    def _generation_kwargs(self, backend_config, inputs):
        kwargs = {
            **inputs,
            "max_new_tokens": backend_config.maxTokens,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        # temperature=0 is the benchmark's deterministic greedy setting.
        if backend_config.temperature > 0:
            kwargs.update({"do_sample": True, "temperature": backend_config.temperature})
            if backend_config.topK > 0:
                kwargs["top_k"] = backend_config.topK
        else:
            kwargs["do_sample"] = False
        return kwargs

    def _token_count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False))
    def measureLLMServingTelemetry(self):
        if self.telemetry_meter is None:
            return []
        return self.telemetry_meter.measure()

    def closeLLMServingTelemetry(self):
        if self.telemetry_meter is not None:
            self.telemetry_meter.close()

def create_huggingface_interface(device="cpu", telemetry_meter=None):
    return HuggingFaceLocalServing_With_Telemetry(device=device, telemetry_meter=telemetry_meter)

def main():
    ExecuteGUI(HuggingFaceLocalServing_With_Telemetry())


if __name__ == "__main__":
    main()
