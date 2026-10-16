"""Local Hugging Face implementation of the AI-BMT LLM Serving API.

This is a reference implementation for a non-HTTP serving backend. Run it
like the other GUI submitter examples after installing ``torch`` and
``transformers``. AI-BMT owns request scheduling, timing, and metrics; this
file owns only model loading and generation.
"""

import json
import os
import threading
from queue import Empty

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

from GUI_Mananger import ExecuteGUI, bmt


def _request_params(backend_config):
    """The request params file (llm_serving/request_params.json by default) as a
    dict, without the fields the benchmark sets."""
    return json.loads(backend_config.requestParamsJson) if backend_config.requestParamsJson else {}


class _StopWhenCancelled(StoppingCriteria):
    """Ends generate() early once the user presses Stop in AI-BMT."""

    def __init__(self, observer):
        super().__init__()
        self.observer = observer

    def __call__(self, input_ids, scores, **kwargs):
        return self.observer.isCancelled()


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

    def inferLLMServingRequest(self, backend_config, request, observer):
        """Run one chat request and forward every generated fragment to AI-BMT.

        ``observer`` is created by the benchmark core. Calling
        ``onTextDelta`` with the first non-empty fragment records TTFT; later
        fragments measure inter-token latency and reconstruct the completion.
        Never finalize the observer: that is owned by the benchmark core.
        """
        # This example loads a text-only causal LM. Answering MMVP questions
        # without looking at the image would give meaningless scores.
        if any(message.images for message in request.messages):
            raise RuntimeError(
                "This example runs a text-only model and does not support image inputs "
                "(MMVP / include_mmvp). Use a vision-language backend instead.")
        inputs = self._tokenize_chat(backend_config, request.messages)
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            # Poll rather than waiting forever if the generation thread fails.
            timeout=1.0,
        )
        generation = self._generation_kwargs(backend_config, request, inputs)
        generation["streamer"] = streamer
        # Poll observer.isCancelled() so Stop does not wait for the whole reply.
        generation["stopping_criteria"] = StoppingCriteriaList([_StopWhenCancelled(observer)])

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
        if observer.isCancelled():
            raise RuntimeError("LLM Serving request was cancelled.")

        usage = bmt.LLMServingRequestUsage()
        usage.promptTokens = int(inputs["input_ids"].shape[-1])
        usage.completionTokens = self._token_count(completion_text)
        usage.totalTokens = usage.promptTokens + usage.completionTokens
        return usage

    def _tokenize_chat(self, backend_config, messages):
        """Apply the model's chat template, like an OpenAI-compatible server."""
        template_kwargs = _request_params(backend_config).get("chat_template_kwargs") or {}
        text = self.tokenizer.apply_chat_template(
            [{"role": message.role, "content": message.content} for message in messages],
            add_generation_prompt=True,
            tokenize=False,
            **template_kwargs,
        )
        # The rendered template already contains any BOS token.
        return self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(
            self.device
        )

    def _generation_kwargs(self, backend_config, request, inputs):
        max_tokens = (
            request.maxTokens if request.maxTokens is not None else backend_config.maxTokens
        )
        kwargs = {
            **inputs,
            "max_new_tokens": max_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        # ignore_eos / min_tokens: generate exactly max_tokens tokens, like
        # vLLM / SGLang do for performance runs.
        if backend_config.sendIgnoreEos or backend_config.sendMinTokens:
            kwargs["min_new_tokens"] = max_tokens
        # Sampling settings from the request params file; temperature 0 (the
        # default) is greedy decoding.
        params = _request_params(backend_config)
        temperature = params.get("temperature", 0.0)
        if temperature > 0:
            kwargs.update({"do_sample": True, "temperature": temperature})
            for name in ("top_k", "top_p", "repetition_penalty"):
                if params.get(name) is not None and not (name == "top_k" and params[name] < 1):
                    kwargs[name] = params[name]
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

def create_huggingface_interface(device=None, telemetry_meter=None):
    """device: e.g. "cuda:0" or "cpu"; None uses CUDA when available."""
    return HuggingFaceLocalServing_With_Telemetry(device=device, telemetry_meter=telemetry_meter)

def main():
    ExecuteGUI(HuggingFaceLocalServing_With_Telemetry())


if __name__ == "__main__":
    main()
