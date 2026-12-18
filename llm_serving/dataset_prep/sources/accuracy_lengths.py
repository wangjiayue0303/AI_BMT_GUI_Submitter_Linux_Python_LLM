"""Prompt lengths of the accuracy questions for one tokenizer (accuracy_lengths.<tag>.json).

Rules: docs/step8/max_sequence_length_plan.md, Section 4.

The C++ core filters an accuracy question when
    prompt_tokens + max_tokens(task) > max_sequence_length
so prompt_tokens must be the length of the prompt the engine receives: the
user message composed exactly as the core does, rendered with the chat
template (generation prompt included), and for MMVP the image tokens too.
"""

from datetime import datetime, timezone
from pathlib import Path

from . import tokenizer_utils

# Must equal the "chat_template_kwargs" of llm_serving/request_params.json; the
# core rejects a lengths file whose meta differs from the run's request params.
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}
MMVP_COUNTER = "hf_processor"


def compose_user_message(record):
    """composeLLMServingUserMessage() in llm_serving_request_builder.cpp."""
    instruction = record.get("additional_instruction", "")
    if not instruction:
        return record["content"]
    return instruction + "\n\n" + record["content"]


def text_prompt_tokens(tokenizer, record):
    return tokenizer_utils.prompt_tokens(tokenizer, [{"role": "user", "content": compose_user_message(record)}])


def load_image_processor(name_or_path):
    """The model's HF processor when it handles images, else None (text-only model)."""
    from transformers import AutoProcessor

    try:
        processor = AutoProcessor.from_pretrained(name_or_path)
    except ImportError as error:
        # A vision-language processor whose dependencies are missing (e.g. Qwen3-VL
        # needs torch and torchvision): do not mistake the model for a text-only one.
        raise SystemExit(
            f"{name_or_path}: its Hugging Face processor needs packages that are not installed "
            f"(MMVP image tokens). Install torch and torchvision (see requirements.txt), "
            f"or prepare without the MMVP download.\n  {str(error).strip().splitlines()[0]}"
        ) from error
    except Exception:  # noqa: BLE001 - text-only models often have no processor at all
        return None
    return processor if getattr(processor, "image_processor", None) is not None else None


def image_prompt_tokens(processor, record, dataset_dir):
    """Image and text tokens of one MMVP request, as the HF processor counts them.

    The core sends the images first, then the text (ai_bmt_openai_chat_completions_interface.cpp).
    """
    from PIL import Image

    images = [Image.open(Path(dataset_dir) / path).convert("RGB") for path in record["images"]]
    content = [{"type": "image"} for _ in images]
    content.append({"type": "text", "text": compose_user_message(record)})
    text = processor.apply_chat_template([{"role": "user", "content": content}],
                                         add_generation_prompt=True, tokenize=False, **CHAT_TEMPLATE_KWARGS)
    return len(processor(text=[text], images=images)["input_ids"][0])


def build(records_by_task, tokenizer, tokenizer_id, processor=None, dataset_dir=None):
    """The lengths document for one tokenizer.

    records_by_task: {task: [accuracy records]} in file order. MMVP records are
    counted only when an image processor is given; without one, mmvp is left out.
    """
    prompt_tokens = {}
    for task, records in records_by_task.items():
        if task == "mmvp":
            if processor is None:
                continue
            prompt_tokens[task] = {str(r["id"]): image_prompt_tokens(processor, r, dataset_dir) for r in records}
        else:
            prompt_tokens[task] = {str(r["id"]): text_prompt_tokens(tokenizer, r) for r in records}
    return {
        "meta": {
            "tokenizer_id": tokenizer_id,
            "chat_template_kwargs": dict(CHAT_TEMPLATE_KWARGS),
            "mmvp_counter": MMVP_COUNTER if "mmvp" in prompt_tokens else None,
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "prompt_tokens": prompt_tokens,
    }
