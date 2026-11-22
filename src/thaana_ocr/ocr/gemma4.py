from __future__ import annotations

import inspect
from typing import Any


DEFAULT_PROMPT = """Read the visible document text faithfully.
Preserve Thaana characters in their original Unicode order. Do not reverse strings.
Do not translate or summarize. Preserve line and paragraph boundaries where possible.
Return only the recognized text."""

# Gemma 4 visual token budgets from the model card. OCR uses the highest budget.
SUPPORTED_IMAGE_TOKEN_BUDGETS = (70, 140, 280, 560, 1120)
_IMAGE_TOKEN_ATTRIBUTES = ("max_image_tokens", "image_seq_length", "max_soft_tokens")


def apply_image_token_budget(processor, max_image_tokens: int) -> list[str]:
    """Set the visual token budget on attributes the installed processor actually exposes."""
    if max_image_tokens not in SUPPORTED_IMAGE_TOKEN_BUDGETS:
        allowed = ", ".join(str(value) for value in SUPPORTED_IMAGE_TOKEN_BUDGETS)
        raise ValueError(f"max_image_tokens must be one of {allowed}, got {max_image_tokens}")

    targets = [processor]
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is not None:
        targets.append(image_processor)

    applied: list[str] = []
    for target in targets:
        for name in _IMAGE_TOKEN_ATTRIBUTES:
            if not hasattr(target, name):
                continue
            try:
                setattr(target, name, max_image_tokens)
            except Exception:
                continue
            applied.append(f"{type(target).__name__}.{name}")
    return applied


def load_multimodal_class():
    """Prefer the Gemma 4 model-card class, then the older image-text auto class."""
    try:
        from transformers import AutoModelForMultimodalLM
        return AutoModelForMultimodalLM
    except ImportError:
        try:
            from transformers import AutoModelForImageTextToText
            return AutoModelForImageTextToText
        except ImportError as exc:
            raise RuntimeError(
                "This Transformers version exposes neither AutoModelForMultimodalLM "
                "nor AutoModelForImageTextToText. Install Transformers 5.24 or newer "
                "and check the Gemma 4 model card."
            ) from exc


class Gemma4OCR:
    """
    Image-to-text adapter for google/gemma-4-E4B-it.

    Loading follows the model card for Transformers 5.24: AutoModelForMultimodalLM,
    dtype, image content before text, and thinking disabled so the decode is the
    transcription.
    """

    def __init__(
        self,
        model_id: str = "google/gemma-4-E4B-it",
        device_map: str = "auto",
        torch_dtype: Any = "auto",
        max_new_tokens: int = 2048,
        max_image_tokens: int = 1120,
    ):
        try:
            import torch
            from transformers import AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "Install the model/runtime dependencies from env/mac or env/train."
            ) from exc

        self.torch = torch
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.max_image_tokens = max_image_tokens
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.image_token_budget_targets = apply_image_token_budget(
            self.processor, max_image_tokens
        )

        model_class = load_multimodal_class()
        self.model_class_name = model_class.__name__
        self.model = model_class.from_pretrained(
            model_id,
            device_map=device_map,
            **_dtype_kwargs(model_class, torch_dtype),
        )

    def recognize(self, image, prompt: str | None = None) -> str:
        from PIL import Image

        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL.Image.Image")

        user_prompt = prompt or DEFAULT_PROMPT
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": user_prompt},
            ],
        }]

        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        )
        if not isinstance(inputs, dict):
            inputs = dict(inputs)
        inputs = _move_to_input_device(self.model, inputs)

        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )

        input_length = inputs["input_ids"].shape[-1]
        generated = output[0][input_length:]
        decoded = self.processor.decode(generated, skip_special_tokens=False)
        text = _parsed_answer(self.processor, decoded, inputs["input_ids"])
        if not text:
            text = self.processor.decode(generated, skip_special_tokens=True)
        return text.strip()


def _dtype_kwargs(model_class, torch_dtype: Any) -> dict[str, Any]:
    parameters = inspect.signature(model_class.from_pretrained).parameters
    if "dtype" in parameters:
        return {"dtype": torch_dtype}
    return {"torch_dtype": torch_dtype}


def _move_to_input_device(model, inputs: dict) -> dict:
    try:
        device = model.get_input_embeddings().weight.device
    except Exception:
        device = getattr(model, "device", None)
    if device is None:
        return inputs
    moved = {}
    for key, value in inputs.items():
        moved[key] = value.to(device) if hasattr(value, "to") else value
    return moved


def _parsed_answer(processor, decoded: str, prefix) -> str:
    if not hasattr(processor, "parse_response"):
        return ""
    try:
        parsed = processor.parse_response(decoded, prefix=prefix)
    except Exception:
        return ""
    return _unwrap_parsed(parsed).strip()


def _unwrap_parsed(parsed) -> str:
    if parsed is None:
        return ""
    if isinstance(parsed, str):
        return parsed
    if isinstance(parsed, dict):
        if isinstance(parsed.get("text"), str):
            return parsed["text"]
        for key in ("content", "response", "answer"):
            if key in parsed:
                return _unwrap_parsed(parsed[key])
        return ""
    if isinstance(parsed, list):
        parts = [_unwrap_parsed(item) for item in parsed]
        return "".join(part for part in parts if part)
    for attr in ("text", "content", "response"):
        if hasattr(parsed, attr):
            return _unwrap_parsed(getattr(parsed, attr))
    return ""
