from __future__ import annotations

from typing import Any


DEFAULT_PROMPT = """Read the visible document text faithfully.
Preserve Thaana characters in their original Unicode order. Do not reverse strings.
Do not translate or summarize. Preserve line and paragraph boundaries where possible.
Return only the recognized text."""


class Gemma4OCR:
    """
    Thin image-to-text adapter for Gemma 4.

    Transformers APIs for newly released multimodal models can change. This adapter
    deliberately keeps model loading isolated so it can be updated after validating
    the exact Gemma 4 model card and installed Transformers version.
    """

    def __init__(
        self,
        model_id: str = "google/gemma-4-E4B-it",
        device_map: str = "auto",
        torch_dtype: Any = "auto",
        max_new_tokens: int = 2048,
    ):
        try:
            import torch
            from transformers import AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "Install the model/runtime dependencies from env/mac or env/train."
            ) from exc

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id)

        # Prefer the current multimodal image-text class if present; fall back only
        # when the installed Transformers release exposes the generic class.
        model_class = None
        try:
            from transformers import AutoModelForImageTextToText
            model_class = AutoModelForImageTextToText
        except ImportError:
            try:
                from transformers import AutoModelForMultimodalLM
                model_class = AutoModelForMultimodalLM
            except ImportError as exc:
                raise RuntimeError(
                    "This Transformers version exposes neither "
                    "AutoModelForImageTextToText nor AutoModelForMultimodalLM. "
                    "Check the Gemma 4 model card and install a compatible release."
                ) from exc

        self.model = model_class.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            device_map=device_map,
        )
        self.max_new_tokens = max_new_tokens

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

        # Use the processor's chat template when supported by the model package.
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )

        # device_map='auto' may distribute modules. Move inputs to the model's
        # input-embedding device rather than assuming CUDA or MPS.
        try:
            input_device = self.model.get_input_embeddings().weight.device
            inputs = {k: v.to(input_device) if hasattr(v, "to") else v for k, v in inputs.items()}
        except Exception:
            pass

        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )

        input_length = inputs["input_ids"].shape[-1]
        generated = output[:, input_length:]
        return self.processor.batch_decode(
            generated, skip_special_tokens=True
        )[0].strip()
