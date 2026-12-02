from __future__ import annotations

import inspect

from thaana_ocr.ocr.gemma4 import _dtype_kwargs, apply_image_token_budget, load_multimodal_class


_VISION_AUDIO_PARTS = {
    "vision_tower",
    "vision_model",
    "visual",
    "image_tower",
    "embed_vision",
    "multi_modal_projector",
    "audio_tower",
    "audio_model",
    "embed_audio",
    "audio_embed",
}
# PEFT fullmatches this against the whole module path. A bare "vision_tower"
# never matches "model.vision_tower....q_proj", so those Gemma4ClippableLinear
# wrappers were selected alongside the language linears and LoRA refused them.
_VISION_EXCLUDE = (
    r"(?:.*\.)?(?:vision_tower|vision_model|visual|image_tower|embed_vision|"
    r"multi_modal_projector|audio_tower|audio_model|embed_audio|audio_embed)(?:\..*)?"
)


def is_vision_or_audio(parameter_name: str) -> bool:
    parts = parameter_name.lower().replace("-", "_").split(".")
    return any(part in _VISION_AUDIO_PARTS or part.startswith("vision") or part.startswith("audio") for part in parts)


def freeze_vision_and_audio(model) -> list[str]:
    frozen = []
    for name, parameter in model.named_parameters():
        if is_vision_or_audio(name):
            parameter.requires_grad = False
            frozen.append(name)
    return frozen


def load_processor(model_name: str, max_image_tokens: int):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model_name)
    apply_image_token_budget(processor, max_image_tokens)
    return processor


def load_qlora_model(config: dict):
    """Load Gemma 4 in NF4 and attach language-only LoRA. Requires CUDA."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError(
            "QLoRA requires CUDA. Sync env/train on the Linux NVIDIA server and rerun. "
            "See TRAINING_SETUP.md."
        )

    model_cfg = config["model"]
    compute_dtype = getattr(torch, str(model_cfg.get("compute_dtype", "bfloat16")))
    quantization = BitsAndBytesConfig(
        load_in_4bit=bool(model_cfg.get("load_in_4bit", True)),
        bnb_4bit_quant_type=str(model_cfg.get("quantization", "nf4")),
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    model_class = load_multimodal_class()
    model = model_class.from_pretrained(
        model_cfg["name"],
        device_map="auto",
        quantization_config=quantization,
        **_dtype_kwargs(model_class, compute_dtype),
    )
    checkpointing = bool(config["training"].get("gradient_checkpointing", False))
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=checkpointing,
    )
    freeze = bool(model_cfg.get("freeze_vision_encoder", True))
    if freeze:
        freeze_vision_and_audio(model)
    model = get_peft_model(model, _lora_config(config["lora"], exclude_vision=freeze))
    if freeze:
        freeze_vision_and_audio(model)
    if checkpointing:
        model.config.use_cache = False
    return model


def _lora_config(lora_section: dict, exclude_vision: bool):
    from peft import LoraConfig

    kwargs = {
        "r": int(lora_section["rank"]),
        "lora_alpha": int(lora_section["alpha"]),
        "lora_dropout": float(lora_section["dropout"]),
        "target_modules": list(lora_section["target_modules"]),
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    if exclude_vision and "exclude_modules" in inspect.signature(LoraConfig.__init__).parameters:
        kwargs["exclude_modules"] = _VISION_EXCLUDE
    return LoraConfig(**kwargs)
