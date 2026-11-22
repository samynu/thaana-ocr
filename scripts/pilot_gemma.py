from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

from PIL import Image

from thaana_ocr.training.collator import AssistantMaskedCollator
from thaana_ocr.training.config import load_training_config
from thaana_ocr.training.model import is_vision_or_audio, load_processor, load_qlora_model
from thaana_ocr.training.samples import build_messages


def main():
    parser = argparse.ArgumentParser(
        description="Run one Gemma 4 forward and backward pass and write a checklist report."
    )
    parser.add_argument("--config", default="configs/training-l40s.yaml")
    parser.add_argument("--report", default="outputs/gemma-pilot.json")
    args = parser.parse_args()

    config = load_training_config(args.config)
    try:
        report = run_pilot(config)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    output = Path(args.report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}")
    if not report["image_tensor_keys"] or report["vision_parameters_still_trainable"]:
        raise SystemExit("Pilot checklist failed. See the report.")
    if report["assistant_tokens"] == 0 or report["masked_prompt_tokens"] == 0:
        raise SystemExit("Assistant mask does not separate the prompt from the answer.")


def run_pilot(config: dict) -> dict:
    import torch
    import transformers

    model = load_qlora_model(config)
    processor = load_processor(config["model"]["name"], config["model"]["max_image_tokens"])
    image = Image.new("RGB", (64, 64), color=(255, 255, 255))
    record = {
        "image": "synthetic.png",
        "document_id": "pilot",
        "direction": "rtl",
        "blocks": [{
            "id": "b1",
            "type": "heading",
            "bbox": [0.1, 0.1, 0.9, 0.3],
            "reading_order": 0,
            "text": "ދިވެހި ބަސް",
        }],
        "tables": [],
    }
    batch = AssistantMaskedCollator(processor)([build_messages(record, image)])
    labels = batch["labels"]
    assistant_tokens = int((labels != -100).sum())
    masked_prompt_tokens = int((labels == -100).sum())
    if assistant_tokens == 0 or masked_prompt_tokens == 0:
        raise RuntimeError("Assistant mask does not separate the prompt from the answer.")

    image_keys = [
        key for key, value in batch.items()
        if key not in {"input_ids", "attention_mask", "labels"}
        and hasattr(getattr(value, "dtype", None), "is_floating_point")
        and value.dtype.is_floating_point
    ]
    if not image_keys:
        raise RuntimeError("No image tensors are present in the batch.")

    device = _input_device(model)
    moved = {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in _model_inputs(model, batch).items()
    }
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model.train()
    outputs = model(**moved)
    loss = getattr(outputs, "loss", None)
    if loss is None:
        raise RuntimeError("Model forward pass did not return a loss. Labels were not accepted.")
    loss.backward()

    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    vision_trainable = [name for name in trainable if is_vision_or_audio(name)]
    frozen_vision = [
        name for name, parameter in model.named_parameters()
        if is_vision_or_audio(name) and not parameter.requires_grad
    ]
    template = getattr(processor, "chat_template", None) or getattr(
        getattr(processor, "tokenizer", None), "chat_template", ""
    )
    peak = None
    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / (1024 ** 3)

    return {
        "transformers_version": transformers.__version__,
        "model_class": type(model).__name__,
        "chat_template_excerpt": str(template)[:500],
        "batch_keys": sorted(batch.keys()),
        "image_tensor_keys": image_keys,
        "assistant_tokens": assistant_tokens,
        "masked_prompt_tokens": masked_prompt_tokens,
        "trainable_parameters": trainable,
        "frozen_vision_parameter_count": len(frozen_vision),
        "vision_parameters_still_trainable": vision_trainable,
        "loss": float(loss.detach().cpu()),
        "backward_ok": True,
        "peak_memory_gb": peak,
    }


def _input_device(model):
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(parameter.device for parameter in model.parameters() if parameter.requires_grad)


def _model_inputs(model, batch: dict) -> dict:
    signature = inspect.signature(model.forward)
    blocked = {"assistant_masks", "assistant_tokens_mask"}
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()):
        return {key: value for key, value in batch.items() if key not in blocked}
    allowed = set(signature.parameters)
    return {key: value for key, value in batch.items() if key in allowed}


if __name__ == "__main__":
    main()
