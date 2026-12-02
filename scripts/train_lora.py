from __future__ import annotations

import argparse
import inspect
from pathlib import Path

from torch.utils.data import Dataset

from thaana_ocr.data.annotations import read_jsonl
from thaana_ocr.preprocessing.images import load_image
from thaana_ocr.training.collator import AssistantMaskedCollator
from thaana_ocr.training.config import load_training_config
from thaana_ocr.training.model import load_processor, load_qlora_model
from thaana_ocr.training.samples import build_messages
from thaana_ocr.training.schedule import optimizer_warmup_steps


def main():
    parser = argparse.ArgumentParser(description="QLoRA fine-tune Gemma 4 for Thaana OCR.")
    parser.add_argument("--config", default="configs/training-l40s.yaml")
    parser.add_argument("--train-annotations", required=True)
    parser.add_argument("--eval-annotations")
    parser.add_argument("--image-root", default=".")
    parser.add_argument("--output")
    parser.add_argument(
        "--resume",
        nargs="?",
        const=True,
        default=None,
        help="Resume from the latest checkpoint in the output directory, or from an explicit checkpoint path.",
    )
    args = parser.parse_args()

    config = load_training_config(args.config)
    if args.output:
        config["training"]["output_dir"] = args.output
    try:
        model = load_qlora_model(config)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    processor = load_processor(config["model"]["name"], config["model"]["max_image_tokens"])
    image_root = Path(args.image_root)
    train_data = AnnotationPages(args.train_annotations, image_root)
    eval_data = AnnotationPages(args.eval_annotations, image_root) if args.eval_annotations else None
    collator = AssistantMaskedCollator(
        processor,
        max_sequence_length=int(config["training"].get("max_sequence_length", 8192)),
    )

    from transformers import Trainer

    trainer = Trainer(
        model=model,
        args=_training_arguments(
            config,
            has_eval=eval_data is not None,
            train_size=len(train_data),
        ),
        train_dataset=train_data,
        eval_dataset=eval_data,
        data_collator=collator,
    )
    trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model(config["training"]["output_dir"])
    processor.save_pretrained(config["training"]["output_dir"])


class AnnotationPages(Dataset):
    def __init__(self, path, image_root: Path):
        self.rows = list(read_jsonl(path))
        self.image_root = image_root

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        return build_messages(row, load_image(_resolve(row["image"], self.image_root)))


def _resolve(image: str, image_root: Path) -> Path:
    path = Path(image)
    if path.is_file():
        return path
    return image_root / path


def _training_arguments(config: dict, has_eval: bool, train_size: int):
    from transformers import TrainingArguments

    section = config["training"]
    strategy = section.get("evaluation_strategy", "epoch") if has_eval else "no"
    kwargs = {
        "output_dir": section["output_dir"],
        "num_train_epochs": section["epochs"],
        "per_device_train_batch_size": section["batch_size"],
        "per_device_eval_batch_size": section["batch_size"],
        "gradient_accumulation_steps": section["gradient_accumulation"],
        "learning_rate": section["learning_rate"],
        "gradient_checkpointing": section["gradient_checkpointing"],
        "bf16": section["bf16"],
        "max_grad_norm": section["max_grad_norm"],
        "save_strategy": section["save_strategy"],
        "logging_steps": section.get("logging_steps", 10),
        "remove_unused_columns": False,
        "report_to": "none",
    }
    if "save_steps" in section:
        kwargs["save_steps"] = section["save_steps"]
    if "save_total_limit" in section:
        kwargs["save_total_limit"] = section["save_total_limit"]
    parameters = inspect.signature(TrainingArguments.__init__).parameters
    if "warmup_ratio" in parameters:
        kwargs["warmup_ratio"] = section["warmup_ratio"]
    else:
        kwargs["warmup_steps"] = optimizer_warmup_steps(
            train_size,
            batch_size=section["batch_size"],
            gradient_accumulation=section["gradient_accumulation"],
            epochs=section["epochs"],
            warmup_ratio=section["warmup_ratio"],
        )
    if "eval_strategy" in parameters:
        kwargs["eval_strategy"] = strategy
    else:
        kwargs["evaluation_strategy"] = strategy
    return TrainingArguments(**kwargs)


if __name__ == "__main__":
    main()
