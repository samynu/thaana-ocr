from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

from thaana_ocr.data.annotations import read_jsonl
from thaana_ocr.training.config import load_training_config
from thaana_ocr.training.mlx_samples import mlx_chat_row
from thaana_ocr.training.progress import write_training_progress


def main():
    parser = argparse.ArgumentParser(
        description="MLX LoRA fine-tune of the 4-bit Gemma 4 checkpoint. Mac alternative to scripts/train_lora.py."
    )
    parser.add_argument("--config", default="configs/training-mlx.yaml")
    parser.add_argument("--train-annotations", required=True)
    parser.add_argument("--image-root", default=".")
    parser.add_argument("--iters", type=int)
    parser.add_argument("--output")
    args = parser.parse_args()

    config = load_training_config(args.config)
    if args.output:
        config["training"]["output_dir"] = args.output
    rows = _rows(args.train_annotations, Path(args.image_root))
    try:
        _train(config, rows, Path(args.image_root), args.iters)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc


def _checkpoint_layer_types(model) -> None:
    from mlx_vlm.trainer.core import grad_checkpoint

    seen: set[type] = set()
    for _, module in model.named_modules():
        layers = getattr(module, "layers", None)
        if not layers:
            continue
        layer_type = type(layers[0])
        if layer_type in seen:
            continue
        seen.add(layer_type)
        grad_checkpoint(layers[0])


def _freeze_supported_leaves(model) -> None:
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    leaves = tree_flatten(model.leaf_modules(), is_leaf=lambda module: isinstance(module, nn.Module))
    for _, module in leaves:
        if not hasattr(module, "_no_grad"):
            continue
        module.freeze(recurse=False)


def _rows(path: str, image_root: Path) -> list[dict]:
    rows = []
    for record in read_jsonl(path):
        image = Path(record["image"])
        if not image.is_file():
            image = image_root / image
        rows.append(mlx_chat_row(record, image))
    if not rows:
        raise SystemExit(f"No pages in {path}")
    return rows


def _train(config: dict, rows: list[dict], image_root: Path, iters: int | None) -> None:
    try:
        import mlx.core as mx
        import mlx.optimizers as optim
        from mlx_vlm.trainer.common import engine
        from mlx_vlm.trainer.common.callbacks import TrainingCallback
        from mlx_vlm.trainer.common.config import CoreTrainingArgs
        from mlx_vlm.trainer.core import TrainingArgs
        from mlx_vlm.trainer.peft.utils import get_peft_model
        from mlx_vlm.trainer.vlm.cross_entropy.dataset import VisionDataset
        from mlx_vlm.trainer.vlm.cross_entropy.trainer import (
            _legacy_task,
            _resolve_adapter_file,
            vision_language_loss_fn,
        )
        from mlx_vlm.utils import load, load_config
    except ImportError as exc:
        raise RuntimeError(
            "MLX training needs the env/mac environment with mlx-vlm installed."
        ) from exc

    from thaana_ocr.ocr.gemma4 import apply_image_token_budget

    model_cfg = config["model"]
    lora = config["lora"]
    train_cfg = config["training"]
    model, processor = load(model_cfg["name"])
    apply_image_token_budget(processor, model_cfg["max_image_tokens"])
    # Gemma 4's audio embedding has no `_no_grad`, so `model.freeze()` raises.
    # Freeze the leaves that support it, then attach LoRA with freeze=False so
    # the new adapters stay trainable.
    _freeze_supported_leaves(model)
    if train_cfg.get("grad_checkpoint", True):
        # mlx-vlm only checkpoints a direct child that owns `.layers`. Gemma 4
        # keeps those lists under language_model.model and the vision encoder.
        _checkpoint_layer_types(model)
    get_peft_model(
        model,
        linear_layers=lora["target_modules"],
        rank=lora["rank"],
        alpha=lora["alpha"],
        dropout=lora["dropout"],
        freeze=False,
    )
    dataset = VisionDataset(
        rows,
        load_config(model_cfg["name"]),
        processor,
        config=SimpleNamespace(
            train_on_completions=bool(train_cfg.get("train_on_completions", True)),
            chat_template_kwargs={"enable_thinking": False},
        ),
        base_path=image_root,
    )
    output = Path(train_cfg["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(0)
    training_args = TrainingArgs(
        batch_size=int(train_cfg["batch_size"]),
        iters=int(iters if iters is not None else train_cfg["iters"]),
        max_seq_length=int(train_cfg["max_seq_length"]),
        adapter_file=str(output / "adapters.safetensors"),
        grad_checkpoint=False,
        grad_clip=train_cfg.get("max_grad_norm"),
        gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation", 1)),
        steps_per_report=int(train_cfg.get("steps_per_report", 1)),
        steps_per_save=int(train_cfg.get("steps_per_save", train_cfg["iters"])),
    )
    completions = bool(train_cfg.get("train_on_completions", True))
    optimizer = optim.AdamW(learning_rate=float(train_cfg["learning_rate"]))

    class _ProgressCallback(TrainingCallback):
        def __init__(self, directory: Path) -> None:
            self.directory = directory
            self.rows: list[dict] = []

        def on_train_loss_report(self, train_info: dict) -> None:
            self.rows.append(dict(train_info))
            write_training_progress(self.directory, self.rows)

    engine.train(
        model,
        optimizer,
        dataset,
        None,
        CoreTrainingArgs(
            batch_size=training_args.batch_size,
            iters=training_args.iters,
            val_batches=training_args.val_batches,
            steps_per_report=training_args.steps_per_report,
            steps_per_eval=training_args.steps_per_eval,
            steps_per_save=training_args.steps_per_save,
            adapter_file=str(_resolve_adapter_file(training_args)),
            grad_checkpoint=training_args.grad_checkpoint,
            gradient_accumulation_steps=training_args.gradient_accumulation_steps,
            grad_clip=training_args.grad_clip,
            clear_cache_threshold=1,
        ),
        _legacy_task(training_args, vision_language_loss_fn, completions, 77091),
        training_callback=_ProgressCallback(output),
        optimizer_update=optimizer.update,
        evaluate_before_step=True,
    )
    print(f"Wrote {output / 'training-curve.png'}")
    print(f"Wrote {output / 'training-metrics.md'}")


if __name__ == "__main__":
    main()
