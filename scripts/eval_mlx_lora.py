from __future__ import annotations

import argparse
import json
from pathlib import Path

import regex

from thaana_ocr.data.annotations import read_jsonl
from thaana_ocr.evaluation.pages import page_plaintext
from thaana_ocr.evaluation.text import (
    character_error_rate,
    grapheme_character_error_rate,
    normalize_thaana,
)
from thaana_ocr.ocr.gemma4 import DEFAULT_PROMPT


def main():
    parser = argparse.ArgumentParser(
        description="Transcribe annotated pages with an MLX Gemma checkpoint and score them."
    )
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--image-root", default=".")
    parser.add_argument("--model", default="mlx-community/gemma-4-e4b-it-4bit")
    parser.add_argument("--adapter")
    parser.add_argument("--max-image-tokens", type=int, default=70)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rows = list(_load_rows(args.annotations, Path(args.image_root)))
    predictions = _transcribe(rows, args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions),
        encoding="utf-8",
    )
    print(json.dumps(_summary(predictions), ensure_ascii=False, indent=2))
    print(f"Wrote {output}")


def _load_rows(path: str, image_root: Path) -> list[dict]:
    for record in read_jsonl(path):
        image = Path(record["image"])
        if not image.is_file():
            image = image_root / image
        if not image.is_file():
            raise SystemExit(f"Missing image: {record['image']}")
        yield {"image": str(image), "reference": page_plaintext(record)}


def _transcribe(rows: list[dict], args) -> list[dict]:
    try:
        from mlx_vlm.generate.dispatch import generate
        from mlx_vlm.prompt_utils import apply_chat_template
        from mlx_vlm.utils import load, load_config
    except ImportError as exc:
        raise SystemExit("MLX evaluation needs the env/mac environment with mlx-vlm installed.") from exc

    from thaana_ocr.ocr.gemma4 import apply_image_token_budget

    model, processor = load(args.model)
    if args.adapter:
        from mlx_vlm.trainer.peft.utils import apply_lora_layers

        _give_modules_a_freeze_set(model)
        model = apply_lora_layers(model, args.adapter)
    apply_image_token_budget(processor, args.max_image_tokens)
    config = load_config(args.model)
    prompt = apply_chat_template(
        processor,
        config,
        args.prompt,
        num_images=1,
        enable_thinking=False,
    )
    predictions = []
    for index, row in enumerate(rows, start=1):
        result = generate(
            model,
            processor,
            prompt,
            image=[row["image"]],
            temperature=0,
            max_tokens=args.max_tokens,
            verbose=False,
        )
        hypothesis = getattr(result, "text", str(result))
        reference = row["reference"]
        prefix = normalize_thaana(reference)[: len(normalize_thaana(hypothesis))]
        predictions.append({
            "image": row["image"],
            "text": hypothesis,
            "cer": character_error_rate(reference, hypothesis),
            "prefix_cer": character_error_rate(prefix, hypothesis),
            "grapheme_cer": grapheme_character_error_rate(reference, hypothesis),
            "prefix_grapheme_cer": grapheme_character_error_rate(
                _grapheme_prefix(reference, hypothesis),
                hypothesis,
            ),
        })
        print(
            f"{index}/{len(rows)} prefix_cer={predictions[-1]['prefix_cer']:.3f} "
            f"cer={predictions[-1]['cer']:.3f} {row['image']}",
            flush=True,
        )
    return predictions


def _give_modules_a_freeze_set(model) -> None:
    """Gemma 4's audio embedding has no `_no_grad`, so `model.freeze()` crashes."""
    for _, module in model.named_modules():
        if not hasattr(module, "_no_grad"):
            module._no_grad = set()


def _grapheme_prefix(reference: str, hypothesis: str) -> str:
    reference_graphemes = regex.findall(r"\X", normalize_thaana(reference))
    hypothesis_graphemes = regex.findall(r"\X", normalize_thaana(hypothesis))
    return "".join(reference_graphemes[: len(hypothesis_graphemes)])


def _summary(predictions: list[dict]) -> dict:
    count = len(predictions) or 1
    return {
        "pages": len(predictions),
        "cer": sum(row["cer"] for row in predictions) / count,
        "prefix_cer": sum(row["prefix_cer"] for row in predictions) / count,
        "grapheme_cer": sum(row["grapheme_cer"] for row in predictions) / count,
        "prefix_grapheme_cer": sum(row["prefix_grapheme_cer"] for row in predictions) / count,
    }


if __name__ == "__main__":
    main()
