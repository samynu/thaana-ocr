from __future__ import annotations

import argparse
import json
from pathlib import Path

from thaana_ocr.inference.pipeline import ThaanaOCRPipeline
from thaana_ocr.layout.factory import build_layout_detector
from thaana_ocr.ocr.gemma4 import Gemma4OCR, STRUCTURE_PROMPT, resolve_inference_settings
from thaana_ocr.tables.factory import build_table_recognizer


def main():
    parser = argparse.ArgumentParser(description="Run full-page Thaana OCR.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="google/gemma-4-E4B-it")
    parser.add_argument("--adapter", help="CUDA LoRA directory. Loads the base model in NF4.")
    parser.add_argument(
        "--structure",
        action="store_true",
        help="Ask the base model for GitHub-flavored Markdown. Omit --adapter.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--max-image-tokens", type=int)
    parser.add_argument("--layout", choices=["noop", "docling"], default="noop")
    parser.add_argument("--tables", choices=["noop", "docling"], default="noop")
    args = parser.parse_args()
    if args.structure and args.adapter:
        parser.error("--structure targets the base model; omit --adapter.")

    load_in_4bit, max_image_tokens = resolve_inference_settings(
        adapter_path=args.adapter,
        load_in_4bit=None,
        max_image_tokens=args.max_image_tokens,
    )
    backend = Gemma4OCR(
        model_id=args.model,
        max_new_tokens=args.max_new_tokens,
        max_image_tokens=max_image_tokens,
        adapter_path=args.adapter,
        load_in_4bit=load_in_4bit,
        prompt=STRUCTURE_PROMPT if args.structure else None,
    )
    pipeline = ThaanaOCRPipeline(
        backend,
        layout_detector=build_layout_detector(args.layout),
        table_recognizer=build_table_recognizer(args.tables),
    )
    result = pipeline.process(args.image)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
