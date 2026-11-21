from __future__ import annotations

import argparse
import json
from pathlib import Path

from thaana_ocr.ocr.gemma4 import Gemma4OCR
from thaana_ocr.inference.pipeline import ThaanaOCRPipeline


def main():
    parser = argparse.ArgumentParser(description="Run full-page Thaana OCR.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="google/gemma-4-E4B-it")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    args = parser.parse_args()

    from thaana_ocr.preprocessing.images import load_image

    backend = Gemma4OCR(model_id=args.model, max_new_tokens=args.max_new_tokens)
    pipeline = ThaanaOCRPipeline(backend)
    result = pipeline.process(args.image)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
