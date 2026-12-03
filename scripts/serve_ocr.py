from __future__ import annotations

import argparse
import os

import uvicorn

from thaana_ocr.api import create_app
from thaana_ocr.inference.pipeline import ThaanaOCRPipeline
from thaana_ocr.ocr.gemma4 import Gemma4OCR, STRUCTURE_PROMPT


def main():
    parser = argparse.ArgumentParser(description="Serve Thaana OCR.")
    parser.add_argument("--adapter", help="CUDA LoRA directory. Omit this to serve the base model.")
    parser.add_argument(
        "--structure",
        action="store_true",
        help="Use the English Markdown prompt on the base model.",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default="google/gemma-4-E4B-it")
    args = parser.parse_args()
    if args.structure and args.adapter:
        parser.error("--structure targets the base model; omit --adapter.")
    if not args.structure and not args.adapter:
        parser.error("Pass --adapter or --structure.")

    token = os.environ.get("OCR_API_TOKEN", "")
    if not token:
        raise SystemExit("OCR_API_TOKEN is required.")
    backend = Gemma4OCR(
        model_id=args.model,
        adapter_path=args.adapter,
        prompt=STRUCTURE_PROMPT if args.structure else None,
    )
    app = create_app(ThaanaOCRPipeline(backend), token)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
