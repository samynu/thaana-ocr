# Implementation notes

Thaana strings stay in their original Unicode logical order. Nothing in this package reverses them for RTL.

Implemented:
- Separate `uv` environments for macOS development and Linux/NVIDIA training.
- JSONL annotation loading, JSON Schema validation, and document-grouped splits.
- EXIF-aware image loading and normalized region crops.
- RTL reading order: full-width headers, columns from right to left, then full-width footers.
- Docling layout and table adapters, plus the original no-op adapters.
- Gemma 4 image-to-text adapter aligned with the Transformers 5.24 model card (`AutoModelForMultimodalLM`, image before text, thinking disabled).
- Region and table-cell OCR assembled into one page JSON document.
- Unicode NFC/whitespace normalization, character CER, grapheme-cluster CER, WER, and TEDS.
- QLoRA training script and a one-batch pilot. The pilot must pass on a CUDA machine before `train_lora.py` is used. Assistant labels come from the processor mask.
- Mac alternative: `scripts/train_mlx_lora.py` with `configs/training-mlx.yaml` trains LoRA on `mlx-community/gemma-4-e4b-it-4bit`. Those adapters do not load in the CUDA trainer.

Still requires a GPU run, not more scaffold code:
1. Run `scripts/pilot_gemma.py` against the pinned Transformers release and confirm image tensors, the assistant mask, frozen vision parameters, and peak memory.
2. Benchmark the Docling layout and table adapters on real Thaana pages.
3. Fine-tune with `scripts/train_lora.py` only after that pilot succeeds.
