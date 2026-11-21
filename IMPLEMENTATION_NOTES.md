# Implementation notes

This is a starter scaffold, not a trained OCR model.

Implemented:
- Separate `uv` environments for macOS development and Linux/NVIDIA training.
- JSONL annotation loading, JSON Schema validation, and document-grouped splits.
- EXIF-aware image loading.
- Layout and table adapter protocols with clearly labelled no-op placeholders.
- Isolated Gemma 4 image-to-text adapter and full-page JSON pipeline.
- Unicode NFC/whitespace normalization and basic CER/WER.

Next:
1. Validate Gemma 4 loading and image processor behavior against the exact pinned Transformers release.
2. Implement and benchmark a real layout detector on Thaana pages.
3. Implement table detection/structure recognition.
4. Add region crops and explicit reading-order reconstruction.
5. Verify multimodal labels and run a one-batch forward/backward test before LoRA training.

Thaana strings remain in their original Unicode logical order; never reverse them for RTL.
