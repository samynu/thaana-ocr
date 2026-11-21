# Thaana OCR — starter source package

A modular starter repository for a multimodal Thaana OCR system using:
- Gemma 4 E4B Instruct as the multimodal OCR / interpretation model
- a replaceable document-layout detector
- a replaceable table-structure recognizer
- explicit RTL-aware reading order and structured document output
- separate macOS development and Linux/NVIDIA training environments managed with `uv`

> **Status:** this is a runnable project scaffold and data/evaluation foundation, not a trained OCR model. Model APIs and processor behavior must be validated against the exact Gemma 4 Transformers release before training. No model weights or datasets are included.

## 1. Repository layout

```text
thaana-ocr/
├── pyproject.toml
├── env/
│   ├── mac/pyproject.toml
│   └── train/pyproject.toml
├── configs/
│   ├── project.yaml
│   └── training-l40s.yaml
├── schemas/
│   └── annotation.schema.json
├── scripts/
│   ├── validate_annotations.py
│   ├── make_splits.py
│   ├── inspect_image.py
│   └── run_ocr.py
├── src/thaana_ocr/
│   ├── data/
│   ├── preprocessing/
│   ├── layout/
│   ├── ocr/
│   ├── tables/
│   ├── evaluation/
│   └── inference/
└── tests/
```

## 2. Requirements

- Python 3.11
- `uv`
- macOS: Apple Silicon recommended for development; PyTorch MPS is optional
- Training: Linux + NVIDIA GPU; L40S 48 GB is a sensible starting point, while 80 GB GPUs provide more headroom
- Hugging Face access to `google/gemma-4-E4B-it` may require accepting the model's access terms

## 3. Install on the Mac

```bash
uv python install 3.11
cd env/mac
uv lock
uv sync
```

Run commands from `env/mac` using `uv run`, for example:

```bash
uv run python ../../scripts/validate_annotations.py --annotations ../../data/annotations/train.jsonl
uv run python ../../scripts/inspect_image.py --image /path/to/page.png
```

## 4. Install on a Linux NVIDIA training server

Check the NVIDIA driver first:

```bash
nvidia-smi
```

Then:

```bash
uv python install 3.11
cd env/train
uv lock
uv sync
uv run python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

The CUDA wheel index is configured as an example for CUDA 12.8-compatible PyTorch wheels. If your driver or chosen PyTorch release requires a different wheel family, adjust the index in `env/train/pyproject.toml` before locking.

## 5. Dataset annotation format

Each JSONL line represents one page/document image. See `schemas/annotation.schema.json` and `data/annotations/example.jsonl`.

Important conventions:
- Bounding boxes are normalized `[x_min, y_min, x_max, y_max]` in the original image coordinate space.
- `reading_order` is an explicit integer sequence. Do not rely on a global x/y sort for multi-column pages.
- `column_id` is optional but recommended for multi-column documents.
- Keep the source Thaana text in its original Unicode order. Do not reverse strings to simulate RTL.
- For tables, annotate rows and cells explicitly; include `row_span` and `col_span` when known.
- Keep pages from the same source document in the same train/validation/test split to avoid leakage.

Example:

```json
{
  "image": "data/raw/page_0001.png",
  "document_id": "book_001",
  "page_number": 1,
  "direction": "rtl",
  "blocks": [
    {
      "id": "b1",
      "type": "heading",
      "bbox": [0.12, 0.05, 0.88, 0.13],
      "reading_order": 0,
      "text": "ދިވެހި ބަސް"
    }
  ],
  "tables": []
}
```

## 6. Run annotation checks and splits

```bash
uv run python ../../scripts/validate_annotations.py \
  --annotations ../../data/annotations/train.jsonl

uv run python ../../scripts/make_splits.py \
  --annotations ../../data/annotations/all.jsonl \
  --output-dir ../../data/splits \
  --seed 42
```

`make_splits.py` groups by `document_id` before splitting.

## 7. Run the OCR pipeline

The pipeline is deliberately adapter-based. The default layout and table adapters are safe no-op implementations; they let you test the orchestration without pretending that layout detection is already solved.

After implementing/configuring a real layout adapter and installing the training/runtime environment:

```bash
uv run python ../../scripts/run_ocr.py \
  --image /path/to/page.png \
  --output ../../outputs/page.json \
  --model google/gemma-4-E4B-it
```

The Gemma adapter uses the Transformers `AutoProcessor` and `AutoModelForImageTextToText` entry points where available. The code checks for model loading support and fails with an actionable message if the installed Transformers build does not expose the required class. Validate the exact model card's recommended API before production use.

## 8. Training is intentionally a separate milestone

This package does **not** ship a speculative training loop or hand-written multimodal label masking. Before fine-tuning:
1. Pin a tested Transformers version and verify Gemma 4 processor/model loading.
2. Inspect the actual chat template and tokenized assistant boundaries.
3. Verify that image tensors are present in the batch.
4. Run a single forward pass and one backward pass.
5. Confirm trainable parameter names and vision-encoder freezing behavior.
6. Record peak GPU memory for the chosen image resolution/token budget.
7. Only then add the LoRA/QLoRA training recipe.

Starting point configuration is in `configs/training-l40s.yaml`; values are not guaranteed to fit without a pilot.

## 9. Evaluation

The evaluation module provides Unicode-aware normalization and CER/WER helpers. It intentionally does not reverse RTL text. For production evaluation, add grapheme-cluster CER and task-specific table metrics such as TEDS.

## 10. Data and model storage

Do not commit raw documents, trained weights, Hugging Face tokens, `.env` files, or large generated outputs. Use the `.gitignore` and keep model/data storage outside the source repository.
