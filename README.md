# Thaana OCR — starter source package

A modular starter repository for a multimodal Thaana OCR system using:
- Gemma 4 E4B Instruct as the multimodal OCR / interpretation model
- a replaceable document-layout detector
- a replaceable table-structure recognizer
- explicit RTL-aware reading order and structured document output
- separate macOS development and Linux/NVIDIA training environments managed with `uv`

> **Status:** runnable OCR pipeline, evaluation, and a QLoRA training script. No model weights or datasets are included. Run `scripts/pilot_gemma.py` on a CUDA machine before fine-tuning. The 4-bit training config is a starting point and is not guaranteed to fit without that pilot.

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
│   ├── run_ocr.py
│   ├── evaluate_predictions.py
│   ├── pilot_gemma.py
│   └── train_lora.py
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

The pipeline is adapter-based. `--layout noop` and `--tables noop` are the defaults, so this command runs without a layout model:

```bash
uv run python ../../scripts/run_ocr.py \
  --image /path/to/page.png \
  --output ../../outputs/page.json \
  --model google/gemma-4-E4B-it
```

Docling supplies layout regions and table structure when those backends are selected. Gemma still reads the text, including table cells that have boxes. Region crops are assembled in RTL reading order: full-width headers, then columns from right to left, then full-width footers. Thaana strings are not reversed.

```bash
uv run python ../../scripts/run_ocr.py \
  --image /path/to/page.png \
  --output ../../outputs/page.json \
  --model google/gemma-4-E4B-it \
  --layout docling \
  --tables docling \
  --max-image-tokens 1120
```

OCR defaults to a 1120 visual-token budget. The supported Gemma 4 budgets are 70, 140, 280, 560, and 1120. The budget is applied only when the installed processor exposes it.

The Gemma adapter loads `AutoModelForMultimodalLM` with `dtype`, puts the image before the instruction, and disables thinking. `AutoModelForImageTextToText` is only a fallback. Validate the exact model card before production use.

## 8. Training

Fine-tuning stays on the Linux NVIDIA environment. The recipe is QLoRA from `configs/training-l40s.yaml`: NF4, frozen vision and audio towers, and LoRA on the language projections listed in that file. The training image budget stays 560.

Run the one-batch pilot before a full training job. It checks the chat template, image tensors, assistant-token mask, frozen parameter names, a forward pass, a backward pass, and peak GPU memory. It does not save weights. If the processor cannot mask assistant tokens, the pilot stops instead of training on the prompt.

```bash
cd env/train
uv run python ../../scripts/pilot_gemma.py \
  --config ../../configs/training-l40s.yaml \
  --report ../../outputs/gemma-pilot.json

uv run python ../../scripts/train_lora.py \
  --config ../../configs/training-l40s.yaml \
  --train-annotations ../../data/splits/train.jsonl \
  --eval-annotations ../../data/splits/validation.jsonl \
  --image-root ../..
```

Both commands exit immediately when CUDA is unavailable. Labels come from `return_assistant_tokens_mask`; prompt tokens are set to `-100`.

## 9. Evaluation

The evaluation module provides Unicode-aware normalization, character CER, grapheme-cluster CER, and WER. It does not reverse RTL text. Table scores use tree-edit distance similarity (TEDS), including a structure-only score that ignores cell text.

```bash
uv run python ../../scripts/evaluate_predictions.py \
  --references ../../data/splits/test.jsonl \
  --hypotheses ../../outputs/predictions.jsonl \
  --output ../../outputs/scores.json
```

## 10. Data and model storage

Do not commit raw documents, trained weights, Hugging Face tokens, `.env` files, or large generated outputs. Use the `.gitignore` and keep model/data storage outside the source repository.
