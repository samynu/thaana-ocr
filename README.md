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

A ready printed-page source is [`alakxender/dhivehi-image-bbox-prompt`](https://huggingface.co/datasets/alakxender/dhivehi-image-bbox-prompt) (MIT). It has 52,864 training pages and 5,874 validation pages, with COCO boxes and Thaana line text. The full download is about 103 GB. `scripts/import_dhivehi_bbox.py` converts boxes to normalized `[x_min, y_min, x_max, y_max]`, maps `Title` to `heading` and `Text` to `paragraph`, and orders regions right to left. Full-width titles stay first. `Columns` boxes are skipped. Pictures and captions in the sampled pages have no transcript, so training text comes from titles and text lines.

The count flags read that many pages from the first shard of each split. `--all` walks all 184 training shards and 25 validation shards, streams each parquet file, and skips JPEGs that are already on disk so a stopped import can be rerun. Run `--all` on the training machine. The full set does not belong on the Mac. [RUNPOD.md](RUNPOD.md) is the L40S procedure.

Run the sample from `env/mac`. The default writes 24 training pages and 8 validation pages, about 22 MB of JPEGs under `data/raw/dhivehi-bbox/`. Those images stay out of git.

```bash
cd env/mac
uv run python ../../scripts/import_dhivehi_bbox.py --train-count 48 --validation-count 16 --image-dir "../../data/raw/dhivehi-bbox" --annotation-dir "../../data/annotations"
```

The annotation files are `data/annotations/dhivehi-bbox-train.jsonl` and `data/annotations/dhivehi-bbox-validation.jsonl`. Image paths are relative to the repository root, so training uses `--image-root ../..` after `cd env/mac`.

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

The primary recipe is Linux NVIDIA QLoRA from `configs/training-l40s.yaml`: NF4, frozen vision and audio towers, and LoRA on the language projections listed in that file. The training image budget stays 560. Adapters from that run are not interchangeable with the MLX adapters below. The full 103 GB job, including the Runpod L40S machine, is [RUNPOD.md](RUNPOD.md).

Run the one-batch pilot before a full training job. It checks the chat template, image tensors, assistant-token mask, frozen parameter names, a forward pass, a backward pass, and peak GPU memory. It does not save weights. If the processor cannot mask assistant tokens, the pilot stops instead of training on the prompt.

```bash
cd env/train
uv run python ../../scripts/pilot_gemma.py \
  --config ../../configs/training-l40s.yaml \
  --report ../../outputs/gemma-pilot.json

uv run python ../../scripts/train_lora.py \
  --config ../../configs/training-l40s.yaml \
  --train-annotations ../../data/annotations/dhivehi-bbox-train.jsonl \
  --eval-annotations ../../data/annotations/dhivehi-bbox-validation.jsonl \
  --image-root ../.. \
  --output ../../outputs/thaana-gemma-e4b
```

Both commands exit immediately when CUDA is unavailable. Labels come from `return_assistant_tokens_mask`; prompt tokens are set to `-100`. The trainer writes a checkpoint every 500 steps and keeps the last two. Pass `--resume` to continue from the latest checkpoint in `--output`, or `--resume /path/to/checkpoint-500` to choose one.

On a Mac, `configs/training-mlx.yaml` is the alternative. It LoRA-tunes the already quantized `mlx-community/gemma-4-e4b-it-4bit` checkpoint through `mlx-vlm`, freezes the base including the vision tower, and trains only on the assistant transcription. The image budget is 70 tokens and the sequence limit is 256. On this 16 GB Mac a 144-token update peaked at 8.4 GB. A 768-token page ran out of GPU memory, and 280 visual tokens did too. It is not a substitute for the L40S job.

```bash
cd env/mac
uv run python ../../scripts/train_mlx_lora.py \
  --config ../../configs/training-mlx.yaml \
  --train-annotations ../../data/annotations/dhivehi-bbox-train.jsonl \
  --image-root ../.. \
  --output ../../outputs/thaana-gemma-e4b-mlx
```

Each reported step rewrites `training-curve.png` and `training-metrics.md` in that output directory, so the loss graph and the step table stay current while the run is going.

After that run, score the held-out pages in `data/annotations/dhivehi-bbox-validation.jsonl`. Stay in `env/mac` and point `--adapter` at the directory that holds `adapters.safetensors`. The script loads the adapter itself; `mlx_vlm.generate --adapter-path` still crashes on this checkpoint.

```bash
uv run python ../../scripts/eval_mlx_lora.py \
  --annotations ../../data/annotations/dhivehi-bbox-validation.jsonl \
  --image-root ../.. \
  --adapter ../../outputs/thaana-gemma-e4b-mlx \
  --output ../../outputs/thaana-gemma-e4b-mlx/validation.jsonl
```

Each page is printed as it finishes. The JSONL stores the transcription plus character and grapheme error rates. The final summary is the mean across the file. Generation stops at 128 tokens, so `prefix_cer` compares the start of the page with the transcription, while `cer` compares that short transcription with the whole page. Omit `--adapter` to score the base checkpoint on the same file.

The CUDA command above trains on that same training file and evaluates on the validation file. The MLX script trains on the training file only. [RUNPOD.md](RUNPOD.md) is the full-dataset procedure.

```mermaid
flowchart TD
  cmd["scripts/train_mlx_lora.py"] --> cfg["configs/training-mlx.yaml"]
  cmd --> pages["data/annotations/dhivehi-bbox-train.jsonl"]
  pages --> resolve["Resolve each image under --image-root"]
  resolve --> row["Chat row: image, OCR prompt, page text in reading order"]
  row --> data["VisionDataset, thinking off, loss on the assistant text only"]
  cfg --> model["mlx-community/gemma-4-e4b-it-4bit"]
  model --> budget["Processor visual budget: 70 tokens"]
  budget --> freeze["Freeze base weights, including vision and audio"]
  freeze --> checkpoint["Checkpoint language and vision layers"]
  checkpoint --> lora["LoRA rank 8 on language q, k, v, o, gate, up, down"]
  lora --> step["AdamW, batch 1, 20 updates, sequences capped at 256"]
  data --> step
  step --> out["outputs/thaana-gemma-e4b-mlx/adapters.safetensors and adapter_config.json"]
```

`--iters 1` stops after a single update. The saved files are `adapters.safetensors` and `adapter_config.json` under `outputs/thaana-gemma-e4b-mlx`.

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
