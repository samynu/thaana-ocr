# Train on a Runpod L40S

Full CUDA QLoRA for Gemma 4 E4B on the Dhivehi printed-page set. The recipe is [`configs/training-l40s.yaml`](configs/training-l40s.yaml): NF4, frozen vision tower, 560 visual tokens, batch 1, gradient accumulation 8, 3 epochs. The import is about 103 GB and 52,864 training pages plus 5,874 validation pages. One epoch is about 6,600 optimizer steps. Plan on one to three days, then stop the Pod.

This checkout has no git remote. Copy it from the Mac with `rsync`. Use `git clone` only after the repository has a remote.

## 1. Create the Pod

Use [Secure Cloud](https://docs.runpod.io/pods/choose-a-pod), an L40S with 48 GB, and a current Runpod PyTorch template. The template supplies the NVIDIA driver. `uv sync` installs this project's CUDA 12.8 PyTorch into `env/train`.

Storage, from the [Pod storage guide](https://docs.runpod.io/pods/storage/types):

- Container disk: 40 GB. This holds the OS and is erased when the Pod stops.
- Network volume: 400 GB. Create it in a data center that has an L40S, then attach it while creating the Pod. It mounts at `/workspace` and replaces the volume disk. It survives stopping and terminating the Pod, which is where the dataset, Hugging Face cache, and checkpoints go.

Attach the network volume while creating the Pod. Put the dataset, model cache, and checkpoints on that volume.

The volume keeps billing after the GPU stops, at about $0.07 per GB per month for the first terabyte. Stop the Pod when training finishes. Terminating the Pod does not delete the network volume.

## 2. Connect

Add an SSH public key in the Runpod account settings, then use the SSH command on the Pod's connect tab. The exact host and port are shown there: [Connect to a Pod with SSH](https://docs.runpod.io/pods/configuration/use-ssh).

On the Pod:

```bash
nvidia-smi
```

## 3. Put tools on the volume

The home directory is on the container disk, so a Pod restart drops `~/.local`. Keep `uv`, Python, and the Hugging Face cache on `/workspace`.

```bash
cat >/workspace/env.sh <<'EOF'
export UV_INSTALL_DIR=/workspace/uv
export UV_PYTHON_INSTALL_DIR=/workspace/uv/python
export UV_CACHE_DIR=/workspace/uv-cache
export PATH="/workspace/uv:$PATH"
export HF_HOME=/workspace/huggingface
export HF_HUB_CACHE=/workspace/huggingface/hub
EOF
source /workspace/env.sh
mkdir -p /workspace/huggingface /workspace/thaana-ocr

curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.11
```

Source `/workspace/env.sh` again in every new shell, including after a restart. If `uv` is missing after a stop, rerun the installer. The dataset and checkpoints stay on the volume.

## 4. Copy the repository

From the Mac, at the repository root, substitute the host and port from the connect tab:

```bash
rsync -av -e "ssh -p PORT" \
  --exclude='.venv' \
  --exclude='**/.venv' \
  --exclude='models/' \
  --exclude='outputs/' \
  --exclude='data/raw/' \
  --exclude='data/processed/' \
  ./ root@HOST:/workspace/thaana-ocr/
```

On the Pod:

```bash
source /workspace/env.sh
cd /workspace/thaana-ocr/env/train
uv lock
uv sync --locked
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Accept the license for `google/gemma-4-E4B-it` on Hugging Face, then:

```bash
uv run hf auth login
```

## 5. Import the full dataset

Run this from the repository root so image paths in the JSONL stay relative (`data/raw/dhivehi-bbox/...`). `--all` reads all 184 training shards and 25 validation shards. If the download stops, run the same command again. JPEGs already on disk are kept, and the JSONL is rewritten.

```bash
source /workspace/env.sh
cd /workspace/thaana-ocr
uv run --project env/train python scripts/import_dhivehi_bbox.py \
  --all \
  --image-dir data/raw/dhivehi-bbox \
  --annotation-dir data/annotations
```

Wait until both splits print their final page counts. The files are `data/annotations/dhivehi-bbox-train.jsonl` and `data/annotations/dhivehi-bbox-validation.jsonl`. A stopped run leaves a partial JSONL until this command finishes.

## 6. Pilot, then train

The pilot is one forward and backward pass. It does not save weights. Train only after it prints a passing report.

```bash
source /workspace/env.sh
cd /workspace/thaana-ocr/env/train
uv run python ../../scripts/pilot_gemma.py \
  --config ../../configs/training-l40s.yaml \
  --report /workspace/thaana-ocr/outputs/gemma-pilot.json

uv run python ../../scripts/train_lora.py \
  --config ../../configs/training-l40s.yaml \
  --train-annotations ../../data/annotations/dhivehi-bbox-train.jsonl \
  --eval-annotations ../../data/annotations/dhivehi-bbox-validation.jsonl \
  --image-root ../.. \
  --output /workspace/thaana-ocr/outputs/thaana-gemma-e4b
```

Checkpoints are written every 500 steps. The two newest are kept. Evaluation runs once per epoch. Leave the shell under `tmux` or `nohup` so an SSH drop does not kill the process. A stopped Pod does not keep the process running. Start the Pod again and resume:

```bash
source /workspace/env.sh
cd /workspace/thaana-ocr/env/train
uv run python ../../scripts/train_lora.py \
  --config ../../configs/training-l40s.yaml \
  --train-annotations ../../data/annotations/dhivehi-bbox-train.jsonl \
  --eval-annotations ../../data/annotations/dhivehi-bbox-validation.jsonl \
  --image-root ../.. \
  --output /workspace/thaana-ocr/outputs/thaana-gemma-e4b \
  --resume
```

`--resume` with no path uses the latest checkpoint in `--output`. `--resume /workspace/thaana-ocr/outputs/thaana-gemma-e4b/checkpoint-500` selects one.

## 7. Copy the adapter home and stop the GPU

From the Mac:

```bash
rsync -av -e "ssh -p PORT" \
  root@HOST:/workspace/thaana-ocr/outputs/thaana-gemma-e4b/ \
  ./outputs/thaana-gemma-e4b/
```

Stop the Pod from the console. GPU billing ends. The network volume remains until you delete it. See [Manage Pods](https://docs.runpod.io/pods/manage-pods).
