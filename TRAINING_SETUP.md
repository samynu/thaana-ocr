
### **Install uv on the remote server**

```
curl -LsSf https://astral.sh/uv/install.sh | sh

source $HOME/.local/bin/env

uv python install 3.11
```

Verify the GPU:

```
nvidia-smi
```

Verify CUDA through PyTorch after installing dependencies:

```
cd thaana-ocr/env/train

uv sync

uv run python -c "
import torch
print('CUDA:', torch.cuda.is_available())
print('GPU:', torch.cuda.get_device_name(0))
print('VRAM:', torch.cuda.get_device_properties(0).total_memory / 1024**3)
print('BF16:', torch.cuda.is_bf16_supported())
"
```


### **Configure Hugging Face**

```
uv run hf auth login
```

Set model and dataset cache locations:

```
mkdir -p /mnt/ocr-data
mkdir -p /mnt/ocr-models/huggingface

export HF_HOME=/mnt/ocr-models/huggingface
export HF_HUB_CACHE=/mnt/ocr-models/huggingface/hub
```


## **Connect your Mac to the remote server**

I recommend SSH-based development.

On your Mac:

```
ssh-keygen -t ed25519 -C "thaana-ocr"
```

Copy the public key to the server:

```
ssh-copy-id ubuntu@YOUR_SERVER_IP
```

Connect:

```
ssh ubuntu@YOUR_SERVER_IP
```

You can use VS Code Remote SSH or your preferred editor to work directly on the remote server when necessary.

However, I prefer keeping the Mac as the primary development environment and transferring training data and source code when required.

### **Synchronise your project**

From your Mac:

```
rsync -av \
  --exclude='.venv' \
  --exclude='**/.venv' \
  --exclude='models/' \
  --exclude='outputs/' \
  --exclude='data/raw/' \
  --exclude='data/processed/' \
  ./ ubuntu@YOUR_SERVER_IP:~/thaana-ocr/
```

Transfer your annotated training data separately:

```
rsync -av \
  data/annotations/ \
  ubuntu@YOUR_SERVER_IP:/mnt/ocr-data/annotations/
```

For larger datasets, I would eventually use an object-storage bucket rather than repeatedly copying files over SSH.


On your remote Linux server:

```
cd env/train
uv lock
uv sync --locked
cd ../..
```