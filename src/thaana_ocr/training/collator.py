from __future__ import annotations


ASSISTANT_MASK_KEYS = ("assistant_masks", "assistant_tokens_mask")
_MASK_ERROR = (
    "Processor did not return an assistant token mask. "
    "Refusing to train on prompt tokens. "
    "Check the Gemma 4 chat template and Transformers version."
)


def extract_assistant_mask(batch: dict):
    for key in ASSISTANT_MASK_KEYS:
        mask = batch.get(key)
        if mask is not None:
            return mask
    raise RuntimeError(_MASK_ERROR)


def apply_assistant_mask(token_ids: list[int], mask: list[int]) -> list[int]:
    if len(token_ids) != len(mask):
        raise ValueError("assistant mask length does not match input_ids")
    if not any(int(flag) for flag in mask):
        raise RuntimeError("Assistant token mask is empty. Refusing to train without answer tokens.")
    return [int(token) if int(flag) else -100 for token, flag in zip(token_ids, mask)]


class AssistantMaskedCollator:
    """Tokenize chat examples and set prompt labels to -100 using the processor mask."""

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, examples: list[dict]) -> dict:
        encoded = [self._encode(example["messages"]) for example in examples]
        return _pad_batch(encoded, _pad_token_id(self.processor))

    def _encode(self, messages) -> dict:
        try:
            encoded = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=False,
                enable_thinking=False,
                return_assistant_tokens_mask=True,
            )
        except TypeError as exc:
            raise RuntimeError(_MASK_ERROR) from exc
        if not isinstance(encoded, dict):
            encoded = dict(encoded)
        mask = extract_assistant_mask(encoded)
        for key in ASSISTANT_MASK_KEYS:
            encoded.pop(key, None)
        input_ids = encoded["input_ids"]
        labels = apply_assistant_mask(_flat_ints(input_ids), _flat_ints(mask))
        encoded["labels"] = _labels_like(input_ids, labels)
        return encoded


def _flat_ints(value) -> list[int]:
    if hasattr(value, "detach"):
        value = value.detach().cpu().reshape(-1)
        return [int(item) for item in value.tolist()]
    if isinstance(value, list):
        flat: list[int] = []
        for item in value:
            if isinstance(item, list):
                flat.extend(int(part) for part in item)
            else:
                flat.append(int(item))
        return flat
    raise TypeError("token ids and assistant masks must be tensors or lists")


def _labels_like(input_ids, labels: list[int]):
    import torch
    tensor = torch.tensor(labels, dtype=getattr(input_ids, "dtype", torch.long))
    if hasattr(input_ids, "shape") and len(input_ids.shape) == 2:
        return tensor.view(1, -1)
    return tensor


def _pad_token_id(processor) -> int:
    tokenizer = getattr(processor, "tokenizer", processor)
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        pad = getattr(tokenizer, "eos_token_id", 0)
    return 0 if pad is None else int(pad)


def _pad_batch(rows: list[dict], pad_id: int) -> dict:
    import torch

    lengths = [_sequence_length(row["input_ids"]) for row in rows]
    width = max(lengths)
    batch: dict = {}
    token_keys = _token_keys(rows, lengths)
    for key in token_keys:
        padded = [
            _pad_tokens(row[key], width, _pad_value(key, pad_id))
            for row in rows
        ]
        batch[key] = torch.stack(padded)
    extra_keys = set().union(*(row.keys() for row in rows)) - set(token_keys)
    for key in sorted(extra_keys):
        values = [row[key] for row in rows if key in row]
        if len(values) != len(rows) or not all(hasattr(value, "shape") for value in values):
            continue
        shapes = {tuple(value.shape) for value in values}
        if len(shapes) != 1:
            raise ValueError(f"Cannot batch {key}: shapes differ {sorted(shapes)}")
        first = values[0]
        if first.dim() >= 1 and first.shape[0] == 1:
            batch[key] = torch.cat(values, dim=0)
        else:
            batch[key] = torch.stack(values)
    return batch


def _sequence_length(input_ids) -> int:
    if hasattr(input_ids, "shape"):
        return int(input_ids.shape[-1])
    row = input_ids[0] if input_ids and isinstance(input_ids[0], list) else input_ids
    return len(row)


def _token_keys(rows: list[dict], lengths: list[int]) -> list[str]:
    keys = []
    for key in rows[0]:
        value = rows[0][key]
        if _is_token_row(value, lengths[0]):
            keys.append(key)
    return keys


def _is_token_row(value, length: int) -> bool:
    return hasattr(value, "dim") and value.dim() == 2 and int(value.shape[0]) == 1 and int(value.shape[-1]) == length


def _pad_value(key: str, pad_id: int) -> int:
    if key == "labels":
        return -100
    if key == "attention_mask":
        return 0
    if key == "input_ids":
        return pad_id
    return 0


def _pad_tokens(value, width: int, fill: int):
    import torch
    row = value.view(-1)
    missing = width - int(row.shape[0])
    if missing < 0:
        raise ValueError("token row is longer than the padded width")
    if missing == 0:
        return row
    return torch.nn.functional.pad(row, (0, missing), value=fill)
