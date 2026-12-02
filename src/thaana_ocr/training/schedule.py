from __future__ import annotations

import math


def optimizer_warmup_steps(
    train_size: int,
    *,
    batch_size: int,
    gradient_accumulation: int,
    epochs: int,
    warmup_ratio: float,
) -> int:
    """Convert a warmup ratio into optimizer steps for Transformers without warmup_ratio."""
    microbatch = batch_size * gradient_accumulation
    if train_size <= 0 or microbatch <= 0 or epochs <= 0:
        return 0
    total_steps = math.ceil(train_size / microbatch) * epochs
    return int(warmup_ratio * total_steps)
