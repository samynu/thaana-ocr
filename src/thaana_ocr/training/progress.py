from __future__ import annotations

import csv
from pathlib import Path


_COLUMNS = (
    ("iteration", "Step"),
    ("train_loss", "Loss"),
    ("train_perplexity", "Perplexity"),
    ("train_token_accuracy", "Token accuracy"),
    ("train_num_tokens", "Trained tokens"),
    ("peak_memory", "Peak memory (GB)"),
    ("step_time", "Step time (s)"),
)


def write_training_progress(directory: Path, rows: list[dict]) -> None:
    """Rewrite the metrics table and loss graph from every step reported so far."""
    directory.mkdir(parents=True, exist_ok=True)
    _write_csv(directory / "training-metrics.csv", rows)
    _write_markdown(directory / "training-metrics.md", rows)
    _write_plot(directory / "training-curve.png", rows)


def _number(value) -> float:
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def _cell(row: dict, key: str) -> str:
    if key not in row or row[key] is None:
        return ""
    value = _number(row[key])
    if key == "train_token_accuracy":
        return f"{value * 100:.1f}%"
    if key == "iteration":
        return str(int(value))
    if key == "train_num_tokens":
        return str(int(value))
    return f"{value:.4f}"


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(label for _, label in _COLUMNS)
        for row in rows:
            writer.writerow(_cell(row, key) for key, _ in _COLUMNS)


def _write_markdown(path: Path, rows: list[dict]) -> None:
    header = "| " + " | ".join(label for _, label in _COLUMNS) + " |"
    rule = "| " + " | ".join("---" for _ in _COLUMNS) + " |"
    body = [
        "| " + " | ".join(_cell(row, key) for key, _ in _COLUMNS) + " |"
        for row in rows
    ]
    path.write_text("\n".join([header, rule, *body]) + "\n", encoding="utf-8")


def _write_plot(path: Path, rows: list[dict]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    steps = [int(_number(row["iteration"])) for row in rows]
    loss = [_number(row["train_loss"]) for row in rows]
    accuracy = [_number(row["train_token_accuracy"]) * 100 for row in rows]

    figure, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    axes[0].plot(steps, loss, marker="o", color="#3b6ea5")
    axes[0].set_ylabel("Train loss")
    axes[0].set_title("Train loss by update")
    axes[1].plot(steps, accuracy, marker="o", color="#2f7d4a")
    axes[1].set_ylabel("Token accuracy (%)")
    axes[1].set_xlabel("Update")
    axes[1].set_title("Next-token accuracy by update")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
