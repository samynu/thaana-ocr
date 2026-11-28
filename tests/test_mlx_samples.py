from importlib.util import find_spec
from pathlib import Path

from thaana_ocr.training.config import load_training_config
from thaana_ocr.training.mlx_samples import mlx_chat_row
from thaana_ocr.training.progress import write_training_progress


def test_mlx_row_keeps_logical_order_and_image_path():
    record = {
        "image": "data/raw/page.png",
        "blocks": [
            {"type": "paragraph", "reading_order": 1, "text": "ފަހު"},
            {"type": "heading", "reading_order": 0, "text": "ދިވެހި"},
        ],
    }

    row = mlx_chat_row(record, Path("data/raw/page.png"))

    assert row["images"] == ["data/raw/page.png"]
    assert row["messages"][0]["role"] == "user"
    assert row["messages"][1]["content"] == "ދިވެހި\n\nފަހު"


def test_mlx_config_uses_the_quantized_checkpoint():
    config = load_training_config(Path(__file__).parents[1] / "configs/training-mlx.yaml")

    assert config["model"]["name"] == "mlx-community/gemma-4-e4b-it-4bit"
    assert config["model"]["max_image_tokens"] == 70
    assert config["lora"]["rank"] == 8
    assert config["training"]["output_dir"] == "outputs/thaana-gemma-e4b-mlx"


def test_training_progress_rewrites_the_table_and_graph(tmp_path):
    write_training_progress(
        tmp_path,
        [
            {
                "iteration": 1,
                "train_loss": 2.5,
                "train_perplexity": 12.1825,
                "train_token_accuracy": 0.4,
                "train_num_tokens": 100,
                "peak_memory": 9.1,
                "step_time": 2.0,
            },
            {
                "iteration": 2,
                "train_loss": 1.5,
                "train_perplexity": 4.4817,
                "train_token_accuracy": 0.6,
                "train_num_tokens": 110,
                "peak_memory": 9.2,
                "step_time": 2.1,
            },
        ],
    )

    table = (tmp_path / "training-metrics.md").read_text(encoding="utf-8")
    assert "| Step | Loss | Perplexity | Token accuracy |" in table
    assert "| 1 | 2.5000 | 12.1825 | 40.0% | 100 | 9.1000 | 2.0000 |" in table
    assert "| 2 | 1.5000 | 4.4817 | 60.0% | 110 | 9.2000 | 2.1000 |" in table
    assert "2.5000,12.1825,40.0%" in (tmp_path / "training-metrics.csv").read_text(encoding="utf-8")
    if find_spec("matplotlib") is not None:
        assert (tmp_path / "training-curve.png").stat().st_size > 0
