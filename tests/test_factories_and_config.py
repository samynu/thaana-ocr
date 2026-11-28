from pathlib import Path

import pytest

from thaana_ocr.layout.factory import build_layout_detector
from thaana_ocr.ocr.gemma4 import SUPPORTED_IMAGE_TOKEN_BUDGETS, apply_image_token_budget
from thaana_ocr.tables.factory import build_table_recognizer
from thaana_ocr.training.config import load_training_config
from thaana_ocr.training.model import is_vision_or_audio


def test_image_token_budget_is_applied_only_to_existing_attributes():
    class Processor:
        max_image_tokens = 70

    processor = Processor()
    applied = apply_image_token_budget(processor, 1120)

    assert applied == ["Processor.max_image_tokens"]
    assert processor.max_image_tokens == 1120


def test_image_token_budget_rejects_unsupported_values():
    with pytest.raises(ValueError):
        apply_image_token_budget(object(), 100)


def test_supported_budgets_match_the_model_card():
    assert SUPPORTED_IMAGE_TOKEN_BUDGETS == (70, 140, 280, 560, 1120)


def test_factories_default_to_noop_adapters():
    assert type(build_layout_detector()).__name__ == "NoOpLayoutDetector"
    assert type(build_table_recognizer("noop")).__name__ == "NoOpTableRecognizer"
    with pytest.raises(ValueError):
        build_layout_detector("missing")


def test_l40s_config_keeps_the_documented_budget():
    config_path = Path(__file__).resolve().parents[1] / "configs" / "training-l40s.yaml"
    config = load_training_config(config_path)
    assert config["model"]["name"] == "google/gemma-4-E4B-it"
    assert config["model"]["max_image_tokens"] == 560
    assert config["model"]["freeze_vision_encoder"] is True
    assert config["lora"]["rank"] == 16
    assert config["training"]["save_strategy"] == "steps"
    assert config["training"]["save_steps"] == 500
    assert config["training"]["save_total_limit"] == 2
    assert config["training"]["logging_steps"] == 10
    assert config["training"]["evaluation_strategy"] == "epoch"


def test_vision_markers_do_not_match_language_projections():
    assert is_vision_or_audio("model.vision_tower.encoder.layers.0.self_attn.q_proj")
    assert is_vision_or_audio("model.audio_tower.layers.0")
    assert not is_vision_or_audio("model.language_model.layers.0.self_attn.q_proj")
    assert not is_vision_or_audio("model.layers.0.mlp.gate_proj")
