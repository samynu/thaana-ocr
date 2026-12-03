from pathlib import Path

import pytest

from thaana_ocr.layout.factory import build_layout_detector
from thaana_ocr.ocr.gemma4 import (
    STRUCTURE_PROMPT,
    SUPPORTED_IMAGE_TOKEN_BUDGETS,
    apply_image_token_budget,
    resolve_inference_settings,
)
from thaana_ocr.tables.factory import build_table_recognizer
from thaana_ocr.training.config import load_training_config
from thaana_ocr.training.model import _VISION_EXCLUDE, is_vision_or_audio
from thaana_ocr.training.schedule import optimizer_warmup_steps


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


def test_cuda_adapter_inference_matches_the_training_load():
    assert resolve_inference_settings(
        adapter_path="outputs/thaana-gemma-e4b",
        load_in_4bit=None,
        max_image_tokens=None,
    ) == (True, 560)
    assert resolve_inference_settings(
        adapter_path=None,
        load_in_4bit=None,
        max_image_tokens=None,
    ) == (False, 1120)
    assert resolve_inference_settings(
        adapter_path="outputs/thaana-gemma-e4b",
        load_in_4bit=None,
        max_image_tokens=1120,
    ) == (True, 1120)


def test_structure_prompt_asks_the_base_model_for_markdown():
    assert "GitHub-flavored Markdown" in STRUCTURE_PROMPT
    assert "Markdown table" in STRUCTURE_PROMPT
    assert "Return only the Markdown." in STRUCTURE_PROMPT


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


def test_warmup_ratio_becomes_optimizer_steps_for_the_full_set():
    assert optimizer_warmup_steps(
        52864,
        batch_size=1,
        gradient_accumulation=8,
        epochs=3,
        warmup_ratio=0.05,
    ) == 991


def test_vision_exclude_matches_full_module_paths():
    import re

    assert re.fullmatch(_VISION_EXCLUDE, "model.vision_tower.encoder.layers.0.self_attn.q_proj")
    assert re.fullmatch(_VISION_EXCLUDE, "model.audio_tower.layers.0.mlp.gate_proj")
    assert re.fullmatch(
        _VISION_EXCLUDE, "model.language_model.layers.0.self_attn.q_proj"
    ) is None


def test_vision_markers_do_not_match_language_projections():
    assert is_vision_or_audio("model.vision_tower.encoder.layers.0.self_attn.q_proj")
    assert is_vision_or_audio("model.audio_tower.layers.0")
    assert not is_vision_or_audio("model.language_model.layers.0.self_attn.q_proj")
    assert not is_vision_or_audio("model.layers.0.mlp.gate_proj")
