import pytest

from thaana_ocr.training.collator import apply_assistant_mask, extract_assistant_mask
from thaana_ocr.training.collator import AssistantMaskedCollator


def test_assistant_mask_hides_prompt_tokens():
    assert apply_assistant_mask([7, 8, 9, 10], [0, 0, 1, 1]) == [-100, -100, 9, 10]


def test_empty_assistant_mask_is_rejected():
    with pytest.raises(RuntimeError):
        apply_assistant_mask([1, 2], [0, 0])


def test_collator_refuses_to_invent_a_mask():
    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["return_assistant_tokens_mask"] is True
            assert kwargs["enable_thinking"] is False
            return {"input_ids": [[1, 2, 3]]}

    with pytest.raises(RuntimeError, match="assistant token mask"):
        AssistantMaskedCollator(Processor())([{"messages": []}])


def test_extract_accepts_either_mask_key():
    assert extract_assistant_mask({"assistant_tokens_mask": [0, 1]}) == [0, 1]
