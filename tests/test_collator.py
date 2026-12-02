import pytest

from thaana_ocr.training.collator import apply_assistant_mask, extract_assistant_mask
from thaana_ocr.training.collator import AssistantMaskedCollator, _truncate_sequence


def test_assistant_mask_hides_prompt_tokens():
    assert apply_assistant_mask([7, 8, 9, 10], [0, 0, 1, 1]) == [-100, -100, 9, 10]


def test_empty_assistant_mask_is_rejected():
    with pytest.raises(RuntimeError):
        apply_assistant_mask([1, 2], [0, 0])


def test_collator_masks_the_prompt_when_the_template_has_no_generation_span():
    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            if kwargs["add_generation_prompt"]:
                return {"input_ids": [[1, 2]]}
            return {"input_ids": [[1, 2, 3, 4]], "assistant_masks": [[0, 0, 0, 0]]}

    collator = AssistantMaskedCollator(Processor())
    mask = collator._mask_from_prompt_prefix(
        [{"role": "user"}, {"role": "assistant"}],
        [1, 2, 3, 4],
    )

    assert mask == [0, 0, 1, 1]
    assert apply_assistant_mask([1, 2, 3, 4], mask) == [-100, -100, 3, 4]


def test_collator_refuses_to_invent_a_mask():
    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["return_assistant_tokens_mask"] is True
            assert kwargs["enable_thinking"] is False
            return {"input_ids": [[1, 2, 3]]}

    with pytest.raises(RuntimeError, match="assistant token mask"):
        AssistantMaskedCollator(Processor())([{"messages": []}])


def test_collator_keeps_the_prompt_and_drops_the_tail_past_the_length_cap():
    class Tokens:
        def __init__(self, values):
            self.values = list(values)
            self.shape = (1, len(self.values))

        def dim(self):
            return 2

        def __getitem__(self, item):
            index = item[-1] if isinstance(item, tuple) else item
            return Tokens(self.values[index])

    clipped = _truncate_sequence(
        {
            "input_ids": Tokens([1, 2, 3, 4, 5]),
            "attention_mask": Tokens([1, 1, 1, 1, 1]),
            "labels": Tokens([-100, -100, 3, 4, 5]),
        },
        4,
    )

    assert clipped["input_ids"].values == [1, 2, 3, 4]
    assert clipped["labels"].values == [-100, -100, 3, 4]
    assert clipped["attention_mask"].values == [1, 1, 1, 1]


def test_extract_accepts_either_mask_key():
    assert extract_assistant_mask({"assistant_tokens_mask": [0, 1]}) == [0, 1]
