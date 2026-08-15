"""Assistant-only tokenization for APPWorld code-action SFT rows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


def as_token_list(value: Any) -> list[int]:
    if isinstance(value, torch.Tensor):
        value = value.tolist()
    if value and isinstance(value[0], list):
        value = value[0]
    return value


def encode_last_assistant_action(
    sample: dict[str, Any],
    tokenizer: Any,
    max_length: int = 32_768,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """Mask the full history and supervise only the current Python action."""
    messages = sample["messages"]
    common = {"tokenize": True, "enable_thinking": enable_thinking}
    context_ids = as_token_list(
        tokenizer.apply_chat_template(
            messages[:-1], add_generation_prompt=True, **common
        )
    )
    full_ids = as_token_list(
        tokenizer.apply_chat_template(
            messages, add_generation_prompt=False, **common
        )
    )
    if full_ids[: len(context_ids)] != context_ids:
        raise ValueError("The chat template generation prefix does not match the full sample")
    if len(full_ids) > max_length:
        raise ValueError(f"Sample length {len(full_ids)} exceeds max_length={max_length}")

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": [-100] * len(context_ids) + full_ids[len(context_ids) :],
        "metadata": sample.get("metadata", {}),
    }


@dataclass
class LastAssistantActionCollator:
    tokenizer: Any
    pad_to_multiple_of: int = 8

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        max_length = max(len(item["input_ids"]) for item in features)
        max_length = (
            (max_length + self.pad_to_multiple_of - 1) // self.pad_to_multiple_of
        ) * self.pad_to_multiple_of

        def pad(values: list[int], value: int) -> list[int]:
            return values + [value] * (max_length - len(values))

        return {
            "input_ids": torch.tensor(
                [pad(item["input_ids"], pad_id) for item in features], dtype=torch.long
            ),
            "attention_mask": torch.tensor(
                [pad(item["attention_mask"], 0) for item in features], dtype=torch.long
            ),
            "labels": torch.tensor(
                [pad(item["labels"], -100) for item in features], dtype=torch.long
            ),
        }
