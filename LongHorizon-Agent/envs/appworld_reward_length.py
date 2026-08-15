"""Length-penalized reward manager for APPWorld veRL rollouts."""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any

import torch

from verl import DataProto
from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase
from verl.workers.reward_manager.abstract import AbstractRewardManager

from envs.appworld_reward import (
    _get_last_extras,
    _get_task_id,
    _get_turn_scores,
    _last_score,
    _reward_extra_info,
)


class AppWorldTurnRewardManager(AbstractRewardManager, RewardManagerBase):
    """Apply a small response-length penalty on top of APPWorld process reward.

    The launcher still imports ``AppWorldTurnRewardManager`` by name; this file
    provides a separate implementation so existing experiments keep using
    ``appworld_reward.py`` unchanged.
    """

    def __init__(self, config: Any, tokenizer: Any, compute_score: Any = None, **kwargs: Any):
        self.config = config
        self.tokenizer = tokenizer
        self.compute_score = compute_score
        self.loop = None
        self.length_penalty_coef = float(os.environ.get("APPWORLD_LENGTH_PENALTY_COEF", "0.02"))
        self.length_penalty_max_tokens = int(
            os.environ.get("APPWORLD_LENGTH_PENALTY_MAX_TOKENS", "2048")
        )
        self.penalize_success = os.environ.get("APPWORLD_LENGTH_PENALTY_SUCCESS", "0") == "1"

    def __call__(self, data, return_dict: bool = False):
        reward_from_rm_scores = self._extract_reward_from_rm_scores(data, return_dict)
        if reward_from_rm_scores is not None:
            return reward_from_rm_scores

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)

        for i in range(len(data)):
            item = data[i]
            valid_response_length, reward_index = self._response_length_and_index(item)

            base_score = _last_score(_get_turn_scores(item.non_tensor_batch))
            task_id = _get_task_id(item.non_tensor_batch)
            extras = _get_last_extras(item.non_tensor_batch)
            score, length_penalty = self._apply_length_penalty(
                base_score,
                valid_response_length,
                extras,
            )
            reward_tensor[i, reward_index] = score

            info = _reward_extra_info(score, task_id, extras)
            info.update(
                {
                    "base_score": base_score,
                    "score_after_length_penalty": score,
                    "response_tokens": valid_response_length,
                    "length_penalty": length_penalty,
                    "length_penalty_coef": self.length_penalty_coef,
                    "length_penalty_max_tokens": self.length_penalty_max_tokens,
                }
            )
            for key, value in info.items():
                reward_extra_info[key].append(value)

        if return_dict:
            return {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info}
        return reward_tensor

    async def run_single(self, data: DataProto) -> dict[str, Any]:
        assert len(data) == 1, "AppWorldTurnRewardManager only supports single data item"
        item = data[0]
        valid_response_length, _ = self._response_length_and_index(item)
        base_score = _last_score(_get_turn_scores(item.non_tensor_batch))
        task_id = _get_task_id(item.non_tensor_batch)
        extras = _get_last_extras(item.non_tensor_batch)
        score, length_penalty = self._apply_length_penalty(
            base_score,
            valid_response_length,
            extras,
        )
        info = _reward_extra_info(score, task_id, extras)
        info.update(
            {
                "base_score": base_score,
                "score_after_length_penalty": score,
                "response_tokens": valid_response_length,
                "length_penalty": length_penalty,
                "length_penalty_coef": self.length_penalty_coef,
                "length_penalty_max_tokens": self.length_penalty_max_tokens,
            }
        )
        return {"reward_score": score, "reward_extra_info": info}

    def _response_length_and_index(self, item: DataProto) -> tuple[int, int]:
        try:
            response_mask = item.batch["response_mask"]
        except KeyError:
            response_mask = None

        responses = item.batch["responses"]
        if response_mask is not None:
            valid_response_length = int(response_mask.sum().item())
            reward_index = max(min(valid_response_length, responses.numel()) - 1, 0)
            return valid_response_length, reward_index

        flat_responses = responses.flatten()
        pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            valid_response_length = int(flat_responses.numel())
        else:
            valid_response_length = int((flat_responses != pad_token_id).sum().item())
        reward_index = max(min(valid_response_length, flat_responses.numel()) - 1, 0)
        return valid_response_length, reward_index

    def _apply_length_penalty(
        self,
        base_score: float,
        response_tokens: int,
        extras: dict[str, Any],
    ) -> tuple[float, float]:
        if bool(extras.get("verifier_success", False)) and not self.penalize_success:
            return float(base_score), 0.0

        length_ratio = min(max(response_tokens, 0) / self.length_penalty_max_tokens, 1.0)
        length_penalty = self.length_penalty_coef * length_ratio
        return float(base_score) - float(length_penalty), float(length_penalty)
