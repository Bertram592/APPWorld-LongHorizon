"""Reward manager for APPWorld veRL multi-turn rollouts."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch

from verl import DataProto
from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase
from verl.workers.reward_manager.abstract import AbstractRewardManager


def _last_score(turn_scores: Any) -> float:
    if turn_scores is None:
        return 0.0
    if isinstance(turn_scores, torch.Tensor):
        if turn_scores.numel() == 0:
            return 0.0
        return float(turn_scores.flatten()[-1].item())
    if hasattr(turn_scores, "tolist"):
        turn_scores = turn_scores.tolist()
    if isinstance(turn_scores, (list, tuple)):
        if not turn_scores:
            return 0.0
        return float(turn_scores[-1])
    return float(turn_scores)


EXTRA_INFO_KEYS = (
    "progress",
    "process_score",
    "outcome_score",
    "num_execution_errors",
    "error_penalty",
    "reward_mode",
    "reason",
    "turns",
    "num_code_actions",
    "claimed_complete",
    "verifier_success",
    "delta_phi",
    "delta_process_reward",
    "delta_reward",
    "behavior_reward",
    "behavior_reward_sum",
    "positive_behavior_turns",
    "nonzero_behavior_turns",
    "api_success_reward",
    "db_change_reward",
    "execution_error_penalty",
    "repeated_error_penalty",
    "no_progress_penalty",
    "db_changed",
    "api_call_success",
    "no_progress_turns",
    "cumulative_process_reward",
    "verifier_phi",
    "verifier_num_tests",
    "delta_reward_sum",
    "positive_delta_turns",
    "nonzero_delta_turns",
)

EXTRA_INFO_DEFAULTS = {
    "progress": 0.0,
    "process_score": 0.0,
    "outcome_score": 0.0,
    "num_execution_errors": 0,
    "error_penalty": 0.0,
    "reward_mode": "binary",
    "reason": "unknown",
    "turns": 0,
    "num_code_actions": 0,
    "claimed_complete": False,
    "verifier_success": False,
    "delta_phi": 0.0,
    "delta_process_reward": 0.0,
    "delta_reward": 0.0,
    "behavior_reward": 0.0,
    "behavior_reward_sum": 0.0,
    "positive_behavior_turns": 0,
    "nonzero_behavior_turns": 0,
    "api_success_reward": 0.0,
    "db_change_reward": 0.0,
    "execution_error_penalty": 0.0,
    "repeated_error_penalty": 0.0,
    "no_progress_penalty": 0.0,
    "db_changed": False,
    "api_call_success": False,
    "no_progress_turns": 0,
    "cumulative_process_reward": 0.0,
    "verifier_phi": 0.0,
    "verifier_num_tests": 0,
    "delta_reward_sum": 0.0,
    "positive_delta_turns": 0,
    "nonzero_delta_turns": 0,
}


def _reward_extra_info(
    score: float,
    task_id: Any = None,
    extras: dict[str, Any] | None = None,
) -> dict[str, Any]:
    extras = extras or {}
    acc = float(bool(extras["verifier_success"])) if "verifier_success" in extras else score
    info = {
        "score": score,
        "acc": acc,
        "reward": score,
        "task_id": task_id,
    }
    for key in EXTRA_INFO_KEYS:
        info[key] = extras.get(key, EXTRA_INFO_DEFAULTS[key])
    return info


def _get_turn_scores(non_tensor_batch: dict[str, Any]) -> Any:
    if "turn_scores" in non_tensor_batch:
        return non_tensor_batch.get("turn_scores")
    tool_extra_fields = non_tensor_batch.get("tool_extra_fields")
    if isinstance(tool_extra_fields, dict):
        return tool_extra_fields.get("turn_scores")
    return None


def _as_float_list(values: Any) -> list[float]:
    if values is None:
        return []
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().flatten().tolist()
    elif hasattr(values, "tolist"):
        values = values.tolist()
    if isinstance(values, (list, tuple)):
        output = []
        for value in values:
            try:
                output.append(float(value))
            except (TypeError, ValueError):
                output.append(0.0)
        return output
    try:
        return [float(values)]
    except (TypeError, ValueError):
        return []


def _assistant_segment_ends(response_mask: torch.Tensor) -> list[int]:
    mask = response_mask.detach().cpu().bool().tolist()
    ends: list[int] = []
    in_segment = False
    for index, valid in enumerate(mask):
        if valid:
            in_segment = True
            continue
        if in_segment:
            ends.append(index - 1)
            in_segment = False
    if in_segment:
        ends.append(len(mask) - 1)
    return ends


def _last_valid_index(response_mask: torch.Tensor) -> int:
    indices = torch.nonzero(response_mask.bool(), as_tuple=False)
    if indices.numel() == 0:
        return 0
    return int(indices.flatten()[-1].item())


def _assign_turn_scores(
    reward_row: torch.Tensor,
    response_mask: torch.Tensor,
    turn_scores: list[float],
) -> bool:
    if not turn_scores:
        return False
    segment_ends = _assistant_segment_ends(response_mask)
    if not segment_ends:
        return False
    aligned_scores = turn_scores[-len(segment_ends) :]
    aligned_ends = segment_ends[-len(aligned_scores) :]
    for score, index in zip(aligned_scores, aligned_ends, strict=False):
        reward_row[index] += float(score)
    return True


def _get_task_id(non_tensor_batch: dict[str, Any]) -> Any:
    extra_info = non_tensor_batch.get("extra_info", {})
    if isinstance(extra_info, dict) and "task_id" in extra_info:
        return extra_info["task_id"]
    tool_extra_fields = non_tensor_batch.get("tool_extra_fields")
    if isinstance(tool_extra_fields, dict):
        extras = tool_extra_fields.get("extras")
        if isinstance(extras, dict) and "task_id" in extras:
            return extras["task_id"]
    return None


def _get_last_extras(non_tensor_batch: dict[str, Any]) -> dict[str, Any]:
    extras = non_tensor_batch.get("extras")
    tool_extra_fields = non_tensor_batch.get("tool_extra_fields")
    if extras is None and isinstance(tool_extra_fields, dict):
        extras = tool_extra_fields.get("extras")
    if hasattr(extras, "tolist"):
        extras = extras.tolist()
    if isinstance(extras, (list, tuple)):
        for item in reversed(extras):
            if isinstance(item, dict):
                return item
        return {}
    if isinstance(extras, dict):
        return extras
    return {}


def _has_delta_turn_scores(data: DataProto) -> bool:
    for i in range(len(data)):
        item = data[i]
        turn_scores = _as_float_list(_get_turn_scores(item.non_tensor_batch))
        if not turn_scores:
            continue
        extras = _get_last_extras(item.non_tensor_batch)
        if str(extras.get("reward_mode", "binary")) == "delta":
            return True
    return False


class AppWorldTurnRewardManager(AbstractRewardManager, RewardManagerBase):
    """Use the final reward emitted by AppWorldInteraction.

    ToolAgentLoop stores Interaction rewards in non_tensor_batch["turn_scores"].
    This manager writes the last turn score to the final response token.
    """

    def __init__(self, config: Any, tokenizer: Any, compute_score: Any = None, **kwargs: Any):
        self.config = config
        self.tokenizer = tokenizer
        self.compute_score = compute_score
        self.loop = None

    def __call__(self, data, return_dict: bool = False):
        if "rm_scores" in data.batch.keys() and not _has_delta_turn_scores(data):
            reward_from_rm_scores = self._extract_reward_from_rm_scores(data, return_dict)
            if reward_from_rm_scores is not None:
                return reward_from_rm_scores

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)

        for i in range(len(data)):
            item = data[i]
            response_mask = item.batch["response_mask"]
            reward_index = _last_valid_index(response_mask)

            turn_scores = _as_float_list(_get_turn_scores(item.non_tensor_batch))
            task_id = _get_task_id(item.non_tensor_batch)
            extras = _get_last_extras(item.non_tensor_batch)
            reward_mode = str(extras.get("reward_mode", "binary"))
            use_turn_scores = reward_mode == "delta"
            if use_turn_scores:
                assigned = _assign_turn_scores(reward_tensor[i], response_mask, turn_scores)
                if not assigned:
                    reward_tensor[i, reward_index] = _last_score(turn_scores)
            else:
                reward_tensor[i, reward_index] = _last_score(turn_scores)

            score = float(reward_tensor[i].sum().item())
            extras = dict(extras)
            if reward_mode == "delta":
                process_scores = turn_scores[:-1] if len(turn_scores) > 1 else []
                extras["delta_reward_sum"] = float(sum(process_scores))
                extras["positive_delta_turns"] = sum(1 for value in process_scores if value > 0)
                extras["nonzero_delta_turns"] = sum(1 for value in process_scores if abs(value) > 1e-12)

            for key, value in _reward_extra_info(score, task_id, extras).items():
                reward_extra_info[key].append(value)

        if return_dict:
            return {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info}
        return reward_tensor

    async def run_single(self, data: DataProto) -> dict[str, Any]:
        assert len(data) == 1, "AppWorldTurnRewardManager only supports single data item"
        item = data[0]
        score = _last_score(_get_turn_scores(item.non_tensor_batch))
        task_id = _get_task_id(item.non_tensor_batch)
        extras = _get_last_extras(item.non_tensor_batch)
        return {
            "reward_score": score,
            "reward_extra_info": _reward_extra_info(score, task_id, extras),
        }
