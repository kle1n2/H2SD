"""HHSD privileged-teacher input construction.

The public HHSD pipeline is deliberately offline during training: successful
rollouts are rephrased, while unsuccessful rollouts consume the pre-generated
top-level ``hint`` field.  This module never calls an external API.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from verl import DataProto
from verl.utils.model import compute_position_id_with_mask
from verl.utils.torch_functional import postprocess_data


def _as_messages(raw_prompt: Any) -> list[dict[str, str]]:
    if isinstance(raw_prompt, np.ndarray):
        raw_prompt = raw_prompt.tolist()
    if isinstance(raw_prompt, list):
        messages = []
        for item in raw_prompt:
            if isinstance(item, dict) and "role" in item and "content" in item:
                messages.append({"role": item["role"], "content": str(item["content"])})
        if messages:
            return messages
    return [{"role": "user", "content": str(raw_prompt)}]


def _remove_thinking_trace(text: str) -> str:
    import re

    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _pick_non_tensor(values: Any, idx: int) -> Any:
    if values is None or idx >= len(values):
        return None
    return values[idx]


def _extract_ground_truth(batch: DataProto, idx: int) -> str:
    reward_model = batch.non_tensor_batch.get("reward_model", None)
    if reward_model is not None and idx < len(reward_model) and isinstance(reward_model[idx], dict):
        value = reward_model[idx].get("ground_truth", None)
        if value is not None:
            return str(value)

    extra_info = batch.non_tensor_batch.get("extra_info", None)
    if extra_info is not None and idx < len(extra_info) and isinstance(extra_info[idx], dict):
        for key in ("ground_truth", "final_answer", "solution"):
            if key in extra_info[idx] and extra_info[idx][key] is not None:
                return str(extra_info[idx][key])
    return ""


def _extract_offline_teacher_hint(batch: DataProto, idx: int) -> str:
    """Return the verified, pre-generated hint for one training sample."""
    value = _pick_non_tensor(batch.non_tensor_batch.get("hint", None), idx)
    if value is not None:
        return _remove_thinking_trace(str(value))

    extra_info = _pick_non_tensor(batch.non_tensor_batch.get("extra_info", None), idx)
    if isinstance(extra_info, dict):
        value = extra_info.get("hint")
        if value is not None:
            return _remove_thinking_trace(str(value))
    return ""


def _extract_prompt_text(batch: DataProto, idx: int) -> str:
    raw_messages = _as_messages(batch.non_tensor_batch["raw_prompt"][idx])
    return raw_messages[-1]["content"] if raw_messages else ""


def _decode_response(batch: DataProto, tokenizer: Any, idx: int) -> str:
    response_ids = batch.batch["responses"][idx]
    response_mask = batch.batch.get("response_mask", None)
    if response_mask is not None:
        valid_length = int(response_mask[idx].sum().item())
        response_ids = response_ids[:valid_length]
    return tokenizer.decode(response_ids, skip_special_tokens=True)


def _is_correct(batch: DataProto, idx: int, tokenizer: Any) -> bool:
    non_tensor = batch.non_tensor_batch
    for key in ("exact_match", "acc"):
        value = _pick_non_tensor(non_tensor.get(key, None), idx)
        if value is not None:
            try:
                return float(value) == 1.0
            except (TypeError, ValueError):
                return str(value).strip().lower() in {"1", "1.0", "true"}

    for key in ("token_level_rewards", "token_level_scores"):
        rewards = batch.batch.get(key, None)
        if rewards is not None:
            return float(rewards[idx].sum().item()) == 1.0

    ground_truth = _extract_ground_truth(batch, idx)
    if not ground_truth:
        return False
    from hhsd.tasks import compute_score

    data_source = _pick_non_tensor(non_tensor.get("data_source", None), idx)
    extra_info = _pick_non_tensor(non_tensor.get("extra_info", None), idx)
    result = compute_score(
        data_source=str(data_source),
        solution_str=_decode_response(batch, tokenizer, idx),
        ground_truth=ground_truth,
        extra_info=extra_info if isinstance(extra_info, dict) else None,
    )
    return float(result.get("exact_match", result.get("acc", result["score"]))) == 1.0


class _SafeFormatDict(dict):
    def __missing__(self, key: str) -> str:
        return ""


def _render_template(template: str, **kwargs: Any) -> str:
    safe_kwargs = _SafeFormatDict({key: "" if value is None else str(value) for key, value in kwargs.items()})
    try:
        return template.format_map(safe_kwargs)
    except Exception:
        return template


def build_rlsd_teacher_inputs(
    batch: DataProto,
    tokenizer: Any,
    max_prompt_length: int,
    max_response_length: int,
    prompt_truncation: str,
    teacher_enable_thinking: bool | None,
    rephrase_system_prompt: str,
    rephrase_user_template: str,
    teacher_hint_system_prompt: str,
    teacher_hint_user_template: str,
    teacher_feedback_source: str = "offline",
) -> tuple[DataProto, dict[str, float], list[bool]]:
    """Build teacher inputs for the two HHSD branches.

    Correct samples use the task-specific rephrase prompt.  Incorrect samples
    require a non-empty dataset ``hint`` and use the task-specific self-teacher
    prompt.  The teacher scores the student's existing response tokens; it does
    not generate a new target.
    """
    if "raw_prompt" not in batch.non_tensor_batch:
        raise ValueError("RLSD teacher requires raw_prompt in non_tensor_batch.")

    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    original_responses = batch.batch["responses"].clone()
    original_response_mask = batch.batch["response_mask"].clone()
    original_response_length = original_responses.shape[-1]
    if max_response_length <= 0:
        raise ValueError(f"RLSD max_response_length must be positive, got {max_response_length}")

    teacher_response_mask = original_response_mask.clone()
    if original_response_length > max_response_length:
        responses = original_responses[:, :max_response_length].contiguous()
        response_mask = original_response_mask[:, :max_response_length].contiguous()
        teacher_response_mask[:, max_response_length:] = 0
    else:
        responses = original_responses
        response_mask = original_response_mask

    teacher_input_ids = []
    teacher_attention_mask = []
    teacher_sys_prompt_log: list[str] = [""] * len(batch)
    teacher_user_prompt_log: list[str] = [""] * len(batch)
    branch_counts = {
        "correct_rephrase": 0,
        "incorrect_hint": 0,
    }
    teacher_feedback_source = str(teacher_feedback_source or "offline").strip().lower()
    if teacher_feedback_source != "offline":
        raise ValueError(
            "HHSD training only supports teacher_feedback_source='offline'; "
            "generate and verify hints before training."
        )
    correct_per_sample: list[bool] = []
    update_per_sample: list[bool] = []
    sample_contexts: list[dict[str, Any]] = []

    for i in range(len(batch)):
        prompt_text = _extract_prompt_text(batch, i)
        response_text = _decode_response(batch, tokenizer, i)
        uid_values = batch.non_tensor_batch.get("uid", None)
        uid = str(_pick_non_tensor(uid_values, i) or i)

        sample_is_correct = _is_correct(batch, i, tokenizer)
        correct_per_sample.append(sample_is_correct)
        sample_should_update = True
        if sample_is_correct:
            branch = "correct_rephrase"
            sys_prompt = rephrase_system_prompt
            user_prompt_template = rephrase_user_template
            user_prompt_kwargs = {"first_response": response_text}
            messages = None
        else:
            messages = None
            branch = "incorrect_hint"
            hint_text = _extract_offline_teacher_hint(batch, i)
            if not hint_text:
                raise ValueError(
                    "HHSD training requires a non-empty top-level 'hint' field "
                    f"for sample index {i} (uid={uid!r})."
                )
            sys_prompt = teacher_hint_system_prompt
            user_prompt_template = teacher_hint_user_template
            user_prompt_kwargs = {"hint_text": hint_text, "hint_yaml": hint_text}
        data_source = _pick_non_tensor(batch.non_tensor_batch.get("data_source"), i)
        if str(data_source) == "sudoku":
            import re
            from hhsd.tasks.base import load_prompt

            match = re.search(r"\b(6|8)x\1\b", prompt_text)
            if match is None:
                raise ValueError(f"Sudoku sample {i} must specify 6x6 or 8x8")
            size = match[1]
            directory = "rephrase" if sample_is_correct else "self_teacher"
            sys_prompt = load_prompt(f"{directory}/sudoku{size}x{size}_system.txt")
        branch_counts[branch] += 1
        update_per_sample.append(sample_should_update)
        sample_contexts.append(
            {
                "index": i,
                "sys_prompt": sys_prompt,
                "user_prompt_template": user_prompt_template,
                "user_prompt_kwargs": user_prompt_kwargs,
                "prompt_text": prompt_text,
                "response_text": response_text,
                "messages": messages,
            }
        )

    for context in sample_contexts:
        i = context["index"]
        user_prompt_kwargs = dict(context["user_prompt_kwargs"])

        messages = context.get("messages")
        if messages is None:
            user_prompt = _render_template(
                context["user_prompt_template"],
                prompt=context["prompt_text"],
                response=context["response_text"],
                previous_attempt=context["response_text"],
                **user_prompt_kwargs,
            )
            messages = [{"role": "system", "content": context["sys_prompt"]}, {"role": "user", "content": user_prompt}]

        sys_log_text = ""
        user_log_text = ""
        for msg in messages:
            role = msg.get("role")
            content = msg.get("content", "")
            if role == "system" and not sys_log_text:
                sys_log_text = content
            elif role == "user":
                user_log_text = user_log_text + "\n\n" + content if user_log_text else content
        teacher_sys_prompt_log[i] = sys_log_text
        teacher_user_prompt_log[i] = user_log_text

        apply_chat_template_kwargs = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        # RLSD 与当前 SDAIO tokenizer 的 thinking 开关保持一致，
        # 但这只影响 teacher prompt 的编码方式，不会走 SDPO 的 reprompt 语义。
        if teacher_enable_thinking is not None:
            apply_chat_template_kwargs["enable_thinking"] = teacher_enable_thinking

        privileged_prompt = tokenizer.apply_chat_template(messages, **apply_chat_template_kwargs)
        encoded = tokenizer(privileged_prompt, return_tensors="pt", add_special_tokens=False)
        prompt_ids, prompt_mask = postprocess_data(
            encoded["input_ids"],
            encoded["attention_mask"],
            max_prompt_length,
            pad_token_id=pad_token_id,
            left_pad=True,
            truncation=prompt_truncation,
        )

        full_input_ids = torch.cat([prompt_ids, responses[i].unsqueeze(0)], dim=-1)
        full_attention_mask = torch.cat([prompt_mask, response_mask[i].unsqueeze(0).to(prompt_mask.dtype)], dim=-1)
        teacher_input_ids.append(full_input_ids.squeeze(0))
        teacher_attention_mask.append(full_attention_mask.squeeze(0))

    teacher_input_ids = torch.stack(teacher_input_ids, dim=0)
    teacher_attention_mask = torch.stack(teacher_attention_mask, dim=0)
    teacher_position_ids = compute_position_id_with_mask(teacher_attention_mask)

    tensors = {
        "input_ids": teacher_input_ids,
        "attention_mask": teacher_attention_mask,
        "position_ids": teacher_position_ids,
        "responses": responses,
        "response_mask": response_mask,
        "rlsd_teacher_response_mask": teacher_response_mask,
        "rlsd_update_seq_per_sample": torch.tensor(update_per_sample, dtype=torch.float32),
    }
    if "prompts" in batch.batch.keys():
        tensors["prompts"] = batch.batch["prompts"].clone()

    denom = max(len(batch), 1)
    metrics = {
        "rlsd/teacher_branch_correct_rephrase_fraction": float(branch_counts["correct_rephrase"] / denom),
        "rlsd/teacher_branch_incorrect_hint_fraction": float(branch_counts["incorrect_hint"] / denom),
        "rlsd/teacher_online_api_calls": 0.0,
        "rlsd/teacher_update_sample_fraction": float(sum(1 for value in update_per_sample if value) / denom),
        "rlsd/teacher_response_budget": float(max_response_length),
        "rlsd/teacher_response_truncated_fraction": float(
            (original_response_mask[:, max_response_length:].sum(dim=-1) > 0).float().mean().item()
            if original_response_length > max_response_length
            else 0.0
        ),
    }
    uid_values = batch.non_tensor_batch.get("uid", np.array([str(i) for i in range(len(batch))], dtype=object))
    return DataProto.from_dict(
        tensors=tensors,
        non_tensors={
            "uid": uid_values,
            "rlsd_teacher_system_prompt": np.array(teacher_sys_prompt_log, dtype=object),
            "rlsd_teacher_user_prompt": np.array(teacher_user_prompt_log, dtype=object),
        },
    ), metrics, correct_per_sample


def attach_teacher_log_probs(
    batch: DataProto,
    teacher_output: DataProto,
    output_key: str = "rlsd_teacher_log_probs",
    target_response_length: int | None = None,
) -> DataProto:
    tensor_key = "ref_log_prob" if "ref_log_prob" in teacher_output.batch.keys() else output_key
    log_probs = teacher_output.batch[tensor_key].float()
    if target_response_length is not None and log_probs.shape[-1] != target_response_length:
        if log_probs.shape[-1] > target_response_length:
            log_probs = log_probs[:, :target_response_length].contiguous()
        else:
            pad_shape = list(log_probs.shape)
            pad_shape[-1] = target_response_length - log_probs.shape[-1]
            log_probs = torch.cat([log_probs, log_probs.new_zeros(pad_shape)], dim=-1)
    return batch.union(DataProto.from_dict(tensors={output_key: log_probs}))
