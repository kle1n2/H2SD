# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Single Process Actor
"""

import logging
import os
from types import SimpleNamespace
from typing import Optional

import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.tensor import DTensor

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.trainer.ppo.core_algos import (
    agg_loss,
    compute_policy_loss_vanilla,
    compute_self_distillation_loss,
    compute_srpo_entropy_weights,
    get_policy_loss_fn,
    kl_penalty,
)
from verl.utils.attention_utils import index_first_axis, pad_input, rearrange, unpad_input
from verl.utils.device import get_device_id, get_device_name
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.memory_utils import (
    format_batch_debug_summary,
    is_memory_debug_verbose_enabled,
    log_memory_debug,
)
from verl.utils.profiler import GPUMemoryLogger
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import prepare_dynamic_batch, restore_dynamic_batch
from verl.utils.torch_dtypes import PrecisionType
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import gather_outputs_and_unpad, slice_input_tensor, ulysses_pad, ulysses_pad_and_slice_inputs
from verl.workers.actor import BasePPOActor
from verl.workers.config import ActorConfig

__all__ = ["DataParallelPPOActor"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class TrustRegionTeacher(nn.Module):
    def __init__(self, ref_module: nn.Module, student_module: nn.Module, mix_coef: float) -> None:
        super().__init__()
        self.ref_module = ref_module
        self.student_module = student_module
        self.mix_coef = float(mix_coef)

    def forward(self, *args, **kwargs):
        ref_out = self.ref_module(*args, **kwargs)
        student_out = self.student_module(*args, **kwargs)
        ref_logits = ref_out.logits if hasattr(ref_out, "logits") else ref_out[0]
        student_logits = student_out.logits if hasattr(student_out, "logits") else student_out[0]
        logits = torch.lerp(ref_logits, student_logits, self.mix_coef)
        return SimpleNamespace(logits=logits)


class DataParallelPPOActor(BasePPOActor):
    """FSDP DataParallel PPO Actor or Ref worker

    Args:
        config (ActorConfig): Actor config
        actor_module (nn.Module): Actor or ref module
        actor_optimizer (torch.optim.Optimizer, optional): Actor optimizer. Defaults to None.
    """

    def __init__(self, config: ActorConfig, actor_module: nn.Module, actor_optimizer: torch.optim.Optimizer = None):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        self.teacher_module: Optional[nn.Module] = None
        role = "Ref" if actor_optimizer is None else "Actor"

        self.use_remove_padding = self.config.get("use_remove_padding", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_remove_padding={self.use_remove_padding}")
        self.use_fused_kernels = self.config.get("use_fused_kernels", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_fused_kernels={self.use_fused_kernels}")

        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        self.use_dynamic_bsz = self.config.get("use_dynamic_bsz", False)

        self.use_prefix_grouper = self.config.get("use_prefix_grouper", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_prefix_grouper={self.use_prefix_grouper}")

        if self.config.entropy_from_logits_with_chunking:
            entropy_from_logits = verl_F.entropy_from_logits_with_chunking
        else:
            entropy_from_logits = verl_F.entropy_from_logits

        self.compute_entropy_from_logits = (
            torch.compile(entropy_from_logits, dynamic=True)
            if self.config.get("use_torch_compile", True)  # use torch compile by default
            else entropy_from_logits
        )
        self.device_name = get_device_name()
        self.param_dtype = PrecisionType.to_dtype(self.config.fsdp_config.get("dtype", "bfloat16"))
        if self.param_dtype == torch.float16:
            from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler

            self.scaler = ShardedGradScaler(growth_interval=400)
        else:
            self.scaler = None

        # Sum of squared probabilities computation (for optimal_token_baseline)
        # Only initialize if calculate_sum_pi_squared config is enabled
        if self.config.get("calculate_sum_pi_squared", False):
            self.calculate_sum_pi_squared_from_logits = (
                torch.compile(verl_F.calculate_sum_pi_squared_from_logits, dynamic=True)
                if self.config.get("use_torch_compile", True)
                else verl_F.calculate_sum_pi_squared_from_logits
            )
            assert not (self.use_fused_kernels or self.use_prefix_grouper), (
                "calculate_sum_pi_squared is not supported with "
                f"{self.use_fused_kernels=} or {self.use_prefix_grouper=} for now."
            )

    def _update_teacher(self) -> None:
        self_distillation_cfg = getattr(self.config, "self_distillation", None)
        loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
        if not self_distillation_cfg or loss_mode not in {"sdpo", "srpo"}:
            return
        teacher_regularization = getattr(self_distillation_cfg, "teacher_regularization", "ema")
        if teacher_regularization != "ema":
            return
        update_rate = getattr(self_distillation_cfg, "teacher_update_rate", 0.0)
        if update_rate == 0.0:
            return
        if self.teacher_module is None or self.teacher_module is self.actor_module:
            raise ValueError("EMA teacher requires a separate teacher_module in the actor worker.")
        with torch.no_grad():
            for teacher_param, student_param in zip(
                self.teacher_module.parameters(),
                self.actor_module.parameters(),
            ):
                student_data = student_param.data.to(device=teacher_param.device)
                teacher_param.data.mul_(1.0 - update_rate).add_(student_data, alpha=update_rate)

    def hard_sync_teacher_from_student(self) -> None:
        """RLSD：把 actor_module 的当前参数 hard-copy 给 teacher_module（=ref_module_fsdp）。

        与 _update_teacher 的 EMA 不同，这里是显式的同步窗口（每 N step 一次），
        对应 RLSD 论文里 frozen-between-sync 的 privileged teacher 设定。
        """
        if self.teacher_module is None or self.teacher_module is self.actor_module:
            return
        with torch.no_grad():
            for teacher_param, student_param in zip(
                self.teacher_module.parameters(),
                self.actor_module.parameters(),
            ):
                student_data = student_param.data.to(device=teacher_param.device)
                teacher_param.data.copy_(student_data)

    @staticmethod
    def _has_non_empty_multi_modal_inputs(multi_modal_inputs) -> bool:
        if multi_modal_inputs is None:
            return False
        for inputs in multi_modal_inputs:
            if inputs is None:
                continue
            inputs = getattr(inputs, "data", inputs)
            if isinstance(inputs, dict):
                if not inputs:
                    continue
                for value in inputs.values():
                    if value is None:
                        continue
                    if isinstance(value, torch.Tensor) and value.numel() == 0:
                        continue
                    return True
            else:
                return True
        return False

    def _forward_micro_batch(
        self,
        micro_batch: dict[str, torch.Tensor],
        temperature: float,
        calculate_entropy: bool = False,
        return_all_logps: bool = False,
        distill_topk: Optional[int] = None,
        topk_indices: Optional[torch.Tensor] = None,
        module: Optional[nn.Module] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Returns:
            dict[str, torch.Tensor]:
                log_probs: (bs, response_len)
                if calculate_entropy is True:
                    entropys: (bs, response_len)
                if calculate_sum_pi_squared is False:
                    sum_pi_squared: (bs, response_len)
                if distill_topk or topk_indices is set:
                    topk_logps: (bs, response_len, k)
                    topk_indices: (bs, response_len, k)
        """
        calculate_sum_pi_squared = self.config.get("calculate_sum_pi_squared", False)
        sum_pi_squared_checkpointing = self.config.get("sum_pi_squared_checkpointing", False)
        use_topk = distill_topk is not None or topk_indices is not None
        compute_all_logps = return_all_logps and not use_topk
        return_topk_indices = use_topk and topk_indices is None
        if (return_all_logps or use_topk) and self.use_fused_kernels:
            raise ValueError("Logit distillation requires disabling fused kernels.")

        model = module or self.actor_module

        # PrefixGrouper path for shared-prefix optimization
        if self.use_prefix_grouper:
            can_use_pg = (
                not self.use_remove_padding
                and not self.use_ulysses_sp
                and not self.use_fused_kernels
                and not self.use_dynamic_bsz
                and not return_all_logps
                and not use_topk
            )
            if can_use_pg and "response_mask" in micro_batch and "uid" in micro_batch:
                from verl.trainer.ppo.prefix_grouper_utils import forward_micro_batch_with_prefix_grouper

                return forward_micro_batch_with_prefix_grouper(
                    micro_batch=micro_batch,
                    model=model,
                    temperature=temperature,
                    calculate_entropy=calculate_entropy,
                    device_name=self.device_name,
                    param_dtype=self.param_dtype,
                    use_chunking_entropy=self.config.get("entropy_from_logits_with_chunking", False),
                )

        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch.keys():
            from verl.utils.model import extract_multi_modal_inputs

            multi_modal_inputs = extract_multi_modal_inputs(micro_batch["multi_modal_inputs"])

        with torch.autocast(device_type=self.device_name, dtype=self.param_dtype):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)  # (bsz, 4, seqlen) -> (4, bsz, seqlen)

            if self.use_remove_padding:
                input_ids_rmpad, indices, cu_seqlens, *_ = unpad_input(
                    input_ids.unsqueeze(-1), attention_mask
                )  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                if position_ids.dim() == 3:
                    position_ids_rmpad = (
                        index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices)
                        .transpose(0, 1)
                        .unsqueeze(1)
                    )  # (4, bsz, seqlen) -> (4, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(
                        rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                    ).transpose(0, 1)

                is_mask_all_zero = attention_mask.sum() == 0
                if is_mask_all_zero:
                    input_ids_rmpad = torch.zeros(
                        (1, self.ulysses_sequence_parallel_size),
                        device=input_ids.device,
                        dtype=input_ids.dtype,
                    )
                    if position_ids.dim() == 3:
                        position_ids_rmpad = torch.zeros(
                            (position_ids.shape[0], 1, self.ulysses_sequence_parallel_size),
                            device=position_ids.device,
                            dtype=position_ids.dtype,
                        )
                    else:
                        position_ids_rmpad = torch.zeros(
                            (1, self.ulysses_sequence_parallel_size),
                            device=position_ids.device,
                            dtype=position_ids.dtype,
                        )

                if "image_bound" in multi_modal_inputs:
                    from verl.utils.dataset.vision_utils import process_multi_modal_inputs_for_minicpmo

                    multi_modal_inputs = process_multi_modal_inputs_for_minicpmo(
                        input_ids, attention_mask, position_ids, cu_seqlens, multi_modal_inputs
                    )

                # for compute the log_prob
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

                # pad and slice the inputs if sp > 1
                if self.use_ulysses_sp:
                    is_vlm_model = hasattr(
                        getattr(model, "module", model).config,
                        "vision_config",
                    )
                    if is_vlm_model:
                        # vlm model's inputs will be sliced after embedding
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    else:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled,
                        position_ids_rmpad=None,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                output = model(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,
                    position_ids=position_ids_rmpad,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                    entropy_rmpad = output.entropy.squeeze(0)  # (total_nnz,)

                else:
                    logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                    logits_rmpad.div_(temperature)
                    all_logps_rmpad = torch.log_softmax(logits_rmpad, dim=-1) if compute_all_logps else None

                    # if use_sp: ((total_nnz / sp) + pad) ; if not use_sp: (batch, seqlen)
                    inplace_backward = True
                    if calculate_entropy:
                        inplace_backward = False
                    log_probs = logprobs_from_logits(
                        logits=logits_rmpad,
                        labels=input_ids_rmpad_rolled,
                        inplace_backward=inplace_backward,
                    )

                    # compute entropy
                    if calculate_entropy:
                        # ((total_nnz / sp) + pad)
                        entropy_rmpad = (
                            self.compute_entropy_from_logits(logits_rmpad)
                            if not self.config.entropy_checkpointing
                            else torch.utils.checkpoint.checkpoint(self.compute_entropy_from_logits, logits_rmpad)
                        )

                    if use_topk:
                        if topk_indices is None:
                            topk = min(distill_topk, logits_rmpad.shape[-1])
                            topk_logits_rmpad, topk_indices_rmpad = torch.topk(logits_rmpad, topk, dim=-1)
                        else:
                            topk = topk_indices.size(-1)
                            full_topk_indices = torch.zeros(
                                batch_size,
                                seqlen,
                                topk,
                                device=topk_indices.device,
                                dtype=topk_indices.dtype,
                            )
                            full_topk_indices[:, -response_length - 1 : -1, :] = topk_indices
                            topk_indices_rmpad = index_first_axis(
                                rearrange(full_topk_indices, "b s k -> (b s) k"), indices
                            )
                            if self.use_ulysses_sp:
                                topk_indices_rmpad = slice_input_tensor(
                                    topk_indices_rmpad.unsqueeze(0), dim=1, padding=True
                                ).squeeze(0)
                            topk_logits_rmpad = torch.gather(logits_rmpad, dim=-1, index=topk_indices_rmpad)
                        logsumexp_rmpad = torch.logsumexp(logits_rmpad, dim=-1, keepdim=True)
                        topk_logps_rmpad = topk_logits_rmpad - logsumexp_rmpad

                    # Compute sum_pi_squared if requested (for optimal_token_baseline)
                    if calculate_sum_pi_squared:
                        sum_pi_squared_rmpad = (
                            self.calculate_sum_pi_squared_from_logits(logits_rmpad)
                            if not sum_pi_squared_checkpointing
                            else torch.utils.checkpoint.checkpoint(
                                self.calculate_sum_pi_squared_from_logits, logits_rmpad
                            )
                        )

                # gather log_prob if sp > 1
                if self.use_ulysses_sp:
                    # gather and unpad for the ulysses sp
                    log_probs = gather_outputs_and_unpad(
                        log_probs,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )
                    if calculate_entropy:
                        entropy_rmpad = gather_outputs_and_unpad(
                            entropy_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                    if use_topk:
                        topk_logps_rmpad = gather_outputs_and_unpad(
                            topk_logps_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                        if return_topk_indices:
                            topk_indices_rmpad = gather_outputs_and_unpad(
                                topk_indices_rmpad,
                                gather_dim=0,
                                unpad_dim=0,
                                padding_size=pad_size,
                            )
                    if calculate_sum_pi_squared:
                        sum_pi_squared_rmpad = gather_outputs_and_unpad(
                            sum_pi_squared_rmpad, gather_dim=0, unpad_dim=0, padding_size=pad_size
                        )

                if is_mask_all_zero:
                    log_probs = log_probs[:0]
                    if calculate_entropy:
                        entropy_rmpad = entropy_rmpad[:0]
                    if compute_all_logps:
                        all_logps_rmpad = all_logps_rmpad[:0]
                    if use_topk:
                        topk_logps_rmpad = topk_logps_rmpad[:0]
                        if return_topk_indices:
                            topk_indices_rmpad = topk_indices_rmpad[:0]

                # pad back to (bsz, seqlen)
                if calculate_entropy:
                    full_entropy = pad_input(
                        hidden_states=entropy_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                if calculate_sum_pi_squared:
                    full_sum_pi_squared = pad_input(
                        hidden_states=sum_pi_squared_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                if compute_all_logps:
                    full_all_logps = pad_input(
                        hidden_states=all_logps_rmpad,
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                if use_topk:
                    full_topk_logps = pad_input(
                        hidden_states=topk_logps_rmpad,
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                    if return_topk_indices:
                        full_topk_indices = pad_input(
                            hidden_states=topk_indices_rmpad,
                            indices=indices,
                            batch=batch_size,
                            seqlen=seqlen,
                        )
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=indices,
                    batch=batch_size,
                    seqlen=seqlen,
                )

                # only return response part:
                if calculate_entropy:
                    entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                if calculate_sum_pi_squared:
                    # (bsz, response_length)
                    sum_pi_squared = full_sum_pi_squared.squeeze(-1)[:, -response_length - 1 : -1]
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                if compute_all_logps:
                    all_logps = full_all_logps[:, -response_length - 1 : -1, :]
                if use_topk:
                    topk_logps = full_topk_logps[:, -response_length - 1 : -1, :]
                    if return_topk_indices:
                        topk_indices = full_topk_indices[:, -response_length - 1 : -1, :]

            else:  # not using rmpad and no ulysses sp
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                output = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs[:, -response_length - 1 : -1]
                    entropy = output.entropy[:, -response_length - 1 : -1]  # (bsz, response_length)

                else:
                    logits = output.logits

                    logits.div_(temperature)
                    logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
                    log_probs = logprobs_from_logits(logits, micro_batch["responses"])
                    if compute_all_logps:
                        all_logps = torch.log_softmax(logits, dim=-1)
                    if use_topk:
                        if topk_indices is None:
                            topk = min(distill_topk, logits.size(-1))
                            topk_logits, topk_indices = torch.topk(logits, topk, dim=-1)
                        else:
                            topk_logits = torch.gather(logits, dim=-1, index=topk_indices)
                        logsumexp = torch.logsumexp(logits, dim=-1, keepdim=True)
                        topk_logps = topk_logits - logsumexp
                    if calculate_entropy:
                        if not self.config.entropy_checkpointing:
                            entropy = verl_F.entropy_from_logits(logits)  # (bsz, response_length)
                        else:
                            entropy = torch.utils.checkpoint.checkpoint(verl_F.entropy_from_logits, logits)
                    # Compute sum_pi_squared if requested (for optimal_token_baseline)
                    if calculate_sum_pi_squared:
                        sum_pi_squared = (
                            self.calculate_sum_pi_squared_from_logits(logits)
                            if not sum_pi_squared_checkpointing
                            else torch.utils.checkpoint.checkpoint(self.calculate_sum_pi_squared_from_logits, logits)
                        )

            outputs = {"log_probs": log_probs}
            if calculate_entropy:
                outputs["entropys"] = entropy
            if calculate_sum_pi_squared:
                outputs["sum_pi_squared"] = sum_pi_squared
            if compute_all_logps:
                outputs["all_logps"] = all_logps
            if use_topk:
                outputs["topk_logps"] = topk_logps
                if return_topk_indices:
                    outputs["topk_indices"] = topk_indices
            return outputs

    def _optimizer_step(self):
        assert self.config.grad_clip is not None
        if self.scaler is not None:
            self.scaler.unscale_(self.actor_optimizer)
        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        elif isinstance(self.actor_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)

        if isinstance(grad_norm, DTensor):
            grad_norm = grad_norm.full_tensor()

        # if grad_norm is not finite, skip the update
        if not torch.isfinite(grad_norm):
            print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")
            self.actor_optimizer.zero_grad()
            return grad_norm

        if self.scaler is not None:
            self.scaler.step(self.actor_optimizer)
            self.scaler.update()
        else:
            self.actor_optimizer.step()
        return grad_norm

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob(self, data: DataProto, calculate_entropy: bool = False) -> dict[str, torch.Tensor]:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            dict[str, torch.Tensor]: a dict containing keys
                - ``log_probs``: tensor of shape [batch_size, response_length]. torch.float32.
                - ``entropys``: tensor of shape [batch_size, response_length]. torch.float32.
                - ``sum_pi_squared``: tensor of shape [batch_size, response_length]. torch.float32.
        """
        calculate_sum_pi_squared = self.config.get("calculate_sum_pi_squared", False)
        log_memory_debug(
            "dp_actor.compute_log_prob.entry",
            {
                "calculate_entropy": calculate_entropy,
                "micro_batch_size": data.meta_info.get("micro_batch_size", "n/a"),
                "use_dynamic_bsz": data.meta_info.get("use_dynamic_bsz", "n/a"),
            },
            logger,
        )

        # set to eval
        self.actor_module.eval()

        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]
        pad_token_id = data.meta_info.get("pad_token_id", 0)
        has_multi_modal_inputs = self._has_non_empty_multi_modal_inputs(
            data.non_tensor_batch.get("multi_modal_inputs")
        )

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []
        if self.use_prefix_grouper:
            select_keys += [k for k in ["prompts", "response_mask"] if k in data.batch]
            if "uid" in data.non_tensor_batch:
                non_tensor_select_keys.append("uid")

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)
        if is_memory_debug_verbose_enabled():
            log_memory_debug(
                "dp_actor.compute_log_prob.after_select",
                format_batch_debug_summary(data.batch, ["input_ids", "attention_mask", "position_ids", "responses"]),
                logger,
            )

        if use_dynamic_bsz:
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, batch_idx_list = prepare_dynamic_batch(data, max_token_len=max_token_len)
            extra = {"micro_batch_count": len(micro_batches), "max_token_len": max_token_len}
            if is_memory_debug_verbose_enabled() and micro_batches:
                extra.update(format_batch_debug_summary(micro_batches[0].batch, ["input_ids", "attention_mask"]))
            log_memory_debug("dp_actor.compute_log_prob.after_dynamic_batch", extra, logger)
        else:
            micro_batches = data.split(micro_batch_size)
            log_memory_debug(
                "dp_actor.compute_log_prob.after_split",
                {"micro_batch_count": len(micro_batches), "micro_batch_size": micro_batch_size},
                logger,
            )

        log_probs_lst = []
        entropy_lst = []
        sum_pi_squared_lst = []
        for idx, micro_batch in enumerate(micro_batches):
            micro_batch = micro_batch.to(get_device_id())
            if idx == 0:
                extra = {"first_micro_batch_idx": idx}
                if is_memory_debug_verbose_enabled():
                    extra.update(format_batch_debug_summary(micro_batch.batch, ["input_ids", "attention_mask"]))
                log_memory_debug("dp_actor.compute_log_prob.after_first_micro_batch_to_device", extra, logger)
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch, "pad_token_id": pad_token_id}
            with torch.no_grad():
                outputs = self._forward_micro_batch(
                    model_inputs, temperature=temperature, calculate_entropy=calculate_entropy
                )
            log_probs_lst.append(outputs["log_probs"])
            if calculate_entropy:
                entropy_lst.append(outputs["entropys"])
            if calculate_sum_pi_squared:
                sum_pi_squared_lst.append(outputs["sum_pi_squared"])

        log_probs = torch.concat(log_probs_lst, dim=0)
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)
        if calculate_sum_pi_squared:
            sum_pi_squared = torch.concat(sum_pi_squared_lst, dim=0)

        if use_dynamic_bsz:
            log_probs = restore_dynamic_batch(log_probs, batch_idx_list)
            if calculate_entropy:
                entropys = restore_dynamic_batch(entropys, batch_idx_list)
            if calculate_sum_pi_squared:
                sum_pi_squared = restore_dynamic_batch(sum_pi_squared, batch_idx_list)

        outputs = {"log_probs": log_probs}
        if calculate_entropy:
            outputs["entropys"] = entropys
        if calculate_sum_pi_squared:
            outputs["sum_pi_squared"] = sum_pi_squared
        log_memory_debug(
            "dp_actor.compute_log_prob.exit",
            {"output_batch_size": outputs["log_probs"].shape[0], "output_response_len": outputs["log_probs"].shape[1]},
            logger,
        )
        return outputs

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        # make sure we are in training mode
        self.actor_module.train()
        log_memory_debug(
            "dp_actor.update_policy.entry",
            {
                "ppo_mini_batch_size": self.config.ppo_mini_batch_size,
                "ppo_epochs": self.config.ppo_epochs,
                "use_dynamic_bsz": self.config.use_dynamic_bsz,
            },
            logger,
        )

        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        pad_token_id = data.meta_info.get("pad_token_id", 0)

        # RLSD reverse_kl 混合更新：当 advantage estimator=RLSD 且 correct/wrong update
        # mode 有任一路为 reverse_kl 时，
        # ray_trainer 会把 raw 0/1 verifier reward 判定的 correct_seq_mask、teacher logp、
        # teacher prompt（rephrase/feedback 拼出来）等透传过来。走 reverse_kl 的样本 PG
        # advantage 已在 compute_rlsd_advantage 里被置零；这里在 self.teacher_module（=ref_module_fsdp）上再做
        # 一次 forward 取 teacher topk_logps（与 student topk_indices 对齐），调用 SDPO 同款
        # compute_self_distillation_loss 的 full-logit 分支，loss_mask 限定在对应样本上。
        kl_update_modes = {"reverse_kl", "forward_kl"}
        rlsd_wrong_update_mode = str(data.meta_info.get("rlsd_wrong_update_mode", "rlsd")).strip().lower()
        rlsd_correct_update_mode = str(data.meta_info.get("rlsd_correct_update_mode", "rlsd")).strip().lower()
        rlsd_kl_enabled = (
            (
                rlsd_wrong_update_mode in kl_update_modes
                or rlsd_correct_update_mode in kl_update_modes
            )
            and "rlsd_correct_seq_mask" in data.batch.keys()
            and "rlsd_teacher_input_ids" in data.batch.keys()
        )
        rlsd_all_kl = (
            rlsd_kl_enabled
            and rlsd_wrong_update_mode in kl_update_modes
            and rlsd_correct_update_mode in kl_update_modes
        )
        rlsd_reverse_kl_coef = float(data.meta_info.get("rlsd_reverse_kl_coef", 1.0))
        rlsd_forward_kl_coef = float(data.meta_info.get("rlsd_forward_kl_coef", 1.0))
        loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")

        self_distillation_enabled = loss_mode in {"sdpo", "srpo"}
        srpo_enabled = loss_mode == "srpo"
        self_distillation_cfg = getattr(self.config, "self_distillation", None)
        if self_distillation_enabled:
            self_distillation_required_keys = {
                "teacher_input_ids",
                "teacher_attention_mask",
                "teacher_position_ids",
                "self_distillation_mask",
            }
            if srpo_enabled:
                self_distillation_required_keys.update({"srpo_sdpo_mask", "srpo_grpo_mask"})
            assert self_distillation_required_keys.issubset(set(data.batch.keys())), f"Missing required keys: {self_distillation_required_keys - set(data.batch.keys())}"

        select_keys = [
            "responses",
            "response_mask",
            "input_ids",
            "attention_mask",
            "position_ids",
            "old_log_probs",
            "advantages",
        ]
        if self.use_prefix_grouper and "prompts" in data.batch.keys():
            select_keys.append("prompts")
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        if self_distillation_enabled:
            select_keys.extend(list(self_distillation_required_keys))
        if rlsd_kl_enabled:
            # RLSD reverse KL 走 SDPO 同款 full-logit 分支：
            #   - rlsd_correct_seq_mask / rlsd_correct_seq_per_sample 用于挑出 correct/wrong 样本
            #   - rlsd_teacher_log_probs 是 mixed 模式下 RLSD reweight 用的 chosen-token logp；
            #     当 correct/wrong 都走 reverse_kl 时，ray_trainer 会跳过这个前置 logp。
            #   - rlsd_teacher_input_ids/attention_mask/position_ids 是 build_rlsd_teacher_inputs
            #     拼出的 teacher prompt + student response，dp_actor 在 self.teacher_module
            #     上再做一次 forward 拿 teacher topk_logps（和 student topk_indices 对齐）。
            select_keys.extend(
                [
                    "rlsd_correct_seq_mask",
                    "rlsd_correct_seq_per_sample",
                    "rlsd_update_seq_per_sample",
                    "rlsd_teacher_response_mask",
                    "rlsd_teacher_input_ids",
                    "rlsd_teacher_attention_mask",
                    "rlsd_teacher_position_ids",
                    "rlsd_teacher_responses",
                ]
            )
            if "rlsd_teacher_log_probs" in data.batch.keys():
                select_keys.append("rlsd_teacher_log_probs")
        # Include pre-computed IS weights if present in batch
        # Weights are computed centrally in trainer and added to batch when algorithm.rollout_is=True
        if "rollout_is_weights" in data.batch.keys():
            select_keys.append("rollout_is_weights")
        # Include rollout_log_probs for computing rollout_corr metrics in bypass mode
        if "rollout_log_probs" in data.batch.keys():
            select_keys.append("rollout_log_probs")

        has_multi_modal_inputs = self._has_non_empty_multi_modal_inputs(
            data.non_tensor_batch.get("multi_modal_inputs")
        )
        non_tensor_select_keys = []
        if has_multi_modal_inputs:
            non_tensor_select_keys.append("multi_modal_inputs")
        if self.use_prefix_grouper and "uid" in data.non_tensor_batch.keys():
            non_tensor_select_keys.append("uid")

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)
        if is_memory_debug_verbose_enabled():
            extra = format_batch_debug_summary(
                data.batch,
                ["input_ids", "attention_mask", "position_ids", "responses", "response_mask", "old_log_probs", "advantages"],
            )
            extra["global_token_num"] = data.meta_info.get("global_token_num", "n/a")
            log_memory_debug("dp_actor.update_policy.after_select", extra, logger)

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        mini_batches = data.split(self.config.ppo_mini_batch_size)
        log_memory_debug(
            "dp_actor.update_policy.after_minibatch_split",
            {"mini_batch_count": len(mini_batches), "ppo_mini_batch_size": self.config.ppo_mini_batch_size},
            logger,
        )

        on_policy = len(mini_batches) == 1 and self.config.ppo_epochs == 1

        metrics = {
            "actor/pg_loss": 0.0,
            "actor/kl_loss": 0.0,
        }
        did_update = False
        for _ in range(self.config.ppo_epochs):
            for batch_idx, mini_batch in enumerate(mini_batches):
                if self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = prepare_dynamic_batch(mini_batch, max_token_len=max_token_len)
                    extra = {
                        "epoch_batch_idx": batch_idx,
                        "micro_batch_count": len(micro_batches),
                        "max_token_len": max_token_len,
                    }
                    if is_memory_debug_verbose_enabled():
                        extra.update(
                            format_batch_debug_summary(
                                mini_batch.batch,
                                ["input_ids", "attention_mask", "responses", "response_mask"],
                            )
                        )
                    log_memory_debug("dp_actor.update_policy.after_dynamic_batch", extra, logger)
                else:
                    self.gradient_accumulation = (
                        self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    )
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)
                    log_memory_debug(
                        "dp_actor.update_policy.after_microbatch_split",
                        {
                            "epoch_batch_idx": batch_idx,
                            "micro_batch_count": len(micro_batches),
                            "ppo_micro_batch_size_per_gpu": self.config.ppo_micro_batch_size_per_gpu,
                        },
                        logger,
                    )

                self.actor_optimizer.zero_grad()
                log_memory_debug("dp_actor.update_policy.after_zero_grad", {"epoch_batch_idx": batch_idx}, logger)

                for micro_idx, micro_batch in enumerate(micro_batches):
                    micro_batch = micro_batch.to(get_device_id())
                    if micro_idx == 0:
                        extra = {"epoch_batch_idx": batch_idx, "first_micro_batch_idx": micro_idx}
                        if is_memory_debug_verbose_enabled():
                            extra.update(
                                format_batch_debug_summary(
                                    micro_batch.batch,
                                    ["input_ids", "attention_mask", "responses", "response_mask"],
                                )
                            )
                        log_memory_debug("dp_actor.update_policy.after_first_micro_batch_to_device", extra, logger)
                    micro_batch_metrics = {}
                    model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch, "pad_token_id": pad_token_id}
                    response_mask = model_inputs["response_mask"]
                    old_log_prob = model_inputs["old_log_probs"]
                    advantages = model_inputs["advantages"]

                    entropy_coeff = self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode

                    calculate_entropy = self.config.calculate_entropy or (entropy_coeff != 0)
                    self_distillation_mask = model_inputs.get("self_distillation_mask") if self_distillation_enabled else None
                    if self_distillation_enabled:
                        assert not has_multi_modal_inputs, "Multi-modal inputs are not supported for distillation"

                    if self.config.use_dynamic_bsz:
                        loss_scale_factor = response_mask.shape[0] / self.config.ppo_mini_batch_size
                    else:
                        loss_scale_factor = 1 / self.gradient_accumulation

                    teacher_regularization = self_distillation_cfg.get("teacher_regularization", "ema")
                    if teacher_regularization == "trust-region" and self.use_fused_kernels:
                        raise ValueError("trust-region teacher requires disabling fused kernels to access logits.")
                    # all return: (bsz, response_length)
                    return_all_logps = self_distillation_cfg.full_logit_distillation and not self_distillation_cfg.distillation_topk
                    distill_topk = self_distillation_cfg.distillation_topk if self_distillation_cfg.full_logit_distillation else None
                    outputs = self._forward_micro_batch(
                        model_inputs,
                        temperature=temperature,
                        calculate_entropy=calculate_entropy,
                        return_all_logps=return_all_logps,
                        distill_topk=distill_topk,
                    )
                    log_prob = outputs["log_probs"]
                    entropy = outputs["entropys"] if calculate_entropy else None
                    student_all_logps = outputs.get("all_logps") if return_all_logps else None
                    student_topk_logps = outputs.get("topk_logps") if distill_topk else None
                    student_topk_indices = outputs.get("topk_indices") if distill_topk else None

                    # for fully_async_policy
                    if hasattr(self.config, "use_rollout_log_probs") and self.config.use_rollout_log_probs:
                        old_log_prob = model_inputs["old_log_probs"]
                    else:
                        if on_policy:
                            old_log_prob = log_prob.detach()
                        else:
                            old_log_prob = model_inputs["old_log_probs"]

                    # vanilla -> verl.trainer.ppo.core_algos.compute_policy_loss_vanilla

                    # Extract pre-computed rollout correction weights if present
                    # Weights are computed centrally in trainer and added when algorithm.rollout_is=True
                    rollout_is_weights = model_inputs.get("rollout_is_weights", None)

                    if self_distillation_enabled:
                        teacher_inputs = {
                            "responses": model_inputs["responses"],
                            "input_ids": model_inputs["teacher_input_ids"],
                            "attention_mask": model_inputs["teacher_attention_mask"],
                            "position_ids": model_inputs["teacher_position_ids"],
                        }
                        teacher_model = self.teacher_module or self.actor_module
                        if teacher_regularization == "trust-region" and (
                            self.teacher_module is None or self.teacher_module is self.actor_module
                        ):
                            raise ValueError("trust-region teacher requires a separate teacher_module in the actor worker.")
                        with torch.no_grad():
                            teacher_outputs = self._forward_micro_batch(
                                teacher_inputs,
                                temperature=temperature,
                                calculate_entropy=srpo_enabled,
                                return_all_logps=return_all_logps,
                                distill_topk=distill_topk,
                                topk_indices=student_topk_indices,
                                module=teacher_model,
                            )
                        teacher_log_prob = teacher_outputs["log_probs"]
                        teacher_all_logps = teacher_outputs.get("all_logps") if return_all_logps else None
                        teacher_topk_logps = teacher_outputs.get("topk_logps") if distill_topk else None
                        if srpo_enabled:
                            if loss_agg_mode != "token-mean":
                                raise ValueError("SRPO requires actor_rollout_ref.actor.loss_agg_mode=token-mean.")
                            srpo_sdpo_mask = model_inputs["srpo_sdpo_mask"].to(response_mask.dtype)
                            srpo_grpo_mask = model_inputs["srpo_grpo_mask"].to(response_mask.dtype)
                            srpo_sdpo_token_mask = response_mask * srpo_sdpo_mask.unsqueeze(1)
                            teacher_entropy = teacher_outputs["entropys"]
                            entropy_beta = float(self_distillation_cfg.get("dynamic_weighting_beta", 1.0))
                            entropy_weights = compute_srpo_entropy_weights(
                                teacher_entropy,
                                srpo_sdpo_token_mask,
                                entropy_beta,
                            )
                            sdpo_loss, sdpo_metrics = compute_self_distillation_loss(
                                student_log_probs=log_prob,
                                teacher_log_probs=teacher_log_prob,
                                response_mask=response_mask,
                                self_distillation_config=self_distillation_cfg,
                                old_log_probs=old_log_prob,
                                student_all_log_probs=student_all_logps,
                                teacher_all_log_probs=teacher_all_logps,
                                student_topk_log_probs=student_topk_logps,
                                teacher_topk_log_probs=teacher_topk_logps,
                                self_distillation_mask=srpo_sdpo_mask,
                                loss_agg_mode=loss_agg_mode,
                                rollout_is_weights=rollout_is_weights,
                                distillation_token_weights=entropy_weights,
                                normalization_mask=response_mask,
                            )
                            grpo_response_mask = response_mask * srpo_grpo_mask.unsqueeze(1)
                            grpo_loss, grpo_metrics = compute_policy_loss_vanilla(
                                old_log_prob=old_log_prob,
                                log_prob=log_prob,
                                advantages=advantages,
                                response_mask=grpo_response_mask,
                                loss_agg_mode=loss_agg_mode,
                                config=self.config,
                                rollout_is_weights=rollout_is_weights,
                                normalization_mask=response_mask,
                            )
                            pg_loss = sdpo_loss + grpo_loss
                            active_sdpo_weights = entropy_weights[srpo_sdpo_token_mask.bool()]
                            pg_metrics = {
                                **{f"srpo/sdpo_{key.split('/')[-1]}": value for key, value in sdpo_metrics.items()},
                                **{f"srpo/grpo_{key.split('/')[-1]}": value for key, value in grpo_metrics.items()},
                                "srpo/sdpo_loss": sdpo_loss.detach().item(),
                                "srpo/grpo_loss": grpo_loss.detach().item(),
                                "srpo/sdpo_sample_fraction": srpo_sdpo_mask.float().mean().item(),
                                "srpo/grpo_sample_fraction": srpo_grpo_mask.float().mean().item(),
                                "srpo/sdpo_token_fraction": (
                                    srpo_sdpo_token_mask.sum() / response_mask.sum().clamp(min=1.0)
                                ).item(),
                                "srpo/teacher_entropy_mean": (
                                    teacher_entropy[srpo_sdpo_token_mask.bool()].mean().item()
                                    if srpo_sdpo_token_mask.any()
                                    else 0.0
                                ),
                                "srpo/dynamic_weight_mean": (
                                    active_sdpo_weights.mean().item() if active_sdpo_weights.numel() else 0.0
                                ),
                                "self_distillation/empty_target_batch": srpo_sdpo_mask.sum().item() == 0,
                            }
                        else:
                            pg_loss, pg_metrics = compute_self_distillation_loss(
                                student_log_probs=log_prob,
                                teacher_log_probs=teacher_log_prob,
                                response_mask=response_mask,
                                self_distillation_config=self_distillation_cfg,
                                old_log_probs=old_log_prob,
                                student_all_log_probs=student_all_logps,
                                teacher_all_log_probs=teacher_all_logps,
                                student_topk_log_probs=student_topk_logps,
                                teacher_topk_log_probs=teacher_topk_logps,
                                self_distillation_mask=self_distillation_mask,
                                loss_agg_mode=loss_agg_mode,
                                rollout_is_weights=rollout_is_weights,
                            )
                            pg_metrics["self_distillation/empty_target_batch"] = (
                                self_distillation_mask.sum().item() == 0
                            )
                        micro_batch_metrics.update(pg_metrics)
                    else:
                        if rlsd_all_kl:
                            pg_loss = log_prob.new_zeros(())
                            pg_metrics = {
                                "rlsd/skip_pg_loss_all_kl": 1.0,
                                "rlsd/skip_pg_loss_all_reverse_kl": float(
                                    rlsd_wrong_update_mode == "reverse_kl"
                                    and rlsd_correct_update_mode == "reverse_kl"
                                ),
                            }
                        else:
                            # gpg -> verl.trainer.ppo.core_algos.compute_policy_loss_gpg
                            # clip_cov -> verl.trainer.ppo.core_algos.compute_policy_loss_clip_cov
                            policy_loss_fn = get_policy_loss_fn(loss_mode)

                            # Compute policy loss (any function is expected to return 2 values)
                            pg_loss, pg_metrics = policy_loss_fn(
                                old_log_prob=old_log_prob,
                                log_prob=log_prob,
                                advantages=advantages,
                                response_mask=response_mask,
                                loss_agg_mode=loss_agg_mode,
                                config=self.config,
                                rollout_is_weights=rollout_is_weights,
                            )
                        micro_batch_metrics.update(pg_metrics)

                        # RLSD reverse KL distillation：
                        # 与 SDPO compute_self_distillation_loss 的 full-logit 分支一致。
                        # 共用 student forward 已经产出的 student_topk_logps 和 student_topk_indices，
                        # 然后在 self.teacher_module（=ref_module_fsdp）上对 teacher prompt 做一次
                        # forward，传入 student_topk_indices，让 teacher 在相同索引上输出 logp。
                        # 最后调用 compute_self_distillation_loss，self_distillation_mask 设为
                        # 配置中需要 reverse KL 的样本 per-sample mask，把 KL 限定在这些样本上。
                        if rlsd_kl_enabled:
                            if not (return_all_logps or distill_topk):
                                raise ValueError(
                                    "RLSD KL update modes require actor_rollout_ref.actor.self_distillation"
                                    ".full_logit_distillation=True (and a non-null distillation_topk if "
                                    "you want top-k mode like SDPO ARC default)."
                                )
                            rlsd_teacher_responses = model_inputs.get("rlsd_teacher_responses", model_inputs["responses"])
                            teacher_inputs_rlsd = {
                                "responses": rlsd_teacher_responses,
                                "input_ids": model_inputs["rlsd_teacher_input_ids"],
                                "attention_mask": model_inputs["rlsd_teacher_attention_mask"],
                                "position_ids": model_inputs["rlsd_teacher_position_ids"],
                            }
                            rlsd_teacher_response_len = rlsd_teacher_responses.shape[-1]
                            rlsd_teacher_topk_indices = (
                                student_topk_indices[:, :rlsd_teacher_response_len].contiguous()
                                if student_topk_indices is not None
                                else None
                            )
                            rlsd_teacher_model = self.teacher_module or self.actor_module
                            with torch.no_grad():
                                rlsd_teacher_outputs = self._forward_micro_batch(
                                    teacher_inputs_rlsd,
                                    temperature=temperature,
                                    calculate_entropy=False,
                                    return_all_logps=return_all_logps,
                                    distill_topk=distill_topk,
                                    topk_indices=rlsd_teacher_topk_indices,
                                    module=rlsd_teacher_model,
                                )
                            rlsd_teacher_log_prob = rlsd_teacher_outputs["log_probs"]
                            rlsd_teacher_all_logps = (
                                rlsd_teacher_outputs.get("all_logps") if return_all_logps else None
                            )
                            rlsd_teacher_topk_logps = (
                                rlsd_teacher_outputs.get("topk_logps") if distill_topk else None
                            )

                            def _pad_or_truncate_response_dim(tensor: torch.Tensor | None, target_len: int):
                                if tensor is None or tensor.dim() < 2 or tensor.shape[1] == target_len:
                                    return tensor
                                if tensor.shape[1] > target_len:
                                    return tensor[:, :target_len, ...].contiguous()
                                pad_shape = list(tensor.shape)
                                pad_shape[1] = target_len - tensor.shape[1]
                                return torch.cat([tensor, tensor.new_zeros(pad_shape)], dim=1)

                            full_response_len = response_mask.shape[-1]
                            rlsd_teacher_log_prob = _pad_or_truncate_response_dim(
                                rlsd_teacher_log_prob, full_response_len
                            )
                            rlsd_teacher_all_logps = _pad_or_truncate_response_dim(
                                rlsd_teacher_all_logps, full_response_len
                            )
                            rlsd_teacher_topk_logps = _pad_or_truncate_response_dim(
                                rlsd_teacher_topk_logps, full_response_len
                            )
                            rlsd_response_mask = response_mask
                            if "rlsd_teacher_response_mask" in model_inputs:
                                rlsd_response_mask = rlsd_response_mask * model_inputs[
                                    "rlsd_teacher_response_mask"
                                ].to(rlsd_response_mask.dtype)

                            # Per-sample masks allow wrong/correct samples to choose KL directions independently.
                            correct_seq_per_sample = model_inputs["rlsd_correct_seq_per_sample"]
                            wrong_seq_per_sample = (1.0 - correct_seq_per_sample).to(response_mask.dtype)
                            correct_seq_per_sample = correct_seq_per_sample.to(response_mask.dtype)
                            update_seq_per_sample = model_inputs.get("rlsd_update_seq_per_sample", None)
                            if update_seq_per_sample is None:
                                update_seq_per_sample = torch.ones_like(correct_seq_per_sample)
                            else:
                                update_seq_per_sample = update_seq_per_sample.to(response_mask.dtype)

                            for kl_mode, alpha_override, kl_coef in (
                                ("reverse_kl", None, rlsd_reverse_kl_coef),
                                ("forward_kl", 0.0, rlsd_forward_kl_coef),
                            ):
                                if (
                                    rlsd_wrong_update_mode != kl_mode
                                    and rlsd_correct_update_mode != kl_mode
                                ):
                                    continue
                                kl_wrong_seq_per_sample = torch.zeros_like(wrong_seq_per_sample)
                                kl_correct_seq_per_sample = torch.zeros_like(correct_seq_per_sample)
                                if rlsd_wrong_update_mode == kl_mode:
                                    kl_wrong_seq_per_sample = wrong_seq_per_sample * update_seq_per_sample
                                if rlsd_correct_update_mode == kl_mode:
                                    kl_correct_seq_per_sample = correct_seq_per_sample * update_seq_per_sample
                                kl_seq_per_sample = (
                                    kl_wrong_seq_per_sample + kl_correct_seq_per_sample
                                ).clamp(max=1.0)

                                kl_loss, kl_metrics = compute_self_distillation_loss(
                                    student_log_probs=log_prob,
                                    teacher_log_probs=rlsd_teacher_log_prob,
                                    response_mask=rlsd_response_mask,
                                    self_distillation_config=self_distillation_cfg,
                                    old_log_probs=old_log_prob,
                                    student_all_log_probs=student_all_logps,
                                    teacher_all_log_probs=rlsd_teacher_all_logps,
                                    student_topk_log_probs=student_topk_logps,
                                    teacher_topk_log_probs=rlsd_teacher_topk_logps,
                                    self_distillation_mask=kl_seq_per_sample,
                                    loss_agg_mode=loss_agg_mode,
                                    rollout_is_weights=rollout_is_weights,
                                    alpha_override=alpha_override,
                                )
                                kl_loss = kl_loss * kl_coef
                                pg_loss = pg_loss + kl_loss
                                with torch.no_grad():
                                    kl_export = {
                                        f"rlsd/{kl_mode}_{k.split('/')[-1]}": v
                                        for k, v in kl_metrics.items()
                                    }
                                    kl_export[f"rlsd/{kl_mode}_loss"] = kl_loss.detach().item()
                                    kl_export[f"rlsd/{kl_mode}_sample_frac"] = (
                                        kl_seq_per_sample.float().mean().item()
                                    )
                                    kl_export[f"rlsd/{kl_mode}_wrong_sample_frac"] = (
                                        kl_wrong_seq_per_sample.float().mean().item()
                                    )
                                    kl_export[f"rlsd/{kl_mode}_correct_sample_frac"] = (
                                        kl_correct_seq_per_sample.float().mean().item()
                                    )
                                micro_batch_metrics.update(kl_export)

                    # Skip if using bypass_mode loss (metrics already computed in pg_metrics)
                    rollout_log_prob = model_inputs.get("rollout_log_probs", None)
                    if loss_mode != "bypass_mode" and rollout_log_prob is not None:
                        # Compute metrics using CURRENT policy π_θ vs π_rollout
                        # Tracks evolving off-policy gap as π_θ updates during mini-batch training
                        from verl.trainer.ppo.rollout_corr_helper import compute_rollout_corr_metrics_from_logprobs

                        rollout_corr_metrics = compute_rollout_corr_metrics_from_logprobs(
                            log_prob=log_prob,
                            rollout_log_prob=rollout_log_prob,
                            response_mask=response_mask,
                        )
                        micro_batch_metrics.update(rollout_corr_metrics)

                    policy_loss = pg_loss
                    if calculate_entropy and entropy is not None:
                        entropy_agg = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
                        micro_batch_metrics["actor/entropy"] = entropy_agg.detach().item()
                        if entropy_coeff != 0:
                            policy_loss -= entropy_agg * entropy_coeff

                    if self.config.use_kl_loss:
                        ref_log_prob = model_inputs["ref_log_prob"]
                        # compute kl loss
                        kld = kl_penalty(
                            logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type
                        )
                        kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        metrics["actor/kl_loss"] += kl_loss.detach().item() * loss_scale_factor
                        micro_batch_metrics["actor/kl_coef"] = self.config.kl_loss_coef

                    if self.config.use_dynamic_bsz:
                        # relative to the dynamic bsz
                        loss = policy_loss * loss_scale_factor
                    else:
                        loss = policy_loss * loss_scale_factor
                    if self.scaler is not None:
                        self.scaler.scale(loss).backward()
                    else:
                        loss.backward()

                    metrics["actor/pg_loss"] += pg_loss.detach().item() * loss_scale_factor
                    append_to_dict(metrics, micro_batch_metrics)

                grad_norm = self._optimizer_step()
                log_memory_debug(
                    "dp_actor.update_policy.after_minibatch",
                    {"epoch_batch_idx": batch_idx, "micro_batch_count": len(micro_batches)},
                    logger,
                )
                if torch.isfinite(grad_norm).item():
                    did_update = True
                mini_batch_metrics = {"actor/grad_norm": grad_norm.detach().item()}
                append_to_dict(metrics, mini_batch_metrics)
        self.actor_optimizer.zero_grad()
        if did_update:
            self._update_teacher()
        log_memory_debug("dp_actor.update_policy.exit", {"did_update": did_update}, logger)
        return metrics
