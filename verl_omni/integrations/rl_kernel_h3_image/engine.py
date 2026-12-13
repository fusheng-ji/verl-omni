# SPDX-License-Identifier: Apache-2.0
"""``rl_kernel_h3_image``: the MiniMax-H3-Image FlowGRPO + LoRA actor on RL-Kernel's TP grid (fork only).

The engine runs the recipe's replay (``MiniMaxH3ImageFlowGRPO.forward_and_sample_previous_step``)
on RL-Kernel's strict image transformer behind verl's ``BaseEngine`` interface, so the v1 sync
trainer and ``ActorRolloutRefWorker`` run it unchanged:

* **Topology.** One TP grid over every actor rank (``h3_tp.make_grid(tp, 1)``), each rank holding
  its weight shards (:mod:`.strict_model`) and its LoRA shards. To verl the engine is DP = 1: every
  rank receives the whole batch and runs every pass; outputs come from rank 0.
* **Model inputs.** Per pass (one trajectory, one SDE-window step): the recorded rows
  ``all_latents[:, step]`` (FP32), the unpadded prompt states, RL-Kernel's packed layout of the
  prompt's token tags and the latent grid (``h3_image_omni.request_layout``) and its row-timestep
  plan of the recorded PDD head. The rollout's bound transformer builds the same ``StepInputs`` from
  the engine's call and checks the engine's packed metadata against that layout row for row.
* **Transition and loss.** The velocity goes through RL-Kernel's CPS transition
  (:func:`.common.strict_sample_h3_transition`, the rollout's too), then the recipe's loss function.
* **Gradient scale.** As upstream with DP = W: every rank runs all ``N`` micro-batches of the
  mini-batch, so ``GA = N * S`` and each pass's loss is ``l / (N * S)``; ``sp_size = 1``. The grid's
  LoRA gradients are exact TP shards of the single-GPU gradient (``h3_image_lora_gradient_gate``).
* **Optimizer.** FP32 masters of this rank's LoRA shards, gradients accumulated in FP32 in pass
  order, the exact global norm (TP-replicated tensors counted once, ``parallel_lora.lora_counted``,
  per-rank sums added in rank order), clip as ``clip_grad_norm_``, AdamW (single-tensor kernels).
  The forward reads the masters' BF16 values (the rollout gets the same BF16 tensors).
* **R/R digests.** Every replay pass digests its input rows, velocity and ``prev_sample_mean``
  (:mod:`.common`) and compares them with the rollout's ``rlk_h3i_*`` fields.
* **LoRA sync.** :meth:`RLKernelH3ImageEngine.rlk_export_lora` writes the whole BF16 LoRA to a
  ``/dev/shm`` file; the sync hook (:mod:`.sync_hook`) has each rollout replica load and shard it.

Deviations from the stock recipe: no LoRA on the two token-refiner blocks (RL-Kernel's image grid
trains the 50 transformer blocks); LoRA ``A`` drawn by RL-Kernel's RNG (peft's distribution, not its
stream). RL-Kernel is imported lazily (in :meth:`initialize`), so importing this module, which
``verl_omni.workers.engine`` does in every process, needs neither RL-Kernel nor a GPU.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any, Callable, Optional

import torch
import torch.distributed as dist
from tensordict import TensorDict
from verl.trainer.config import CheckpointConfig
from verl.utils import tensordict_utils as tu
from verl.utils.device import get_device_id, get_device_name, get_torch_device
from verl.workers.engine.base import BaseEngine, BaseEngineCtx, EngineRegistry
from verl.workers.engine.utils import prepare_micro_batches

from verl_omni.integrations.rl_kernel_h3_image import common
from verl_omni.integrations.rl_kernel_h3_image.config import (
    RLKernelH3ImageEngineConfig,
    RLKernelH3ImageOptimizerConfig,
)
from verl_omni.workers.engine.fsdp.diffusers_impl import DiffusersFSDPEngine

__all__ = ["RLKernelH3ImageEngine"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

CHECKPOINT_CONTRACT = "verl-omni-rl-kernel-h3-image-engine-ckpt-v1"
_FORBIDDEN_SYNC_ROOTS = ("/tmp",)


def _rank_world() -> tuple[int, int]:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _all_gather_object(obj: Any) -> list[Any]:
    if not (dist.is_available() and dist.is_initialized()):
        return [obj]
    out: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj)
    return out


def _check_model_config(model_config) -> None:
    """Refuse every LoRA / model setting the grid does not implement."""
    if int(getattr(model_config, "lora_rank", 0) or 0) <= 0:
        raise ValueError("rl_kernel_h3_image engine trains a LoRA only: set actor_rollout_ref.model.lora_rank > 0")
    if getattr(model_config, "lora_adapter_path", None) is not None:
        raise NotImplementedError("rl_kernel_h3_image engine does not load a peft adapter (lora_adapter_path)")
    targets = getattr(model_config, "target_modules", None)
    targets = {targets} if isinstance(targets, str) else {str(t) for t in (targets or [])}
    if targets != set(common.RECIPE_LORA_TARGETS):
        raise ValueError(
            f"rl_kernel_h3_image engine attaches LoRA to exactly {list(common.RECIPE_LORA_TARGETS)}, "
            f"got {sorted(targets)}"
        )
    for name in ("target_parameters", "exclude_modules"):
        if getattr(model_config, name, None):
            raise NotImplementedError(f"rl_kernel_h3_image engine does not support {name}")
    init = getattr(model_config, "lora_init_weights", "gaussian")
    if str(init).lower() not in {"gaussian", "true"}:
        raise ValueError(f"rl_kernel_h3_image engine initialises LoRA with B = 0 (gaussian/true), got {init!r}")
    lora_settings = getattr(model_config, "lora", None) or {}
    if lora_settings.get("merge", False):
        raise NotImplementedError("rl_kernel_h3_image engine syncs the adapter; lora.merge=true is not supported")
    if float(model_config.lora_alpha) != int(model_config.lora_alpha):
        raise ValueError("rl_kernel_h3_image engine needs an integer lora_alpha")


def _transformer_dir(model_config) -> str:
    """The actor checkpoint's Diffusers ``transformer`` dir, resolved like the FSDP engine's ``_build_module``."""
    config_path = getattr(model_config, "config_path", None)
    if config_path:
        return str(config_path)
    return os.path.join(str(model_config.local_path), getattr(model_config, "transformer_subfolder", "transformer"))


@EngineRegistry.register(model_type="diffusion_model", backend=[common.STRATEGY], device=["cuda"])
class RLKernelH3ImageEngine(BaseEngine):
    """verl engine over RL-Kernel's H3-Image TP grid (verl DP = 1, LoRA only). See the module doc."""

    def __init__(
        self,
        model_config,
        engine_config: RLKernelH3ImageEngineConfig,
        optimizer_config: RLKernelH3ImageOptimizerConfig,
        checkpoint_config: CheckpointConfig,
    ):
        super().__init__()
        if not isinstance(engine_config, RLKernelH3ImageEngineConfig):
            raise TypeError(
                f"rl_kernel_h3_image engine needs RLKernelH3ImageEngineConfig, got {type(engine_config).__name__}: "
                "select it with diffusion/model_engine=rl_kernel_h3_image"
            )
        if not isinstance(optimizer_config, RLKernelH3ImageOptimizerConfig):
            raise TypeError(
                f"rl_kernel_h3_image engine needs RLKernelH3ImageOptimizerConfig, got {type(optimizer_config)}"
            )
        if engine_config.forward_only:
            raise NotImplementedError("rl_kernel_h3_image engine does not serve a forward-only (reference) model")
        if engine_config.require_strict_mode and not common.strict_mode():
            raise RuntimeError(f"rl_kernel_h3_image engine is the R/R arm: set {common.MODE_ENV}=strict")
        _check_model_config(model_config)
        from verl_omni.pipelines.minimax_h3_image_flow_grpo.diffusers_training_adapter import MiniMaxH3ImageFlowGRPO
        from verl_omni.pipelines.model_base import DiffusionModelBase

        adapter = DiffusionModelBase.get_class(model_config)
        if adapter is not MiniMaxH3ImageFlowGRPO:
            raise NotImplementedError(f"rl_kernel_h3_image engine runs MiniMax-H3-Image FlowGRPO only, got {adapter}")

        self.model_config = model_config
        self.engine_config = engine_config
        self.optimizer_config = optimizer_config
        self.checkpoint_config = checkpoint_config
        self.mode = None
        self._adapter = adapter
        self.rank, self.world_size = _rank_world()
        self.tp = int(engine_config.tp) or self.world_size
        if self.tp != self.world_size:
            raise ValueError(
                f"rl_kernel_h3_image engine runs TP over every actor rank: tp={self.tp}, world={self.world_size}"
            )
        self.lora_scale = float(model_config.lora_alpha) / float(model_config.lora_rank)
        self.transformer_dir = _transformer_dir(model_config)

        self.grid = None
        self.model = None
        self.scheduler = None
        self.optimizer = None
        self.lr_scheduler = None
        self._device: Optional[torch.device] = None
        self._keys: list[tuple[int, str, str]] = []  # (block, target, part), in a fixed order
        self._masters: dict[tuple[int, str, str], torch.nn.Parameter] = {}
        self._grads: dict[tuple[int, str, str], torch.Tensor] = {}
        self._held: Optional[list[dict[str, Any]]] = None  # GridTraining.lora of the current version
        self._lora_version = 0
        self._exported_version: Optional[int] = None
        self._layouts: dict[tuple, Any] = {}

    # --- build ------------------------------------------------------------------------------------

    def initialize(self):
        """Grid, sharded strict transformer, LoRA (B = 0) masters, AdamW, constant LR."""
        from rl_engine.validation.models import h3_image_parallel as hp
        from rl_engine.validation.models import h3_tp
        from verl.utils.torch_functional import get_constant_schedule_with_warmup

        from verl_omni.integrations.rl_kernel_h3_image import strict_model as sm

        cfg = self.engine_config
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self._device = torch.device(get_device_name(), get_device_id())
        get_torch_device().set_device(self._device)
        if cfg.attention == "fa4":
            from rl_engine.backends.cuda.model_specific.minimax_h3 import fa4_attention

            fa4_attention.core()
        self.grid = h3_tp.make_grid(
            self.tp,
            1,
            attention=cfg.attention,
            cp_mode="ulysses",
            max_size_bytes=hp.collective_bytes(1, [cfg.max_rows * cfg.row_batch]),
            lora_gemm=cfg.lora_gemm,
        )
        if self.grid.tp_rank != self.rank:
            raise RuntimeError(f"grid TP rank {self.grid.tp_rank} != global rank {self.rank}")
        strict, shards, adaln = sm.load_sharded_strict(self.transformer_dir, self.tp, self.rank, self._device)
        self.model = sm.make_sharded_parallel(strict, self.grid, shards, adaln)
        self.num_layers = strict.num_layers

        spec = sm.lora_spec(int(self.model_config.lora_rank), float(self.model_config.lora_alpha), cfg.lora_seed)
        if float(spec.lora_scale) != self.lora_scale:
            raise RuntimeError(f"RL-Kernel LoRA scale {spec.lora_scale} != lora_alpha / lora_rank = {self.lora_scale}")
        full = sm.make_full_lora(spec, self.num_layers)
        mine = sm.shard_full_lora(full, self.tp, self.rank)
        del full
        for b, block in enumerate(mine):
            for target in sorted(block):
                for part in sorted(block[target]):
                    key = (b, target, part)
                    self._keys.append(key)
                    self._masters[key] = torch.nn.Parameter(block[target][part].to(self._device, torch.float32))
        opt = self.optimizer_config
        self.optimizer = torch.optim.AdamW(
            [self._masters[k] for k in self._keys],
            lr=opt.lr,
            betas=tuple(opt.betas),
            eps=opt.eps,
            weight_decay=opt.weight_decay,
            foreach=False,
            fused=False,
        )
        self.lr_scheduler = get_constant_schedule_with_warmup(optimizer=self.optimizer, num_warmup_steps=0)
        self.scheduler = self._adapter.build_scheduler(self.model_config)
        self._refresh_held()
        logger.warning(
            "rl_kernel_h3_image engine rank %d: tp=%d attention=%s lora_gemm=%s, %d LoRA tensors, %.2f GiB allocated",
            self.rank,
            self.tp,
            cfg.attention,
            cfg.lora_gemm,
            len(self._keys),
            get_torch_device().memory_allocated(self._device) / 2**30,
        )

    def _refresh_held(self) -> None:
        """The forward's LoRA: the masters' BF16 values (also what the rollout receives)."""
        from verl_omni.integrations.rl_kernel_h3_image import strict_model as sm

        blocks: list[dict[str, dict[str, torch.Tensor]]] = [{} for _ in range(self.num_layers)]
        for b, target, part in self._keys:
            blocks[b].setdefault(target, {})[part] = self._masters[(b, target, part)].detach().to(torch.bfloat16)
        self._held = sm.grid_lora(blocks, self.lora_scale)

    def held_bf16(self) -> list[dict[str, dict[str, torch.Tensor]]]:
        assert self._held is not None
        return [entry["tensors"] for entry in self._held]

    # --- verl engine surface ------------------------------------------------------------------

    @property
    def is_param_offload_enabled(self) -> bool:
        return False

    @property
    def is_optimizer_offload_enabled(self) -> bool:
        return False

    def train_mode(self, **kwargs):
        return RLKernelH3ImageModeCtx(self, mode="train", **kwargs)

    def eval_mode(self, **kwargs):
        return RLKernelH3ImageModeCtx(self, mode="eval", **kwargs)

    def get_data_parallel_rank(self):
        return 0

    def get_data_parallel_size(self):
        return 1

    def get_data_parallel_group(self):
        return None

    def is_mp_src_rank_with_outputs(self):
        return self.rank == 0

    def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
        """Offload is not supported; ``BaseEngineCtx``'s ``to("cpu", False, False, False)`` is a no-op."""
        super().to(device=device, model=model, optimizer=optimizer, grad=grad)
        if device == "cpu" and (model or optimizer or grad):
            raise NotImplementedError("rl_kernel_h3_image engine does not support offload: the grid stays resident")

    def disable_adapter(self):
        raise NotImplementedError("rl_kernel_h3_image engine has no reference policy (disable_adapter)")

    def get_per_tensor_param(self, **kwargs):
        raise NotImplementedError(
            "rl_kernel_h3_image engine does not export peft tensors; the R/R sync hook calls rlk_export_lora"
        )

    def get_lora_peft_config(self, adapter_name: str = "default") -> dict[str, Any]:
        """Collective-free LoRA metadata (peft ``LoraConfig`` dict) of the trained adapter."""
        if (adapter_name or "default") != "default":
            raise NotImplementedError(
                f"rl_kernel_h3_image engine trains the 'default' adapter only, got {adapter_name!r}"
            )
        from peft import LoraConfig

        return LoraConfig(
            r=int(self.model_config.lora_rank),
            lora_alpha=self.model_config.lora_alpha,
            target_modules=list(common.RECIPE_LORA_TARGETS),
            lora_dropout=0.0,
            bias="none",
            init_lora_weights="gaussian",
        ).to_dict()

    # --- forward / backward -------------------------------------------------------------------

    _unpad_nested_embeds = staticmethod(DiffusersFSDPEngine._unpad_nested_embeds)
    postprocess_batch_func = DiffusersFSDPEngine.postprocess_batch_func

    def _layout(self, tags: torch.Tensor, height: int, width: int):
        """RL-Kernel's packed layout and row-timestep plan of a prompt and a latent grid (cached)."""
        from rl_engine.integrations.engines.rollout.vllm import h3_image_omni as io
        from rl_engine.models.minimax_h3_image import pdd_schedule as ps

        key = (tuple(int(t) for t in tags.tolist()), int(height), int(width))
        hit = self._layouts.get(key)
        if hit is None:
            layout = io.request_layout(tags, [], height, width)
            hit = (layout, ps.row_timestep_plan(layout))
            if len(self._layouts) > 256:
                self._layouts.clear()
            self._layouts[key] = hit
        return hit

    def _step_inputs(self, micro_batch: TensorDict, step: int):
        """``(StepInputs, head)`` of one pass (batch 1), checked against the recorded head and sigma."""
        from rl_engine.validation.models import h3_image_step as hs

        from verl_omni.pipelines.minimax_h3_image_flow_grpo.common import parse_image_latent_meta

        rows = micro_batch["all_latents"][:, step]
        if rows.dtype != torch.float32 or rows.dim() != 3 or rows.shape[0] != 1:
            raise ValueError(f"all_latents[:, {step}] must be FP32 (1, N, 96), got {rows.dtype} {list(rows.shape)}")
        embeds = micro_batch["prompt_embeds"]
        mask = micro_batch.get("prompt_embeds_mask", None)
        if isinstance(embeds, torch.Tensor) and embeds.is_nested:
            embeds, mask = self._unpad_nested_embeds(embeds, mask)
        length = int(mask[0].sum()) if mask is not None else int(embeds.shape[1])
        text = embeds[0, :length]
        tags = micro_batch["prompt_token_tags"][0, :length].to("cpu", torch.long)
        _, height, width = parse_image_latent_meta(micro_batch["latent_meta"])
        head = int(micro_batch["pdd_step_indices"][0, step])
        sigma = float(self.scheduler.sigmas[head])
        if float(micro_batch["pdd_step_sigmas"][0, step]) != sigma:
            raise ValueError("H3 Image actor and rollout PDD sigma grids disagree")
        layout, plan = self._layout(tags, height, width)
        unique, indices = plan[head]
        # as the rollout's binding builds them (h3_image_omni.step_inputs): the plan's tensors unchanged
        inputs = hs.StepInputs(rows.contiguous(), text[None], layout, unique, indices, head)
        return inputs, head

    @staticmethod
    def _loss_data(micro_batch: TensorDict, step: int) -> TensorDict:
        """Upstream PPO engine's per-step loss inputs."""
        data = tu.get_tensordict(
            {
                key: micro_batch[key][:, step]
                for key in ("old_log_probs", "advantages")
                if micro_batch.get(key, None) is not None
            },
        )
        tu.assign_non_tensor(
            data,
            gradient_accumulation_steps=tu.get_non_tensor_data(
                micro_batch, "gradient_accumulation_steps", default=None
            ),
            sp_size=tu.get_non_tensor_data(micro_batch, "sp_size", default=None),
        )
        for key in (
            "ref_log_prob",
            "ref_prev_sample_mean",
            "teacher_prev_sample_mean",
            "old_prev_sample_mean",
            "rollout_is_weights",
        ):
            if micro_batch.get(key, None) is not None:
                data[key] = micro_batch[key][:, step]
        return data

    def _sink(self, block: int, name: str, grad: torch.Tensor) -> None:
        """``GridTraining.grad_sink``: add a LoRA leaf's gradient (``lora.<target>.<part>``) in FP32."""
        if not name.startswith("lora."):
            raise RuntimeError(f"gradient of a frozen leaf {name} of block {block}")
        rest = name[len("lora.") :]
        if rest.startswith("ff.net.0.proj."):
            target, part = "ff.net.0.proj", rest[len("ff.net.0.proj.") :]
        else:
            target, part = rest.rsplit(".", 1)
        key = (block, target, part)
        if key not in self._masters:
            raise RuntimeError(f"gradient for unknown LoRA tensor {key}")
        g = grad.detach().to(torch.float32)
        acc = self._grads.get(key)
        if acc is None:
            self._grads[key] = g.clone()
        else:
            acc.add_(g)

    def _layout_key(self, micro_batch: TensorDict) -> tuple:
        """The cache key of a micro-batch's packed layout (prompt token tags, latent grid)."""
        from verl_omni.pipelines.minimax_h3_image_flow_grpo.common import parse_image_latent_meta

        embeds = micro_batch["prompt_embeds"]
        mask = micro_batch.get("prompt_embeds_mask", None)
        if isinstance(embeds, torch.Tensor) and embeds.is_nested:
            embeds, mask = self._unpad_nested_embeds(embeds, mask)
        length = int(mask[0].sum()) if mask is not None else int(embeds.shape[1])
        tags = tuple(int(t) for t in micro_batch["prompt_token_tags"][0, :length].tolist())
        _, height, width = parse_image_latent_meta(micro_batch["latent_meta"])
        return tags, int(height), int(width)

    def _row_groups(self, micro_batches: list) -> list[list[int]]:
        """Micro-batch indices grouped by layout (first appearance order), at most ``row_batch`` each."""
        by_key: dict[tuple, list[int]] = {}
        for i, micro_batch in enumerate(micro_batches):
            by_key.setdefault(self._layout_key(micro_batch), []).append(i)
        size = int(self.engine_config.row_batch)
        return [members[j : j + size] for members in by_key.values() for j in range(0, len(members), size)]

    def forward_step_group(self, group: list, loss_function, forward_only: bool, step: int, digests: bool):
        """One (group of same-layout micro-batches, SDE step) pass through the grid
        (``forward_batch``): every request's transition and loss as in :meth:`forward_step`, one
        backward of their sum. Returns ``[(output, digests)]`` in the group's order."""
        from rl_engine.integrations.engines.rollout.vllm import h3_omni_model as om
        from rl_engine.validation.models import h3_image_parallel as hp

        prepared = [self._step_inputs(micro_batch, step) for micro_batch in group]
        training = hp.GridTraining(
            lora=self._held,
            grad_sink=None if forward_only else self._sink,
            checkpoint_blocks=bool(self.model_config.enable_gradient_checkpointing) and not forward_only,
        )
        algo = self.model_config.algo
        results = []
        with torch.set_grad_enabled(not forward_only), om.torch_default_sdpa():
            velocities = self.model.forward_batch([inputs for inputs, _ in prepared], training=training)
            total = None
            for micro_batch, (inputs, head), velocity in zip(group, prepared, velocities, strict=True):
                _, log_prob, mean, std, sqrt_dt = common.strict_sample_h3_transition(
                    self.scheduler,
                    inputs.image_rows,
                    velocity,
                    head,
                    noise_level=algo.noise_level,
                    sde_type=algo.sde_type,
                    prev_sample=micro_batch["all_latents"][:, step + 1],
                )
                model_output = {"log_probs": log_prob, "prev_sample_mean": mean, "std_dev_t": std, "sqrt_dt": sqrt_dt}
                if loss_function is not None:
                    loss, metrics = loss_function(
                        model_output=model_output, data=self._loss_data(micro_batch, step), dp_group=None
                    )
                else:
                    assert forward_only, "forward_only must be True when loss_function is None"
                    loss, metrics = torch.tensor(1.0, device=self._device), {}
                total = loss if total is None else total + loss
                found = None
                if digests:
                    found = (
                        common.exact_digest(inputs.image_rows[0]),
                        common.exact_digest(velocity[0]),
                        common.exact_digest(mean[0]),
                    )
                results.append((loss, model_output, metrics, found))
            if not forward_only:
                total.backward()
        return [
            (
                {
                    "model_output": {
                        k: v.detach() if isinstance(v, torch.Tensor) else v for k, v in model_output.items()
                    },
                    "loss": float(loss.detach().item()),
                    "metrics": metrics,
                },
                found,
            )
            for loss, model_output, metrics, found in results
        ]

    def forward_step(self, micro_batch: TensorDict, loss_function, forward_only: bool, step: int, digests: bool):
        """One (micro-batch, SDE step) pass; in training also the backward (the loss returned is detached)."""
        from rl_engine.integrations.engines.rollout.vllm import h3_omni_model as om
        from rl_engine.validation.models import h3_image_parallel as hp

        inputs, head = self._step_inputs(micro_batch, step)
        training = hp.GridTraining(
            lora=self._held,
            grad_sink=None if forward_only else self._sink,
            checkpoint_blocks=bool(self.model_config.enable_gradient_checkpointing) and not forward_only,
        )
        algo = self.model_config.algo
        with torch.set_grad_enabled(not forward_only), om.torch_default_sdpa():
            velocity = self.model(inputs, training=training)
            _, log_prob, mean, std, sqrt_dt = common.strict_sample_h3_transition(
                self.scheduler,
                inputs.image_rows,
                velocity,
                head,
                noise_level=algo.noise_level,
                sde_type=algo.sde_type,
                prev_sample=micro_batch["all_latents"][:, step + 1],
            )
            model_output = {"log_probs": log_prob, "prev_sample_mean": mean, "std_dev_t": std, "sqrt_dt": sqrt_dt}
            if loss_function is not None:
                loss, metrics = loss_function(
                    model_output=model_output, data=self._loss_data(micro_batch, step), dp_group=None
                )
            else:
                assert forward_only, "forward_only must be True when loss_function is None"
                loss, metrics = torch.tensor(1.0, device=self._device), {}
            if not forward_only:
                loss.backward()
        found = None
        if digests:
            found = (
                common.exact_digest(inputs.image_rows[0]),
                common.exact_digest(velocity[0]),
                common.exact_digest(mean[0]),
            )
        output = {
            "model_output": {k: v.detach() if isinstance(v, torch.Tensor) else v for k, v in model_output.items()},
            "loss": float(loss.detach().item()),
            "metrics": metrics,
        }
        return loss.detach(), output, found

    def forward_backward_batch(self, data: TensorDict, loss_function: Callable, forward_only: bool = False):
        """Micro-batches (batch 1) x SDE steps in upstream's order; ``loss / GA`` with ``GA = n_micro * n_steps``."""
        if tu.get_non_tensor_data(data, "micro_batch_size_per_gpu", default=None) != 1:
            raise ValueError("rl_kernel_h3_image engine needs micro_batch_size_per_gpu=1 (actor and log-prob)")
        fields = common.DIGEST_FIELDS
        has_digests = all(f in data.keys() for f in fields)
        if self.engine_config.require_rollout_digests and not has_digests:
            raise KeyError(f"the batch lacks the rollout's {list(fields)} (R/R replay gate)")
        num_timesteps = int(data["all_timesteps"].shape[1])
        return_model_output = tu.get_non_tensor_data(data, "return_model_output", default=False)
        tu.assign_non_tensor(data, sp_size=1)
        tu.assign_non_tensor(data, use_dynamic_bsz=False)
        micro_batches, indices = prepare_micro_batches(data=data, dp_group=None, same_micro_num_in_dp=True)
        gradient_accumulation_steps = len(micro_batches) * num_timesteps
        # The train pass replays the rollout's policy until this mini-batch's first optimizer step changes
        # the LoRA; the old-log-prob pass always does (the R/R gate).
        compare = has_digests and (forward_only or self._lora_version == self._exported_version)
        mismatches = dict.fromkeys(fields, 0)
        if int(self.engine_config.row_batch) > 1:
            output_lst = self._grouped_passes(
                micro_batches,
                loss_function,
                forward_only,
                num_timesteps,
                gradient_accumulation_steps,
                compare,
                return_model_output,
                mismatches,
            )
            micro_batches = []  # consumed
        else:
            output_lst = []
        for micro_batch in micro_batches:
            if len(micro_batch) != 1:
                raise ValueError(f"rl_kernel_h3_image engine needs micro-batches of 1, got {len(micro_batch)}")
            micro_batch = micro_batch.to(self._device)
            tu.assign_non_tensor(micro_batch, gradient_accumulation_steps=gradient_accumulation_steps)
            meta_info_lst: dict[str, list] = {"model_output": [], "loss": [], "metrics": []}
            for step in range(num_timesteps):
                _, meta_info, found = self.forward_step(
                    micro_batch, loss_function=loss_function, forward_only=forward_only, step=step, digests=compare
                )
                if compare:
                    for f, digest in zip(fields, found, strict=True):
                        mismatches[f] += common.count_mismatches(micro_batch[f][0, step], digest)
                if not forward_only and not return_model_output:
                    meta_info.pop("model_output", None)
                for key, val in meta_info.items():
                    meta_info_lst[key].append(val)
            output_lst.append(meta_info_lst)

        out = self.postprocess_batch_func(output_lst=output_lst, indices=indices, data=data)
        if has_digests:
            tag = common.METRIC_PREFIX if forward_only else common.METRIC_PREFIX + "train_"
            passes = len(output_lst) * num_timesteps
            if compare:
                out["metrics"][tag + "input_mismatch"] = mismatches[common.INPUT_DIGEST_FIELD]
                out["metrics"][tag + "velocity_mismatch"] = mismatches[common.VELOCITY_DIGEST_FIELD]
                out["metrics"][tag + "mean_mismatch"] = mismatches[common.MEAN_DIGEST_FIELD]
                out["metrics"][tag + "digests_compared"] = passes
                if any(mismatches.values()):
                    logger.warning(
                        "rl_kernel_h3_image replay digests differ from the rollout's: %s of %d", mismatches, passes
                    )
            else:
                out["metrics"][tag + "digests_skipped"] = passes
        return out

    def _grouped_passes(
        self,
        micro_batches: list,
        loss_function,
        forward_only: bool,
        num_timesteps: int,
        gradient_accumulation_steps: int,
        compare: bool,
        return_model_output: bool,
        mismatches: dict,
    ) -> list[dict]:
        """``row_batch > 1``: each layout group runs every SDE step in one grid pass; the
        per-micro-batch outputs come back in the micro-batches' order (as the loop builds them)."""
        moved = []
        for micro_batch in micro_batches:
            if len(micro_batch) != 1:
                raise ValueError(f"rl_kernel_h3_image engine needs micro-batches of 1, got {len(micro_batch)}")
            micro_batch = micro_batch.to(self._device)
            tu.assign_non_tensor(micro_batch, gradient_accumulation_steps=gradient_accumulation_steps)
            moved.append(micro_batch)
        fields = common.DIGEST_FIELDS
        output_lst: list[dict] = [{"model_output": [], "loss": [], "metrics": []} for _ in moved]
        for members in self._row_groups(moved):
            for step in range(num_timesteps):
                group = [moved[i] for i in members]
                for i, (meta_info, found) in zip(
                    members,
                    self.forward_step_group(group, loss_function, forward_only, step, compare),
                    strict=True,
                ):
                    if compare:
                        for f, digest in zip(fields, found, strict=True):
                            mismatches[f] += common.count_mismatches(moved[i][f][0, step], digest)
                    if not forward_only and not return_model_output:
                        meta_info.pop("model_output", None)
                    for key, val in meta_info.items():
                        output_lst[i][key].append(val)
        return output_lst

    # --- optimizer ----------------------------------------------------------------------------

    def optimizer_zero_grad(self):
        self._grads = {}
        for p in self._masters.values():
            p.grad = None

    def optimizer_step(self) -> float:
        """Exact global norm -> clip to ``clip_grad`` (as ``clip_grad_norm_``) -> AdamW if finite."""
        from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel_lora as pl

        missing = [k for k in self._keys if k not in self._grads]
        if missing and len(missing) != len(self._keys):
            raise RuntimeError(f"{len(missing)} LoRA tensors got no gradient, e.g. {missing[:3]}")
        zero = not self._grads
        local = torch.zeros((), dtype=torch.float64, device=self._device)
        for key in self._keys:
            if not zero and pl.lora_counted(key[1], key[2], self.rank, 0):
                local += self._grads[key].double().pow(2).sum()
        per_rank = _all_gather_object(float(local.item()))
        total = 0.0
        for value in per_rank:  # rank order: the same scalar on every rank
            total += value
        grad_norm = math.sqrt(total)
        if not math.isfinite(grad_norm):
            logger.warning("grad_norm is not finite: %s; skipping this optimizer step.", grad_norm)
            self.optimizer_zero_grad()
            return grad_norm
        coef = self.optimizer_config.clip_grad / (grad_norm + 1e-6)
        for key in self._keys:
            g = self._grads[key] if not zero else torch.zeros_like(self._masters[key])
            if coef < 1.0:
                g = g * torch.tensor(coef, dtype=torch.float32, device=g.device)
            self._masters[key].grad = g
        self.optimizer.step()
        self.optimizer_zero_grad()
        self._lora_version += 1
        self._refresh_held()
        return grad_norm

    def lr_scheduler_step(self):
        self.lr_scheduler.step()
        return self.lr_scheduler.get_last_lr()[0]

    # --- R/R sync -------------------------------------------------------------------------------

    def rlk_capabilities(self) -> dict[str, Any]:
        return {
            "strategy": common.STRATEGY,
            "tp": self.tp,
            "rank": self.rank,
            "lora_scale": self.lora_scale,
            "attention": str(self.engine_config.attention),
            "lora_gemm": str(self.engine_config.lora_gemm),
            "max_rows": int(self.engine_config.max_rows),
            "transformer_dir": self.transformer_dir,
            "transition_contract": common.transition_contract(),
        }

    def rlk_export_lora(self, directory: str, rollout_tp: int) -> dict[str, Any]:
        """Collective over the actor ranks: the whole BF16 LoRA in ``<directory>/lora.pt``.

        Every rank writes its shards; rank 0 assembles the whole LoRA, re-shards it for the actor
        TP size and checks every rank's shards (so the replicated tensors agree too), writes it, and
        returns the digests each rollout TP rank must hold after sharding it for ``rollout_tp``.
        """
        from verl_omni.integrations.rl_kernel_h3_image import strict_model as sm

        real = os.path.realpath(directory)
        if any(real == root or real.startswith(root + os.sep) for root in _FORBIDDEN_SYNC_ROOTS):
            raise ValueError(f"LoRA sync files go to /dev/shm or shared storage, never /tmp: {directory}")
        mine = [{t: {p: v.cpu() for p, v in parts.items()} for t, parts in block.items()} for block in self.held_bf16()]
        part_path = os.path.join(directory, f"actor-rank{self.rank}.pt")
        torch.save(mine, part_path)
        digests = _all_gather_object(sm.lora_digests(mine))
        reply: dict[str, Any] = {}
        if self.rank == 0:
            try:
                per_rank = [
                    torch.load(os.path.join(directory, f"actor-rank{r}.pt"), map_location="cpu", weights_only=True)
                    for r in range(self.tp)
                ]
                full = sm.assemble_full_lora(per_rank)
                again = [sm.lora_digests(sm.shard_full_lora(full, self.tp, r)) for r in range(self.tp)]
                if again != digests:
                    bad = [r for r in range(self.tp) if again[r] != digests[r]]
                    raise RuntimeError(f"the assembled LoRA does not re-shard to actor ranks {bad}' tensors")
                path = os.path.join(directory, "lora.pt")
                torch.save(full, path + ".part")
                os.replace(path + ".part", path)
                reply = {
                    "path": path,
                    "full_digest": sm.lora_digests(full),
                    "rollout_digests": [
                        sm.lora_digests(sm.shard_full_lora(full, rollout_tp, r)) for r in range(rollout_tp)
                    ],
                }
            except Exception as e:  # every rank raises below
                reply = {"error": f"{type(e).__name__}: {e}"}
        replies = _all_gather_object(reply)
        os.remove(part_path)
        if replies[0].get("error"):
            raise RuntimeError(f"rlk_export_lora failed on rank 0: {replies[0]['error']}")
        self._exported_version = self._lora_version
        return {**replies[0], "scale": self.lora_scale, "lora_version": self._lora_version, "actor_digests": digests}

    # --- checkpoint ---------------------------------------------------------------------------

    def _checkpoint_file(self, local_path: str, rank: int) -> str:
        return os.path.join(local_path, f"rl_kernel_h3_image_world_{self.world_size}_rank_{rank}.pt")

    def save_checkpoint(
        self, local_path: str, hdfs_path: Optional[str] = None, global_step: int = 0, max_ckpt_to_keep=None, **kwargs
    ):
        """One file per rank: LoRA masters, AdamW state, LR scheduler."""
        if hdfs_path is not None:
            raise NotImplementedError("rl_kernel_h3_image engine saves local checkpoints only")
        os.makedirs(local_path, exist_ok=True)
        state = {
            "engine": {
                "contract": CHECKPOINT_CONTRACT,
                "tp": self.tp,
                "rank": self.rank,
                "global_step": int(global_step),
                "lora_version": self._lora_version,
                "keys": [list(k) for k in self._keys],
            },
            "masters": [self._masters[k].detach().cpu() for k in self._keys],
            "optimizer": self.optimizer.state_dict(),
            "lr_scheduler": self.lr_scheduler.state_dict(),
        }
        path = self._checkpoint_file(local_path, self.rank)
        torch.save(state, path + ".tmp")
        os.replace(path + ".tmp", path)
        _barrier()

    def load_checkpoint(
        self, local_path: str, hdfs_path: Optional[str] = None, del_local_after_load: bool = True, **kwargs
    ):
        if hdfs_path is not None:
            raise NotImplementedError("rl_kernel_h3_image engine loads local checkpoints only")
        state = torch.load(self._checkpoint_file(local_path, self.rank), map_location="cpu", weights_only=False)
        meta = state["engine"]
        if (meta["contract"], meta["tp"], meta["rank"]) != (CHECKPOINT_CONTRACT, self.tp, self.rank):
            raise ValueError(f"checkpoint written by {meta}, this rank is tp={self.tp} rank={self.rank}")
        if [tuple(k) for k in meta["keys"]] != self._keys:
            raise ValueError("checkpoint LoRA tensors differ from this engine's")
        with torch.no_grad():
            for key, value in zip(self._keys, state["masters"], strict=True):
                self._masters[key].copy_(value.to(self._device))
        self.optimizer.load_state_dict(state["optimizer"])
        self.lr_scheduler.load_state_dict(state["lr_scheduler"])
        self._lora_version = int(meta["lora_version"])
        self._exported_version = None
        self._refresh_held()
        _barrier()


class RLKernelH3ImageModeCtx(BaseEngineCtx):
    """Train / eval context: sets ``engine.mode``; leaving train mode drops any gradients (as upstream)."""

    def __exit__(self, exc_type, exc_value, traceback):
        if self.mode == "train":
            self.engine.optimizer_zero_grad()
        super().__exit__(exc_type, exc_value, traceback)
