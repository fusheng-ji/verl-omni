# SPDX-License-Identifier: Apache-2.0
"""Configs of the ``rl_kernel_h3_image`` actor engine (fork branch ``rl-kernel/h3-image-rr`` only).

Selected by the Hydra group ``diffusion/model_engine=rl_kernel_h3_image``, which sets
``actor_rollout_ref.actor.strategy=rl_kernel_h3_image`` and builds
:class:`RLKernelH3ImageDiffusionActorConfig`; the engine then receives
:class:`RLKernelH3ImageEngineConfig` and :class:`RLKernelH3ImageOptimizerConfig`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from verl.workers.config.engine import EngineConfig
from verl.workers.config.optimizer import OptimizerConfig

from verl_omni.integrations.rl_kernel_h3_image.common import STRATEGY
from verl_omni.workers.config.diffusion.actor import DiffusionActorConfig

__all__ = [
    "RLKernelH3ImageEngineConfig",
    "RLKernelH3ImageOptimizerConfig",
    "RLKernelH3ImageDiffusionActorConfig",
]


@dataclass
class RLKernelH3ImageEngineConfig(EngineConfig):
    """RL-Kernel H3-Image TP grid over every actor rank (verl DP = 1), LoRA on the 50 blocks."""

    _mutable_fields = EngineConfig._mutable_fields | {"strategy"}

    # The backend registered in EngineRegistry.
    strategy: str = STRATEGY

    # Tensor-parallel size of the grid; 0 takes the default process group's size (every actor rank).
    tp: int = 0

    # The grid's attention: "h3_full" (#553's kernels) or "fa4" (FlashAttention 4, deterministic backward).
    # The rollout runs the same one.
    attention: str = "fa4"

    # The LoRA products: "ieee" (FP32 arithmetic) or "fast" (BF16 tensor cores, other bytes). The rollout
    # runs the same.
    lora_gemm: str = "ieee"

    # Longest packed sequence (rows) a grid collective must hold (h3_image_parallel.collective_bytes).
    max_rows: int = 4096

    # Seed of RL-Kernel's own LoRA A draw (B = 0); not peft's RNG stream.
    lora_seed: int = 0
    # Requests of one prompt layout per grid pass (ParallelImageTransformer.forward_batch, RL-Kernel
    # feat/h3-image-grid-batch): the micro-batches of a mini-batch that share a prompt layout run each SDE
    # step together, up to this many. Each request's velocity keeps its own bytes (the R/R gate is
    # unchanged); a LoRA gradient sums the group's rows in one reduction (other bytes than 1). 1: one
    # request per pass.
    row_batch: int = 1

    # Fail a replay pass whose batch lacks the rollout's rlk_h3i_* digest fields (R/R gate input).
    require_rollout_digests: bool = True

    # Refuse to build unless RL_KERNEL_H3_IMAGE_MODE=strict (the R/R arm).
    require_strict_mode: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.strategy != STRATEGY:
            raise ValueError(f"rl_kernel_h3_image engine requires strategy={STRATEGY!r}, got {self.strategy!r}")
        if self.tp < 0:
            raise ValueError(f"Invalid tp: {self.tp}. Must be 0 (every actor rank) or a positive size")
        if self.attention not in ("h3_full", "fa4"):
            raise ValueError(f"Invalid attention: {self.attention}. Must be one of ['fa4', 'h3_full']")
        if self.lora_gemm not in ("ieee", "fast"):
            raise ValueError(f"Invalid lora_gemm: {self.lora_gemm}. Must be one of ['fast', 'ieee']")
        if self.max_rows <= 0:
            raise ValueError(f"Invalid max_rows: {self.max_rows}")
        if self.row_batch < 1:
            raise ValueError(f"Invalid row_batch: {self.row_batch}. Must be >= 1")
        if self.param_offload or self.optimizer_offload:
            raise ValueError("rl_kernel_h3_image engine does not support param_offload or optimizer_offload")


@dataclass
class RLKernelH3ImageOptimizerConfig(OptimizerConfig):
    """AdamW with single-tensor kernels on FP32 LoRA masters, constant learning rate."""

    # Optimizer type; only "adamw" (torch.optim.AdamW, foreach=False, fused=False).
    optimizer: str = "adamw"

    # Adam epsilon (torch default, as in the recipe).
    eps: float = 1e-8

    # LR scheduler type; only "constant" (the recipe's).
    lr_scheduler_type: str = "constant"

    def __post_init__(self):
        super().__post_init__()
        if self.optimizer != "adamw":
            raise ValueError(f"Invalid optimizer: {self.optimizer}. Must be one of ['adamw']")
        if self.lr_scheduler_type != "constant":
            raise ValueError(f"Invalid lr_scheduler_type: {self.lr_scheduler_type}. Must be one of ['constant']")
        if (self.lr_warmup_steps or 0) > 0 or self.lr_warmup_steps_ratio != 0.0:
            raise ValueError("rl_kernel_h3_image engine runs a constant learning rate without warmup")
        if self.clip_grad is None or not self.clip_grad > 0:
            raise ValueError(f"rl_kernel_h3_image engine needs a positive clip_grad, got {self.clip_grad}")


@dataclass
class RLKernelH3ImageDiffusionActorConfig(DiffusionActorConfig):
    """Diffusion actor whose engine is the RL-Kernel H3-Image grid (``strategy=rl_kernel_h3_image``)."""

    strategy: str = STRATEGY
    rl_kernel_h3_image: RLKernelH3ImageEngineConfig = field(default_factory=RLKernelH3ImageEngineConfig)
    optim: RLKernelH3ImageOptimizerConfig = field(default_factory=RLKernelH3ImageOptimizerConfig)

    def __post_init__(self):
        super().__post_init__()
        if self.strategy != STRATEGY:
            raise ValueError(f"RLKernelH3ImageDiffusionActorConfig requires strategy={STRATEGY!r}")
        self.engine = self.rl_kernel_h3_image
