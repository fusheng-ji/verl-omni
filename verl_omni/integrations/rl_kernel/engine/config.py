# SPDX-License-Identifier: Apache-2.0
"""Configs of the ``rl_kernel_h3`` actor engine (fork ``rl-kernel/h3`` only, not for upstream).

Selected by the Hydra group ``diffusion/model_engine=rl_kernel_h3``, which sets
``actor_rollout_ref.actor.strategy=rl_kernel_h3`` and builds
:class:`RLKernelH3DiffusionActorConfig`; the engine then receives
:class:`RLKernelH3EngineConfig` and :class:`RLKernelH3OptimizerConfig`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from verl.workers.config.engine import EngineConfig
from verl.workers.config.optimizer import OptimizerConfig

from verl_omni.workers.config.diffusion.actor import DiffusionActorConfig

__all__ = [
    "RL_KERNEL_H3_STRATEGY",
    "RLKernelH3EngineConfig",
    "RLKernelH3OptimizerConfig",
    "RLKernelH3DiffusionActorConfig",
]

RL_KERNEL_H3_STRATEGY = "rl_kernel_h3"

# The run's topology (FORK-INTERFACE.md): 8 actor ranks as TP4 x CP2, or as DP replicas of a TP4, TP2 or
# TP1 grid that split the passes (TP4 x DP2, TP2 x DP4, TP1 x DP8); one rollout replica, of the actor's
# TP size, per (DP replica, CP rank), or, for TP1 x DP8, rollout replicas of a larger TP size (rollout_tp).
# Every one gives the bytes of the single-GPU run. Keys are (tp, cp, dp).
SUPPORTED_GRIDS = {(4, 2, 1), (4, 1, 2), (2, 1, 4), (1, 1, 8)}


@dataclass
class RLKernelH3EngineConfig(EngineConfig):
    """RL-Kernel H3 grid engine (``h3-grid-train-v1``): TP x CP x DP on the default process group (verl DP = 1)."""

    _mutable_fields = EngineConfig._mutable_fields | {"strategy"}

    # The backend registered in EngineRegistry.
    strategy: str = RL_KERNEL_H3_STRATEGY

    # Tensor-parallel size of the grid; equals the rollout replica's TP size (one shard file per TP rank).
    tp: int = 4

    # Context-parallel size of the grid; one rollout replica per CP rank.
    cp: int = 2

    # Data-parallel replicas of the grid, internal to the engine (verl sees DP = 1): the replicas split the
    # passes and add their LoRA gradients in pass order, the bytes of one replica running every pass.
    dp: int = 1

    # TP size of the rollout replicas when it is not the actor's (0: the actor's). Only DP replicas of a
    # tp=1 grid hold every cut of the LoRA: rollout_tp consecutive replicas then feed one rollout replica,
    # each the TP rank it shares a GPU with (a TP1 rollout replica holds the whole DiT and text encoder,
    # which does not fit on a GPU next to a TP1 actor).
    rollout_tp: int = 0

    # How the CP ranks split attention: "ring" or "ulysses" (both reproduce the single-GPU run bitwise).
    cp_mode: str = "ring"

    # The grid's attention: "h3_full" (#553's kernels, ring or Ulysses) or "fa4" (FlashAttention 4 with its
    # deterministic backward, Ulysses only); the rollout runs the same one.
    attention: str = "h3_full"

    # The LoRA products: "ieee" (FP32 arithmetic, RL-Kernel's h3-parallel-lora-v2) or "fast" (the BF16-valued
    # products on BF16 tensor cores, h3-parallel-lora-fast-v1: other bytes, 5-12x faster); the rollout runs the same.
    lora_gemm: str = "ieee"

    # Shard the residual-stream rows across the TP group: true needs each CP rank's rows % tp == 0 on every
    # sequence; "auto" shards a sequence only when its rows split so (G6 packs vary with the prompt). Same bytes.
    sequence_parallel: bool | str = False

    # False runs the 8 boundary modules (proj_in/out, refiner, ...) on Diffusers' code; required on B200.
    strict_boundaries: bool = False

    # LoRA on the 2 token-refiner blocks as well as the 50 transformer blocks (the recipe's targets).
    refiner_lora: bool = True

    # Seed of RL-Kernel's own LoRA A draw (B = 0); not peft's RNG stream.
    lora_seed: int = 0

    # Fail a replay pass whose batch lacks the rollout's rlk_h3_* digest fields (R/R gate input).
    require_rollout_digests: bool = True

    # Refuse to replay while sample_h3_transition is still the upstream scheduler (R/R needs RL-Kernel's).
    require_patched_transition: bool = True

    # Refuse to build unless RL_KERNEL_H3_MODE=strict (the R/R arm).
    require_strict_mode: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.strategy != RL_KERNEL_H3_STRATEGY:
            raise ValueError(f"rl_kernel_h3 engine requires strategy={RL_KERNEL_H3_STRATEGY!r}, got {self.strategy!r}")
        if (self.tp, self.cp, self.dp) not in SUPPORTED_GRIDS:
            raise ValueError(
                f"Invalid grid tp={self.tp} x cp={self.cp} x dp={self.dp}. Must be one of (tp, cp, dp) in "
                f"{sorted(SUPPORTED_GRIDS)}"
            )
        if self.rollout_tp not in (0, self.tp):
            if self.tp != 1 or self.cp != 1 or self.rollout_tp < 1 or self.dp % self.rollout_tp:
                raise ValueError(
                    f"Invalid rollout_tp: {self.rollout_tp} for tp={self.tp} x cp={self.cp} x dp={self.dp}. Must be "
                    "0 (the actor's TP size), or a divisor of dp on a tp=1, cp=1 grid"
                )
        valid_cp_modes = {"ring", "ulysses"}
        if self.cp_mode not in valid_cp_modes:
            raise ValueError(f"Invalid cp_mode: {self.cp_mode}. Must be one of {sorted(valid_cp_modes)}")
        valid_attentions = {"h3_full", "fa4"}
        if self.attention not in valid_attentions:
            raise ValueError(f"Invalid attention: {self.attention}. Must be one of {sorted(valid_attentions)}")
        valid_lora_gemms = {"ieee", "fast"}
        if self.lora_gemm not in valid_lora_gemms:
            raise ValueError(f"Invalid lora_gemm: {self.lora_gemm}. Must be one of {sorted(valid_lora_gemms)}")
        if not (isinstance(self.sequence_parallel, bool) or self.sequence_parallel == "auto"):
            raise ValueError(f"Invalid sequence_parallel: {self.sequence_parallel!r}. Must be true, false or 'auto'")
        if self.attention == "fa4" and self.cp_mode != "ulysses":
            raise ValueError("attention='fa4' needs cp_mode='ulysses' (the ring continues #553's dK/dV chain)")
        if self.param_offload or self.optimizer_offload:
            raise ValueError("rl_kernel_h3 engine does not support param_offload or optimizer_offload")
        if self.strict_boundaries and self.refiner_lora:
            raise ValueError(
                "refiner_lora runs on the provider refiner: strict_boundaries=True would ignore it "
                "(H3GridActor refuses the combination)"
            )


@dataclass
class RLKernelH3OptimizerConfig(OptimizerConfig):
    """AdamW with single-tensor kernels (``H3GridActor``'s ``make_optimizer``), constant learning rate."""

    # Optimizer type; only "adamw" (RL-Kernel make_optimizer: foreach=False, fused=False).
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
            raise ValueError("rl_kernel_h3 engine runs a constant learning rate without warmup")
        if self.clip_grad is None or not self.clip_grad > 0:
            raise ValueError(f"rl_kernel_h3 engine needs a positive clip_grad, got {self.clip_grad}")


@dataclass
class RLKernelH3DiffusionActorConfig(DiffusionActorConfig):
    """Diffusion actor whose engine is the RL-Kernel H3 grid (``strategy=rl_kernel_h3``)."""

    strategy: str = RL_KERNEL_H3_STRATEGY
    rl_kernel_h3: RLKernelH3EngineConfig = field(default_factory=RLKernelH3EngineConfig)
    optim: RLKernelH3OptimizerConfig = field(default_factory=RLKernelH3OptimizerConfig)

    def __post_init__(self):
        super().__post_init__()
        if self.strategy != RL_KERNEL_H3_STRATEGY:
            raise ValueError(f"RLKernelH3DiffusionActorConfig requires strategy={RL_KERNEL_H3_STRATEGY!r}")
        self.engine = self.rl_kernel_h3
