# SPDX-License-Identifier: Apache-2.0
"""``rl_kernel_h3``: the MiniMax-H3 FlowGRPO + LoRA actor on RL-Kernel's TP x CP grid (fork only).

The engine drives RL-Kernel's ``H3GridActor`` (``h3-grid-train-v1``, RL-Kernel PR E) behind verl's
``BaseEngine`` interface, so the v1 sync trainer and ``ActorRolloutRefWorker`` run it unchanged:

* **Topology.** ``make_grid(tp, cp, dp=dp)`` over the default process group: global rank
  ``g = dp_rank * tp * cp + cp_rank * tp + tp_rank`` (TP4 x CP2, or DP replicas of one grid: TP4 x DP2,
  TP2 x DP4, TP1 x DP8).
  Every rank holds this TP rank's weight shards of the transformer and its LoRA shards. To verl the
  engine is DP = 1: every rank receives the whole batch. With ``dp > 1`` the replicas split its
  passes (replica ``r`` runs passes ``r, r + dp, ...``) and add each round's LoRA gradients in pass
  order (RL-Kernel ``H3GridActor.exchange``; ``finish_grads`` hands every replica the sum), so the
  gradients are the bytes one replica running every pass would hold; every rank then gathers every
  pass's outputs.
* **Model inputs and loss.** Inputs are built by the upstream MiniMax-H3 FlowGRPO adapter
  (``MiniMaxH3FlowGRPO.prepare_model_inputs``); the grid computes the velocity; the adapter's own
  ``forward_and_sample_previous_step`` turns it into ``log_probs`` / ``prev_sample_mean`` through the
  (possibly patched) ``sample_h3_transition``; the upstream loss function computes the loss. The
  trainer therefore receives the ``model_output`` structure of the FSDP engine.
* **Replay digests.** On every replay pass the engine digests its velocity and ``prev_sample_mean``
  (layout in :mod:`.digests`) and compares them with the rollout's ``rlk_h3_*`` fields.
* **LoRA sync.** ``rl_kernel_capabilities`` / ``rl_kernel_export_lora`` (FORK-INTERFACE.md) replace
  the stock adapter export; ``get_per_tensor_param`` is not provided.

RL-Kernel is imported lazily (in :meth:`RLKernelH3Engine.initialize`), so importing this module, which
``verl_omni.workers.engine`` does in every process, needs neither RL-Kernel nor a GPU.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import time
from typing import Any, Callable, Optional

import torch
import torch.distributed as dist
from tensordict import TensorDict
from verl.trainer.config import CheckpointConfig
from verl.utils import tensordict_utils as tu
from verl.utils.device import get_device_id, get_device_name
from verl.workers.engine.base import BaseEngine, BaseEngineCtx, EngineRegistry
from verl.workers.engine.utils import prepare_micro_batches

from verl_omni.workers.engine.fsdp.diffusers_impl import DiffusersFSDPEngine

from .config import RL_KERNEL_H3_STRATEGY, RLKernelH3EngineConfig, RLKernelH3OptimizerConfig
from .digests import MEAN_DIGEST_FIELD, VELOCITY_DIGEST_FIELD, count_mismatches, h3_pair_digest

__all__ = ["RLKernelH3Engine", "RL_KERNEL_H3_CONTRACT", "H3_RECIPE_LORA_TARGETS", "METRIC_PREFIX"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# The RL-Kernel training contract this engine is written against (FORK-INTERFACE.md).
RL_KERNEL_H3_CONTRACT = "h3-grid-train-v1"
# The recipe's LoRA targets (run_minimax_h3_t2va_lora_v1.sh); RL-Kernel attaches exactly these.
H3_RECIPE_LORA_TARGETS = ("to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2")
# Step metrics of the actor-side digest comparison. The old-log-prob pass reports
# ``rollout_corr/rlk_{velocity,mean}_mismatch`` (the R/R gate, forwarded by the trainer hook);
# the train pass reports ``rollout_corr/rlk_train_*`` (logged as ``actor/rollout_corr/rlk_train_*``).
METRIC_PREFIX = "rollout_corr/rlk_"
CHECKPOINT_CONTRACT = "verl-omni-rl-kernel-h3-engine-ckpt-v1"
_UPSTREAM_TRANSITION_MODULE = "verl_omni.pipelines.minimax_h3_flow_grpo.common"
# LoRA sync files go to shared storage or /dev/shm (FORK-INTERFACE.md); /tmp is cleared between jobs.
_FORBIDDEN_SYNC_ROOTS = ("/tmp",)


def _rank_world() -> tuple[int, int]:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _normalize_targets(target_modules: Any) -> set[str]:
    if isinstance(target_modules, str):
        return {target_modules}
    return {str(t) for t in (target_modules or [])}


def _check_model_config(model_config) -> None:
    """Refuse every LoRA / model setting the RL-Kernel grid does not implement."""
    lora_rank = int(getattr(model_config, "lora_rank", 0) or 0)
    if lora_rank <= 0:
        raise ValueError("rl_kernel_h3 engine trains a LoRA only: set actor_rollout_ref.model.lora_rank > 0")
    if getattr(model_config, "lora_adapter_path", None) is not None:
        raise NotImplementedError("rl_kernel_h3 engine does not load a peft adapter (lora_adapter_path)")
    targets = _normalize_targets(getattr(model_config, "target_modules", None))
    if targets != set(H3_RECIPE_LORA_TARGETS):
        raise ValueError(
            f"rl_kernel_h3 engine attaches LoRA to exactly {list(H3_RECIPE_LORA_TARGETS)} of every block, "
            f"got target_modules={sorted(targets)}"
        )
    if getattr(model_config, "target_parameters", None):
        raise NotImplementedError("rl_kernel_h3 engine does not support target_parameters")
    if getattr(model_config, "exclude_modules", None):
        raise NotImplementedError("rl_kernel_h3 engine does not support exclude_modules")
    init = getattr(model_config, "lora_init_weights", "gaussian")
    if str(init).lower() not in {"gaussian", "true"}:
        raise ValueError(
            f"rl_kernel_h3 engine initialises LoRA with B = 0 (lora_init_weights gaussian/true), got {init!r}"
        )
    if getattr(model_config, "lora_dtype", None) not in (None, "bfloat16", "bf16"):
        raise ValueError("rl_kernel_h3 engine holds LoRA in BF16 (lora_dtype null or bfloat16)")
    adapters = tuple(getattr(model_config, "policy_state_adapters", ("default",)) or ("default",))
    if adapters != ("default",):
        raise NotImplementedError(f"rl_kernel_h3 engine trains the 'default' adapter only, got {adapters}")
    lora_settings = getattr(model_config, "lora", None) or {}
    if lora_settings.get("merge", False):
        raise NotImplementedError("rl_kernel_h3 engine syncs adapter shards; lora.merge=true is not supported")


def _transformer_dir(model_config) -> str:
    """The actor checkpoint's ``transformer/`` dir, resolved like the FSDP engine's ``_build_module``."""
    config_path = getattr(model_config, "config_path", None)
    if config_path:
        return str(config_path)
    return os.path.join(str(model_config.local_path), getattr(model_config, "transformer_subfolder", "transformer"))


class _PhaseTimes:
    """Opt-in wall times of the engine's phases (``RL_KERNEL_H3_PHASE_TIMES=1``), printed per call.

    Each mark waits for the device, so a phase's time is its own; that costs a little throughput, so
    it is off unless asked for. Off, every method returns at once.
    """

    def __init__(self):
        self.on = os.environ.get("RL_KERNEL_H3_PHASE_TIMES", "0") == "1"
        self.device: Optional[torch.device] = None
        self.totals: dict[str, float] = {}
        self._last = 0.0

    def _now(self) -> float:
        if self.device is not None and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def start(self) -> None:
        if self.on:
            self._last = self._now()

    def mark(self, name: str) -> None:
        """The time since the last ``start`` or ``mark`` goes to ``name``."""
        if self.on:
            now = self._now()
            self.totals[name] = self.totals.get(name, 0.0) + now - self._last
            self._last = now

    def report(self, tag: str, rank: str, show: bool = True, **counts: int) -> None:
        """Print and reset the totals (``show=False``: reset only, e.g. on all but one TP rank)."""
        if self.on and show:
            times = " ".join(f"{k}={v:.3f}" for k, v in self.totals.items())
            extra = " ".join(f"{k}={v}" for k, v in counts.items())
            print(f"rlk_h3_phase_s {tag} {rank} {extra} total={sum(self.totals.values()):.3f} {times}", flush=True)
        self.totals = {}


class _GridVelocity:
    """Stands in for the transformer inside the upstream adapter's replay: returns the grid's output.

    ``MiniMaxH3FlowGRPO.forward_and_sample_previous_step`` calls ``module(**model_inputs)`` (through
    ``h3_ulysses_forward``, a no-op at ``sp_size=1``); this object hands back the ``(video, audio)``
    velocity the grid already computed for exactly those inputs.
    """

    def __init__(self, video: torch.Tensor, audio: torch.Tensor, hidden_states: torch.Tensor):
        self._out = (video, audio)
        self._hidden_states = hidden_states

    def __call__(self, **inputs):
        if inputs.get("hidden_states") is not self._hidden_states or "attention_mask" in inputs:
            raise RuntimeError("the adapter replayed different model inputs than the grid ran")
        return self._out


@EngineRegistry.register(model_type="diffusion_model", backend=[RL_KERNEL_H3_STRATEGY], device=["cuda"])
class RLKernelH3Engine(BaseEngine):
    """verl engine over RL-Kernel's ``H3GridActor`` (TP x CP x DP on 8 ranks, verl DP = 1, LoRA only).

    **Engine-internal DP.** With ``dp > 1`` the split of the passes over the replicas is the engine's
    (module doc); verl still sees DP = 1, and everything below holds unchanged: the loss scale, the
    outputs and the metrics are those of one replica running every pass.

    **DP = 1 on 8 ranks.** ``get_data_parallel_rank()`` is 0 and ``get_data_parallel_size()`` is 1 on
    every rank, so the dispatcher gives every rank the whole batch and every rank runs the same
    micro-batches in the same order; ``get_data_parallel_group()`` is ``None`` (the worker's
    ``_postprocess_output`` all-reduce / all-gather runs on the collect rank only and would hang on
    the world group); ``is_mp_src_rank_with_outputs()`` is True on global rank 0 only, so outputs are
    collected once, not 8 times.

    **Gradient scale.** Upstream (FSDP2 on W ranks, DP = W, ``sp_size = 1``) gives rank ``r`` its
    ``N / W`` trajectories of the mini-batch; each pass's loss is ``l / GA_r`` with
    ``GA_r = (N / W) * S`` (S SDE steps), and FSDP2 averages the W ranks' gradients, so the
    optimizer sees ``(1 / W) * sum_r sum_{i in r, s} grad l_is / ((N / W) * S)
    = (1 / (N * S)) * sum_{i, s} grad l_is``: the mean over all passes of the mini-batch.
    Here every rank runs all ``N`` micro-batches, so ``GA = N * S`` and each pass's loss is
    ``l / (N * S)``; the grid's per-rank LoRA gradients are exact shards (and CP replicas) of the
    single-GPU gradient of that loss (RL-Kernel G5), i.e. of ``(1 / (N * S)) * sum grad l_is``.
    That is the same mean, so no ``x sp``, ``x world``, ``x cp`` or averaging factor may be applied:
    the engine sets the integer ``sp_size = 1`` on the batch (``diffusion_loss`` multiplies by it,
    and raises on ``None``) and does no gradient reduction of its own. All 8 ranks compute the same
    scalar loss (the grid's outputs are replicated), and the loss metric is reported once (rank 0).

    **LoRA init.** RL-Kernel's ``attach_lora`` draws ``A ~ N(0, 1) / r`` per (seed, block, target) on
    the CPU and sets ``B = 0`` (the recipe's ``gaussian`` init: peft draws ``A ~ N(0, 1 / r)`` and
    ``B = 0`` too). The distribution is peft's; the RNG stream is not, so the initial ``A`` differs
    from a peft run with the same seed. With ``B = 0`` the initial policy equals the base model.
    """

    def __init__(
        self,
        model_config,
        engine_config: RLKernelH3EngineConfig,
        optimizer_config: RLKernelH3OptimizerConfig,
        checkpoint_config: CheckpointConfig,
    ):
        super().__init__()
        if not isinstance(engine_config, RLKernelH3EngineConfig):
            raise TypeError(
                f"rl_kernel_h3 engine needs RLKernelH3EngineConfig, got {type(engine_config).__name__}: "
                "select it with diffusion/model_engine=rl_kernel_h3, not only actor.strategy"
            )
        if not isinstance(optimizer_config, RLKernelH3OptimizerConfig):
            raise TypeError(f"rl_kernel_h3 engine needs RLKernelH3OptimizerConfig, got {type(optimizer_config)}")
        if engine_config.forward_only:
            raise NotImplementedError("rl_kernel_h3 engine does not serve a forward-only (reference) model")
        if engine_config.param_offload or engine_config.optimizer_offload:
            raise NotImplementedError("rl_kernel_h3 engine does not support offload")
        mode = os.environ.get("RL_KERNEL_H3_MODE", "off")
        if engine_config.require_strict_mode and mode != "strict":
            raise RuntimeError(f"rl_kernel_h3 engine is the R/R arm: set RL_KERNEL_H3_MODE=strict (got {mode!r})")
        _check_model_config(model_config)

        self.model_config = model_config
        self.engine_config = engine_config
        self.optimizer_config = optimizer_config
        self.checkpoint_config = checkpoint_config
        self.mode = None

        self.tp, self.cp, self.dp = engine_config.tp, engine_config.cp, engine_config.dp
        self.rank, self.world_size = _rank_world()
        size = self.tp * self.cp
        if self.world_size != size * self.dp:
            raise ValueError(
                f"rl_kernel_h3 engine runs tp={self.tp} x cp={self.cp} x dp={self.dp} = {size * self.dp} actor "
                f"ranks; the default process group has {self.world_size}"
            )
        self.dp_rank, in_grid = divmod(self.rank, size)
        self.cp_rank, self.tp_rank = divmod(in_grid, self.tp)
        # The rollout replicas' TP size: the actor's, or a larger one fed by TP1 DP replicas (config.py).
        self.rollout_tp = int(getattr(engine_config, "rollout_tp", 0) or self.tp)
        self.lora_scale = float(model_config.lora_alpha) / float(model_config.lora_rank)
        self.transformer_dir = _transformer_dir(model_config)
        self._adapter = self._resolve_adapter(model_config)

        self.contract: Optional[str] = None
        self.actor = None
        self.optimizer = None
        self.lr_scheduler = None
        self.module = None
        self.scheduler = None
        self.grid = None
        self._device: Optional[torch.device] = None
        # The LoRA version: optimizer steps taken. The rollout holds the last exported version.
        self._lora_version = 0
        self._exported_version: Optional[int] = None
        self._saved_checkpoints: list[str] = []
        self._transition_checked = False
        self._phases = _PhaseTimes()

    @staticmethod
    def _resolve_adapter(model_config):
        from verl_omni.pipelines.minimax_h3_flow_grpo.diffusers_training_adapter import MiniMaxH3FlowGRPO
        from verl_omni.pipelines.model_base import DiffusionModelBase

        adapter = DiffusionModelBase.get_class(model_config)
        if adapter is not MiniMaxH3FlowGRPO:
            raise NotImplementedError(
                f"rl_kernel_h3 engine runs MiniMax-H3 FlowGRPO only, got adapter {adapter.__name__} for "
                f"({model_config.architecture!r}, {model_config.algorithm!r})"
            )
        return adapter

    # --- build ------------------------------------------------------------------------------------

    def initialize(self):
        """Grid, weight-sharded model, frozen base, LoRA (B = 0), ``H3GridActor``, AdamW, constant LR."""
        from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel_lora as pl
        from rl_engine.integrations.engines.train import h3_grid_actor as ga
        from rl_engine.validation.models import h3_lora, h3_sharded_load, h3_tp
        from verl.utils.torch_functional import get_constant_schedule_with_warmup

        if ga.CONTRACT != RL_KERNEL_H3_CONTRACT:
            raise RuntimeError(f"RL-Kernel provides {ga.CONTRACT!r}, this engine needs {RL_KERNEL_H3_CONTRACT!r}")
        rlk_targets = {t.removeprefix("attn.") for t in pl.TARGETS}
        if rlk_targets != set(H3_RECIPE_LORA_TARGETS):
            raise RuntimeError(f"RL-Kernel LoRA targets {sorted(rlk_targets)} differ from the recipe's")

        cfg = self.engine_config
        # The canonical run and G5 run without TF32; pin it for the whole actor process.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self._device = torch.device(get_device_name(), get_device_id())
        self._phases.device = self._device

        grid_kw = {"dp": self.dp} if self.dp > 1 else {}  # dp=1: the call of RL-Kernel builds before DP
        grid = h3_tp.make_grid(
            self.tp, self.cp, attention=cfg.attention, cp_mode=cfg.cp_mode, lora_gemm=cfg.lora_gemm, **grid_kw
        )
        held = (grid.tp_rank, grid.cp_rank, getattr(grid, "dp_rank", 0))
        if held != (self.tp_rank, self.cp_rank, self.dp_rank):
            raise RuntimeError(f"grid rank {held} != ({self.tp_rank}, {self.cp_rank}, {self.dp_rank})")
        model = h3_sharded_load.load_sharded_model(self.transformer_dir, self.tp, grid.tp_rank, self._device)
        # No H3 module depends on train/eval mode (no dropout); eval keeps the call identical to the rollout's.
        model.eval()
        if self.model_config.enable_gradient_checkpointing:
            model.enable_gradient_checkpointing()
        for p in model.parameters():
            p.requires_grad_(False)
        h3_lora.attach_lora(
            model,
            self.tp,
            grid.tp_rank,
            rank=int(self.model_config.lora_rank),
            alpha=float(self.model_config.lora_alpha),
            seed=cfg.lora_seed,
            b_zero=True,
            device=self._device,
            refiner=cfg.refiner_lora,
        )
        actor = ga.H3GridActor(model, grid, sp=cfg.sequence_parallel, strict_boundaries=cfg.strict_boundaries)
        if actor.scale != self.lora_scale:
            raise RuntimeError(f"LoRA scale {actor.scale} != lora_alpha / lora_rank = {self.lora_scale}")
        opt = self.optimizer_config
        self.optimizer = ga.make_optimizer(
            actor.parameters(),
            lr=opt.lr,
            weight_decay=opt.weight_decay,
            betas=tuple(opt.betas),
            eps=opt.eps,
        )
        self.lr_scheduler = get_constant_schedule_with_warmup(optimizer=self.optimizer, num_warmup_steps=0)
        self.contract = ga.CONTRACT
        self.actor, self.grid, self.module = actor, grid, model
        self.scheduler = self._adapter.build_scheduler(self.model_config)

    # --- verl engine surface ------------------------------------------------------------------

    @property
    def is_param_offload_enabled(self) -> bool:
        return False

    @property
    def is_optimizer_offload_enabled(self) -> bool:
        return False

    def train_mode(self, **kwargs):
        return RLKernelH3ModeCtx(self, mode="train", **kwargs)

    def eval_mode(self, **kwargs):
        return RLKernelH3ModeCtx(self, mode="eval", **kwargs)

    def get_data_parallel_rank(self):
        return 0

    def get_data_parallel_size(self):
        return 1

    def get_data_parallel_group(self):
        return None

    def is_mp_src_rank_with_outputs(self):
        return self.rank == 0

    def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
        """Offload is not supported: moving anything to the CPU is refused; everything stays resident.

        ``BaseEngineCtx`` calls ``to("cpu", model=False, optimizer=False, grad=False)`` on every mode
        exit (both offload properties are False), which is a no-op here.
        """
        super().to(device=device, model=model, optimizer=optimizer, grad=grad)
        if device == "cpu" and (model or optimizer or grad):
            raise NotImplementedError("rl_kernel_h3 engine does not support offload: the grid model stays resident")

    def disable_adapter(self):
        raise NotImplementedError("rl_kernel_h3 engine has no reference policy (disable_adapter)")

    def get_per_tensor_param(self, base_sync_done: bool = True, adapter_name: Optional[str] = None, **kwargs):
        """G7 R/P arm only (``RL_KERNEL_H3_ARM=rp``): the whole LoRA in peft's Diffusers names for the stock
        rollout's adapter sync, plus the peft config. Collective over all actor ranks: every rank exports
        its shards (``rl_kernel_export_lora``, which marks this LoRA version as the rollout's) and rebuilds
        the whole LoRA from its replica's files (``mixed.peft_tensors_from_grid_files``, checked by
        re-cutting). Adapter tensors only: the stock rollout keeps the base weights it loaded.

        The R/R arm never calls this: its sync hook loads the shards on the rollout binding."""
        from verl_omni.integrations.rl_kernel import mixed
        from verl_omni.integrations.rl_kernel.rollout import sync_hook
        from verl_omni.integrations.rl_kernel.rollout.transition import require_strict_transition

        if mixed.arm() != "rp":
            raise NotImplementedError(
                "rl_kernel_h3 engine does not export full LoRA tensors; the R/R sync hook calls "
                "rl_kernel_export_lora(directory) and loads the shards on the rollout (FORK-INTERFACE.md)"
            )
        if not base_sync_done:
            raise NotImplementedError("rl_kernel_h3 engine exports adapter tensors only (R/P: base_sync_done=True)")
        if self.rollout_tp != self.tp:
            raise NotImplementedError("the R/P sync runs rollout replicas of the actor's TP size")
        require_strict_transition()  # this actor process replays through RL-Kernel's transition (R/P)
        seq = getattr(self, "_rp_sync_seq", 0)
        self._rp_sync_seq = seq + 1
        run_dir = os.path.join(sync_hook.sync_root(), sync_hook.run_id() + "-rp")
        version_dir = os.path.join(run_dir, f"v{seq:06d}")
        os.makedirs(version_dir, exist_ok=True)
        out = self.rl_kernel_export_lora(version_dir)  # the export gathers every rank's status: files exist
        folder = os.path.dirname(out["path"])
        error, tensors = None, {}
        try:
            states = [torch.load(os.path.join(folder, f"rank{r}.pt"), weights_only=True) for r in range(self.tp)]
            tensors = mixed.peft_tensors_from_grid_files(states)
        except Exception as exc:  # reported to every rank, then raised there
            error = f"{type(exc).__name__}: {exc}"
        statuses = [error]
        if dist.is_available() and dist.is_initialized():
            statuses = [None] * dist.get_world_size()
            dist.all_gather_object(statuses, error)
        failed = {rank: e for rank, e in enumerate(statuses) if e}
        if failed:
            raise RuntimeError(f"R/P LoRA rebuild failed on ranks {failed}")
        if self.rank == 0:
            for name in os.listdir(run_dir):
                path = os.path.join(run_dir, name)
                if name.startswith("v") and os.path.abspath(path) != os.path.abspath(version_dir):
                    shutil.rmtree(path, ignore_errors=True)
        return iter(tensors.items()), self.get_lora_peft_config(adapter_name=adapter_name or "default")

    def get_lora_peft_config(self, adapter_name: str = "default") -> dict[str, Any]:
        """Collective-free LoRA metadata (peft ``LoraConfig`` dict) of the trained adapter."""
        if (adapter_name or "default") != "default":
            raise NotImplementedError(f"rl_kernel_h3 engine trains the 'default' adapter only, got {adapter_name!r}")
        from peft import LoraConfig

        return LoraConfig(
            r=int(self.model_config.lora_rank),
            lora_alpha=self.model_config.lora_alpha,
            target_modules=list(H3_RECIPE_LORA_TARGETS),
            lora_dropout=0.0,
            bias="none",
            init_lora_weights="gaussian",
        ).to_dict()

    # --- forward / backward -------------------------------------------------------------------

    _unpad_nested_embeds = staticmethod(DiffusersFSDPEngine._unpad_nested_embeds)
    _unpad_condition_rows = DiffusersFSDPEngine._unpad_condition_rows
    postprocess_batch_func = DiffusersFSDPEngine.postprocess_batch_func

    def _check_transition(self) -> None:
        """Refuse to replay with the upstream transition when the R/R arm needs RL-Kernel's."""
        if self._transition_checked or not self.engine_config.require_patched_transition:
            return
        import verl_omni.pipelines.minimax_h3_flow_grpo.diffusers_training_adapter as actor_adapter

        fn = actor_adapter.sample_h3_transition
        code = getattr(fn, "__code__", None)
        upstream = getattr(fn, "__module__", "") == _UPSTREAM_TRANSITION_MODULE and (
            code is None or "h3_sample_previous_step" not in code.co_names
        )
        if upstream:
            raise RuntimeError(
                "the actor adapter still calls the upstream sample_h3_transition; the R/R arm replays through "
                "RL-Kernel's h3_sample_previous_step (installed by the rollout branch's transition patch)"
            )
        self._transition_checked = True

    def prepare_model_inputs(self, micro_batch: TensorDict, step: int):
        """Upstream PPO engine's input preparation (nested-embed unpadding) + the H3 adapter."""
        prompt_embeds = micro_batch.get("prompt_embeds", None)
        prompt_embeds_mask = micro_batch.get("prompt_embeds_mask", None)
        negative_prompt_embeds = micro_batch.get("negative_prompt_embeds", None)
        negative_prompt_embeds_mask = micro_batch.get("negative_prompt_embeds_mask", None)
        if isinstance(prompt_embeds, torch.Tensor) and prompt_embeds.is_nested:
            prompt_embeds, prompt_embeds_mask = self._unpad_nested_embeds(prompt_embeds, prompt_embeds_mask)
        if isinstance(negative_prompt_embeds, torch.Tensor) and negative_prompt_embeds.is_nested:
            negative_prompt_embeds, negative_prompt_embeds_mask = self._unpad_nested_embeds(
                negative_prompt_embeds, negative_prompt_embeds_mask
            )
        self._unpad_condition_rows(micro_batch)
        return self._adapter.prepare_model_inputs(
            module=self.module,
            model_config=self.model_config,
            latents=micro_batch["all_latents"],
            timesteps=micro_batch["all_timesteps"],
            prompt_embeds=prompt_embeds,
            prompt_embeds_mask=prompt_embeds_mask,
            negative_prompt_embeds=negative_prompt_embeds,
            negative_prompt_embeds_mask=negative_prompt_embeds_mask,
            micro_batch=micro_batch,
            step=step,
        )

    def prepare_model_outputs(self, output, micro_batch: TensorDict):
        log_prob, prev_sample_mean, std_dev_t, sqrt_dt = output
        return {
            "log_probs": log_prob,
            "prev_sample_mean": prev_sample_mean,
            "std_dev_t": std_dev_t,
            "sqrt_dt": sqrt_dt,
        }

    @staticmethod
    def _grid_inputs(model_inputs: dict) -> dict:
        """The transformer kwargs of the adapter's inputs (its private ``_h3_*`` keys removed)."""
        if model_inputs.get("_h3_sp_size", 1) not in (None, 1):
            raise ValueError("rl_kernel_h3 engine runs the adapter at sp_size=1 (the grid does its own CP)")
        return {k: v for k, v in model_inputs.items() if not k.startswith("_h3_")}

    @staticmethod
    def _loss_data(micro_batch: TensorDict, step: int) -> TensorDict:
        """The upstream PPO engine's per-step loss inputs (``old_log_probs`` / ``advantages`` / ... at ``step``)."""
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

    @staticmethod
    def _step_digests(video, audio, prev_sample_mean, model_inputs) -> tuple[torch.Tensor, torch.Tensor]:
        """``(velocity, mean)`` digests of this pass in the layout of :mod:`.digests` (batch 1)."""
        from verl_omni.pipelines.minimax_h3_flow_grpo.common import split_joint_latents

        video_mask = model_inputs["_h3_video_update_mask"]
        audio_mask = model_inputs["_h3_audio_update_mask"]
        velocity = h3_pair_digest(video.float()[:, video_mask], audio.float()[:, audio_mask])
        mean_video, mean_audio = split_joint_latents(
            prev_sample_mean, int(video_mask.sum().item()), int(audio_mask.sum().item())
        )
        return velocity, h3_pair_digest(mean_video, mean_audio)

    def forward_step(
        self,
        micro_batch: TensorDict,
        loss_function,
        forward_only: bool,
        step: int,
        digests: bool = True,
        pass_index: Optional[int] = None,
    ):
        """One (micro-batch, SDE step) pass. In training the grid also runs the backward, adding each
        LoRA gradient into its parameter; the returned loss is detached (do not call ``backward``).
        Returns ``(loss, output, (velocity_digest, mean_digest) or None)``. ``pass_index`` (``dp > 1``) is
        this pass's place in the accumulation: its gradients wait for ``H3GridActor.exchange``."""
        model_inputs, negative_model_inputs = self.prepare_model_inputs(micro_batch=micro_batch, step=step)
        if negative_model_inputs is not None:
            raise NotImplementedError("rl_kernel_h3 engine does not run CFG (negative model inputs)")
        grid_inputs = self._grid_inputs(model_inputs)
        held: dict[str, Any] = {}
        phases = self._phases
        phases.mark("inputs")

        def replay(video: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
            phases.mark("model_forward")
            raw = self._adapter.forward_and_sample_previous_step(
                _GridVelocity(video, audio, grid_inputs["hidden_states"]),
                self.scheduler,
                self.model_config,
                model_inputs,
                None,
                micro_batch,
                step,
            )
            model_output = self.prepare_model_outputs(raw, micro_batch)
            if digests:
                held["digests"] = self._step_digests(video, audio, model_output["prev_sample_mean"], model_inputs)
            if loss_function is not None:
                data = self._loss_data(micro_batch, step)
                loss, metrics = loss_function(model_output=model_output, data=data, dp_group=None)
            else:
                assert forward_only, "forward_only must be True when loss_function is None"
                loss, metrics = torch.tensor(1.0, device=self._device), {}
            held["model_output"] = {
                k: v.detach() if isinstance(v, torch.Tensor) else v for k, v in model_output.items()
            }
            held["metrics"] = metrics
            phases.mark("replay_loss")
            return loss

        if forward_only:
            with torch.no_grad():
                video, audio = self.actor.forward(grid_inputs)
                loss = replay(video, audio)
        else:
            if loss_function is None:
                raise ValueError("a training pass needs a loss function")
            deferred = {} if pass_index is None else {"defer": pass_index}
            loss, _ = self.actor.forward_backward(grid_inputs, replay, **deferred)
            phases.mark("model_backward")
        output = {"model_output": held["model_output"], "loss": float(loss.detach().item()), "metrics": held["metrics"]}
        return loss.detach(), output, held.get("digests")

    def forward_backward_batch(self, data: TensorDict, loss_function: Callable, forward_only: bool = False):
        """Micro-batches (batch 1 each) x SDE steps in upstream's order, ``loss / GA`` with
        ``GA = n_micro * n_steps`` and integer ``sp_size = 1`` (see the class doc for the scale)."""
        micro_batch_size = tu.get_non_tensor_data(data, "micro_batch_size_per_gpu", default=None)
        if micro_batch_size != 1:
            raise ValueError(
                "rl_kernel_h3 engine runs one packed sequence per grid call: micro_batch_size_per_gpu must be 1 "
                "(actor.ppo_micro_batch_size_per_gpu, rollout.log_prob_micro_batch_size_per_gpu), "
                f"got {micro_batch_size}"
            )
        has_digests = VELOCITY_DIGEST_FIELD in data.keys() and MEAN_DIGEST_FIELD in data.keys()
        if self.engine_config.require_rollout_digests and not has_digests:
            raise KeyError(
                f"the batch lacks the rollout's {VELOCITY_DIGEST_FIELD} / {MEAN_DIGEST_FIELD} fields (R/R replay gate)"
            )
        self._check_transition()
        phases = self._phases
        phases.start()

        num_timesteps = int(data["all_timesteps"].shape[1])
        return_model_output = tu.get_non_tensor_data(data, "return_model_output", default=False)
        tu.assign_non_tensor(data, sp_size=1)
        # As upstream: the worker injects the EngineConfig default (True); diffusion always uses fixed micro-batches.
        tu.assign_non_tensor(data, use_dynamic_bsz=False)
        micro_batches, indices = prepare_micro_batches(data=data, dp_group=None, same_micro_num_in_dp=True)
        gradient_accumulation_steps = len(micro_batches) * num_timesteps

        # The train pass replays the rollout's policy only until this mini-batch's first optimizer step
        # changes the LoRA; the old-log-prob pass always does (the R/R gate).
        compare = has_digests and (forward_only or self._lora_version == self._exported_version)
        for micro_batch in micro_batches:
            if len(micro_batch) != 1:
                raise ValueError(f"rl_kernel_h3 engine needs micro-batches of 1, got {len(micro_batch)}")
        # The passes in upstream's order (micro-batch major); replica r runs r, r + dp, ... (dp = 1: all).
        passes = [(i, step) for i in range(len(micro_batches)) for step in range(num_timesteps)]
        results: dict[int, tuple[dict, tuple[int, int]]] = {}
        on_device: tuple[int, Any] = (-1, None)
        phases.mark("micro_batches")
        for first in range(0, len(passes), self.dp):
            n = first + self.dp_rank
            if n < len(passes):
                i, step = passes[n]
                if on_device[0] != i:
                    moved = micro_batches[i].to(self._device)
                    tu.assign_non_tensor(moved, gradient_accumulation_steps=gradient_accumulation_steps)
                    on_device = (i, moved)
                    phases.mark("to_device")
                micro_batch = on_device[1]
                _, meta_info, step_digests = self.forward_step(
                    micro_batch,
                    loss_function=loss_function,
                    forward_only=forward_only,
                    step=step,
                    digests=compare,
                    pass_index=n if self.dp > 1 else None,
                )
                counts = (0, 0)
                if compare:
                    velocity, mean = step_digests
                    counts = (
                        count_mismatches(micro_batch[VELOCITY_DIGEST_FIELD][0, step], velocity),
                        count_mismatches(micro_batch[MEAN_DIGEST_FIELD][0, step], mean),
                    )
                if not forward_only and not return_model_output:
                    meta_info.pop("model_output", None)
                results[n] = (meta_info, counts)
                phases.mark("output_and_compare")
            if self.dp > 1 and not forward_only:
                self.actor.exchange()
                phases.mark("exchange")
        if self.dp > 1:
            results = self._gather_passes(results, len(passes))
            phases.mark("gather_passes")
        mismatches = {"velocity": 0, "mean": 0}
        compared = 4 * len(passes) if compare else 0  # two fields x two modalities, count_mismatches' unit
        output_lst = []
        for i in range(len(micro_batches)):
            meta_info_lst: dict[str, list] = {"model_output": [], "loss": [], "metrics": []}
            for step in range(num_timesteps):
                meta_info, (velocity_bad, mean_bad) = results[i * num_timesteps + step]
                mismatches["velocity"] += velocity_bad
                mismatches["mean"] += mean_bad
                for key, val in meta_info.items():
                    meta_info_lst[key].append(val)
            output_lst.append(meta_info_lst)

        out = self.postprocess_batch_func(output_lst=output_lst, indices=indices, data=data)
        if has_digests:
            tag = METRIC_PREFIX if forward_only else METRIC_PREFIX + "train_"
            if compare:
                out["metrics"][tag + "velocity_mismatch"] = mismatches["velocity"]
                out["metrics"][tag + "mean_mismatch"] = mismatches["mean"]
                out["metrics"][tag + "digests_compared"] = compared
                if mismatches["velocity"] or mismatches["mean"]:
                    logger.warning(
                        "rl_kernel_h3 replay digests differ from the rollout's: velocity %d, mean %d of %d",
                        mismatches["velocity"],
                        mismatches["mean"],
                        compared,
                    )
            else:
                out["metrics"][tag + "digests_skipped"] = 4 * len(micro_batches) * num_timesteps
        phases.mark("postprocess")
        phases.report("forward" if forward_only else "train", self._rank_label(), self.tp_rank == 0, passes=len(passes))
        return out

    def _gather_passes(self, results: dict, total: int) -> dict:
        """Every pass's ``(meta_info, mismatch counts)`` from the replica that ran it, on every rank
        (over this rank's DP column; the replicas' outputs are replicated within each)."""
        device = self._device

        def move(obj, to):
            if isinstance(obj, torch.Tensor):
                return obj.detach().to(to)
            if isinstance(obj, dict):
                return {k: move(v, to) for k, v in obj.items()}
            if isinstance(obj, list | tuple):
                return type(obj)(move(v, to) for v in obj)
            return obj

        everyone: list[Any] = [None] * self.dp
        dist.all_gather_object(everyone, move(results, "cpu"), group=self.grid.dp_group)
        merged = {n: v for got in everyone for n, v in got.items()}
        if sorted(merged) != list(range(total)):
            raise RuntimeError(f"the DP replicas ran passes {sorted(merged)} of {total}")
        return {n: move(v, device) for n, v in merged.items()}

    # --- optimizer ----------------------------------------------------------------------------

    def optimizer_zero_grad(self):
        if self.actor is not None:
            self.actor.zero_grad()

    def optimizer_step(self) -> float:
        """``finish_grads`` -> exact clip to ``clip_grad`` -> AdamW step if the norm is finite."""
        phases = self._phases
        phases.start()
        self.actor.finish_grads()
        phases.mark("finish_grads")
        grad_norm = float(self.actor.clip_grad_norm_(self.optimizer_config.clip_grad))
        phases.mark("clip")
        if math.isfinite(grad_norm):
            self.optimizer.step()
            self._lora_version += 1
        else:
            logger.warning("grad_norm is not finite: %s; skipping this optimizer step.", grad_norm)
            self.actor.zero_grad()
        phases.mark("adamw")
        phases.report("optimizer", self._rank_label(), self.tp_rank == 0)
        return grad_norm

    def _rank_label(self) -> str:
        return f"dp{self.dp_rank}.cp{self.cp_rank}.tp{self.tp_rank}"

    def lr_scheduler_step(self):
        self.lr_scheduler.step()
        return self.lr_scheduler.get_last_lr()[0]

    # --- RL-Kernel sync interface (FORK-INTERFACE.md) -------------------------------------------

    def rl_kernel_capabilities(self) -> dict[str, Any]:
        """What the R/R sync hook needs to install and feed the rollout binding."""
        # The sync hook pairs rollout replica k with actor CP group k: with DP, one group per
        # (DP replica, CP rank), k = dp_rank * cp + cp_rank (the actor's export folder ``cp<k>/``).
        # With rollout_tp != tp (TP1 DP replicas), the grid the hook sees is the rollout's: actor
        # replica d is TP rank d % rollout_tp of rollout replica d // rollout_tp.
        tp, replicas, tp_rank, replica = self.tp, self.cp * self.dp, self.tp_rank, self.dp_rank * self.cp + self.cp_rank
        if self.rollout_tp != self.tp:
            tp, replicas = self.rollout_tp, self.dp // self.rollout_tp
            replica, tp_rank = divmod(self.dp_rank, self.rollout_tp)
        return {
            "contract": self.contract,
            "tp": tp,
            "cp": replicas,
            "tp_rank": tp_rank,
            "cp_rank": replica,
            "lora_scale": float(self.actor.scale),
            "strict_boundaries": bool(self.engine_config.strict_boundaries),
            "attention": str(self.engine_config.attention),
            "lora_gemm": str(self.engine_config.lora_gemm),
            "transformer_dir": self.transformer_dir,
            "refiner_lora": bool(self.engine_config.refiner_lora),
            **({"grid_cp": self.cp, "dp": self.dp} if self.dp > 1 else {}),
            **({"actor_tp": self.tp} if self.rollout_tp != self.tp else {}),
        }

    def rl_kernel_export_lora(self, directory: str) -> dict[str, Any]:
        """Collective over all actor ranks: write ``<directory>/cp<c>/rank<t>.pt`` (``H3GridActor.export``,
        which also checks that the CP replicas agree) and mark this LoRA version as the rollout's. With
        ``rollout_tp`` the file is the cut of the rollout TP rank this actor replica shares a GPU with."""
        real = os.path.realpath(directory)
        if any(real == root or real.startswith(root + os.sep) for root in _FORBIDDEN_SYNC_ROOTS):
            raise ValueError(f"LoRA sync files go to shared storage or /dev/shm, never /tmp: {directory}")
        cut = {"rollout_tp": self.rollout_tp} if self.rollout_tp != self.tp else {}
        out = self.actor.export(directory, **cut)
        self._exported_version = self._lora_version
        return {
            "rollout_source": out["rollout_source"],
            "scale": float(self.actor.scale),
            "digests": out["digests"],
            "path": out["path"],
            "lora_version": self._lora_version,
        }

    def rl_kernel_readback(self) -> dict[str, Any]:
        """What this engine runs, for the per-step evidence."""
        import verl_omni.pipelines.minimax_h3_flow_grpo.diffusers_training_adapter as actor_adapter

        fn = actor_adapter.sample_h3_transition
        return {
            "engine": RL_KERNEL_H3_STRATEGY,
            "actor": self.actor.readback(),
            "transition": f"{getattr(fn, '__module__', '?')}.{getattr(fn, '__qualname__', '?')}",
            "lora_version": self._lora_version,
            "exported_version": self._exported_version,
        }

    # --- checkpoint ---------------------------------------------------------------------------

    def _checkpoint_file(self, local_path: str, rank: int) -> str:
        return os.path.join(local_path, f"rl_kernel_h3_world_{self.world_size}_rank_{rank}.pt")

    def save_checkpoint(
        self,
        local_path: str,
        hdfs_path: Optional[str] = None,
        global_step: int = 0,
        max_ckpt_to_keep: Optional[int] = None,
        **kwargs,
    ) -> None:
        """One file per rank: ``H3GridActor.checkpoint_state`` (LoRA, AdamW, RNG) + LR scheduler."""
        if hdfs_path is not None:
            raise NotImplementedError("rl_kernel_h3 engine saves local checkpoints only")
        os.makedirs(local_path, exist_ok=True)
        state = {
            "engine": {
                "contract": CHECKPOINT_CONTRACT,
                "tp": self.tp,
                "cp": self.cp,
                "rank": self.rank,
                "world_size": self.world_size,
                "global_step": int(global_step),
                "lora_version": self._lora_version,
            },
            "actor": self.actor.checkpoint_state(self.optimizer),
            "lr_scheduler": self.lr_scheduler.state_dict(),
        }
        path = self._checkpoint_file(local_path, self.rank)
        torch.save(state, path + ".tmp")
        os.replace(path + ".tmp", path)
        _barrier()
        if local_path not in self._saved_checkpoints:
            self._saved_checkpoints.append(local_path)
        if max_ckpt_to_keep and max_ckpt_to_keep > 0:
            while len(self._saved_checkpoints) > max_ckpt_to_keep:
                old = self._saved_checkpoints.pop(0)
                if self.rank == 0 and os.path.isdir(old):
                    shutil.rmtree(old, ignore_errors=True)

    def load_checkpoint(
        self, local_path: str, hdfs_path: Optional[str] = None, del_local_after_load: bool = True, **kwargs
    ) -> None:
        """Restore this rank's file (``del_local_after_load`` applies to HDFS copies only and is ignored)."""
        if hdfs_path is not None:
            raise NotImplementedError("rl_kernel_h3 engine loads local checkpoints only")
        path = self._checkpoint_file(local_path, self.rank)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"no rl_kernel_h3 checkpoint for rank {self.rank}: {path}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        meta = state["engine"]
        mine = (CHECKPOINT_CONTRACT, self.tp, self.cp, self.rank, self.world_size)
        theirs = (meta.get("contract"), meta.get("tp"), meta.get("cp"), meta.get("rank"), meta.get("world_size"))
        if theirs != mine:
            raise ValueError(f"checkpoint {path} was written by {theirs}, this rank is {mine}")
        self.actor.load_checkpoint_state(state["actor"], self.optimizer)
        self.lr_scheduler.load_state_dict(state["lr_scheduler"])
        self._lora_version = int(meta["lora_version"])
        self._exported_version = None
        _barrier()


class RLKernelH3ModeCtx(BaseEngineCtx):
    """Train / eval context: sets ``engine.mode``; leaving train mode drops any gradients (as upstream)."""

    def __exit__(self, exc_type, exc_value, traceback):
        if self.mode == "train":
            self.engine.optimizer_zero_grad()
        super().__exit__(exc_type, exc_value, traceback)
