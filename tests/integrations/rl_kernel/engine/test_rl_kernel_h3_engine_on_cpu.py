# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the ``rl_kernel_h3`` engine with a fake RL-Kernel actor (no GPU, no grid).

The fake actor keeps ``H3GridActor``'s contract (fresh gradient leaves per pass, gradients added
into ``.grad`` in pass order, ``export`` / ``checkpoint_state`` file formats) over a tiny elementwise
"transformer"; everything around it (the upstream MiniMax-H3 adapter, the shared scheduler,
``diffusion_loss`` / FlowGRPO, verl's micro-batching) is the real code.
"""

from __future__ import annotations

import os
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from verl.trainer.config import CheckpointConfig
from verl.utils import tensordict_utils as tu
from verl.workers.engine.base import EngineRegistry

from verl_omni.integrations.rl_kernel.engine import digests as dg
from verl_omni.integrations.rl_kernel.engine import h3_engine
from verl_omni.integrations.rl_kernel.engine.config import (
    RLKernelH3DiffusionActorConfig,
    RLKernelH3EngineConfig,
    RLKernelH3OptimizerConfig,
)
from verl_omni.integrations.rl_kernel.engine.h3_engine import (
    H3_RECIPE_LORA_TARGETS,
    METRIC_PREFIX,
    RLKernelH3Engine,
)
from verl_omni.pipelines.minimax_h3_flow_grpo import common as h3c
from verl_omni.pipelines.minimax_h3_flow_grpo.diffusers_training_adapter import MiniMaxH3FlowGRPO
from verl_omni.pipelines.schedulers import FlowMatchSDEDiscreteScheduler
from verl_omni.workers.config.diffusion.actor import DiffusionLossConfig
from verl_omni.workers.utils.losses import diffusion_loss

VIDEO_ROWS, AUDIO_ROWS, TEXT_LEN, TEXT_DIM = 4, 2, 3, 8
NUM_INFERENCE_STEPS = 10
SDE_STEPS = (2, 3)  # the selected scheduler steps of the synthetic trajectories
CPU = torch.device("cpu")


# --- fixtures --------------------------------------------------------------------------------------


def _model_config(**overrides):
    values = dict(
        lora_rank=64,
        lora_alpha=128,
        target_modules=list(H3_RECIPE_LORA_TARGETS),
        lora_init_weights="gaussian",
        lora_adapter_path=None,
        target_parameters=None,
        exclude_modules=None,
        lora_dtype=None,
        policy_state_adapters=("default",),
        lora={},
        config_path="/ckpt/MiniMax-H3/transformer",
        local_path="/ckpt/MiniMax-H3/FL2VA",
        transformer_subfolder="transformer",
        architecture="MiniMaxH3Pipeline",
        algorithm="flow_grpo",
        external_lib=None,
        enable_gradient_checkpointing=True,
        algo=SimpleNamespace(noise_level=0.8, sde_type="cps"),
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _engine_config(**overrides):
    values = dict(require_patched_transition=False)
    values.update(overrides)
    return RLKernelH3EngineConfig(**values)


@pytest.fixture
def strict_mode(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_H3_MODE", "strict")


def _world(monkeypatch, rank: int, world: int = 8):
    monkeypatch.setattr(h3_engine, "_rank_world", lambda: (rank, world))


class FakeGridActor:
    """``H3GridActor``'s surface over ``video = hidden_states * wv``, ``audio = audio_hidden_states * wa``."""

    CONTRACT = "h3-grid-train-v1"

    def __init__(self, tp_rank: int = 0, cp_rank: int = 0, seed: int = 0):
        gen = torch.Generator().manual_seed(seed)
        self.wv = nn.Parameter(1.0 + 0.1 * torch.randn(h3c.H3_VIDEO_WIDTH, generator=gen))
        self.wa = nn.Parameter(1.0 + 0.1 * torch.randn(h3c.H3_AUDIO_WIDTH, generator=gen))
        self.scale = 2.0
        self.grid = SimpleNamespace(tp=4, cp=2, tp_rank=tp_rank, cp_rank=cp_rank)
        self.names = ["0.attn.to_q.A", "0.attn.to_q.B"]
        self.finished = 0
        self.passes = 0

    def parameters(self):
        return [self.wv, self.wa]

    def _model(self, inputs, wv, wa):
        return inputs["hidden_states"].float() * wv, inputs["audio_hidden_states"].float() * wa

    def forward(self, inputs):
        with torch.no_grad():
            return self._model(inputs, self.wv, self.wa)

    def forward_backward(self, inputs, loss_fn):
        wv = self.wv.detach().requires_grad_(True)
        wa = self.wa.detach().requires_grad_(True)
        video, audio = self._model(inputs, wv, wa)
        loss = loss_fn(video, audio)
        assert loss.dim() == 0
        loss.backward()
        for p, leaf in ((self.wv, wv), (self.wa, wa)):
            p.grad = leaf.grad.clone() if p.grad is None else p.grad.add_(leaf.grad)
        self.passes += 1
        return loss.detach(), (video.detach(), audio.detach())

    def finish_grads(self):
        self.finished += 1

    def clip_grad_norm_(self, max_norm):
        return float(torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm))

    def zero_grad(self):
        for p in self.parameters():
            p.grad = None

    def digests(self):
        from rl_engine.integrations.engines.rollout.vllm.h3_omni_model import tensor_digest

        return {name: tensor_digest(p.detach()) for name, p in zip(self.names, self.parameters(), strict=True)}

    def export(self, directory, **cut):
        self.export_cut = cut
        folder = os.path.join(directory, f"cp{self.grid.cp_rank}")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"rank{self.grid.tp_rank}.pt")
        digests = self.digests()
        torch.save({"tp": 4, "tp_rank": self.grid.tp_rank, "shards": [], "digests": digests}, path)
        return {"path": path, "rollout_source": os.path.join(folder, "rank{rank}.pt"), "digests": digests}

    def checkpoint_state(self, optimizer=None):
        out = {
            "contract": self.CONTRACT,
            "grid": (4, 2, self.grid.tp_rank, self.grid.cp_rank),
            "lora": {"wv": self.wv.detach().clone(), "wa": self.wa.detach().clone()},
            "rng": {"cpu": torch.get_rng_state(), "cuda": None},
        }
        if optimizer is not None:
            out["optimizer"] = optimizer.state_dict()
        return out

    def load_checkpoint_state(self, state, optimizer=None):
        assert state["contract"] == self.CONTRACT
        with torch.no_grad():
            self.wv.copy_(state["lora"]["wv"])
            self.wa.copy_(state["lora"]["wa"])
        if optimizer is not None:
            optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"]["cpu"])

    def readback(self):
        return {"contract": self.CONTRACT}


def _schedulers():
    video_sigmas, audio_sigmas = h3c.h3_sigma_schedules(NUM_INFERENCE_STEPS)
    pair = (FlowMatchSDEDiscreteScheduler(), FlowMatchSDEDiscreteScheduler())
    h3c.configure_flow_scheduler(pair[0], video_sigmas, CPU)
    h3c.configure_flow_scheduler(pair[1], audio_sigmas, CPU)
    return pair


def _engine(monkeypatch, *, rank: int = 0, actor=None, engine_config=None, optim=None):
    monkeypatch.setenv("RL_KERNEL_H3_MODE", "strict")
    _world(monkeypatch, rank)
    engine = RLKernelH3Engine(
        _model_config(),
        engine_config or _engine_config(),
        optim or RLKernelH3OptimizerConfig(lr=3e-4, weight_decay=1e-4),
        CheckpointConfig(),
    )
    # What initialize() builds on the GPU, replaced by CPU stand-ins.
    engine._device = CPU
    engine.contract = FakeGridActor.CONTRACT
    engine.actor = actor or FakeGridActor(tp_rank=engine.tp_rank, cp_rank=engine.cp_rank)
    engine.optimizer = torch.optim.AdamW(engine.actor.parameters(), lr=3e-4, weight_decay=1e-4, foreach=False)
    engine.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(engine.optimizer, lambda _: 1.0)
    engine.scheduler = _schedulers()
    return engine


def _loss_fn():
    config = RLKernelH3DiffusionActorConfig(rollout_n=1, diffusion_loss=DiffusionLossConfig(loss_mode="flow_grpo"))
    return partial(diffusion_loss, config=config)


def _rollout_digests(latents, video_mask, step_indices, wv, wa, schedulers, next_latents):
    """The rollout side of the digest contract, computed independently of the engine."""
    velocity, mean = [], []
    for s, step in enumerate(step_indices):
        video, audio = h3c.split_joint_latents(latents[:, s], VIDEO_ROWS, AUDIO_ROWS)
        next_video, next_audio = h3c.split_joint_latents(next_latents[:, s], VIDEO_ROWS, AUDIO_ROWS)
        v_vel, a_vel = video[0] * wv, audio[0] * wa  # (rows, width): the rollout's 2-D velocity
        v_out = h3c.sample_h3_transition(
            schedulers[0],
            video[:, video_mask],
            v_vel[video_mask].unsqueeze(0),
            step,
            noise_level=0.8,
            sde_type="cps",
            prev_sample=next_video[:, video_mask],
        )
        a_out = h3c.sample_h3_transition(
            schedulers[1], audio, a_vel.unsqueeze(0), step, noise_level=0.8, sde_type="cps", prev_sample=next_audio
        )
        velocity.append(dg.h3_pair_digest(v_vel[video_mask], a_vel))
        mean.append(dg.h3_pair_digest(v_out[2], a_out[2]))
    return torch.stack(velocity), torch.stack(mean)


def _batch(n: int, *, wv=None, wa=None, seed: int = 0, digests: bool = True):
    """``n`` synthetic T2VA trajectories in the layout the H3 rollout stores."""
    gen = torch.Generator().manual_seed(seed)
    steps = len(SDE_STEPS)
    seq_len = TEXT_LEN + VIDEO_ROWS + AUDIO_ROWS
    video_mask = torch.tensor([False] + [True] * (VIDEO_ROWS - 1))  # one conditioning row (FL2VA-like)
    schedulers = _schedulers()
    video_sigmas, audio_sigmas = h3c.h3_sigma_schedules(NUM_INFERENCE_STEPS)
    rows: dict[str, list] = {}
    for _ in range(n):
        cur, nxt = [], []
        for _s in range(steps):
            v = torch.randn(1, VIDEO_ROWS, h3c.H3_VIDEO_WIDTH, generator=gen)
            a = torch.randn(1, AUDIO_ROWS, h3c.H3_AUDIO_WIDTH, generator=gen)
            nv = v + 0.05 * torch.randn(v.shape, generator=gen)
            na = a + 0.05 * torch.randn(a.shape, generator=gen)
            cur.append(h3c.flatten_joint_latents(v, a))
            nxt.append(h3c.flatten_joint_latents(nv, na))
        sample = {
            "all_latents": torch.stack(cur, dim=1),
            "all_next_latents": torch.stack(nxt, dim=1),
            "all_timesteps": torch.tensor([[1.0 - float(video_sigmas[s]) for s in SDE_STEPS]]),
            "h3_audio_timesteps": torch.tensor([[1.0 - float(audio_sigmas[s]) for s in SDE_STEPS]]),
            "h3_step_indices": torch.tensor([SDE_STEPS]),
            "h3_video_rows": torch.tensor([VIDEO_ROWS]),
            "h3_audio_rows": torch.tensor([AUDIO_ROWS]),
            "h3_seq_len": torch.tensor([seq_len]),
            "h3_position_ids": torch.arange(seq_len * 3).reshape(1, seq_len, 3),
            "h3_token_tags": torch.tensor([[1] * TEXT_LEN + [0] * VIDEO_ROWS + [2] * AUDIO_ROWS]),
            "h3_text_indices": torch.arange(TEXT_LEN).unsqueeze(0),
            "h3_video_indices": torch.arange(TEXT_LEN, TEXT_LEN + VIDEO_ROWS).unsqueeze(0),
            "h3_audio_indices": torch.arange(TEXT_LEN + VIDEO_ROWS, seq_len).unsqueeze(0),
            "h3_video_update_mask": video_mask.unsqueeze(0),
            "prompt_embeds": torch.randn(1, TEXT_LEN, TEXT_DIM, generator=gen),
            "prompt_embeds_mask": torch.ones(1, TEXT_LEN, dtype=torch.long),
            "advantages": torch.randn(1, 1, generator=gen).expand(1, steps).clone(),
            "old_log_probs": torch.zeros(1, steps),
        }
        if digests:
            vel, mean = _rollout_digests(
                sample["all_latents"], video_mask, SDE_STEPS, wv, wa, schedulers, sample["all_next_latents"]
            )
            sample[dg.VELOCITY_DIGEST_FIELD] = vel.unsqueeze(0)
            sample[dg.MEAN_DIGEST_FIELD] = mean.unsqueeze(0)
        for key, value in sample.items():
            rows.setdefault(key, []).append(value)
    data = tu.get_tensordict({key: torch.cat(values, dim=0) for key, values in rows.items()})
    tu.assign_non_tensor(data, micro_batch_size_per_gpu=1)
    return data


# --- registration and dispatch ---------------------------------------------------------------------


def test_registered_and_dispatched(monkeypatch):
    import verl_omni.workers.engine as engines

    assert engines.RLKernelH3Engine is RLKernelH3Engine
    assert EngineRegistry._engines["diffusion_model"]["rl_kernel_h3"]["cuda"] is RLKernelH3Engine
    monkeypatch.setenv("VERL_ENGINE_DEVICE", "cuda")
    monkeypatch.delenv("VERL_ENGINE_VENDOR", raising=False)
    assert EngineRegistry.get_engine_cls("diffusion_model", "rl_kernel_h3") is RLKernelH3Engine


def test_registry_new_builds_engine(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_H3_MODE", "strict")
    monkeypatch.setenv("VERL_ENGINE_DEVICE", "cuda")
    _world(monkeypatch, 5)
    engine = EngineRegistry.new(
        model_type="diffusion_model",
        backend="rl_kernel_h3",
        model_config=_model_config(),
        engine_config=_engine_config(),
        optimizer_config=RLKernelH3OptimizerConfig(),
        checkpoint_config=CheckpointConfig(),
    )
    assert isinstance(engine, RLKernelH3Engine)
    assert (engine.tp_rank, engine.cp_rank) == (1, 1)  # g = cp_rank * 4 + tp_rank
    assert engine.transformer_dir == "/ckpt/MiniMax-H3/transformer"
    assert engine.lora_scale == 2.0


def test_transformer_dir_without_config_path(monkeypatch, strict_mode):
    _world(monkeypatch, 0)
    engine = RLKernelH3Engine(
        _model_config(config_path=None), _engine_config(), RLKernelH3OptimizerConfig(), CheckpointConfig()
    )
    assert engine.transformer_dir == "/ckpt/MiniMax-H3/FL2VA/transformer"


# --- refusals ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("world", [1, 4, 16])
def test_refuses_other_world_sizes(monkeypatch, strict_mode, world):
    _world(monkeypatch, 0, world)
    with pytest.raises(ValueError, match="the default process group has"):
        RLKernelH3Engine(_model_config(), _engine_config(), RLKernelH3OptimizerConfig(), CheckpointConfig())


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({"lora_rank": 0}, ValueError),
        ({"target_modules": ["to_q", "to_k", "to_v"]}, ValueError),
        ({"target_modules": "all-linear"}, ValueError),
        ({"lora_init_weights": "pissa"}, ValueError),
        ({"lora_adapter_path": "/some/adapter"}, NotImplementedError),
        ({"exclude_modules": "proj_out"}, NotImplementedError),
        ({"lora_dtype": "float32"}, ValueError),
        ({"policy_state_adapters": ("default", "old")}, NotImplementedError),
        ({"lora": {"merge": True}}, NotImplementedError),
        ({"architecture": "QwenImagePipeline"}, NotImplementedError),
    ],
)
def test_refuses_unsupported_model_configs(monkeypatch, strict_mode, overrides, error):
    _world(monkeypatch, 0)
    with pytest.raises(error):
        RLKernelH3Engine(_model_config(**overrides), _engine_config(), RLKernelH3OptimizerConfig(), CheckpointConfig())


def test_refuses_without_strict_mode(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_H3_MODE", "off")
    _world(monkeypatch, 0)
    with pytest.raises(RuntimeError, match="RL_KERNEL_H3_MODE=strict"):
        RLKernelH3Engine(_model_config(), _engine_config(), RLKernelH3OptimizerConfig(), CheckpointConfig())


def test_refuses_foreign_engine_config_and_forward_only(monkeypatch, strict_mode):
    from verl.workers.config.engine import FSDPEngineConfig

    _world(monkeypatch, 0)
    with pytest.raises(TypeError, match="diffusion/model_engine=rl_kernel_h3"):
        RLKernelH3Engine(_model_config(), FSDPEngineConfig(), RLKernelH3OptimizerConfig(), CheckpointConfig())
    with pytest.raises(NotImplementedError, match="forward-only"):
        RLKernelH3Engine(
            _model_config(), _engine_config(forward_only=True), RLKernelH3OptimizerConfig(), CheckpointConfig()
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"param_offload": True},
        {"optimizer_offload": True},
        {"tp": 8, "cp": 1},
        {"tp": 2, "cp": 4},
        {"cp_mode": "allgather"},
        {"attention": "sdpa"},
        {"attention": "fa4"},  # the ring cannot continue FA4's dK/dV: needs cp_mode="ulysses"
        {"lora_gemm": "tc"},
        {"strict_boundaries": True},
        {"strategy": "fsdp2"},
        {"sequence_parallel": "on"},
        {"sequence_parallel": 1},
    ],
)
def test_engine_config_refusals(kwargs):
    with pytest.raises(ValueError):
        RLKernelH3EngineConfig(**kwargs)


def test_fa4_attention_with_ulysses_is_allowed():
    cfg = RLKernelH3EngineConfig(attention="fa4", cp_mode="ulysses")
    assert (cfg.attention, cfg.cp_mode) == ("fa4", "ulysses")
    assert RLKernelH3EngineConfig().attention == "h3_full"


@pytest.mark.parametrize("lora_gemm", ["ieee", "fast"])
def test_lora_gemm_values(lora_gemm):
    assert RLKernelH3EngineConfig(lora_gemm=lora_gemm).lora_gemm == lora_gemm
    assert RLKernelH3EngineConfig().lora_gemm == "ieee"


@pytest.mark.parametrize("sp", [False, True, "auto"])
def test_sequence_parallel_values(sp):
    assert RLKernelH3EngineConfig(sequence_parallel=sp).sequence_parallel == sp


def test_strict_boundaries_without_refiner_lora_is_allowed():
    assert RLKernelH3EngineConfig(strict_boundaries=True, refiner_lora=False).strict_boundaries


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lr_scheduler_type": "cosine"},
        {"lr_warmup_steps": 10},
        {"lr_warmup_steps_ratio": 0.1},
        {"optimizer": "sgd"},
        {"clip_grad": 0.0},
    ],
)
def test_optimizer_config_refusals(kwargs):
    with pytest.raises(ValueError):
        RLKernelH3OptimizerConfig(**kwargs)


def test_refuses_offload_moves_and_reference_use(monkeypatch):
    engine = _engine(monkeypatch)
    assert engine.is_param_offload_enabled is False and engine.is_optimizer_offload_enabled is False
    engine.to("cpu", model=False, optimizer=False, grad=False)  # what BaseEngineCtx does on exit
    engine.to("cuda", model=True, optimizer=True, grad=True)  # resident already: no-op
    for kwargs in (
        {"model": True, "optimizer": False, "grad": False},
        {"model": True, "optimizer": True, "grad": True},
    ):
        with pytest.raises(NotImplementedError):
            engine.to("cpu", **kwargs)
    with pytest.raises(NotImplementedError):
        engine.disable_adapter()
    with pytest.raises(NotImplementedError):
        engine.get_per_tensor_param(base_sync_done=True)
    with pytest.raises(NotImplementedError):
        engine.get_lora_peft_config(adapter_name="old")


def test_refuses_micro_batches_above_one_and_missing_digests(monkeypatch):
    engine = _engine(monkeypatch)
    data = _batch(2, digests=False)
    with pytest.raises(KeyError, match="rlk_h3_velocity_digest"):
        engine.forward_backward_batch(data, None, forward_only=True)
    data = _batch(2, wv=engine.actor.wv.detach(), wa=engine.actor.wa.detach())
    tu.assign_non_tensor(data, micro_batch_size_per_gpu=2)
    with pytest.raises(ValueError, match="micro_batch_size_per_gpu must be 1"):
        engine.forward_backward_batch(data, None, forward_only=True)


def test_refuses_upstream_transition_when_required(monkeypatch):
    import verl_omni.pipelines.minimax_h3_flow_grpo.diffusers_training_adapter as actor_adapter

    engine = _engine(monkeypatch, engine_config=_engine_config(require_patched_transition=True))
    data = _batch(1, wv=engine.actor.wv.detach(), wa=engine.actor.wa.detach())
    with pytest.raises(RuntimeError, match="upstream sample_h3_transition"):
        engine.forward_backward_batch(data, None, forward_only=True)

    def patched_transition(*args, **kwargs):  # stands in for the rollout branch's patch
        return h3c.sample_h3_transition(*args, **kwargs)

    monkeypatch.setattr(actor_adapter, "sample_h3_transition", patched_transition)
    out = engine.forward_backward_batch(data, None, forward_only=True)
    assert out["model_output"]["log_probs"].shape == (1, len(SDE_STEPS))


# --- DP = 1 ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("rank", range(8))
def test_dp_getters(monkeypatch, rank):
    engine = _engine(monkeypatch, rank=rank)
    assert engine.get_data_parallel_rank() == 0
    assert engine.get_data_parallel_size() == 1
    assert engine.get_data_parallel_group() is None
    assert engine.is_mp_src_rank_with_outputs() is (rank == 0)


# --- replay, sp_size, gradient scale -----------------------------------------------------------------


def _reference_pass(actor, micro_batch, step, schedulers, loss_fn, *, gradient_accumulation_steps):
    """One pass of the upstream FSDP engine's arithmetic on the fake model, outside the engine."""
    model_inputs, _ = MiniMaxH3FlowGRPO.prepare_model_inputs(
        None,
        _model_config(),
        micro_batch["all_latents"],
        micro_batch["all_timesteps"],
        micro_batch["prompt_embeds"],
        micro_batch["prompt_embeds_mask"],
        None,
        None,
        micro_batch,
        step,
    )
    video, audio = actor._model(model_inputs, actor.wv, actor.wa)
    raw = MiniMaxH3FlowGRPO.forward_and_sample_previous_step(
        lambda **_: (video, audio), schedulers, _model_config(), model_inputs, None, micro_batch, step
    )
    data = tu.get_tensordict(
        {"old_log_probs": micro_batch["old_log_probs"][:, step], "advantages": micro_batch["advantages"][:, step]}
    )
    tu.assign_non_tensor(data, gradient_accumulation_steps=gradient_accumulation_steps, sp_size=1)
    loss, _ = loss_fn(model_output={"log_probs": raw[0], "prev_sample_mean": raw[1]}, data=data, dp_group=None)
    return loss, raw


def test_infer_replay_matches_upstream_adapter(monkeypatch):
    engine = _engine(monkeypatch)
    data = _batch(3, wv=engine.actor.wv.detach(), wa=engine.actor.wa.detach())
    tu.assign_non_tensor(data, use_dynamic_bsz=True)  # what the worker injects (EngineConfig default)
    out = engine.infer_batch(data, loss_function=None)
    log_probs = out["model_output"]["log_probs"]
    assert log_probs.shape == (3, len(SDE_STEPS))
    assert out["model_output"]["prev_sample_mean"].shape[:2] == (3, len(SDE_STEPS))
    for i in range(3):
        for step in range(len(SDE_STEPS)):
            with torch.no_grad():
                _, raw = _reference_pass(
                    engine.actor, data[i : i + 1], step, _schedulers(), _loss_fn(), gradient_accumulation_steps=1
                )
            assert torch.equal(log_probs[i, step], raw[0][0])
    # sp_size is an int 1 on the batch (diffusion_loss multiplies by it and raises on None)
    assert tu.get_non_tensor_data(data, "sp_size", default=None) == 1
    assert type(tu.get_non_tensor_data(data, "sp_size", default=None)) is int


def test_diffusion_loss_needs_integer_sp_size():
    data = tu.get_tensordict({"old_log_probs": torch.zeros(1), "advantages": torch.ones(1)})
    tu.assign_non_tensor(data, gradient_accumulation_steps=1)
    with pytest.raises(TypeError):
        _loss_fn()(model_output={"log_probs": torch.zeros(1, requires_grad=True)}, data=data, dp_group=None)


def test_gradient_scale_is_the_mean_over_passes(monkeypatch):
    """The engine's accumulated gradient equals (1 / (N * S)) * sum of per-pass gradients, which is what
    upstream FSDP2 with DP = W (loss / GA_local per rank, then the W-rank average) gives."""
    n, steps = 4, len(SDE_STEPS)
    engine = _engine(monkeypatch)
    actor = engine.actor
    data = _batch(n, wv=actor.wv.detach(), wa=actor.wa.detach(), seed=3)
    old = engine.infer_batch(data, loss_function=None)["model_output"]["log_probs"]
    data["old_log_probs"] = old.clone()

    engine.optimizer_zero_grad()
    out = engine.forward_backward_batch(data, _loss_fn(), forward_only=False)
    assert actor.passes == n * steps
    grads = [p.grad.clone() for p in actor.parameters()]
    assert len(out["loss"]) == n and all(len(per_micro) == steps for per_micro in out["loss"])

    # Reference 1: the mean over all passes of the unscaled per-pass gradient.
    reference = [torch.zeros_like(p) for p in actor.parameters()]
    for i in range(n):
        for step in range(steps):
            for p in actor.parameters():
                p.grad = None
            loss, _ = _reference_pass(
                actor, data[i : i + 1], step, _schedulers(), _loss_fn(), gradient_accumulation_steps=None
            )
            loss.backward()
            for acc, p in zip(reference, actor.parameters(), strict=True):
                acc += p.grad / (n * steps)

    # Reference 2: upstream FSDP2, DP = W: rank r takes N / W samples, loss / ((N / W) * S), W-rank average.
    world = 2
    per_rank = n // world
    upstream = [torch.zeros_like(p) for p in actor.parameters()]
    for r in range(world):
        for p in actor.parameters():
            p.grad = None
        for i in range(r * per_rank, (r + 1) * per_rank):
            for step in range(steps):
                loss, _ = _reference_pass(
                    actor,
                    data[i : i + 1],
                    step,
                    _schedulers(),
                    _loss_fn(),
                    gradient_accumulation_steps=per_rank * steps,
                )
                loss.backward()
        for acc, p in zip(upstream, actor.parameters(), strict=True):
            acc += p.grad / world

    for got, ref, up in zip(grads, reference, upstream, strict=True):
        assert got.abs().sum() > 0
        torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-9)
        torch.testing.assert_close(got, up, rtol=1e-5, atol=1e-9)


def test_train_pass_keeps_upstream_output_structure(monkeypatch):
    engine = _engine(monkeypatch)
    data = _batch(2, wv=engine.actor.wv.detach(), wa=engine.actor.wa.detach())
    data["old_log_probs"] = engine.infer_batch(data)["model_output"]["log_probs"].clone()
    out = engine.forward_backward_batch(data, _loss_fn(), forward_only=False)
    assert out["model_output"] == {}  # dropped in training unless return_model_output
    assert "actor/pg_clipfrac" in out["metrics"]  # the FlowGRPO loss metrics come through
    tu.assign_non_tensor(data, return_model_output=True)
    engine.optimizer_zero_grad()
    out = engine.forward_backward_batch(data, _loss_fn(), forward_only=False)
    assert set(out["model_output"]) == {"log_probs", "prev_sample_mean", "std_dev_t", "sqrt_dt"}
    assert out["model_output"]["log_probs"].shape == (2, len(SDE_STEPS))


# --- optimizer step ----------------------------------------------------------------------------------


def test_optimizer_step_clips_and_steps_on_finite_norm(monkeypatch):
    engine = _engine(monkeypatch)
    actor = engine.actor
    for p in actor.parameters():
        p.grad = torch.ones_like(p)
    before = [p.detach().clone() for p in actor.parameters()]
    norm = engine.optimizer_step()
    assert isinstance(norm, float) and norm == pytest.approx((96 + 32) ** 0.5)
    assert actor.finished == 1
    assert all(not torch.equal(b, p) for b, p in zip(before, actor.parameters(), strict=True))
    assert engine._lora_version == 1
    assert engine.lr_scheduler_step() == pytest.approx(3e-4)


def test_optimizer_step_skips_non_finite_norm(monkeypatch):
    engine = _engine(monkeypatch)
    actor = engine.actor
    for p in actor.parameters():
        p.grad = torch.full_like(p, float("nan"))
    before = [p.detach().clone() for p in actor.parameters()]
    norm = engine.optimizer_step()
    assert norm != norm
    assert all(torch.equal(b, p) for b, p in zip(before, actor.parameters(), strict=True))
    assert all(p.grad is None for p in actor.parameters())
    assert engine._lora_version == 0


def test_train_mode_exit_zeroes_grads(monkeypatch):
    engine = _engine(monkeypatch)
    for p in engine.actor.parameters():
        p.grad = torch.ones_like(p)
    with engine.train_mode():
        assert engine.mode == "train"
    assert engine.mode is None
    assert all(p.grad is None for p in engine.actor.parameters())
    with engine.eval_mode():
        assert engine.mode == "eval"


# --- sync interface ----------------------------------------------------------------------------------


@pytest.mark.parametrize("rank", [0, 3, 4, 7])
def test_capabilities(monkeypatch, rank):
    engine = _engine(monkeypatch, rank=rank)
    caps = engine.rl_kernel_capabilities()
    assert caps == {
        "contract": "h3-grid-train-v1",
        "tp": 4,
        "cp": 2,
        "tp_rank": rank % 4,
        "cp_rank": rank // 4,
        "lora_scale": 2.0,
        "strict_boundaries": False,
        "attention": "h3_full",
        "lora_gemm": "ieee",
        "transformer_dir": "/ckpt/MiniMax-H3/transformer",
        "refiner_lora": True,
    }


def test_export_lora(monkeypatch, tmp_path):
    monkeypatch.setattr(h3_engine, "_FORBIDDEN_SYNC_ROOTS", ())  # pytest's tmp_path lives under /tmp
    engine = _engine(monkeypatch, rank=6)
    out = engine.rl_kernel_export_lora(str(tmp_path / "v1"))
    assert out["rollout_source"] == str(tmp_path / "v1" / "cp1" / "rank{rank}.pt")
    assert out["scale"] == 2.0
    assert out["digests"] == engine.actor.digests()
    assert os.path.isfile(out["rollout_source"].format(rank=2))
    assert torch.load(out["path"], weights_only=True)["digests"] == out["digests"]
    assert engine._exported_version == 0


def test_export_lora_refuses_tmp(monkeypatch):
    engine = _engine(monkeypatch)
    with pytest.raises(ValueError, match="never /tmp"):
        engine.rl_kernel_export_lora("/tmp/rlk-sync/v1")


def test_peft_config_metadata(monkeypatch):
    engine = _engine(monkeypatch)
    cfg = engine.get_lora_peft_config()
    assert cfg["r"] == 64 and cfg["lora_alpha"] == 128
    assert set(cfg["target_modules"]) == set(H3_RECIPE_LORA_TARGETS)
    assert cfg["init_lora_weights"] == "gaussian"


# --- per-step digests --------------------------------------------------------------------------------


def test_digest_layout():
    video = torch.randn(1, 5, 96)
    audio = torch.randn(1, 3, 32)
    d = dg.h3_pair_digest(video, audio)
    assert d.dtype == torch.int64 and d.shape == (dg.DIGEST_WIDTH,)
    assert torch.equal(d, dg.h3_pair_digest(video[0], audio[0]))  # leading singleton does not matter
    changed = video.clone()
    changed[0, 2, 7] = torch.nextafter(changed[0, 2, 7], torch.tensor(1e9))
    assert dg.count_mismatches(d, dg.h3_pair_digest(changed, audio)) == 1
    assert dg.count_mismatches(torch.stack([d, d]), torch.stack([d, d])) == 0
    with pytest.raises(ValueError):
        dg.count_mismatches(d, d[:2])


def test_infer_digests_match_rollout_and_count_mismatches(monkeypatch):
    engine = _engine(monkeypatch)
    n, steps = 3, len(SDE_STEPS)
    data = _batch(n, wv=engine.actor.wv.detach(), wa=engine.actor.wa.detach(), seed=5)
    metrics = engine.infer_batch(data)["metrics"]
    assert metrics[METRIC_PREFIX + "velocity_mismatch"] == 0
    assert metrics[METRIC_PREFIX + "mean_mismatch"] == 0
    assert metrics[METRIC_PREFIX + "digests_compared"] == 4 * n * steps

    data = _batch(n, wv=engine.actor.wv.detach(), wa=engine.actor.wa.detach(), seed=5)
    data[dg.VELOCITY_DIGEST_FIELD][1, 0, 2] += 1  # sample 1, step 0, audio
    data[dg.MEAN_DIGEST_FIELD][2, 1, 0] += 1  # sample 2, step 1, video
    data[dg.MEAN_DIGEST_FIELD][2, 1, 3] += 1  # sample 2, step 1, audio
    metrics = engine.infer_batch(data)["metrics"]
    assert metrics[METRIC_PREFIX + "velocity_mismatch"] == 1
    assert metrics[METRIC_PREFIX + "mean_mismatch"] == 2


def test_train_digests_only_while_lora_is_the_exported_one(monkeypatch, tmp_path):
    monkeypatch.setattr(h3_engine, "_FORBIDDEN_SYNC_ROOTS", ())
    engine = _engine(monkeypatch)
    data = _batch(2, wv=engine.actor.wv.detach(), wa=engine.actor.wa.detach(), seed=7)
    data["old_log_probs"] = engine.infer_batch(data)["model_output"]["log_probs"].clone()
    tag = METRIC_PREFIX + "train_"

    out = engine.forward_backward_batch(data, _loss_fn(), forward_only=False)  # nothing exported yet
    assert out["metrics"][tag + "digests_skipped"] == 4 * 2 * len(SDE_STEPS)
    engine.optimizer_zero_grad()

    engine.rl_kernel_export_lora(str(tmp_path / "v0"))
    out = engine.forward_backward_batch(data, _loss_fn(), forward_only=False)
    assert out["metrics"][tag + "velocity_mismatch"] == 0
    assert out["metrics"][tag + "mean_mismatch"] == 0
    assert out["metrics"][tag + "digests_compared"] == 4 * 2 * len(SDE_STEPS)
    engine.optimizer_step()  # the LoRA changes: the next mini-batch no longer replays the rollout's policy

    engine.optimizer_zero_grad()
    out = engine.forward_backward_batch(data, _loss_fn(), forward_only=False)
    assert tag + "velocity_mismatch" not in out["metrics"]
    assert out["metrics"][tag + "digests_skipped"] == 4 * 2 * len(SDE_STEPS)
    # the old-log-prob pass always compares (it is the R/R gate)
    assert METRIC_PREFIX + "velocity_mismatch" in engine.infer_batch(data)["metrics"]


# --- checkpoint --------------------------------------------------------------------------------------


def test_checkpoint_round_trip(monkeypatch, tmp_path):
    engine = _engine(monkeypatch, rank=5)
    actor = engine.actor
    for p in actor.parameters():
        p.grad = torch.ones_like(p)
    engine.optimizer_step()
    engine.lr_scheduler_step()
    saved = [p.detach().clone() for p in actor.parameters()]
    saved_opt = {k: v.clone() for k, v in engine.optimizer.state[actor.wv].items()}
    path = str(tmp_path / "global_step_1" / "actor")
    engine.save_checkpoint(path, global_step=1)
    assert os.listdir(path) == ["rl_kernel_h3_world_8_rank_5.pt"]

    for p in actor.parameters():
        p.grad = torch.full_like(p, 3.0)
    engine.optimizer_step()
    assert not torch.equal(saved[0], actor.wv)

    fresh = _engine(monkeypatch, rank=5, actor=FakeGridActor(tp_rank=1, cp_rank=1, seed=9))
    fresh.load_checkpoint(path)
    assert all(torch.equal(a, b) for a, b in zip(saved, fresh.actor.parameters(), strict=True))
    state = fresh.optimizer.state[fresh.actor.wv]
    assert all(torch.equal(state[k], v) for k, v in saved_opt.items())
    assert fresh.lr_scheduler.state_dict()["last_epoch"] == 1
    assert fresh._lora_version == 1 and fresh._exported_version is None

    other_rank = _engine(monkeypatch, rank=4)
    with pytest.raises(FileNotFoundError):
        other_rank.load_checkpoint(path)
    os.rename(
        os.path.join(path, "rl_kernel_h3_world_8_rank_5.pt"), os.path.join(path, "rl_kernel_h3_world_8_rank_4.pt")
    )
    with pytest.raises(ValueError, match="written by"):
        other_rank.load_checkpoint(path)
    with pytest.raises(NotImplementedError):
        engine.save_checkpoint(path, hdfs_path="hdfs://x")


def test_checkpoint_keeps_max_ckpt_to_keep(monkeypatch, tmp_path):
    engine = _engine(monkeypatch, rank=0)
    paths = [str(tmp_path / f"global_step_{i}" / "actor") for i in range(3)]
    for i, path in enumerate(paths):
        engine.save_checkpoint(path, global_step=i, max_ckpt_to_keep=2)
    assert not os.path.exists(paths[0])
    assert os.path.isdir(paths[1]) and os.path.isdir(paths[2])


# --- engine-internal DP (tp 4, cp 1, dp 2) -----------------------------------------------------------


class _FakeDP:
    """``all_gather_object`` over threads, one per DP replica."""

    def __init__(self, dp):
        import threading

        self.local = threading.local()
        self.slots = [None] * dp
        self.barrier = threading.Barrier(dp)

    def gather(self, value):
        self.slots[self.local.rank] = value
        self.barrier.wait()
        got = list(self.slots)
        self.barrier.wait()
        return got

    def all_gather_object(self, out, obj, group=None):
        assert group == "column"
        out[:] = self.gather(obj)

    def run(self, fns):
        import threading

        errors, results = [], [None] * len(fns)

        def go(rank, fn):
            self.local.rank = rank
            try:
                results[rank] = fn()
            except BaseException as exc:  # reported by the main thread
                errors.append(exc)
                self.barrier.abort()

        threads = [threading.Thread(target=go, args=(r, f)) for r, f in enumerate(fns)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]
        return results


class FakeDPActor(FakeGridActor):
    """``H3GridActor``'s DP surface: deferred passes keep their gradients; ``exchange`` adds every
    replica's in pass order."""

    def __init__(self, fake, **kw):
        super().__init__(**kw)
        self.fake, self.pending, self.ran = fake, [], []

    def forward_backward(self, inputs, loss_fn, defer=None):
        assert defer is not None, "a DP actor's passes are deferred"
        stash = [p.grad for p in self.parameters()]
        for p in self.parameters():
            p.grad = None
        loss, out = super().forward_backward(inputs, loss_fn)
        self.pending.append((defer, [p.grad.clone() for p in self.parameters()]))
        for p, g in zip(self.parameters(), stash, strict=True):
            p.grad = g
        self.ran.append(defer)
        return loss, out

    def exchange(self):
        mine, self.pending = self.pending, []
        everyone = self.fake.gather(mine)
        for _, grads in sorted((x for got in everyone for x in got), key=lambda x: x[0]):
            for p, g in zip(self.parameters(), grads, strict=True):
                p.grad = g.clone() if p.grad is None else p.grad.add_(g)


def _dp_engines(monkeypatch, fake):
    engines = []
    for r in range(2):
        actor = FakeDPActor(fake)
        engine = _engine(monkeypatch, rank=4 * r, actor=actor, engine_config=_engine_config(cp=1, dp=2))
        engine.grid = SimpleNamespace(dp_group="column")
        engines.append(engine)
    monkeypatch.setattr(h3_engine.dist, "all_gather_object", fake.all_gather_object)
    return engines


def _plain(metrics):
    """Metrics comparable with ``==``: a verl ``Metric`` as its aggregation and values."""

    def one(v):
        if hasattr(v, "aggregation") and hasattr(v, "values"):
            return (str(v.aggregation), [float(x) for x in v.values])
        return v

    return {k: one(v) for k, v in metrics.items()}


def test_dp_config_values():
    assert RLKernelH3EngineConfig(cp=1, dp=2).dp == 2
    assert RLKernelH3EngineConfig(tp=2, cp=1, dp=4).dp == 4
    assert RLKernelH3EngineConfig(tp=1, cp=1, dp=8).dp == 8
    for bad in (dict(cp=2, dp=2), dict(cp=1, dp=1), dict(cp=1, dp=4), dict(tp=2, cp=2, dp=2), dict(tp=1, cp=1, dp=4)):
        with pytest.raises(ValueError, match="Invalid grid"):
            RLKernelH3EngineConfig(**bad)


@pytest.mark.parametrize("tp", [4, 2, 1])
@pytest.mark.parametrize("rank", [0, 3, 4, 7])
def test_dp_ranks_and_capabilities(monkeypatch, rank, tp):
    """Rollout replica k <-> actor DP replica k: the sync hook sees a grid of 8 / tp replicas of TP size tp."""
    dp = 8 // tp
    engine = _engine(monkeypatch, rank=rank, engine_config=_engine_config(tp=tp, cp=1, dp=dp))
    assert (engine.tp_rank, engine.cp_rank, engine.dp_rank) == (rank % tp, 0, rank // tp)
    assert engine.get_data_parallel_size() == 1  # verl sees one replica: every rank gets the whole batch
    caps = engine.rl_kernel_capabilities()
    assert (caps["tp"], caps["cp"], caps["tp_rank"], caps["cp_rank"]) == (tp, dp, rank % tp, rank // tp)
    assert (caps["grid_cp"], caps["dp"]) == (1, dp)


def test_rollout_tp_config_values():
    assert RLKernelH3EngineConfig().rollout_tp == 0
    assert RLKernelH3EngineConfig(rollout_tp=4).rollout_tp == 4  # the actor's own TP size
    for rollout_tp in (1, 2, 4, 8):
        assert RLKernelH3EngineConfig(tp=1, cp=1, dp=8, rollout_tp=rollout_tp).rollout_tp == rollout_tp
    for bad in (dict(rollout_tp=2), dict(tp=2, cp=1, dp=4, rollout_tp=4), dict(tp=1, cp=1, dp=8, rollout_tp=3)):
        with pytest.raises(ValueError, match="Invalid rollout_tp"):
            RLKernelH3EngineConfig(**bad)


@pytest.mark.parametrize("rollout_tp", [2, 4])
@pytest.mark.parametrize("rank", [0, 3, 5, 7])
def test_tp1_replicas_feed_rollout_replicas_of_a_larger_tp(monkeypatch, tmp_path, rank, rollout_tp):
    """TP1 x DP8 actor, rollout replicas of TP 2 or 4: the hook sees the rollout's grid, and the export
    asks the actor for the cut of the rollout TP rank on this GPU."""
    config = _engine_config(tp=1, cp=1, dp=8, rollout_tp=rollout_tp)
    engine = _engine(monkeypatch, rank=rank, engine_config=config)
    assert (engine.tp_rank, engine.cp_rank, engine.dp_rank) == (0, 0, rank)
    caps = engine.rl_kernel_capabilities()
    want = (rollout_tp, 8 // rollout_tp, rank % rollout_tp, rank // rollout_tp)
    assert (caps["tp"], caps["cp"], caps["tp_rank"], caps["cp_rank"]) == want
    assert (caps["actor_tp"], caps["grid_cp"], caps["dp"]) == (1, 1, 8)
    engine.rl_kernel_export_lora(str(tmp_path))
    assert engine.actor.export_cut == {"rollout_tp": rollout_tp}
    same = _engine(monkeypatch, rank=rank, engine_config=_engine_config(tp=1, cp=1, dp=8))
    assert "actor_tp" not in same.rl_kernel_capabilities()
    same.rl_kernel_export_lora(str(tmp_path))
    assert same.actor.export_cut == {}


def test_dp2_splits_the_passes_and_matches_dp1(monkeypatch):
    """Two replicas run the even and the odd passes; every rank ends with the outputs, metrics and
    gradients of one replica running every pass."""
    n = 3  # 6 passes: replica 0 runs 0, 2, 4; replica 1 runs 1, 3, 5
    single = _engine(monkeypatch)
    data = _batch(n, wv=single.actor.wv.detach(), wa=single.actor.wa.detach(), seed=5)
    old = single.infer_batch(data)
    data["old_log_probs"] = old["model_output"]["log_probs"].clone()
    single.optimizer_zero_grad()
    ref = single.forward_backward_batch(data, _loss_fn(), forward_only=False)
    ref_grads = [p.grad.clone() for p in single.actor.parameters()]

    fake = _FakeDP(2)
    engines = _dp_engines(monkeypatch, fake)

    def replica(engine):
        def run():
            mine = _batch(n, wv=engine.actor.wv.detach(), wa=engine.actor.wa.detach(), seed=5)
            infer = engine.infer_batch(mine)
            mine["old_log_probs"] = infer["model_output"]["log_probs"].clone()
            engine.optimizer_zero_grad()
            train = engine.forward_backward_batch(mine, _loss_fn(), forward_only=False)
            return infer, train

        return run

    results = fake.run([replica(e) for e in engines])
    steps = len(SDE_STEPS)
    for r, (engine, (infer, train)) in enumerate(zip(engines, results, strict=True)):
        # the training passes, split: replica r ran passes r, r + 2, ... only
        assert engine.actor.ran == [p for p in range(n * steps) if p % 2 == r]
        assert engine.actor.passes == len(engine.actor.ran)
        assert torch.equal(infer["model_output"]["log_probs"], old["model_output"]["log_probs"])
        for key in old["metrics"]:
            assert infer["metrics"][key] == old["metrics"][key], key
        assert train["loss"] == ref["loss"]
        assert _plain(train["metrics"]) == _plain(ref["metrics"])
        for got, want in zip(engine.actor.parameters(), ref_grads, strict=True):
            assert torch.equal(got.grad, want)


def test_dp2_refuses_a_pass_set_with_a_gap(monkeypatch):
    fake = _FakeDP(2)
    engines = _dp_engines(monkeypatch, fake)

    def gather_lost(n, total):
        return lambda engine: engine._gather_passes({p: ({}, (0, 0)) for p in range(n)}, total)

    with pytest.raises(RuntimeError, match="ran passes"):
        fake.run([lambda e=e: gather_lost(1, 3)(e) for e in engines])
