# SPDX-License-Identifier: Apache-2.0
"""Strict H3 transition patch (FORK-INTERFACE.md "Transition"), on CPU.

RL-Kernel's log-prob mean is a Triton kernel (CUDA only), so the bitwise equivalence with the
upstream scheduler step is checked with ``return_log_prob=False`` (prev_sample, prev_sample_mean,
std_dev_t, sqrt_dt), and the log-prob with a CPU stand-in for the row sums (allclose: upstream uses
``Tensor.mean``, RL-Kernel a fixed-order sum).
"""

import importlib

import pytest
import torch

from verl_omni.integrations.rl_kernel.rollout import transition as rlk_transition
from verl_omni.pipelines.minimax_h3_flow_grpo import common
from verl_omni.pipelines.minimax_h3_flow_grpo.common import (
    H3_AUDIO_WIDTH,
    H3_VIDEO_WIDTH,
    configure_flow_scheduler,
    h3_sigma_schedules,
    sample_h3_transition,
)
from verl_omni.pipelines.schedulers import FlowMatchSDEDiscreteScheduler


@pytest.fixture(autouse=True)
def _upstream_transition(monkeypatch):
    monkeypatch.delenv("RL_KERNEL_H3_MODE", raising=False)
    rlk_transition.uninstall_strict_transition()
    yield
    rlk_transition.uninstall_strict_transition()


def _held():
    return [importlib.import_module(name).sample_h3_transition for name in rlk_transition.T2VA_MODULES]


def _scheduler(modality: str, steps: int = 10) -> FlowMatchSDEDiscreteScheduler:
    video, audio = h3_sigma_schedules(steps)
    scheduler = FlowMatchSDEDiscreteScheduler()
    configure_flow_scheduler(scheduler, video if modality == "video" else audio, "cpu")
    return scheduler


def _inputs(modality: str, seed: int, dtype=torch.float32):
    width = H3_VIDEO_WIDTH if modality == "video" else H3_AUDIO_WIDTH
    gen = torch.Generator().manual_seed(seed)
    sample = torch.randn(1, 12, width, generator=gen)
    velocity = torch.randn(1, 12, width, generator=gen).to(dtype)
    return sample, velocity


def _upstream(*args, **kwargs):
    assert all(fn is sample_h3_transition for fn in _held())
    return sample_h3_transition(*args, **kwargs)


@pytest.mark.parametrize("modality", ["video", "audio"])
@pytest.mark.parametrize("noise_level", [0.8, 0.0])
@pytest.mark.parametrize("velocity_dtype", [torch.float32, torch.bfloat16])
def test_strict_sampling_step_is_bitwise_upstream(modality, noise_level, velocity_dtype):
    scheduler = _scheduler(modality)
    for step in range(len(scheduler.timesteps)):
        sample, velocity = _inputs(modality, seed=step, dtype=velocity_dtype)
        gen_up = torch.Generator().manual_seed(1000 + step)
        gen_rlk = torch.Generator().manual_seed(1000 + step)
        kwargs = dict(noise_level=noise_level, sde_type="cps", return_log_prob=False)
        up = _upstream(scheduler, sample, velocity, step, generator=gen_up, **kwargs)
        got = rlk_transition.strict_sample_h3_transition(scheduler, sample, velocity, step, generator=gen_rlk, **kwargs)
        assert up[1] is None and got[1] is None
        for name, a, b in zip(("prev_sample", "log_prob", "mean", "std_dev_t", "sqrt_dt"), up, got, strict=True):
            if a is None:
                continue
            assert a.shape == b.shape and a.dtype == b.dtype, name
            assert torch.equal(a, b), f"{name} differs at step {step}"
        # Both drew exactly one randn of the model output's shape: the generators stay in step.
        assert torch.equal(torch.randn(3, generator=gen_up), torch.randn(3, generator=gen_rlk))


@pytest.mark.parametrize("modality", ["video", "audio"])
def test_strict_scoring_step_is_bitwise_upstream(modality):
    scheduler = _scheduler(modality)
    for step in range(len(scheduler.timesteps)):
        sample, velocity = _inputs(modality, seed=10 + step)
        prev = sample + 0.01 * torch.randn_like(sample)
        kwargs = dict(noise_level=0.8, sde_type="cps", prev_sample=prev, return_log_prob=False)
        up = _upstream(scheduler, sample, velocity, step, **kwargs)
        got = rlk_transition.strict_sample_h3_transition(scheduler, sample, velocity, step, **kwargs)
        for a, b in zip(up, got, strict=True):
            assert (a is None and b is None) or torch.equal(a, b)


def test_strict_log_prob_matches_upstream_with_cpu_row_sums(monkeypatch):
    from rl_engine.backends.shared.triton.reduction import row_mean

    monkeypatch.setattr(row_mean, "row_sums", lambda flat: flat.sum(dim=1))
    scheduler = _scheduler("video")
    for step in (0, 4, 9):
        sample, velocity = _inputs("video", seed=step)
        gen_up = torch.Generator().manual_seed(step)
        gen_rlk = torch.Generator().manual_seed(step)
        up = _upstream(scheduler, sample, velocity, step, noise_level=0.8, sde_type="cps", generator=gen_up)
        got = rlk_transition.strict_sample_h3_transition(
            scheduler, sample, velocity, step, noise_level=0.8, sde_type="cps", generator=gen_rlk
        )
        assert got[1].shape == up[1].shape == (1,)
        torch.testing.assert_close(got[1], up[1], rtol=1e-5, atol=1e-7)
        assert torch.equal(got[0], up[0]) and torch.equal(got[2], up[2])


def test_wrapper_maps_upstream_arguments(monkeypatch):
    import rl_engine.models.minimax_h3.transition as rlk

    seen = {}

    def fake(sample, h3_velocity, sigmas, sigma_index, **kwargs):
        seen.update(sample=sample, velocity=h3_velocity, sigmas=sigmas, index=sigma_index, **kwargs)
        return ("prev", "lp", "mean", "std", "dt")

    monkeypatch.setattr(rlk, "h3_sample_previous_step", fake)
    scheduler = _scheduler("audio")
    sample, velocity = _inputs("audio", seed=0)
    gen, prev = torch.Generator(), torch.zeros_like(sample)
    out = rlk_transition.strict_sample_h3_transition(
        scheduler, sample, velocity, 3, noise_level=1, sde_type="cps", generator=gen, prev_sample=prev
    )
    assert out == ("prev", "lp", "mean", "std", "dt")
    assert seen["sample"] is sample and seen["velocity"] is velocity and seen["sigmas"] is scheduler.sigmas
    assert seen["index"] == scheduler.index_for_timestep(scheduler.timesteps[3]) == 3
    assert seen["noise_level"] == 1.0 and isinstance(seen["noise_level"], float)
    assert seen["sde_type"] == "cps" and seen["generator"] is gen and seen["prev_sample"] is prev
    assert seen["return_log_prob"] is True
    with pytest.raises(IndexError):
        rlk_transition.strict_sample_h3_transition(scheduler, sample, velocity, 10, noise_level=0.8, sde_type="cps")


def test_strict_transition_refuses_non_cps():
    scheduler = _scheduler("video")
    sample, velocity = _inputs("video", seed=0)
    with pytest.raises(ValueError, match="cps"):
        rlk_transition.strict_sample_h3_transition(
            scheduler, sample, velocity, 0, noise_level=0.8, sde_type="sde", return_log_prob=False
        )


def test_off_mode_install_is_a_no_op_and_upstream_runs():
    assert rlk_transition.install_strict_transition() is None
    assert all(fn is sample_h3_transition for fn in _held())
    assert common.sample_h3_transition.__module__ == common.__name__
    assert rlk_transition.installed_transition_contract() is None
    scheduler = _scheduler("video")
    sample, velocity = _inputs("video", seed=1)
    out = sample_h3_transition(
        scheduler, sample, velocity, 2, noise_level=0.8, sde_type="cps", generator=torch.Generator().manual_seed(0)
    )
    ref = scheduler.sample_previous_step(
        sample=sample,
        model_output=-velocity,
        timestep=scheduler.timesteps[2].expand(1),
        generator=torch.Generator().manual_seed(0),
        noise_level=0.8,
        sde_type="cps",
        return_sqrt_dt=True,
    )
    for a, b in zip(out, ref, strict=True):
        assert torch.equal(a, b)
    assert all(fn is sample_h3_transition for fn in _held())


def test_install_is_idempotent_reads_back_the_contract_and_rebinds_every_t2va_module(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_H3_MODE", "strict")
    assert rlk_transition.install_strict_transition() == "h3-cps-transition-v1"
    assert rlk_transition.install_strict_transition() == "h3-cps-transition-v1"
    assert all(fn is rlk_transition.strict_sample_h3_transition for fn in _held())
    assert rlk_transition.require_strict_transition() == rlk_transition.EXPECTED_CONTRACT
    # H3 Image FlowGRPO keeps the upstream function it bound at import.
    from verl_omni.pipelines.minimax_h3_image_flow_grpo import diffusers_training_adapter as image_actor

    assert image_actor.sample_h3_transition is sample_h3_transition

    calls = []
    import rl_engine.models.minimax_h3.transition as rlk

    monkeypatch.setattr(rlk, "h3_sample_previous_step", lambda *a, **k: calls.append((a, k)) or (1, 2, 3, 4, 5))
    from verl_omni.pipelines.minimax_h3_flow_grpo import diffusers_training_adapter, vllm_omni_rollout_adapter

    scheduler = _scheduler("video")
    sample, velocity = _inputs("video", seed=2)
    for fn in (vllm_omni_rollout_adapter.sample_h3_transition, diffusers_training_adapter.sample_h3_transition):
        assert fn(scheduler, sample, velocity, 1, noise_level=0.8, sde_type="cps") == (1, 2, 3, 4, 5)
    assert len(calls) == 2
    rlk_transition.uninstall_strict_transition()
    assert rlk_transition.installed_transition_contract() is None


def test_patch_passes_the_engine_branch_transition_check(monkeypatch):
    """The rl_kernel_h3 engine replays only if the actor adapter's function is not the upstream one
    (``__module__``) or its code references ``h3_sample_previous_step`` (engine ``_check_transition``)."""

    from verl_omni.pipelines.minimax_h3_flow_grpo import diffusers_training_adapter as actor_adapter

    def engine_accepts(fn):
        code = getattr(fn, "__code__", None)
        upstream = getattr(fn, "__module__", "") == common.__name__ and (
            code is None or "h3_sample_previous_step" not in code.co_names
        )
        return not upstream

    assert not engine_accepts(actor_adapter.sample_h3_transition)
    monkeypatch.setenv("RL_KERNEL_H3_MODE", "strict")
    rlk_transition.install_strict_transition()
    fn = actor_adapter.sample_h3_transition
    assert engine_accepts(fn)
    assert fn.__module__ != common.__name__ and "h3_sample_previous_step" in fn.__code__.co_names


def test_install_refuses_unexpected_contract_and_foreign_functions(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_H3_MODE", "strict")
    import rl_engine.models.minimax_h3.transition as rlk

    monkeypatch.setattr(rlk, "CONTRACT", "h3-cps-transition-v0")
    with pytest.raises(RuntimeError, match="contract"):
        rlk_transition.install_strict_transition()
    assert all(fn is sample_h3_transition for fn in _held())
    monkeypatch.setattr(rlk, "CONTRACT", "h3-cps-transition-v1")

    from verl_omni.pipelines.minimax_h3_flow_grpo import vllm_omni_rollout_adapter

    def other(*args, **kwargs):
        return None

    monkeypatch.setattr(vllm_omni_rollout_adapter, "sample_h3_transition", other)
    with pytest.raises(RuntimeError, match="neither upstream nor strict"):
        rlk_transition.install_strict_transition()
    assert common.sample_h3_transition is sample_h3_transition  # nothing was rebound
    assert rlk_transition.installed_transition_contract().startswith("mixed:")
    with pytest.raises(RuntimeError):
        rlk_transition.require_strict_transition()
