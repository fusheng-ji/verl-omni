# SPDX-License-Identifier: Apache-2.0
"""Per-SDE-step digests: the helper, the strict-mode recording in ``diffuse``, and the fields'
path from the rollout output to the actor batch (both batching transports)."""

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm_omni.diffusion.data import DiffusionOutput as VllmDiffusionOutput
from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.outputs import OmniRequestOutput

from tests.pipelines.test_minimax_h3_flow_grpo_on_cpu import _FakeH3Branch, _layout_metadata, _trajectory
from verl_omni.agent_loop.diffusion_agent_loop import DiffusionAgentLoopWorker
from verl_omni.agent_loop.diffusion_agent_loop_tq import DiffusionAgentLoopWorkerTQ
from verl_omni.integrations.rl_kernel.engine.digests import (
    DIGEST_WIDTH as STEP_DIGEST_WIDTH,
)
from verl_omni.integrations.rl_kernel.engine.digests import (
    MEAN_DIGEST_FIELD,
    VELOCITY_DIGEST_FIELD,
    h3_pair_digest,
)
from verl_omni.integrations.rl_kernel.engine.digests import (
    count_mismatches as count_digest_mismatches,
)
from verl_omni.integrations.rl_kernel.rollout.step_digests import StepDigestRecorder
from verl_omni.integrations.rl_kernel.rollout.step_digests import batch_pair_digest as h3_step_digest
from verl_omni.pipelines.minimax_h3_diffusion_nft.common import MINIMAX_H3_TOKEN_ID_NATIVE_KEY
from verl_omni.pipelines.minimax_h3_flow_grpo.common import H3_AUDIO_WIDTH, H3_VIDEO_WIDTH
from verl_omni.pipelines.minimax_h3_flow_grpo.vllm_omni_rollout_adapter import MiniMaxH3PipelineWithLogProb
from verl_omni.trainer.diffusion.diffusion_trainer_utils import _to_diffusion_worker_tensordict
from verl_omni.trainer.diffusion.v1 import tq_utils
from verl_omni.workers.rollout.vllm_rollout.vllm_omni_async_server import vLLMOmniHttpServer
from verl_omni.workers.rollout.vllm_rollout.vllm_omni_diffusion_strategy import DiffusionStrategy

DIGEST_FIELDS = (VELOCITY_DIGEST_FIELD, MEAN_DIGEST_FIELD)
ADAPTER = "verl_omni.pipelines.minimax_h3_flow_grpo.vllm_omni_rollout_adapter"


def test_step_digest_layout_matches_rl_kernel_exact_digest():
    """The rollout's per-sample digests are the engine branch's ``h3_pair_digest`` = RL-Kernel exact_digest."""
    from rl_engine.validation.models.h3_parallel_model import exact_digest

    video = torch.randn(2, 5, H3_VIDEO_WIDTH)
    audio = torch.randn(2, 3, H3_AUDIO_WIDTH)
    got = h3_step_digest(video, audio)
    assert got.shape == (2, STEP_DIGEST_WIDTH) and got.dtype == torch.int64
    for b in range(2):
        assert got[b].tolist() == exact_digest(video[b]) + exact_digest(audio[b])
        assert torch.equal(got[b], h3_pair_digest(video[b : b + 1], audio[b : b + 1]))  # batch axis irrelevant
    # BF16 is widened to FP32 first, so a BF16 tensor and its FP32 copy digest the same.
    v16 = video.to(torch.bfloat16)
    assert torch.equal(h3_step_digest(v16, audio), h3_step_digest(v16.float(), audio))


def test_mismatch_count_is_per_sample_step_and_modality():
    video, audio = torch.randn(1, 4, H3_VIDEO_WIDTH), torch.randn(1, 2, H3_AUDIO_WIDTH)
    ref = torch.stack([h3_step_digest(video, audio), h3_step_digest(video + 1, audio)], dim=1)
    assert count_digest_mismatches(ref, ref.clone()) == 0
    changed = video.clone()
    changed[0, 1, 7] = torch.nextafter(changed[0, 1, 7], torch.tensor(1e9))  # one ulp, one element
    other = torch.stack([h3_step_digest(changed, audio), h3_step_digest(video + 1, audio)], dim=1)
    assert count_digest_mismatches(ref, other) == 1
    with pytest.raises(ValueError):
        count_digest_mismatches(ref, other[:, :1])


def _pipeline(window):
    pipeline = object.__new__(MiniMaxH3PipelineWithLogProb)
    pipeline.device = torch.device("cpu")
    pipeline._flow_grpo_noise_level = 0.8
    pipeline._flow_grpo_sde_type = "cps"
    pipeline._flow_grpo_window_size = 2
    pipeline._flow_grpo_window_range = window
    pipeline._flow_grpo_sde_contiguous = True
    pipeline._flow_grpo_seed = 123
    pipeline._h3_max_text_len = 2
    pipeline._initial_noise = MagicMock(return_value=(torch.zeros(2, H3_VIDEO_WIDTH), torch.zeros(3, H3_AUDIO_WIDTH)))
    pipeline.record_denoise_step = MagicMock()
    pipeline.progress_bar = lambda total: nullcontext(SimpleNamespace(update=MagicMock()))
    pipeline._resident_dit_layers_on_device = lambda enabled: nullcontext()
    pipeline._layout_outputs = MagicMock(return_value=_layout_metadata())
    return pipeline


def _run_diffuse(monkeypatch, mode):
    if mode is None:
        monkeypatch.delenv("RL_KERNEL_H3_MODE", raising=False)
    else:
        monkeypatch.setenv("RL_KERNEL_H3_MODE", mode)
    pipeline = _pipeline([1, 3])
    velocities = {}

    def transformer(**model_inputs):
        n = len(velocities)
        video = torch.full_like(model_inputs["hidden_states"], float(n + 1), dtype=torch.bfloat16)
        audio = torch.full_like(model_inputs["audio_hidden_states"], -float(n + 1), dtype=torch.bfloat16)
        velocities[n] = (video, audio)
        return video, audio

    pipeline.transformer = transformer
    pipeline._transformer_for_task = MagicMock(return_value=transformer)
    means = []

    def fake_transition(_scheduler, sample, velocity, step, **kwargs):
        mean = sample + velocity.float() * 0.5 + step
        means.append(mean)
        log_prob = torch.tensor([0.1]) if kwargs["return_log_prob"] else None
        return mean + 1, log_prob, mean, torch.tensor(0.1), torch.tensor(0.2)

    packed = {"token_tags": torch.zeros(7, dtype=torch.long), "text_pos": torch.tensor([5, 6])}
    monkeypatch.setattr(f"{ADAPTER}.minimax_h3_packed_sequence", lambda **kwargs: packed)
    monkeypatch.setattr(f"{ADAPTER}.MiniMaxH3DenoiseBranch", _FakeH3Branch)
    monkeypatch.setattr(
        f"{ADAPTER}.h3_sigma_schedules",
        lambda *args: ([1.0, 0.8, 0.6, 0.4, 0.2, 0.0], [1.0, 0.7, 0.5, 0.3, 0.1, 0.0]),
    )
    monkeypatch.setattr(f"{ADAPTER}.configure_flow_scheduler", lambda *args: None)
    monkeypatch.setattr(f"{ADAPTER}.sample_h3_transition", fake_transition)
    monkeypatch.setattr(f"{ADAPTER}.minimax_h3_unpatchify_video_tokens", lambda *a, **k: torch.tensor([1.0]))
    monkeypatch.setattr(f"{ADAPTER}.minimax_h3_unpack_audio_tokens", lambda *a, **k: torch.tensor([2.0]))
    pipeline.diffuse(
        task="t2va",
        text_embeddings=torch.randn(2, 8),
        text_tags=torch.ones(2, dtype=torch.long),
        seed=7,
        latent_t=1,
        latent_h=4,
        latent_w=4,
        audio_t=3,
        num_frames=1,
        num_steps=6,
        video_shift=12.0,
        audio_shift=3.0,
        visual_condition=None,
        visual_condition_shape=None,
        audio_condition=None,
        ref_audio_t=None,
    )
    return pipeline._flow_grpo_trajectory, velocities, means


def test_diffuse_records_step_digests_in_strict_mode_only(monkeypatch):
    trajectory, velocities, means = _run_diffuse(monkeypatch, "strict")
    assert trajectory["h3_step_indices"].tolist() == [[1, 2]]
    for field in DIGEST_FIELDS:
        assert trajectory[field].shape == (1, 2, STEP_DIGEST_WIDTH) and trajectory[field].dtype == torch.int64
    for column, step in enumerate((1, 2)):
        video_v, audio_v = velocities[step]
        # vLLM-Omni's DiT returns unbatched rows; the fake branch's update masks keep every row.
        expected = h3_step_digest(video_v.unsqueeze(0), audio_v.unsqueeze(0))
        assert torch.equal(trajectory[VELOCITY_DIGEST_FIELD][:, column], expected)
        video_mean, audio_mean = means[2 * step], means[2 * step + 1]
        assert torch.equal(trajectory[MEAN_DIGEST_FIELD][:, column], h3_step_digest(video_mean, audio_mean))
    assert count_digest_mismatches(trajectory[VELOCITY_DIGEST_FIELD][:, :1], trajectory[VELOCITY_DIGEST_FIELD][:, 1:])

    for mode in (None, "off"):
        trajectory, _, _ = _run_diffuse(monkeypatch, mode)
        assert not set(DIGEST_FIELDS) & set(trajectory)


def test_recorder_refuses_an_empty_trajectory():
    with pytest.raises(RuntimeError):
        StepDigestRecorder().fields()


def _rollout_extra_fields(trajectory):
    pipeline = object.__new__(MiniMaxH3PipelineWithLogProb)
    pipeline.tokenizer = MagicMock()
    request = SimpleNamespace(
        request_id="h3-digest",
        prompt={"prompt_token_ids": [1, 2]},
        sampling_params=OmniDiffusionSamplingParams(
            extra_args={MINIMAX_H3_TOKEN_ID_NATIVE_KEY: True},
            frame_rate=24,
            output_type="pt",
            max_sequence_length=2,
            num_outputs_per_prompt=1,
        ),
    )
    batch = SimpleNamespace(requests=[request], prompts=[request.prompt], sampling_params=request.sampling_params)

    def fake_forward(*args):
        pipeline._flow_grpo_final_latents = (torch.zeros(1, 24, 2, 4, 4), torch.zeros(2, 32, 8))
        pipeline._flow_grpo_trajectory = trajectory
        return VllmDiffusionOutput(output=(torch.zeros(1, 2, 8, 8, 3, dtype=torch.uint8), torch.zeros(1, 2, 32000)))

    with patch.object(MiniMaxH3Pipeline, "forward", side_effect=fake_forward):
        out = pipeline.forward(batch)
    final_res = OmniRequestOutput.from_diffusion(
        request_id="h3-digest",
        images=out.output["payload"]["video"],
        trajectory_latents=out.trajectory_latents,
        trajectory_timesteps=out.trajectory_timesteps,
        trajectory_log_probs=out.trajectory_log_probs,
        multimodal_output={"metadata": out.output["metadata"]},
    )
    server = object.__new__(vLLMOmniHttpServer)
    server.global_steps = 1
    server.model_config = SimpleNamespace(architecture="MiniMaxH3Pipeline", algorithm="flow_grpo")
    processed = DiffusionStrategy(server).process_output(final_res, None, {"output_type": "pt", "logprobs": True})
    return out.output["metadata"]["rl"], processed.extra_fields


def _digest_trajectory(seed):
    torch.manual_seed(seed)
    trajectory = _trajectory()
    trajectory[VELOCITY_DIGEST_FIELD] = torch.randint(-(2**62), 2**62, (1, 1, STEP_DIGEST_WIDTH))
    trajectory[MEAN_DIGEST_FIELD] = torch.randint(-(2**62), 2**62, (1, 1, STEP_DIGEST_WIDTH))
    return trajectory


@pytest.mark.parametrize("transport", ["ordinary", "tq"])
def test_digest_fields_reach_the_actor_batch(monkeypatch, transport):
    trajectories = [_digest_trajectory(seed) for seed in range(2)]
    internals = []
    for trajectory in trajectories:
        rl, extra = _rollout_extra_fields(trajectory)
        assert set(DIGEST_FIELDS) <= set(rl)
        for field in DIGEST_FIELDS:
            assert torch.equal(extra[field], trajectory[field][0])  # the strategy removes the batch axis
        # DiffusionAgentLoopWorker._agent_loop_postprocess: tensor extra fields get a batch axis.
        padded = {k: v.unsqueeze(0) if isinstance(v, torch.Tensor) else v for k, v in extra.items()}
        internals.append(
            SimpleNamespace(
                prompt_ids=torch.tensor([[1, 2]]),
                response_diffusion_output=torch.zeros(1, 3, 2, 2),
                response_logprobs=None,
                reward_score=1.0,
                num_turns=1,
                metrics=SimpleNamespace(model_dump=lambda: {}),
                extra_fields={k: v for k, v in padded.items() if k in (*DIGEST_FIELDS, "all_next_latents")},
            )
        )
    if transport == "ordinary":
        data = object.__new__(DiffusionAgentLoopWorker)._postprocess(internals)
    else:
        worker = object.__new__(DiffusionAgentLoopWorkerTQ.__ray_metadata__.modified_class)
        stored = {}

        async def put(*, keys, fields, **kwargs):
            stored.update(fields=fields)

        monkeypatch.setattr(tq_utils.tq, "async_kv_batch_put", put)
        asyncio.run(
            worker._write_trajectories_to_tq(
                list(enumerate(internals)), uid="sample", trajectory={"step": 1}, validate=False
            )
        )
        monkeypatch.setattr(tq_utils.tq, "kv_batch_get", lambda **kwargs: stored["fields"])
        data = tq_utils.diffusion_tq_batch_to_dataproto(
            SimpleNamespace(keys=[f"sample_{i}_0" for i in range(2)], partition_id="train")
        )
    worker_batch = _to_diffusion_worker_tensordict(data)
    for field in DIGEST_FIELDS:
        got = worker_batch[field]
        assert got.dtype == torch.int64 and got.shape == (2, 1, STEP_DIGEST_WIDTH)
        for i, trajectory in enumerate(trajectories):
            assert torch.equal(got[i], trajectory[field][0])
