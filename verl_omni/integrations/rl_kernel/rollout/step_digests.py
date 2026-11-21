# SPDX-License-Identifier: Apache-2.0
"""Rollout side of the per-SDE-step trajectory digests (FORK-INTERFACE.md).

The layout is the engine branch's (``verl_omni/integrations/rl_kernel/engine/digests.py``, the one
definition both sides import): ``rlk_h3_velocity_digest`` / ``rlk_h3_mean_digest`` of shape
``(B, n_sde_steps, 4)``, each row ``h3_pair_digest(video, audio)``, with the velocity = the
transformer's velocity rows of the update mask as FP32 and the mean = the transition's
``prev_sample_mean`` (third output) as FP32.

``MiniMaxH3PipelineWithLogProb.diffuse`` creates a :class:`StepDigestRecorder` in strict mode only,
records every selected SDE step and adds :meth:`StepDigestRecorder.fields` to the trajectory, next
to ``all_latents`` / ``all_next_latents``. The fields then travel like the other replay fields:
``forward`` lists them in ``replay_fields`` (the ``rl`` metadata group), the diffusion strategy
copies every ``rl`` key into the rollout's ``extra_fields``, the agent loops carry every tensor
extra field (the TransferQueue loop as a row field), ``diffusion_tq_batch_to_dataproto`` stacks them
into ``DataProto.batch`` and ``_to_diffusion_worker_tensordict`` keeps them for the actor workers.
"""

from __future__ import annotations

import torch

from verl_omni.integrations.rl_kernel.engine.digests import MEAN_DIGEST_FIELD, VELOCITY_DIGEST_FIELD, h3_pair_digest


def batch_pair_digest(video: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
    """``(B, 4)`` int64: :func:`h3_pair_digest` of each sample of ``(B, rows, width)`` tensors."""

    if video.shape[0] != audio.shape[0]:
        raise ValueError(f"video batch {video.shape[0]} != audio batch {audio.shape[0]}")
    return torch.stack([h3_pair_digest(video[b], audio[b]) for b in range(video.shape[0])])


class StepDigestRecorder:
    """Digests of the H3 velocity and ``prev_sample_mean`` at each selected SDE step."""

    def __init__(self) -> None:
        self._velocity: list[torch.Tensor] = []
        self._mean: list[torch.Tensor] = []

    def record(
        self,
        video_velocity: torch.Tensor,
        audio_velocity: torch.Tensor,
        video_mean: torch.Tensor,
        audio_mean: torch.Tensor,
    ) -> None:
        """One selected step: the velocities passed to ``sample_h3_transition`` and the means it returned."""

        self._velocity.append(batch_pair_digest(video_velocity, audio_velocity))
        self._mean.append(batch_pair_digest(video_mean, audio_mean))

    def __len__(self) -> int:
        return len(self._velocity)

    def fields(self) -> dict[str, torch.Tensor]:
        """``{field: (B, n_sde_steps, 4) int64}`` for the trajectory."""

        if not self._velocity:
            raise RuntimeError("no SDE step was recorded")
        return {
            VELOCITY_DIGEST_FIELD: torch.stack(self._velocity, dim=1),
            MEAN_DIGEST_FIELD: torch.stack(self._mean, dim=1),
        }
