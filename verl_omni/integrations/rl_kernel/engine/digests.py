# SPDX-License-Identifier: Apache-2.0
"""Per-SDE-step trajectory digests shared by the R/R rollout and the ``rl_kernel_h3`` actor.

Layout (FORK-INTERFACE.md, "Per-step trajectory digests"). For each sample ``b`` and each selected
SDE step ``s`` (the order of ``all_latents``), the rollout stores two int64 fields

* ``rlk_h3_velocity_digest[b, s] = h3_pair_digest(velocity_video, velocity_audio)``
* ``rlk_h3_mean_digest[b, s] = h3_pair_digest(prev_sample_mean_video, prev_sample_mean_audio)``

of shape ``(B, n_sde_steps, 4)``. The tensors digested are exactly the ones that enter and leave
``sample_h3_transition`` for that sample:

* velocity: the transformer's velocity rows of the update mask (``velocity[update_mask]``), as FP32;
* mean: the transition's ``prev_sample_mean`` (its third output), as FP32.

``h3_pair_digest`` concatenates RL-Kernel's ``exact_digest`` (two wrap-around int64 checksums of the
tensor's bytes, ``rl_engine.validation.models.h3_parallel_model.exact_digest``) of the video tensor and
of the audio tensor: ``[video_0, video_1, audio_0, audio_1]``. The bytes of a contiguous FP32 tensor
do not depend on a leading singleton batch dimension, so ``(n, 96)`` and ``(1, n, 96)`` agree.

A *mismatch* is one (sample, step, modality) whose two checksums differ; ``count_mismatches`` counts
them, so one pass compares ``2 * B * n_sde_steps`` digests per field.

This module imports only torch at import time (RL-Kernel lazily), so the vLLM-Omni worker processes
can import it.
"""

from __future__ import annotations

import torch

__all__ = [
    "VELOCITY_DIGEST_FIELD",
    "MEAN_DIGEST_FIELD",
    "DIGEST_WIDTH",
    "exact_digest",
    "h3_pair_digest",
    "count_mismatches",
]

VELOCITY_DIGEST_FIELD = "rlk_h3_velocity_digest"
MEAN_DIGEST_FIELD = "rlk_h3_mean_digest"
# [video checksum 0, video checksum 1, audio checksum 0, audio checksum 1]
DIGEST_WIDTH = 4
_MODALITIES = 2


def exact_digest(tensor: torch.Tensor) -> list[int]:
    """RL-Kernel's ``exact_digest`` (two int64 checksums of the tensor's bytes)."""
    from rl_engine.validation.models.h3_parallel_model import exact_digest as _rlk_exact_digest

    return _rlk_exact_digest(tensor)


def h3_pair_digest(video: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
    """``int64 (4,)`` digest of one sample's video and audio tensors (cast to FP32, made contiguous)."""
    words = exact_digest(video.detach().float().contiguous()) + exact_digest(audio.detach().float().contiguous())
    return torch.tensor(words, dtype=torch.int64)


def count_mismatches(expected: torch.Tensor, actual: torch.Tensor) -> int:
    """Number of (sample, step, modality) digests that differ between two ``(..., 4)`` int64 tensors."""
    expected = torch.as_tensor(expected).to("cpu", torch.int64)
    actual = torch.as_tensor(actual).to("cpu", torch.int64)
    if expected.shape != actual.shape or expected.shape[-1] != DIGEST_WIDTH:
        raise ValueError(f"digest shapes differ or are not (..., {DIGEST_WIDTH}): {expected.shape} vs {actual.shape}")
    differs = (expected != actual).reshape(*expected.shape[:-1], _MODALITIES, DIGEST_WIDTH // _MODALITIES)
    return int(differs.any(dim=-1).sum().item())
