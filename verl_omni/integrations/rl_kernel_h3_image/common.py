# SPDX-License-Identifier: Apache-2.0
"""Names, the mode switch and the per-step digests shared by the rollout and the actor.

Imports only torch at module import (RL-Kernel lazily), so the vLLM-Omni worker processes and the
trainer driver can import it.

Per-step digests. For each sample ``b`` and each SDE-window step ``s`` (the order of
``all_latents``), the rollout stores three int64 fields of shape ``(B, n_sde_steps, 2)``, each row
RL-Kernel's ``exact_digest`` (two wrap-around int64 checksums of the tensor's bytes,
``h3_parallel_model.exact_digest``) of a contiguous FP32 tensor:

* ``rlk_h3i_input_digest``: the image rows that entered the step (``all_latents[:, s]``);
* ``rlk_h3i_velocity_digest``: the strict transformer's velocity of those rows;
* ``rlk_h3i_mean_digest``: the strict CPS transition's ``prev_sample_mean``.

The actor computes the same three on its replay; a mismatch is one (sample, step) whose two
checksums differ.
"""

from __future__ import annotations

import os

import torch

MODE_ENV = "RL_KERNEL_H3_IMAGE_MODE"
STRATEGY = "rl_kernel_h3_image"
METRIC_PREFIX = "rollout_corr/rlk_"
INPUT_DIGEST_FIELD = "rlk_h3i_input_digest"
VELOCITY_DIGEST_FIELD = "rlk_h3i_velocity_digest"
MEAN_DIGEST_FIELD = "rlk_h3i_mean_digest"
DIGEST_FIELDS = (INPUT_DIGEST_FIELD, VELOCITY_DIGEST_FIELD, MEAN_DIGEST_FIELD)
DIGEST_WIDTH = 2
# The recipe's LoRA targets (run_minimax_h3_image_lora.sh); RL-Kernel's grid attaches exactly these.
RECIPE_LORA_TARGETS = ("to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2")


def strict_mode() -> bool:
    return os.environ.get(MODE_ENV, "off") == "strict"


def exact_digest(tensor: torch.Tensor) -> torch.Tensor:
    """``int64 (2,)``: RL-Kernel's ``exact_digest`` of the tensor as contiguous FP32."""

    from rl_engine.validation.models.h3_parallel_model import exact_digest as _exact

    return torch.tensor(_exact(tensor.detach().float().contiguous()), dtype=torch.int64)


def count_mismatches(expected: torch.Tensor, actual: torch.Tensor) -> int:
    """Number of digests (rows of width 2) that differ between two ``(..., 2)`` int64 tensors."""

    expected = torch.as_tensor(expected).to("cpu", torch.int64)
    actual = torch.as_tensor(actual).to("cpu", torch.int64)
    if expected.shape != actual.shape or expected.shape[-1] != DIGEST_WIDTH:
        raise ValueError(f"digest shapes differ or are not (..., {DIGEST_WIDTH}): {expected.shape} vs {actual.shape}")
    return int((expected != actual).any(dim=-1).sum().item())


def strict_sample_h3_transition(
    scheduler,
    sample: torch.Tensor,
    h3_velocity: torch.Tensor,
    step: int,
    *,
    noise_level: float,
    sde_type: str,
    generator=None,
    prev_sample=None,
    return_log_prob: bool = True,
):
    """verl-omni's ``sample_h3_transition`` on RL-Kernel's strict CPS step (``h3-cps-transition-v1``).

    Same arguments and 5-tuple ``(prev_sample, log_prob, prev_sample_mean, std_dev_t, sqrt_dt)``.
    ``sigmas = scheduler.sigmas`` and ``sigma_index = scheduler.index_for_timestep(scheduler.timesteps[step])``,
    the index the scheduler itself resolves; the log-prob mean is RL-Kernel's fixed-order row mean.
    """

    from rl_engine.models.minimax_h3.transition import h3_sample_previous_step

    if not 0 <= step < len(scheduler.timesteps):
        raise IndexError(f"MiniMax H3 scheduler step {step} is out of range.")
    sigma_index = int(scheduler.index_for_timestep(scheduler.timesteps[step]))
    return h3_sample_previous_step(
        sample,
        h3_velocity,
        scheduler.sigmas,
        sigma_index,
        noise_level=float(noise_level),
        sde_type=sde_type,
        generator=generator,
        prev_sample=prev_sample,
        return_log_prob=return_log_prob,
    )


def transition_contract() -> str:
    from rl_engine.models.minimax_h3 import transition

    return transition.CONTRACT
