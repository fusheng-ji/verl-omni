# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch


def velocity_abs_diff(train_velocity: torch.Tensor, rollout_velocity: torch.Tensor) -> float:
    """Max abs diff for bitwise R/R checks (same shape required)."""
    if train_velocity.shape != rollout_velocity.shape:
        raise ValueError("velocity shape mismatch")
    return (train_velocity.float() - rollout_velocity.float()).abs().max().item()


def prev_sample_mean_abs_diff(train_mean: torch.Tensor, rollout_mean: torch.Tensor) -> float:
    if train_mean.shape != rollout_mean.shape:
        raise ValueError("prev_sample_mean shape mismatch")
    return (train_mean.float() - rollout_mean.float()).abs().max().item()


def register_rl_kernel_metrics() -> None:
    """Hook point for trainer metric registry (implemented in a follow-up commit)."""
    return None
