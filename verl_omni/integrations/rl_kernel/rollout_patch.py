# SPDX-License-Identifier: Apache-2.0
"""Apply RL-Kernel strict vLLM-Omni H3 layers on rollout workers."""
from __future__ import annotations

import os


def should_patch_rollout() -> bool:
    return os.environ.get("RL_KERNEL_H3_MODE", "off") in ("strict", "audit")


def patch_rollout_model(model) -> None:
    if not should_patch_rollout():
        return
    raise NotImplementedError(
        "RL-Kernel rollout patch not wired yet; use vLLM-Omni adapter from RL-Kernel #575"
    )
