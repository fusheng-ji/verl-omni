# SPDX-License-Identifier: Apache-2.0
"""Apply RL-Kernel strict Diffusers H3 blocks before FSDP wrap."""
from __future__ import annotations

import os


def should_patch_actor() -> bool:
    return os.environ.get("RL_KERNEL_H3_MODE", "off") in ("strict", "audit")


def patch_actor_model(model) -> None:
    if not should_patch_actor():
        return
    raise NotImplementedError(
        "RL-Kernel actor patch not wired yet; pin RL-Kernel #574/#575 and import training provider"
    )
