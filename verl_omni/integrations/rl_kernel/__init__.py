# SPDX-License-Identifier: Apache-2.0
"""RL-Kernel strict routing for MiniMax-H3 (train + rollout). See README.md."""

from verl_omni.integrations.rl_kernel.manifest import load_manifest
from verl_omni.integrations.rl_kernel.metrics import register_rl_kernel_metrics

__all__ = ["load_manifest", "register_rl_kernel_metrics"]
