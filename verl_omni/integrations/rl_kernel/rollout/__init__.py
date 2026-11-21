# SPDX-License-Identifier: Apache-2.0
"""RL-Kernel H3 rollout side (R/R arm): worker extension, LoRA sync hook, strict transition, step digests.

Modules are imported where they are used (the worker extension pulls in vLLM-Omni and RL-Kernel),
so importing this package has no side effects.
"""
