# SPDX-License-Identifier: Apache-2.0
"""``rl_kernel_h3`` actor engine (RL-Kernel H3 grid, fork ``rl-kernel/h3`` only).

Kept import-light on purpose: ``digests`` is imported by the vLLM-Omni worker processes. The engine
class lives in ``h3_engine`` (registered by ``verl_omni.workers.engine``), its configs in ``config``.
"""
