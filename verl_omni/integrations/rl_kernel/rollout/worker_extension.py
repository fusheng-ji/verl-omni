# SPDX-License-Identifier: Apache-2.0
"""vLLM-Omni worker extension of the R/R arm: verl-omni's colocate extension + RL-Kernel's H3 binding.

Selected with ``+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.worker_extension_cls=`` this
module's :data:`EXTENSION_QUALNAME`. How the value reaches the diffusion workers (read at verl
2b4ed682, verl-omni a634f4d8, vLLM-Omni 6039984e; ``rollout-notes.md`` has the line references):

1. verl ``vLLMHttpServer.launch_server`` builds ``args = {..., "worker_extension_cls":
   self._get_worker_extension_cls(), ..., **engine_kwargs}`` with ``engine_kwargs =
   rollout.engine_kwargs.vllm_omni``; the later key wins, and ``vLLMOmniHttpServer`` replaces
   verl's managed-argument check with the strategy's ``preprocess_engine_kwargs`` (which only pops
   ``output_mode``), so the override is accepted;
2. ``build_cli_args_from_config`` + the vLLM-Omni serve parser turn it into
   ``--worker-extension-cls`` and back; ``OmniEngineArgs.from_cli_args`` keeps it and
   ``_drop_defaulted_engine_args`` keeps it (it differs from the default);
3. ``DiffusionStrategy.prepare_engine_args`` keeps it (``worker_extension_cls`` is a diffusion
   runtime field of the ingress allowlist) and ``AsyncOmni(**engine_args)`` puts it in
   ``OmniDiffusionConfig.worker_extension_cls``;
4. ``MultiprocExecutor`` passes ``od_config.worker_extension_cls`` to every spawned
   ``WorkerProc``, whose ``_prepare_worker_class`` imports it by qualname (this import runs this
   module, see below) and builds ``type(name, (extension, DiffusionWorker), {})``.

Steps 2-4 are the path the stock colocate extension already takes; the CPU test
``test_rl_kernel_worker_extension_on_cpu.py`` runs steps 1-3 with the pinned parsers. The sync hook
still calls :meth:`RLKernelH3OmniWorkerExtension.rlk_h3_extension_info` before first use and
refuses to continue unless every TP rank reports this class (fail closed).

Importing this module in strict mode installs the strict H3 transition in the importing process
(the vLLM-Omni diffusion workers), see ``transition.py``.
"""

from __future__ import annotations

from typing import Any

from rl_engine.integrations.engines.rollout.vllm.h3_omni_worker import H3OmniWorkerExtension, _all_ranks

from verl_omni.integrations.rl_kernel.rollout import transition as _transition
from verl_omni.workers.rollout.vllm_rollout.utils import vLLMOmniColocateWorkerExtension

EXTENSION_QUALNAME = "verl_omni.integrations.rl_kernel.rollout.worker_extension.RLKernelH3OmniWorkerExtension"

# Installed on import, in every process that imports the extension (no-op unless strict).
_transition.install_strict_transition()


class RLKernelH3OmniWorkerExtension(vLLMOmniColocateWorkerExtension, H3OmniWorkerExtension):
    """verl-omni's colocate extension (custom pipeline, IPC sync, LoRA hijack) + RL-Kernel's H3 binding.

    RL-Kernel's methods (``rlk_h3_install``, ``rlk_h3_load_lora``, ``rlk_h3_lora_digests``,
    ``rlk_h3_report``) run on every TP rank and reply with every rank's result (they gather over the
    TP group, because vLLM-Omni's ``collective_rpc`` returns rank 0's reply only).

    Once the binding is installed the DiT that vLLM's LoRA layers wrap is released and never runs
    again, so the stock adapter sync (``update_weights_from_ipc``) is refused instead of silently
    loading a LoRA nothing uses.
    """

    @_all_ranks
    def rlk_h3_extension_info(self) -> dict[str, Any]:
        """Fail-closed check of the sync hook: which extension and transition this rank runs."""

        from rl_engine.integrations.engines.rollout.vllm import h3_omni_model as om
        from vllm.distributed.parallel_state import get_tp_group

        group = get_tp_group()
        return {
            "extension": EXTENSION_QUALNAME,
            "is_rl_kernel_extension": isinstance(self, RLKernelH3OmniWorkerExtension),
            "worker_class": type(self).__name__,
            "tp": group.world_size,
            "tp_rank": group.rank_in_group,
            "strict_mode": _transition.strict_mode(),
            "transition_contract": _transition.installed_transition_contract(),
            "binding_contract": om.CONTRACT,
            "bound": self._rlk_h3 is not None,
        }

    def update_weights_from_ipc(self, *args: Any, **kwargs: Any):
        if self._rlk_h3 is not None:
            raise RuntimeError(
                "the RL-Kernel H3 binding is installed on this worker: the stock LoRA sync "
                "(update_weights_from_ipc) would not reach the bound model; use rlk_h3_load_lora"
            )
        return super().update_weights_from_ipc(*args, **kwargs)
