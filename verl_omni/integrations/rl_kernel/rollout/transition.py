# SPDX-License-Identifier: Apache-2.0
"""Strict H3 transition: ``sample_h3_transition`` replaced by RL-Kernel's ``h3_sample_previous_step``.

FORK-INTERFACE.md "Transition". With ``RL_KERNEL_H3_MODE=strict``, :func:`install_strict_transition`
rebinds the name ``sample_h3_transition`` to :func:`strict_sample_h3_transition` (same signature,
same 5-tuple) in every MiniMax H3 **T2VA** module that holds it (:data:`T2VA_MODULES`):

* ``minimax_h3_flow_grpo.common`` (the definition);
* ``minimax_h3_flow_grpo.vllm_omni_rollout_adapter`` and ``minimax_h3_flow_grpo.diffusers_training_adapter``,
  which bind the name at import (``from .common import sample_h3_transition``), so rebinding
  ``common`` alone would not reach them. The install imports both before rebinding.

No upstream file is edited for this patch. The replacement is defined here, so its ``__module__``
is not the upstream one and its code references ``h3_sample_previous_step``: that is what the
``rl_kernel_h3`` engine checks before it replays (``_check_transition``). Off mode never installs.

Where it is installed:

* every vLLM-Omni diffusion worker process: ``worker_extension`` installs it on import, and the
  worker imports the extension class by qualname when it builds the worker, before the pipeline;
* the actor process: the LoRA sync hook installs it in its precheck on the first sync
  (``on_init_end``), before any actor replay; the engine refuses to replay without it.

MiniMax H3 Image FlowGRPO (``minimax_h3_image_flow_grpo``) imports the same function and is left
alone; a module imported only after the install would bind the strict function through ``common``.
Strict mode is for the T2VA R/R run only (RL-Kernel refuses any ``sde_type`` other than ``cps``).
"""

from __future__ import annotations

import importlib
import os
import threading
from typing import Any

MODE_ENV = "RL_KERNEL_H3_MODE"
# RL-Kernel PR A (#731) contract name; the readback must report exactly this one.
EXPECTED_CONTRACT = "h3-cps-transition-v1"
NAME = "sample_h3_transition"
T2VA_MODULES = (
    "verl_omni.pipelines.minimax_h3_flow_grpo.common",
    "verl_omni.pipelines.minimax_h3_flow_grpo.vllm_omni_rollout_adapter",
    "verl_omni.pipelines.minimax_h3_flow_grpo.diffusers_training_adapter",
)
_lock = threading.Lock()


def strict_mode() -> bool:
    return os.environ.get(MODE_ENV, "off") == "strict"


def strict_sample_h3_transition(
    scheduler: Any,
    sample,
    h3_velocity,
    step: int,
    *,
    noise_level: float,
    sde_type: str,
    generator=None,
    prev_sample=None,
    return_log_prob: bool = True,
):
    """``sample_h3_transition`` on RL-Kernel's strict CPS step.

    Maps the upstream arguments the way ``h3_sample_previous_step`` documents: ``sigmas =
    scheduler.sigmas`` and ``sigma_index = scheduler.index_for_timestep(scheduler.timesteps[step])``
    (the index the scheduler itself resolves). Returns ``(prev_sample, log_prob, prev_sample_mean,
    std_dev_t, sqrt_dt)`` like upstream; the H3 velocity's sign flip (``model_output =
    -h3_velocity``) happens inside RL-Kernel.
    """

    from rl_engine.models.minimax_h3.transition import h3_sample_previous_step

    if not 0 <= step < len(scheduler.timesteps):
        raise IndexError(f"MiniMax H3 scheduler step {step} is out of range.")
    sigma_index = int(scheduler.index_for_timestep(scheduler.timesteps[step]))
    if isinstance(noise_level, int):
        noise_level = float(noise_level)
    return h3_sample_previous_step(
        sample,
        h3_velocity,
        scheduler.sigmas,
        sigma_index,
        noise_level=noise_level,
        sde_type=sde_type,
        generator=generator,
        prev_sample=prev_sample,
        return_log_prob=return_log_prob,
    )


def _modules() -> list[Any]:
    return [importlib.import_module(name) for name in T2VA_MODULES]


def rl_kernel_contract() -> str:
    from rl_engine.models.minimax_h3 import transition

    return transition.CONTRACT


def upstream_transition() -> Any:
    """The upstream ``sample_h3_transition`` (recorded when this module is first imported)."""

    if _upstream is None:
        raise RuntimeError("this module was (re)imported after the upstream sample_h3_transition was replaced")
    return _upstream


def install_strict_transition() -> str | None:
    """Rebind ``sample_h3_transition`` in :data:`T2VA_MODULES` (strict mode only; idempotent).

    Returns the readback, or ``None`` (and changes nothing) unless ``RL_KERNEL_H3_MODE=strict``.
    Refuses (raises, before changing anything) when RL-Kernel reports a contract other than
    :data:`EXPECTED_CONTRACT` or a module holds a third function under the name.
    """

    if not strict_mode():
        return None
    contract = rl_kernel_contract()
    if contract != EXPECTED_CONTRACT:
        raise RuntimeError(f"RL-Kernel transition contract {contract!r} != expected {EXPECTED_CONTRACT!r}")
    upstream = upstream_transition()
    with _lock:
        modules = _modules()
        for module in modules:
            current = getattr(module, NAME)
            if current is not upstream and current is not strict_sample_h3_transition:
                raise RuntimeError(f"{module.__name__}.{NAME} is neither upstream nor strict: {current!r}")
        for module in modules:
            setattr(module, NAME, strict_sample_h3_transition)
    return installed_transition_contract()


def installed_transition_contract() -> str | None:
    """Readback: the contract every T2VA module runs (``None`` = upstream everywhere)."""

    upstream = upstream_transition()
    held = {module.__name__: getattr(module, NAME) for module in _modules()}
    if all(fn is upstream for fn in held.values()):
        return None
    if all(fn is strict_sample_h3_transition for fn in held.values()):
        return rl_kernel_contract()
    return "mixed:" + ",".join(f"{name}={getattr(fn, '__module__', '?')}" for name, fn in held.items())


def require_strict_transition() -> str:
    """Install (if needed) and check the readback; raises unless the strict transition is active."""

    readback = install_strict_transition()
    if readback != EXPECTED_CONTRACT:
        raise RuntimeError(f"strict H3 transition not active in this process (readback {readback!r})")
    return readback


def uninstall_strict_transition() -> None:
    """Tests only: put the upstream transition back in every T2VA module."""

    upstream = upstream_transition()
    with _lock:
        for module in _modules():
            setattr(module, NAME, upstream)


def _record_upstream() -> Any:
    fn = getattr(importlib.import_module(T2VA_MODULES[0]), NAME)
    return None if getattr(fn, "__module__", None) == __name__ else fn


# The upstream function, for the off-mode checks, uninstall (tests) and the readback.
_upstream: Any = _record_upstream()
