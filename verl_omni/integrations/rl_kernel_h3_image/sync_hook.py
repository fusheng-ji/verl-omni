# SPDX-License-Identifier: Apache-2.0
"""LoRA sync of the H3-Image R/R arm: the actor grid's LoRA -> the rollout replicas' strict binding.

Called from the naive path of ``ActorRolloutRefWorker.update_weights`` (a marked hook in
``verl_omni/workers/engine_workers.py``) when ``RL_KERNEL_H3_IMAGE_MODE=strict`` and the actor
engine is ``rl_kernel_h3_image``:

1. every actor rank: ``engine.rlk_export_lora(<version dir>, rollout_tp)``; rank 0 writes the whole
   BF16 LoRA and the digests every rollout TP rank must hold (one directory per version under
   ``/dev/shm``, never ``/tmp``);
2. the actor ranks holding a rollout server handle (rollout rank 0 of each replica) check once that
   the replica runs :class:`..rollout.RLKernelH3ImageOmniWorkerExtension`, install the strict loop on
   first use (``rlk_h3i_install``: frees the engine DiT, loads the TP shards), then
   ``rlk_h3i_load_lora``; each rollout TP rank's digest must equal the actor's for that rank;
3. a status gather (every rank raises when any failed), older version directories removed.

Upstream's sequencing around the update is kept: resume ``weights``, sync, offload the actor if it
offloads (it does not), clear the KV cache and stamp the step, resume ``kv_cache``. The strict
rollout model is allocated outside vLLM's CuMem pools, so the level-1 sleep leaves it on the GPU.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
from typing import Any

from verl_omni.integrations.rl_kernel_h3_image import common

logger = logging.getLogger(__name__)

SYNC_DIR_ENV = "RL_KERNEL_H3_IMAGE_SYNC_DIR"
DEFAULT_SYNC_ROOT = "/dev/shm/rlk-h3i-lora-sync"
RPC_TIMEOUT_ENV = "RL_KERNEL_H3_IMAGE_RPC_TIMEOUT"
_STATE_ATTR = "_rlk_h3i_sync_state"


class RLKernelSyncError(RuntimeError):
    """The R/R LoRA sync failed; raised on every actor rank."""


def use_rl_kernel_sync(engine: Any) -> bool:
    return common.strict_mode() and callable(getattr(engine, "rlk_export_lora", None))


def _gather(obj: Any) -> list[Any]:
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return [obj]
    out: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj)
    return out


def _fail_all(stage: str, statuses: list[dict[str, Any]]) -> None:
    failed = {s.get("rank"): s["error"] for s in statuses if s.get("error")}
    if failed:
        raise RLKernelSyncError(f"RL-Kernel H3-Image LoRA sync failed at {stage}: {failed}")


def sync_root() -> str:
    root = os.environ.get(SYNC_DIR_ENV) or DEFAULT_SYNC_ROOT
    real = os.path.realpath(root)
    if real == "/tmp" or real.startswith("/tmp/"):
        raise RLKernelSyncError(f"{SYNC_DIR_ENV}={root!r} resolves under /tmp; use /dev/shm or shared storage")
    return root


def run_id() -> str:
    try:
        import ray

        return f"job-{ray.get_runtime_context().get_job_id()}"
    except Exception:
        return "local"


def _per_rank(reply: Any, tp: int, method: str) -> list[dict[str, Any]]:
    """The per-TP-rank dicts of a collective reply (each worker returns every rank's, gathered)."""

    found: dict[int, dict[str, Any]] = {}

    def walk(item: Any) -> None:
        if isinstance(item, list | tuple):
            for x in item:
                walk(x)
        elif isinstance(item, dict):
            rank = item.get("tp_rank", item.get("rank"))
            if rank is None:
                raise RLKernelSyncError(f"{method}: a reply without a rank: {item}")
            if int(rank) in found and found[int(rank)] != item:
                raise RLKernelSyncError(f"{method}: two different replies from rollout rank {rank}")
            found[int(rank)] = item
        elif item is not None:
            raise RLKernelSyncError(f"{method}: unexpected reply {item!r}")

    walk(reply)
    if sorted(found) != list(range(tp)):
        raise RLKernelSyncError(f"{method}: replies from rollout ranks {sorted(found)}, expected 0..{tp - 1}")
    return [found[r] for r in range(tp)]


async def _rpc(rollout: Any, method: str, kwargs: dict[str, Any] | None = None) -> Any:
    if not rollout._ensure_server_handle():
        raise RLKernelSyncError(f"{method}: this actor rank holds no rollout server handle")
    timeout = os.environ.get(RPC_TIMEOUT_ENV)
    return await rollout.server_handle.collective_rpc.remote(
        method, timeout=float(timeout) if timeout else None, kwargs=kwargs or {}, require_ack=True
    )


async def _drive_replica(worker: Any, state: dict[str, Any], export: dict[str, Any], rollout_tp: int) -> dict:
    rollout = worker.rollout
    caps = state["caps"]
    report: dict[str, Any] = {}
    if not state["checked"]:
        info = _per_rank(await _rpc(rollout, "rlk_h3i_info"), rollout_tp, "rlk_h3i_info")
        problems = [
            f"rank {r}: {i}"
            for r, i in enumerate(info)
            if not i.get("is_rl_kernel_extension")
            or i.get("tp") != rollout_tp
            or not i.get("strict_mode")
            or i.get("transition_contract") != caps["transition_contract"]
        ]
        if problems:
            raise RLKernelSyncError(
                "the rollout replica does not run the RL-Kernel H3-Image extension: " + "; ".join(problems)
            )
        bound = [bool(i.get("bound")) for i in info]
        if any(bound) and not all(bound):
            raise RLKernelSyncError(f"the strict loop is bound on some rollout ranks only: {bound}")
        state["bound"] = all(bound)
        state["checked"] = True
    if not state["bound"]:
        t0 = time.perf_counter()
        installed = _per_rank(
            await _rpc(
                rollout,
                "rlk_h3i_install",
                {
                    "transformer_dir": caps["transformer_dir"],
                    "attention": caps["attention"],
                    "lora_gemm": caps["lora_gemm"],
                    "max_rows": caps["max_rows"],
                },
            ),
            rollout_tp,
            "rlk_h3i_install",
        )
        state["bound"] = True
        report["install_s"] = time.perf_counter() - t0
        report["install"] = installed
        logger.warning("RL-Kernel H3-Image rollout bound on replica %s: %s", rollout.replica_rank, installed)
    loaded = _per_rank(
        await _rpc(
            rollout,
            "rlk_h3i_load_lora",
            {"path": export["path"], "scale": export["scale"], "version": export["lora_version"]},
        ),
        rollout_tp,
        "rlk_h3i_load_lora",
    )
    got = [item["digest"] for item in loaded]
    if got != export["rollout_digests"]:
        bad = [r for r in range(rollout_tp) if got[r] != export["rollout_digests"][r]]
        raise RLKernelSyncError(f"rollout ranks {bad} of replica {rollout.replica_rank} hold other LoRA tensors")
    report["loaded"] = loaded
    return report


async def rl_kernel_h3_image_update_weights(worker: Any, global_steps: int | None = None) -> None:
    """The R/R replacement of the naive LoRA sync in ``ActorRolloutRefWorker.update_weights``."""

    from verl.utils.device import set_expandable_segments

    engine = worker.actor.engine
    rollout = worker.rollout
    rollout_tp = int(worker.config.rollout.tensor_model_parallel_size)
    timings: dict[str, float] = {}
    start = time.perf_counter()
    state = getattr(worker, _STATE_ATTR, None)
    error = None
    try:
        if state is None:
            caps = engine.rlk_capabilities()
            state = {
                "caps": caps,
                "run_dir": os.path.join(sync_root(), run_id()),
                "seq": 0,
                "checked": False,
                "bound": False,
            }
            setattr(worker, _STATE_ATTR, state)
        if engine.tp % rollout_tp:
            raise RLKernelSyncError(f"actor TP {engine.tp} is not a multiple of rollout TP {rollout_tp}")
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    _fail_all("precheck", _gather({"rank": engine.rank, "error": error}))

    set_expandable_segments(False)
    if worker.config.rollout.free_cache_engine:
        t0 = time.perf_counter()
        await rollout.resume(tags=["weights"])
        timings["resume_weights"] = time.perf_counter() - t0

    version = f"v{state['seq']:06d}-step{global_steps if global_steps is not None else 'none'}"
    state["seq"] += 1
    version_dir = os.path.join(state["run_dir"], version)
    if engine.rank == 0:
        os.makedirs(version_dir, exist_ok=True)
    _gather(None)  # the directory exists before any rank writes
    t0 = time.perf_counter()
    export = engine.rlk_export_lora(version_dir, rollout_tp)
    timings["export"] = time.perf_counter() - t0

    error, report = None, None
    if rollout._ensure_server_handle():
        try:
            t0 = time.perf_counter()
            report = await _drive_replica(worker, state, export, rollout_tp)
            await rollout.server_handle.clear_kv_cache.remote()
            if global_steps is not None:
                await rollout.server_handle.set_global_steps.remote(global_steps)
            timings["rollout_load"] = time.perf_counter() - t0
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
    statuses = _gather({"rank": engine.rank, "error": error, "drove": report is not None})
    _fail_all("rollout load", statuses)
    drivers = sum(1 for s in statuses if s["drove"])
    if drivers * rollout_tp != engine.tp:
        raise RLKernelSyncError(f"{drivers} actor ranks drove a replica; {engine.tp // rollout_tp} replicas expected")
    if engine.rank == 0:
        _prune_versions(state["run_dir"], keep=version_dir)

    worker._offload_actor_and_empty_cache(timings)
    if worker.config.rollout.free_cache_engine:
        t0 = time.perf_counter()
        await rollout.resume(tags=["kv_cache"])
        timings["resume_kv_cache"] = time.perf_counter() - t0
    worker.base_sync_done = True
    set_expandable_segments(True)
    timings["total"] = time.perf_counter() - start
    if report is not None:
        logger.warning(
            "RL-Kernel H3-Image LoRA sync %s replica %s: version %s %s",
            version,
            rollout.replica_rank,
            export["lora_version"],
            {k: round(v, 3) for k, v in timings.items()},
        )


def _prune_versions(run_dir: str, *, keep: str) -> None:
    try:
        names = os.listdir(run_dir)
    except FileNotFoundError:
        return
    for name in names:
        path = os.path.join(run_dir, name)
        if name.startswith("v") and os.path.isdir(path) and os.path.abspath(path) != os.path.abspath(keep):
            shutil.rmtree(path, ignore_errors=True)
